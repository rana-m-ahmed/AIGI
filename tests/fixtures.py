"""Builds a miniature but schema-faithful copy of every source, plus a local HTTP server with
Range support that stands in for huggingface.co, the Open Images bucket and the B-Free host."""
from __future__ import annotations

import hashlib
import http.server
import io
import json
import os
import re
import subprocess
import tarfile
import threading
import zipfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageFilter

from conftest import photo


def _img(seed: int, h: int, w: int, fake: bool) -> np.ndarray:
    a = photo(h, w, seed=seed)
    if fake:   # generator-ish: smoother + slightly saturated
        im = Image.fromarray(a).filter(ImageFilter.GaussianBlur(0.8))
        a = np.asarray(im).astype(np.float32)
        a = np.clip((a - a.mean()) * 1.05 + a.mean(), 0, 255).astype(np.uint8)
    return a


def _enc(a, fmt, **kw) -> bytes:
    b = io.BytesIO()
    Image.fromarray(a).save(b, format=fmt, **kw)
    return b.getvalue()


def _jpeg(a, rng) -> bytes:
    return _enc(a, "JPEG", quality=int(rng.integers(72, 96)), subsampling=int(rng.choice([0, 2, 2, 2])))


def _write_parquet(path: str, rows: list[dict], rg: int, image_struct: bool = True, img_key="image") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = {k: [r[k] for r in rows] for k in rows[0]}
    if image_struct:
        cols[img_key] = [{"bytes": b, "path": None} for b in cols[img_key]]
    t = pa.table(cols)
    pq.write_table(t, path, row_group_size=rg)


class _RangeHandler(http.server.SimpleHTTPRequestHandler):
    root = "."

    def log_message(self, *a):  # silence
        pass

    def translate_path(self, path):
        path = path.split("?")[0]
        m = re.match(r"^/hf/datasets/([^/]+/[^/]+)/resolve/main/(.+)$", path)
        if m:
            return os.path.join(self.root, "hf", "datasets", m.group(1), m.group(2))
        if path.endswith("/"):
            return os.path.join(self.root, path.lstrip("/"), "index.html")
        return os.path.join(self.root, path.lstrip("/"))

    def _serve(self, head: bool):
        p = self.translate_path(self.path)
        if not os.path.isfile(p):
            self.send_error(404)
            return
        size = os.path.getsize(p)
        rng = self.headers.get("Range")
        start, end, code = 0, size - 1, 200
        if rng:
            m = re.match(r"bytes=(\d+)-(\d*)", rng)
            start = int(m.group(1))
            end = int(m.group(2)) if m.group(2) else size - 1
            end = min(end, size - 1)
            code = 206
        self.send_response(code)
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if head:
            return
        with open(p, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left:
                c = f.read(min(left, 1 << 20))
                if not c:
                    break
                self.wfile.write(c)
                left -= len(c)

    def do_GET(self):
        self._serve(False)

    def do_HEAD(self):
        self._serve(True)


def serve(root: str) -> tuple[http.server.ThreadingHTTPServer, int]:
    h = type("H", (_RangeHandler,), {"root": root})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def build(root: str, port: int) -> dict:
    rng = np.random.default_rng(7)
    seed = [10_000]

    def nxt():
        seed[0] += 1
        return seed[0]
    hf = os.path.join(root, "hf", "datasets")

    # ------------------------------------------------ OpenFake
    of = os.path.join(hf, "ComplexDataLab", "OpenFake")
    train_gens = ["flux.1-dev", "sdxl-base-1.0", "sd-1.5", "ideogram-3.0", "midjourney-6", "dall-e-3",
                  "gpt-image-1", "hunyuan-image"]
    test_only = ["gpt-image-2", "midjourney-7", "recraft-v3"]

    def of_rows(n, gens, real_share, split):
        rows = []
        for i in range(n):
            s = nxt()
            real = rng.random() < real_share
            if real:
                pexels = rng.random() < 0.15
                a = _img(s, int(rng.integers(380, 620)), int(rng.integers(420, 700)), False)
                data, model = _jpeg(a, rng), ("pexels" if pexels else "laion")
                date = "2023-09-01" if pexels else "2021-05-01"
            else:
                g = gens[i % len(gens)]
                a = _img(s, int(rng.integers(512, 768)), int(rng.integers(512, 768)), True)
                data = _enc(a, "PNG") if rng.random() < 0.8 else _enc(a, "JPEG", quality=92)
                model, date = g, "2025-01-01"
            prompt = f"prompt {split} {s % 997} {'cat' if s % 2 else 'city'}"
            rows.append({"image": data, "prompt": prompt, "label": "real" if real else "fake", "model": model,
                         "type": "t2i", "release_date": date, "row_id": str(s),
                         "image_sha256": hashlib.sha256(data).hexdigest(), "prompt_kind": "x",
                         "prompt_model": "x", "prompt_revision": "1", "prompt_version": "1"})
        return rows
    for k in range(4):
        _write_parquet(os.path.join(of, "core", f"train-{k:05d}-of-00004.parquet"), of_rows(90, train_gens, 0.5, "tr"), 15)
    for k in range(2):
        _write_parquet(os.path.join(of, "core", f"test-{k:05d}-of-00002.parquet"),
                       of_rows(40, train_gens[:3] + test_only, 0.4, "te"), 10)
    # real supplement schema (verified 2026-12-05): model, base_model, model_version_name, free-form
    # names; one model is a held-out core/test generator spelled differently ("Recraft V3" vs "recraft-v3")
    cv = of_rows(40, ["PonyXL Art", "DreamShaper", "Recraft V3"], 0.0, "cv")
    for r in cv:
        r["base_model"] = {"PonyXL Art": "Pony", "DreamShaper": "SD 1.5", "Recraft V3": "Recraft"}[r["model"]]
        r["model_version_name"] = "v1"
    _write_parquet(os.path.join(of, "supplement", "civitai", "2026-11", "train-00000-of-00001.parquet"), cv, 10)
    _write_parquet(os.path.join(of, "reddit", "test-00000-of-00001.parquet"),
                   of_rows(30, ["unknown-reddit"], 0.5, "rd"), 10)
    open(os.path.join(of, "README.md"), "w").write("fixture")

    # ------------------------------------------------ Community Forensics (one row group per file)
    cfd = os.path.join(hf, "OwensLab", "CommunityForensics-Small")
    # real CF naming: many free-form HF ids with no recognisable family in the name
    cf_gens = ([f"user{i}/sd15-finetune-{i}" for i in range(6)] + [f"artist{i}/onimai-characters-{i}" for i in range(6)]
               + ["stylegan2-ffhq", "dall-e-3-cf", "pixart-alpha", "openai/improved-ddpm-cifar"])
    arch_of = lambda m: "GAN" if "gan" in m else ("PixDiff" if "ddpm" in m else "LatDiff")  # noqa: E731
    for k in range(3):
        rows = []
        for i in range(70):
            s = nxt()
            real = i % 2 == 0
            if real:
                # real release: reals name their dataset in model_name; real_source is "N/A"
                model = ["COCO", "FFHQ", "VISION", "LandscapesHQ"][i // 2 % 4]
                a = _img(s, int(rng.integers(400, 700)), int(rng.integers(400, 700)), False)
                data, src = (_enc(a, "PNG") if model == "FFHQ" else _jpeg(a, rng)), "N/A"
            else:
                # as on the dataset card, fakes ALSO carry real_source (the prompts' real set)
                src, model = "LAION", cf_gens[(i + k * 7) % len(cf_gens)]
                a = _img(s, 512, 512, True)
                data = _enc(a, "PNG")
            rows.append({"image_data": data, "model_name": model, "label": 0 if real else 1,   # int64 on HF
                         "architecture": "Real" if real else arch_of(model),
                         "subset": "systematic", "real_source": src, "nsfw_flag": bool(i == 13),
                         "format": "png", "resolution": "512"})
        _write_parquet(os.path.join(cfd, "data", f"HFCF_small_{k}.parquet"), rows, 10 ** 6, image_struct=False)
    open(os.path.join(cfd, "README.md"), "w").write("fixture")

    # ------------------------------------------------ DDA split zip + COCO originals
    dd = os.path.join(hf, "Junwei-Xi", "DDA-Training-Set")
    stage = os.path.join(root, "_dda_stage", "DDA-Training-Set")
    coco = os.path.join(root, "kaggle_input", "coco-2017-dataset", "coco2017", "train2017")
    os.makedirs(os.path.join(stage, "real"), exist_ok=True)
    os.makedirs(os.path.join(stage, "sd2.0"), exist_ok=True)       # real release: real/ + sd2.0/
    for d_ in ("real", "sd2.0"):                                     # + editor junk in each folder
        os.makedirs(os.path.join(stage, d_, ".vscode"), exist_ok=True)
        open(os.path.join(stage, d_, ".vscode", "settings.json"), "w").write("{}")
    os.makedirs(coco, exist_ok=True)
    for i in range(60):
        cid = 100000 + i
        a = _img(nxt(), 480, 640, False)
        jb = _jpeg(a, rng)
        open(os.path.join(coco, f"{cid:012d}.jpg"), "wb").write(jb)
        real = np.asarray(Image.open(io.BytesIO(jb)).convert("RGB"))
        Image.fromarray(real).save(os.path.join(stage, "real", f"{cid:012d}.png"))
        rec = np.asarray(Image.fromarray(real).filter(ImageFilter.GaussianBlur(0.6)))
        Image.fromarray(rec).save(os.path.join(stage, "sd2.0", f"{cid:012d}.png"))
    os.makedirs(dd, exist_ok=True)
    subprocess.check_call(["zip", "-q", "-r", "-s", "2m", os.path.join(dd, "DDA-Training-Set_split.zip"),
                           "DDA-Training-Set"], cwd=os.path.join(root, "_dda_stage"))
    parts = sorted(f for f in os.listdir(dd) if f.startswith("DDA-Training-Set_split.z") and not f.endswith(".zip"))
    parts.append("DDA-Training-Set_split.zip")
    open(os.path.join(dd, "README.md"), "w").write("fixture")

    # ------------------------------------------------ B-Free
    bf = os.path.join(root, "bfree")
    os.makedirs(bf, exist_ok=True)
    zr = zipfile.ZipFile(os.path.join(bf, "real_coco.zip"), "w")
    zo = zipfile.ZipFile(os.path.join(bf, "inpainted_origBG.zip"), "w")
    zi = zipfile.ZipFile(os.path.join(bf, "inpainted.zip"), "w")
    zm = zipfile.ZipFile(os.path.join(bf, "masks_and_bbox.zip"), "w")
    for i in range(40):
        stem = f"{200000 + i:012d}"
        a = _img(nxt(), 512, 512, False)
        zr.writestr(f"real/{stem}.jpg", _jpeg(a, rng))
        y0, x0 = int(rng.integers(60, 250)), int(rng.integers(60, 250))
        f = a.copy()
        f[y0:y0 + 180, x0:x0 + 180] = _img(nxt(), 180, 180, True)
        zo.writestr(f"origBG/{stem}.png", _enc(f, "PNG"))
        zi.writestr(f"inpainted/{stem}.png", _enc(_img(nxt(), 512, 512, True), "PNG"))
        m = np.zeros((512, 512), np.uint8)
        m[y0:y0 + 180, x0:x0 + 180] = 255
        zm.writestr(f"masks/{stem}_mask.png", _enc(m, "PNG"))
    for z in (zr, zo, zi, zm):
        z.close()
    with open(os.path.join(bf, "index.html"), "w") as fh:
        fh.write("<html>" + "".join(f'<a href="{n}">{n}</a>' for n in
                                    ["real_coco.zip", "inpainted_origBG.zip", "inpainted.zip", "masks_and_bbox.zip"]) + "</html>")

    # ------------------------------------------------ Open Images over HTTP
    oi = os.path.join(root, "oi", "train")
    os.makedirs(oi, exist_ok=True)
    ids = []
    # 340 train IDs: NB-0 excludes the 80 benchmark IDs and sizes the quota by the measured pass
    # rate (~0.6 here: the watermark gate drops ~40% of fixture images), so 220 was too few.
    # Images 220+ use their own RNG so the rest of the fixture world is unchanged.
    n_train = 340
    for i in range(n_train + 180):
        iid = hashlib.md5(str(i).encode()).hexdigest()[:16]
        ids.append(iid)
        if i < 220:
            a = _img(nxt(), int(rng.integers(500, 768)), int(rng.integers(600, 1024)), False)
            open(os.path.join(oi, f"{iid}.jpg"), "wb").write(_jpeg(a, rng))
        elif i < n_train:
            r2 = np.random.default_rng(10 ** 6 + i)
            a = _img(10 ** 6 + i, int(r2.integers(500, 768)), int(r2.integers(600, 1024)), False)
            open(os.path.join(oi, f"{iid}.jpg"), "wb").write(_jpeg(a, r2))
    with open(os.path.join(root, "oi", "ids.csv"), "w") as fh:
        # boxable-list header; quoted titles with commas, "NaN" rotation, no trailing newline (as released)
        fh.write("ImageID,Subset,OriginalURL,OriginalLandingURL,License,AuthorProfileURL,Author,Title,"
                 "OriginalSize,OriginalMD5,Thumbnail300KURL,Rotation\n")
        lines = []
        for i, iid in enumerate(ids):
            rot = "NaN" if i % 3 == 0 else ("0.0" if i % 3 == 1 else "")
            lines.append(f"{iid},{'train' if i < n_train else 'validation'},http://x,http://y,cc-by,http://a,"
                         f'"Doe, Jane","A title, with commas",1,md5,http://t,{rot}')
        lines.append(f"{ids[0]}x,train,http://x,http://y,cc-by,http://a,me,t,1,md5,http://t,90.0")  # rotated
        fh.write("\n".join(lines))

    # ------------------------------------------------ Kaggle-attached folders
    ki = os.path.join(root, "kaggle_input")
    for style in ("impressionism", "baroque"):
        d = os.path.join(ki, "wikiart", style)
        os.makedirs(d, exist_ok=True)
        for i in range(45):
            open(os.path.join(d, f"w{style}{i}.jpg"), "wb").write(_jpeg(_img(nxt(), 420, 520, False), rng))
    # Kaggle tiny-genimage keeps GenImage's own folder names; one generator sits one level deeper
    gi_dirs = {"adm": "imagenet_ai_0508_adm/train", "glide": "imagenet_glide/train",
               "stable_diffusion_v_1_5": "tiny_genimage_data/imagenet_ai_0424_sdv5/train",
               "midjourney": "imagenet_midjourney/train", "biggan": "imagenet_ai_0419_biggan/train"}
    for g, sub_dir in gi_dirs.items():
        d = os.path.join(ki, "tiny-genimage", sub_dir, "ai")
        n_ = os.path.join(ki, "tiny-genimage", sub_dir, "nature")
        os.makedirs(d, exist_ok=True)
        os.makedirs(n_, exist_ok=True)
        size = 128 if g == "biggan" else (256 if g in ("adm", "glide") else 512)
        for i in range(20):
            Image.fromarray(_img(nxt(), size, size, True)).save(os.path.join(d, f"{g}{i}.png"))
            open(os.path.join(n_, f"n{g}{i}.JPEG"), "wb").write(_jpeg(_img(nxt(), 300, 400, False), rng))
    for lab, sub in (("real", "0_real"), ("fake", "1_fake")):
        d = os.path.join(ki, "chameleon", sub)
        os.makedirs(d, exist_ok=True)
        for i in range(15):
            open(os.path.join(d, f"c{lab}{i}.jpg"), "wb").write(_jpeg(_img(nxt(), 400, 500, lab == "fake"), rng))

    # ------------------------------------------------ evaluation archives
    eg = os.path.join(hf, "Junwei-Xi", "EvalGEN")
    os.makedirs(eg, exist_ok=True)
    with zipfile.ZipFile(os.path.join(eg, "EvalGEN.zip"), "w") as z:
        for g in ("flux", "infinity", "janus"):
            for i in range(12):
                z.writestr(f"EvalGEN/{g}/{i}.jpg", _enc(_img(nxt(), 512, 512, True), "JPEG", quality=96))
        z.writestr("EvalGEN/janus/.ipynb_checkpoints/0-checkpoint.jpg",                    # as released
                   _enc(_img(nxt(), 512, 512, True), "JPEG", quality=96))
    an = os.path.join(hf, "Gaffeyzz", "AIGI-Now")
    os.makedirs(an, exist_ok=True)
    with tarfile.open(os.path.join(an, "AIGI-Now.tar.gz"), "w:gz") as t:
        # real layout: AIGI-Now/<generator>/<subset>/1_fake/*.jpg (reals assumed alike under 0_real)
        for lab, gen in (("0_real", "real-photos"), ("1_fake", "gptimage"), ("1_fake", "seedream")):
            for i in range(10):
                b = _jpeg(_img(nxt(), 400, 400, lab == "1_fake"), rng)
                ti = tarfile.TarInfo(f"AIGI-Now/{gen}/semantic/{lab}/{i}.jpg")
                ti.size = len(b)
                t.addfile(ti, io.BytesIO(b))
    ab = os.path.join(hf, "HorizonTEL", "AIGIBench", "test")
    os.makedirs(ab, exist_ok=True)
    for nm in ("SocialRF", "CommunityAI"):
        with zipfile.ZipFile(os.path.join(ab, f"{nm}.zip"), "w") as z:
            for lab in ("0_real", "1_fake"):
                for i in range(10):
                    z.writestr(f"{nm}/{lab}/{i}.jpg", _jpeg(_img(nxt(), 400, 400, lab == "1_fake"), rng))
    for repo in ("Junwei-Xi/EvalGEN", "Gaffeyzz/AIGI-Now", "HorizonTEL/AIGIBench"):
        open(os.path.join(hf, repo, "README.md"), "w").write("fixture")

    base = f"http://127.0.0.1:{port}"
    ep = {"hf_fs_root": os.path.join(root, "hf"), "hf_http": f"{base}/hf",
          "openimages_img": f"{base}/oi/train/{{id}}.jpg", "openimages_ids": f"{base}/oi/ids.csv",
          "bfree_index": f"{base}/bfree/", "kaggle_input": ki, "extra": {}}
    with open(os.path.join(root, "endpoints.json"), "w") as fh:
        json.dump(ep, fh)
    overrides = {
        "openfake": {"train_index_frac": 1.0, "civitai_index_frac": 1.0,
                     "quota": {"B-fake": 40, "civitai-fake": 12, "B-real": 30, "A-win": 12, "R-real": 8,
                               "T2-real": 10, "T2-fake-per-family": 15, "T3-fake-per-gen": 8, "T3-real": 10,
                               "T3-reddit": 12}},
        "cf": {"cap_gen": 4, "cap_base": 25, "quota": {"B-fake": 26, "B-real": 20, "R-real": 8}},
        "openimages": {"id_hash_frac": 1.0, "quota": {"B-real": 60, "A-win": 25, "C-win": 10, "R-social": 8}},
        "wikiart": {"quota": {"B-real": 20, "R-real": 8}},
        "genimage": {"quota": {"B-fake": 25}},
        "dda": {"parts": parts, "quota": {"A-pair": 20}, "total_pairs_hint": 60},
        "bfree": {"enabled": True, "quota": {"C-pair": 20}},   # keep the B-Free path covered
        "eval": {"max_per_set": 15, "local_sets": {"chameleon": {"real_regex": r"(?:^|/)(0_real)(?:/|$)",
                                                                 "fake_regex": r"(?:^|/)(1_fake)(?:/|$)"}}},
    }
    with open(os.path.join(root, "spec_overrides.json"), "w") as fh:
        json.dump(overrides, fh)
    return {"endpoints": ep, "overrides": overrides, "dda_parts": parts}

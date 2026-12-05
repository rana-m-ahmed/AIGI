"""Worker-side processing. Pure functions of (item, config) so they run in a process pool and
give identical output on every re-run. Kinds:

  single   - one image -> gated, transformed, cropped training crops
  pair     - real + fake of one pair (Block A reconstructions, Block C inpaints): gated as a
             pair, identical geometry, identical crop boxes
  window   - a real kept as a <=512 px window (+ planned crop box) for Part-2 generation
  original - evaluation / R-cal image: bytes stored untouched, only hashes + format recorded
  survey   - header-only format survey for the NB-0 real-format distribution
"""
from __future__ import annotations

import io
import time
import traceback
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
from PIL import Image

from .config import Config
from .gates import (DecodeInfo, GateFail, InvisibleWatermark, VisibleWatermarkModel,
                    decode_normalize, estimate_jpeg_qf, pixel_gates, webp_is_lossless)
from .hashing import bytes_sha256, phash, pixel_sha256
from .transforms import (Box, apply_scale, crop, draw_scale_target, effective_sub, encode_webp_lossless,
                         jpeg_match, jpeg_reencode, place_crops, rng_for, sample_format, window_around)


@dataclass
class Output:
    name: str                 # e.g. "c0", "c0.fake", "win", "orig"
    data: bytes
    ext: str                  # "webp" | original extension
    meta: dict


@dataclass
class Result:
    key: str
    status: str               # "ok" | "drop" | "error"
    reason: str = ""
    outputs: list[Output] = field(default_factory=list)
    image_hashes: list[dict] = field(default_factory=list)   # [{"member", "phash", "sha"}]
    item_meta: dict = field(default_factory=dict)
    survey: dict | None = None
    ms: float = 0.0


# ----------------------------------------------------------------- per-process state
_CFG: Config | None = None
_VIS: Any = None
_INV: Any = None
_VIS_STATUS = "off"


def init_worker(cfg_json: str) -> None:
    import json
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    global _CFG, _VIS, _INV, _VIS_STATUS
    _CFG = Config.from_dict(json.loads(cfg_json))
    _VIS, _INV, _VIS_STATUS = None, None, "off"
    g = _CFG.gate
    if g.use_watermark_model:
        try:
            _VIS = VisibleWatermarkModel(g.watermark_weights or None)
            _VIS.watermark_index = g.watermark_index
            _VIS_STATUS = "on"
        except Exception as e:  # noqa: BLE001
            _VIS_STATUS = f"unavailable:{type(e).__name__}"
    if g.use_invisible_wm:
        try:
            _INV = InvisibleWatermark()
        except Exception:
            _INV = None


def cfg() -> Config:
    assert _CFG is not None, "init_worker not called"
    return _CFG


def run_item(item: dict) -> Result:
    """Entry point for the pool. Never raises: errors become Result(status='error')."""
    t0 = time.perf_counter()
    key = item["key"]
    try:
        kind = item["kind"]
        if kind == "fetch_error":
            raise GateFail(item.get("error", "fetch"))
        fn = {"single": _single, "pair": _pair, "window": _window,
              "original": _original, "survey": _survey}[kind]
        res = fn(item)
    except GateFail as g:
        res = Result(key=key, status="drop", reason=g.reason)
    except Exception as e:  # noqa: BLE001
        res = Result(key=key, status="error",
                     reason=f"error:{type(e).__name__}:{str(e)[:120]}")
        res.item_meta["traceback"] = traceback.format_exc(limit=4)
    res.item_meta = {**item.get("meta", {}), **res.item_meta}
    res.ms = (time.perf_counter() - t0) * 1000
    return res


# ----------------------------------------------------------------- helpers

def _wm_checks(arr: np.ndarray) -> dict:
    c = cfg().gate
    rec: dict = {"vis_wm": _VIS_STATUS}
    if _VIS is not None:
        s = _VIS.score(arr)
        rec["vis_wm_score"] = round(s, 4)
        if s > c.watermark_thr:
            raise GateFail("watermark_visible")
    if _INV is not None:
        rec["inv_wm"] = bool(_INV.detect(arr))
    return rec


def _info_dict(info: DecodeInfo, prefix: str = "") -> dict:
    d = asdict(info)
    return {f"{prefix}{k}": v for k, v in d.items()}


def _encode(arr: np.ndarray) -> bytes:
    return encode_webp_lossless(arr, cfg().jpeg.webp_method)


def _crop_meta(b: Box, **extra: Any) -> dict:
    return {"crop_box": b.as_list(), "lap_var": round(b.lap_var, 3), "control": b.control, **extra}


# ----------------------------------------------------------------- kinds

def _single(item: dict) -> Result:
    c = cfg()
    meta, raw = item["meta"], item["raw"]
    arr, info = decode_normalize(raw, c.gate)
    arr, rec = pixel_gates(arr, info, c.gate)
    rec.update(_wm_checks(arr))
    ph, sha = phash(arr), pixel_sha256(arr)
    key = item["key"]
    aq = asub = None
    block = meta.get("block", "B")
    if meta.get("label") == "fake" and block in ("B", "C") and meta.get("jpeg_match", True):
        rj = rng_for(key, "jpeg")
        if info.lossless:
            arr, aq, asub = jpeg_match(arr, c.real_format_dist[block], rj)
        elif c.jpeg.match_lossy_fakes and info.qf is not None:
            # already-JPEG fake (e.g. an API output at QF 95+): recompress only to a LOWER
            # sampled quality, as web reals are; never upward
            q, sb = sample_format(c.real_format_dist[block], rj)
            if q is not None and q < info.qf - 2:
                arr, aq, asub = jpeg_reencode(arr, q, sb), q, effective_sub(sb)
    target = draw_scale_target(c.scale, rng_for(key, "scale"))
    arr, f = apply_scale(arr, target)
    boxes = place_crops(arr, rng_for(key, "crop"), c.crop)
    if not [b for b in boxes if not b.control]:
        raise GateFail("no_valid_crop")
    base = {**_info_dict(info), **rec, "applied_qf": aq, "applied_sub": asub,
            "scale_target": target, "scale_factor": round(f, 5), "phash": f"{ph:016x}",
            "pixel_sha": sha, "member": "single"}
    outs = [Output(f"c{i}", _encode(crop(arr, b)), "webp", {**base, **_crop_meta(b)})
            for i, b in enumerate(boxes)]
    return Result(key=key, status="ok", outputs=outs,
                  image_hashes=[{"member": "single", "phash": ph, "sha": sha}])


def _decode_pair_member(raw: bytes):
    arr, info = decode_normalize(raw, cfg().gate)
    return arr, info


def _pair(item: dict) -> Result:
    """Real + fake with identical geometry. Gates apply to the pair: either fails -> both go."""
    c = cfg()
    meta, key = item["meta"], item["key"]
    ra, ri = _decode_pair_member(item["raw_real"])
    fa, fi = _decode_pair_member(item["raw_fake"])
    if abs(ra.shape[0] - fa.shape[0]) > 16 or abs(ra.shape[1] - fa.shape[1]) > 16:
        raise GateFail("pair_shape_mismatch")
    h, w = min(ra.shape[0], fa.shape[0]), min(ra.shape[1], fa.shape[1])
    ra, fa = np.ascontiguousarray(ra[:h, :w]), np.ascontiguousarray(fa[:h, :w])
    ra, rrec = pixel_gates(ra, ri, c.gate)
    t, b, l, r = rrec["border_trim"]
    fa = np.ascontiguousarray(fa[t:h - b, l:w - r])
    g2 = cfg().gate
    no_trim = type(g2)(**{**asdict(g2), "border_frac": 1.01})   # same checks, no re-trim
    fa, _ = pixel_gates(fa, fi, no_trim)
    rrec.update({f"real_{k}": v for k, v in _wm_checks(ra).items()})
    rrec.update({f"fake_{k}": v for k, v in _wm_checks(fa).items()})
    hashes = [{"member": "real", "phash": phash(ra), "sha": pixel_sha256(ra)},
              {"member": "fake", "phash": phash(fa), "sha": pixel_sha256(fa)}]

    # JPEG history for the fake: paired with its own real (DDA rule). Block A uses dda_p.
    aq = asub = None
    p = c.jpeg.dda_p if meta.get("block") == "A" else 1.0
    qf_pair = meta.get("paired_qf", ri.qf)
    sub_pair = meta.get("paired_sub", ri.subsampling)
    rj = rng_for(key, "jpeg")
    u = rj.random()
    # Part-2 pairs (aigi_train.gen) come from windows already scaled in Part 1 ("prescaled").
    # Their JPEG matching was done upstream on the fake, in the real's original pixel grid and
    # before the same rescale (pre_applied_qf); nothing is re-applied here.
    prescaled = bool(meta.get("prescaled", False))
    if prescaled:
        if meta.get("pre_applied_qf") is not None:
            aq, asub = int(meta["pre_applied_qf"]), meta.get("pre_applied_sub")
    elif fi.lossless and not meta.get("already_aligned", False) and qf_pair is not None and u < p:
        fa = jpeg_reencode(fa, int(qf_pair), sub_pair)
        aq, asub = int(qf_pair), effective_sub(sub_pair)

    target = draw_scale_target(c.scale, rng_for(key, "scale"))   # always drawn: keeps streams aligned
    if prescaled:            # scaled once in Part 1; the recorded factor is the window's
        target, f = None, float(meta.get("window_scale_factor", 1.0) or 1.0)
    else:
        ra, f = apply_scale(ra, target)
        fa, _ = apply_scale(fa, target)
    mask = meta.get("mask_box")
    if mask is not None:   # original coords -> trimmed -> scaled (prescaled: already in window coords)
        mx, my, mw, mh = mask
        g = 1.0 if prescaled else f
        mask = [int((mx - l) * g), int((my - t) * g), max(1, int(mw * g)), max(1, int(mh * g))]
    boxes = place_crops(ra, rng_for(key, "crop"), c.crop, mask_box=mask)
    if not [bb for bb in boxes if not bb.control]:
        raise GateFail("no_valid_crop")
    base = {"applied_qf": aq, "applied_sub": asub, "scale_target": target,
            "scale_factor": round(f, 5), "mask_box_scaled": mask, **rrec,
            **_info_dict(ri, "real_"), **_info_dict(fi, "fake_")}
    if prescaled:            # the real window's true history is its Part-1 source's
        base.update({"real_fmt": meta.get("window_fmt"), "real_qf": meta.get("window_qf"),
                     "real_subsampling": meta.get("window_sub"), "real_lossless": meta.get("window_qf") is None})
    outs: list[Output] = []
    for i, bb in enumerate(boxes):
        cm = _crop_meta(bb)
        outs.append(Output(f"c{i}.real", _encode(crop(ra, bb)), "webp",
                           {**base, **cm, "member": "real", "label": "real",
                            "phash": f"{hashes[0]['phash']:016x}", "pixel_sha": hashes[0]["sha"]}))
        outs.append(Output(f"c{i}.fake", _encode(crop(fa, bb)), "webp",
                           {**base, **cm, "member": "fake", "label": "fake",
                            "phash": f"{hashes[1]['phash']:016x}", "pixel_sha": hashes[1]["sha"]}))
    return Result(key=key, status="ok", outputs=outs, image_hashes=hashes)


def _window(item: dict) -> Result:
    """Real image for Part-2 generation: gated, scaled like everything else, then a crop box
    is planned and a <=512 px window around it is stored losslessly."""
    c = cfg()
    meta, raw, key = item["meta"], item["raw"], item["key"]
    arr, info = decode_normalize(raw, c.gate)
    arr, rec = pixel_gates(arr, info, c.gate)
    rec.update(_wm_checks(arr))
    ph, sha = phash(arr), pixel_sha256(arr)
    target = draw_scale_target(c.scale, rng_for(key, "scale"))
    arr, f = apply_scale(arr, target)
    # 16-aligned (a multiple of 8, so the grid invariant holds): window_around aligns to 16, and an
    # 8-aligned crop could end up partly outside its window
    wc = replace(c.crop, align=max(c.crop.align, c.crop.window_multiple))
    boxes = [b for b in place_crops(arr, rng_for(key, "crop"), wc, n=1, with_control=False)]
    if not boxes:
        raise GateFail("no_valid_crop")
    b = boxes[0]
    x0, y0, ww, wh = window_around(b, arr.shape[1], arr.shape[0], c.crop)
    win = np.ascontiguousarray(arr[y0:y0 + wh, x0:x0 + ww])
    meta_out = {**_info_dict(info), **rec, "scale_target": target, "scale_factor": round(f, 5),
                "window_box": [x0, y0, ww, wh], "crop_in_window": [b.x - x0, b.y - y0, b.s, b.s],
                "lap_var": round(b.lap_var, 3), "phash": f"{ph:016x}", "pixel_sha": sha,
                "member": "single", "control": False}
    return Result(key=key, status="ok", outputs=[Output("win", _encode(win), "webp", meta_out)],
                  image_hashes=[{"member": "single", "phash": ph, "sha": sha}])


def _jpeg_bytes(arr: np.ndarray, q: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=int(q), subsampling=2)
    return buf.getvalue()


_EXT = {"JPEG": "jpg", "MPO": "jpg", "PNG": "png", "WEBP": "webp", "BMP": "bmp", "TIFF": "tif",
        "GIF": "gif", "HEIF": "heic", "AVIF": "avif"}


def _original(item: dict) -> Result:
    """Evaluation / R-cal: bytes untouched. Only decodability + hashes + format are recorded."""
    c = cfg()
    raw, key, meta = item["raw"], item["key"], item.get("meta", {})
    arr, info = decode_normalize(raw, c.gate, strict_alpha=False, realign_grid=False)   # bytes untouched
    derived = {}
    if meta.get("social_reencode"):          # R-cal social-media style: <=720 px short side, JPEG 70-85
        r = rng_for(key, "social")
        arr, f = apply_scale(arr, 720)
        q = int(r.integers(70, 86))
        raw = _jpeg_bytes(arr, q)
        arr, info = decode_normalize(raw, c.gate)
        derived = {"derived": "social", "derived_q": q, "derived_scale": round(f, 5)}
    elif meta.get("reencode_q"):             # e.g. reals matched to EvalGEN's JPEG quality 96
        q = int(meta["reencode_q"])
        raw = _jpeg_bytes(arr, q)
        arr, info = decode_normalize(raw, c.gate)
        derived = {"derived": f"jpeg{q}"}
    ph, sha = phash(arr), pixel_sha256(arr)
    meta_out = {**_info_dict(info), **derived, "phash": f"{ph:016x}", "pixel_sha": sha,
                "bytes_sha": bytes_sha256(raw), "member": "single", "control": False}
    ext = _EXT.get(info.fmt, "bin")
    return Result(key=key, status="ok", outputs=[Output("orig", raw, ext, meta_out)],
                  image_hashes=[{"member": "single", "phash": ph, "sha": sha}])


def _survey(item: dict) -> Result:
    raw = item["raw"]
    im = Image.open(io.BytesIO(raw))
    fmt = (im.format or "").upper()
    qf = sub = None
    if fmt in ("JPEG", "MPO"):
        q = getattr(im, "quantization", None) or {}
        qf = estimate_jpeg_qf(q[0]) if 0 in q else None
        from PIL import JpegImagePlugin
        try:
            s = int(JpegImagePlugin.get_sampling(im))
            sub = None if s < 0 else s
        except Exception:
            sub = None
        lossless = False
    elif fmt == "WEBP":
        lossless = bool(webp_is_lossless(raw))
    else:
        lossless = fmt in ("PNG", "BMP", "TIFF")
    return Result(key=item["key"], status="ok",
                  survey={"fmt": fmt, "qf": qf, "sub": sub, "lossless": lossless,
                          "w": im.size[0], "h": im.size[1]})

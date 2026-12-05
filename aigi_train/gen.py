"""Part 2 (NB-7): aligned fakes from the Part-1 windows, finished by the Part-1 pair pipeline.

Block A windows -> full autoencoder reconstruction (DDA-style aligned pair).
Block C windows -> local edit: the reconstruction is pasted into a random feathered box, the rest
of the image stays real (B-Free-style partial manipulation; crops are placed over the box).

The GPU part runs in the pipeline's producer thread (both T4s via two threads); the CPU part is
aigi_ingest's `_pair` (gates, DDA JPEG rule, crop placement, encoding, dedup, atomic shards), so
Part-2 pairs obey exactly the same invariants as Part-1 pairs. Windows were scaled in Part 1, so
items carry `prescaled=True` and the window's scale factor (see aigi_ingest.process._pair).

Every random draw depends on the window key only (never on a label)."""
from __future__ import annotations

import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from .config import GenCfg
from .data import decode_rgb, h64
from .tario import PReader

WIN_SUFFIX = ".win.webp"


def vae_short(name: str) -> str:
    return name.split("/")[-1].replace("_", "-")[:40]


def _rng(key: str, purpose: str) -> np.random.Generator:
    return np.random.default_rng(h64("aigi-gen", key, purpose))


def plan_windows(win: pd.DataFrame, cfg: GenCfg) -> pd.DataFrame:
    """win: train_index rows of role gen-input merged with manifest columns. Adds key, block,
    vae, mask_box (C only). Deterministic and order-independent."""
    w = win[win["sample"].str.endswith(WIN_SUFFIX)].copy()
    w = w.sort_values("sample").reset_index(drop=True)
    if cfg.max_windows:   # hash order, not alphabetical: a subset must not be one source / one prefix
        o = np.argsort([h64("aigi-gen", "subset", s) for s in w["sample"]], kind="stable")
        w = w.iloc[np.sort(o[:cfg.max_windows])].reset_index(drop=True)
    w["item_key"] = w["sample"].str[: -len(WIN_SUFFIX)]
    w["gblock"] = w["stratum"].str.split("-").str[0]
    p = np.asarray(cfg.vae_weights, dtype=float)
    p = p / p.sum()
    w["vae"] = [cfg.vaes[int(_rng(k, "vae").choice(len(p), p=p))] for k in w["item_key"]]
    w["key"] = [f"gen:{k}|{vae_short(v)}" for k, v in zip(w["item_key"], w["vae"])]
    return w


def mask_box(key: str, h: int, w: int, cfg: GenCfg) -> list[int]:
    r = _rng(key, "mask")
    area = r.uniform(*cfg.local_area) * h * w
    ar = float(np.exp(r.uniform(np.log(0.5), np.log(2.0))))
    mw = int(np.clip(np.sqrt(area * ar), 32, w))
    mh = int(np.clip(area / max(mw, 1), 32, h))
    x = int(r.integers(0, max(1, w - mw + 1)))
    y = int(r.integers(0, max(1, h - mh + 1)))
    return [x, y, mw, mh]


def composite(real: np.ndarray, recon: np.ndarray, box: list[int], feather: int) -> np.ndarray:
    h, w = real.shape[:2]
    x, y, bw, bh = box
    a = np.zeros((h, w), np.float32)
    a[y:y + bh, x:x + bw] = 1.0
    if feather > 0:   # linear ramp inside the box edge
        yy, xx = np.mgrid[0:h, 0:w]
        d = np.minimum.reduce([xx - x + 1, x + bw - xx, yy - y + 1, y + bh - yy]).astype(np.float32)
        a = np.clip(d / feather, 0, 1) * a
    out = real.astype(np.float32) * (1 - a[..., None]) + recon.astype(np.float32) * a[..., None]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def _js(v):
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return None
    return None if v is None or (isinstance(v, float) and v != v) else v


def match_jpeg_history(fake: np.ndarray, qf: int, sub, f: float, x0: int, y0: int, trim) -> np.ndarray:
    """JPEG(qf, sub) in the ORIGINAL image's 8x8/16x16 grid, then the same Part-1 rescale: up by
    1/f -> pad to the original MCU phase -> JPEG -> unpad -> LANCZOS down by f (f = 1: no
    resampling). The up/down round trip itself low-passes, so finish_pair applies this to BOTH
    members of a pair, never to the fake alone."""
    from aigi_ingest.transforms import jpeg_reencode
    h, w = fake.shape[:2]
    t, l = (int(trim[0]), int(trim[2])) if trim else (0, 0)
    scaled = abs(f - 1.0) > 1e-3
    up = (np.asarray(Image.fromarray(fake).resize((max(8, round(w / f)), max(8, round(h / f))), Image.BICUBIC))
          if scaled else fake)
    ox, oy = int(round(x0 / f + l)) % 16, int(round(y0 / f + t)) % 16   # 16: chroma MCU
    pad = np.pad(up, ((oy, 0), (ox, 0), (0, 0)), mode="edge")
    j = jpeg_reencode(np.ascontiguousarray(pad), int(qf), sub)[oy:, ox:]
    if scaled:
        j = np.asarray(Image.fromarray(np.ascontiguousarray(j)).resize((w, h), Image.LANCZOS))
    return np.ascontiguousarray(j)


def png_bytes(arr: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(arr).save(b, "PNG", compress_level=1)
    return b.getvalue()


# ------------------------------------------------------------------ autoencoders

class VAEBank:
    """One fp32 copy of each autoencoder per device; reconstruct(arrs, vae, dev_idx)."""

    def __init__(self, names, devices, loader=None) -> None:
        import threading
        self.devices = devices
        self.models: dict = {}
        self.locks = {str(d): threading.Lock() for d in devices}   # one job per device at a time
        load = loader or _load_diffusers_vae
        for n in names:
            for d in devices:
                self.models[(n, str(d))] = load(n, d)

    def reconstruct(self, arrs: list[np.ndarray], name: str, dev) -> list[np.ndarray]:
        import torch
        m = self.models[(name, str(dev))]
        with self.locks[str(dev)]:
            x = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).float().to(dev) / 127.5 - 1.0
            with torch.no_grad(), torch.autocast(device_type=torch.device(dev).type, enabled=False):
                y = m(x)
        y = ((y.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        return [np.ascontiguousarray(a) for a in y]


def _load_diffusers_vae(name: str, dev):
    import torch
    from diffusers import AutoencoderKL
    kw = {}
    if "/" in name and name.count("/") > 1:          # "repo/id/subfolder"
        repo, sub = "/".join(name.split("/")[:2]), "/".join(name.split("/")[2:])
        kw["subfolder"] = sub
        name = repo
    vae = AutoencoderKL.from_pretrained(name, torch_dtype=torch.float32, token=os.environ.get("HF_TOKEN"), **kw)
    vae = vae.to(dev).eval()
    vae.enable_slicing()          # one image at a time inside a batch: bounded fp32 memory on a T4

    def run(x):
        z = vae.encode(x).latent_dist.mode()      # deterministic latent (no sampling noise)
        return vae.decode(z).sample
    return run


# ------------------------------------------------------------------ batches for the ingest pipeline

def gen_batches(plan: pd.DataFrame, bank: VAEBank, cfg: GenCfg, *, done: set, dda_p: float = 0.5,
                chunk: int = 64, log=print):
    """Yields aigi_ingest.pipeline.Batch objects; chunks already committed are skipped before any
    GPU work. JPEG matching (DDA rule: block A with probability dda_p, block C always) is done here,
    keyed on the pair only."""
    from aigi_ingest.pipeline import Batch
    reader = PReader()
    devs = bank.devices
    pool = ThreadPoolExecutor(max_workers=len(devs))
    t0, n_done = time.time(), 0
    for c0 in range(0, len(plan), chunk):
        bkey = f"gen-chunk-{c0 // chunk:06d}"
        if bkey in done:
            continue
        part = plan.iloc[c0:c0 + chunk]
        raws = [reader.read(p, o, s) for p, o, s in zip(part["path"], part["offset"], part["size"])]
        arrs = [decode_rgb(r) for r in raws]
        # group by (vae, shape); spread groups over devices
        jobs = {}
        for i, (v, a) in enumerate(zip(part["vae"], arrs)):
            jobs.setdefault((v, a.shape), []).append(i)
        tasks, recon = [], [None] * len(arrs)
        k = 0
        for (v, _), idx in jobs.items():
            for s in range(0, len(idx), cfg.batch):
                sub = idx[s:s + cfg.batch]
                dev = devs[k % len(devs)]
                k += 1
                tasks.append((sub, pool.submit(bank.reconstruct, [arrs[i] for i in sub], v, dev)))
        for sub, fut in tasks:
            for i, r in zip(sub, fut.result()):
                recon[i] = r
        items = []
        for i, r in enumerate(part.itertuples(index=False)):
            items.append(finish_pair(r, arrs[i], raws[i], recon[i], cfg, dda_p))
        n_done += len(items)
        if (c0 // chunk) % 10 == 0:
            log(f"  gen {n_done} windows, {n_done / max(time.time() - t0, 1e-6):.1f}/s")
        yield Batch(bkey, items)
    pool.shutdown()


def finish_pair(r, real: np.ndarray, raw_real: bytes, recon: np.ndarray, cfg: GenCfg, dda_p: float) -> dict:
    """One planned window row `r` + its reconstruction -> a Part-1 `pair` item. Block C pastes the
    reconstruction into a feathered box; then (DDA rule: A with probability dda_p, C always, drawn
    from the pair key only) BOTH members get the identical JPEG-history chain. With an identity
    autoencoder the two members are pixel-identical, whatever the branch (tested)."""
    meta = {"source": "gen", "path": r.sample, "label": "pair", "block": r.gblock, "role": "train",
            "stratum": f"{r.gblock}-pair-gen", "gen": vae_short(r.vae), "family": f"vae:{vae_short(r.vae)}",
            "base": None, "vae": r.vae, "pair_id": r.key, "prescaled": True,
            "window_scale_factor": float(r.scale_factor) if pd.notna(r.scale_factor) else 1.0,
            "window_of": r.item_key}
    qf, sub = _js(getattr(r, "qf", None)), _js(getattr(r, "subsampling", None))   # manifest may hold "85"
    qf = None if qf is None else int(qf)
    sub = None if sub is None else int(sub)
    meta.update(window_fmt=getattr(r, "fmt", None), window_qf=qf, window_sub=sub)
    fake = recon
    if r.gblock == "C":
        box = mask_box(r.key, real.shape[0], real.shape[1], cfg)
        fake = composite(real, fake, box, cfg.feather)
        meta["mask_box"] = box
    p = dda_p if r.gblock == "A" else 1.0
    if qf is not None and _rng(r.key, "jpeg").random() < p:
        wb = _js(getattr(r, "window_box", None)) or [0, 0, 0, 0]
        args = (qf, sub, meta["window_scale_factor"], int(wb[0]), int(wb[1]),
                _js(getattr(r, "border_trim", None)))
        # BOTH members get the identical chain (up 1/f -> JPEG in the original MCU phase -> down f).
        # Applying it to the fake alone low-passes only the fake when f < 1 (an extra resample round
        # trip) = a label-correlated blur shortcut. For the real, the re-encode is at its own QF in
        # its own grid (near-idempotent); in C pairs pixels outside the edited box stay identical.
        fake = match_jpeg_history(fake, *args)
        raw_real = png_bytes(match_jpeg_history(real, *args))
        from aigi_ingest.transforms import effective_sub
        meta.update(pre_applied_qf=qf, pre_applied_sub=effective_sub(sub), pre_applied_both=True)
    return {"key": r.key, "kind": "pair", "raw_real": raw_real, "raw_fake": png_bytes(fake), "meta": meta}


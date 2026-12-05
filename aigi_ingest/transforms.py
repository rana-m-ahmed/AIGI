"""Label-independent transforms (plan Part 1, Section 3), applied in this order:
JPEG-history matching (native resolution, lossless fakes only) -> shared-target scale
-> 8-aligned, texture-selected crop placement. All randomness comes from the caller's rng,
which is seeded from the item key, never from its label."""
from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .config import CropCfg, ScaleCfg


def rng_for(*parts: object) -> np.random.Generator:
    import hashlib
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


# ------------------------------------------------------------------ JPEG history

DEFAULT_SUBSAMPLING = 2   # 4:2:0, also what an unknown (None) source subsampling is encoded as


def effective_sub(subsampling: int | None) -> int:
    return DEFAULT_SUBSAMPLING if subsampling is None else int(subsampling)


def jpeg_reencode(arr: np.ndarray, qf: int, subsampling: int | None) -> np.ndarray:
    buf = io.BytesIO()
    kw = {"quality": int(qf), "optimize": False, "subsampling": effective_sub(subsampling)}
    Image.fromarray(arr).save(buf, format="JPEG", **kw)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.ascontiguousarray(np.asarray(im.convert("RGB")))


def sample_format(dist: list, rng: np.random.Generator) -> tuple[int | None, int | None]:
    """dist: [[qf|None, subsampling|None, weight], ...]; qf None = 'stays lossless'."""
    if not dist:
        raise ValueError("empty real-format distribution: run the NB-0 survey first")
    w = np.array([float(x[2]) for x in dist])
    i = int(rng.choice(len(dist), p=w / w.sum()))
    qf, sub = dist[i][0], dist[i][1]
    return (None if qf is None else int(qf)), (None if sub is None else int(sub))


def jpeg_match(arr: np.ndarray, dist: list, rng: np.random.Generator) -> tuple[np.ndarray, int | None, int | None]:
    qf, sub = sample_format(dist, rng)
    if qf is None:
        return arr, None, None
    return jpeg_reencode(arr, qf, sub), qf, effective_sub(sub)   # record what was actually written


# ------------------------------------------------------------------ scale

def draw_scale_target(cfg: ScaleCfg, rng: np.random.Generator) -> int | None:
    """Label-independent: whether to rescale and to what short side."""
    u, v = rng.random(), rng.random()            # always draw both: keeps the stream aligned
    if u >= cfg.p_scale:
        return None
    lo, hi = math.log(cfg.t_min), math.log(cfg.t_max)
    return int(round(math.exp(lo + v * (hi - lo))))


def apply_scale(arr: np.ndarray, target_short: int | None) -> tuple[np.ndarray, float]:
    if target_short is None:
        return arr, 1.0
    h, w = arr.shape[:2]
    s = min(h, w)
    if s <= target_short:
        return arr, 1.0
    f = target_short / s
    nh, nw = max(1, int(round(h * f))), max(1, int(round(w * f)))
    out = Image.fromarray(arr).resize((nw, nh), Image.LANCZOS)   # antialiased
    return np.ascontiguousarray(np.asarray(out)), f


# ------------------------------------------------------------------ crops

@dataclass
class Box:
    x: int
    y: int
    s: int
    lap_var: float = 0.0
    control: bool = False

    def as_list(self) -> list[int]:
        return [self.x, self.y, self.s, self.s]


def lap_var(gray: np.ndarray) -> float:
    c = gray
    lap = 4.0 * c[1:-1, 1:-1] - c[:-2, 1:-1] - c[2:, 1:-1] - c[1:-1, :-2] - c[1:-1, 2:]
    return float(lap.var())


def _gray(arr: np.ndarray) -> np.ndarray:
    return arr.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _valid(x: int, y: int, s: int, w: int, h: int, cfg: CropCfg,
           mask_box: list[int] | None, avoid_corner: bool) -> bool:
    if avoid_corner and cfg.avoid_corner > 0:
        cx, cy = w * (1 - cfg.avoid_corner), h * (1 - cfg.avoid_corner)
        if x + s > cx and y + s > cy:
            return False
    if mask_box is not None:
        mx, my, mw, mh = mask_box
        ix = max(0, min(x + s, mx + mw) - max(x, mx))
        iy = max(0, min(y + s, my + mh) - max(y, my))
        need = cfg.min_mask_overlap * min(s * s, max(1, mw * mh))
        if ix * iy < need:
            return False
    return True


def _iou(a: Box, b: Box) -> float:
    ix = max(0, min(a.x + a.s, b.x + b.s) - max(a.x, b.x))
    iy = max(0, min(a.y + a.s, b.y + b.s) - max(a.y, b.y))
    inter = ix * iy
    return inter / float(a.s * a.s + b.s * b.s - inter)


def place_crops(arr: np.ndarray, rng: np.random.Generator, cfg: CropCfg, *,
                n: int | None = None, mask_box: list[int] | None = None,
                avoid_corner: bool = True, with_control: bool = True) -> list[Box]:
    """8-aligned crops; each is the best-of-`best_of` valid random positions by Laplacian
    variance. Returns [] if no valid position exists. Draw count from rng is independent of
    image content, so the same key always consumes the same random stream."""
    h, w = arr.shape[:2]
    s, a = cfg.size, cfg.align
    if h < s or w < s:
        return []
    if n is None:
        n = 2 if min(h, w) > cfg.two_crop_short else 1
    xs, ys = (w - s) // a, (h - s) // a          # number of aligned offsets - 1
    # corner avoidance only where a crop can fit outside the corner zone at all; smaller
    # images (e.g. 256 px ADM/GLIDE outputs) are cropped without it
    avoid_corner = avoid_corner and min(h, w) >= s / (1 - cfg.avoid_corner) + a
    gray = _gray(arr)
    boxes: list[Box] = []
    for _ in range(n):
        cands: list[Box] = []
        for _t in range(cfg.max_tries):
            x = int(rng.integers(0, xs + 1)) * a
            y = int(rng.integers(0, ys + 1)) * a
            if not _valid(x, y, s, w, h, cfg, mask_box, avoid_corner):
                continue
            b = Box(x, y, s)
            if any(_iou(b, o) > 0.25 for o in boxes):
                continue
            cands.append(b)
            if len(cands) >= cfg.best_of:
                break
        if not cands:
            break
        for b in cands:
            b.lap_var = lap_var(gray[b.y:b.y + s, b.x:b.x + s])
        boxes.append(max(cands, key=lambda b: b.lap_var))
    if with_control and boxes and rng.random() < cfg.control_frac:
        for _t in range(cfg.max_tries):
            x = int(rng.integers(0, xs + 1)) * a
            y = int(rng.integers(0, ys + 1)) * a
            if _valid(x, y, s, w, h, cfg, mask_box, avoid_corner):
                cb = Box(x, y, s, control=True)
                cb.lap_var = lap_var(gray[y:y + s, x:x + s])
                boxes.append(cb)
                break
    return boxes


def window_around(box: Box, w: int, h: int, cfg: CropCfg) -> tuple[int, int, int, int]:
    """A window (for Part-2 generation) of up to cfg.window px containing the crop, with all
    coordinates and sizes multiples of cfg.window_multiple."""
    m = cfg.window_multiple
    ww = min(cfg.window, (w // m) * m)
    wh = min(cfg.window, (h // m) * m)
    cx, cy = box.x + box.s // 2, box.y + box.s // 2
    x0 = int(np.clip(((cx - ww // 2) // m) * m, 0, ((w - ww) // m) * m))
    y0 = int(np.clip(((cy - wh // 2) // m) * m, 0, ((h - wh) // m) * m))
    # make sure the crop is inside (window >= crop size and alignment may shift it)
    if box.x < x0:
        x0 = (box.x // m) * m
    if box.x + box.s > x0 + ww:
        x0 = min(((box.x + box.s - ww + m - 1) // m) * m, ((w - ww) // m) * m)
    if box.y < y0:
        y0 = (box.y // m) * m
    if box.y + box.s > y0 + wh:
        y0 = min(((box.y + box.s - wh + m - 1) // m) * m, ((h - wh) // m) * m)
    return x0, y0, ww, wh


def crop(arr: np.ndarray, b: Box) -> np.ndarray:
    return np.ascontiguousarray(arr[b.y:b.y + b.s, b.x:b.x + b.s])


def encode_webp_lossless(arr: np.ndarray, method: int = 1) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="WEBP", lossless=True, quality=100, method=method, exact=True)
    return buf.getvalue()


def decode_any(b: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(b)) as im:
        return np.ascontiguousarray(np.asarray(im.convert("RGB")))

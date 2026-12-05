"""Per-image quality gates (plan, Part 1, Section 3).

Every function here is label-blind: it never looks at whether an image is real or fake.
A failed gate raises GateFail(reason); the reason string is what the drop log records.
"""
from __future__ import annotations

import io
import struct
import warnings
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFile, ImageOps, JpegImagePlugin

from .config import GateCfg

ImageFile.LOAD_TRUNCATED_IMAGES = False


class GateFail(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


# IJG standard luminance table (natural order; QF estimation uses the sum, so order is irrelevant)
_STD_LUMA_SUM = float(sum([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
                           14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
                           18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                           49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]))


def estimate_jpeg_qf(luma_table) -> int:
    """Invert the IJG quality scaling from the luminance quantization table."""
    s = float(np.sum(np.asarray(luma_table, dtype=np.float64))) / _STD_LUMA_SUM * 100.0
    if s <= 0:
        return 100
    q = (200.0 - s) / 2.0 if s <= 100.0 else 5000.0 / s
    return int(round(min(100.0, max(1.0, q))))


def webp_is_lossless(raw: bytes) -> bool | None:
    """True for VP8L, False for VP8 (lossy), None if not a WebP container."""
    if len(raw) < 16 or raw[:4] != b"RIFF" or raw[8:12] != b"WEBP":
        return None
    pos, n = 12, len(raw)
    while pos + 8 <= n:
        tag = raw[pos:pos + 4]
        size = struct.unpack("<I", raw[pos + 4:pos + 8])[0]
        if tag == b"VP8L":
            return True
        if tag == b"VP8 ":
            return False
        if tag == b"ANMF":        # animated: look inside the first frame
            pos += 8 + 16
            continue
        pos += 8 + size + (size & 1)
    return None


@dataclass
class DecodeInfo:
    fmt: str
    lossless: bool
    qf: int | None
    subsampling: int | None      # 0=4:4:4, 1=4:2:2, 2=4:2:0 (JPEG only)
    orig_w: int
    orig_h: int
    had_icc: bool
    exif_rotated: bool
    bytes_len: int


def decode_normalize(raw: bytes, cfg: GateCfg, *, strict_alpha: bool = True,
                     realign_grid: bool = True) -> tuple[np.ndarray, DecodeInfo]:
    """Gates 2-5: full decode, EXIF orientation, colour-mode normalisation, alpha.
    ICC profiles are ignored (pixels treated as sRGB) for both classes. Animated images are
    dropped. strict_alpha=False (evaluation originals) keeps transparent images: their bytes
    are stored untouched and the alpha channel is only ignored for hashing."""
    Image.MAX_IMAGE_PIXELS = cfg.max_pixels
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            im = Image.open(io.BytesIO(raw))
            fmt = (im.format or "").upper()
            qf = sub = None
            if fmt in ("JPEG", "MPO"):
                q = getattr(im, "quantization", None) or {}
                if 0 in q:
                    qf = estimate_jpeg_qf(q[0])
                try:
                    sub = int(JpegImagePlugin.get_sampling(im))
                    sub = None if sub < 0 else sub
                except Exception:
                    sub = None
            had_icc = bool(im.info.get("icc_profile"))
            # MPO = camera JPEG + embedded preview(s): frame 0 IS the photo, not an animation
            if getattr(im, "n_frames", 1) > 1 and fmt != "MPO":
                raise GateFail("animated")
            im.load()                                    # full decode; truncation raises here
            exif_rot = False
            orient = None
            try:
                orient = im.getexif().get(0x0112)
                exif_rot = orient not in (None, 1)
            except Exception:
                pass
            src_w, src_h = im.size
            if exif_rot:
                im = ImageOps.exif_transpose(im)
    except GateFail:
        raise
    except Exception as e:  # noqa: BLE001 - any decode problem is a drop
        raise GateFail(f"decode:{type(e).__name__}") from None

    if fmt == "WEBP":
        lossless = bool(webp_is_lossless(raw))
    else:
        lossless = fmt in ("PNG", "BMP", "TIFF", "PPM", "TGA")
        if fmt == "TIFF" and im.info.get("compression") in ("jpeg", "tiff_jpeg"):
            lossless = False

    arr = _to_rgb_array(im, cfg, strict_alpha)
    h, w = arr.shape[:2]                       # size as displayed (recorded), before any realignment
    if exif_rot and fmt in ("JPEG", "MPO") and realign_grid:
        # a flip/rotation moves the JPEG grid origin to the far edge: realign it to phase 0 by
        # dropping the leading partial MCU (training kinds only; evaluation bytes are never touched)
        ox, oy = exif_grid_offset(orient, src_w, src_h, cfg.grid_align)
        if ox or oy:
            arr = np.ascontiguousarray(arr[oy:, ox:])
    return arr, DecodeInfo(fmt=fmt or "UNKNOWN", lossless=lossless, qf=qf, subsampling=sub,
                           orig_w=w, orig_h=h, had_icc=had_icc, exif_rotated=exif_rot,
                           bytes_len=len(raw))


def exif_grid_offset(orient, w: int, h: int, m: int) -> tuple[int, int]:
    """Leading (x, y) pixels to drop after ImageOps.exif_transpose so the source JPEG grid
    (origin at the stored top-left) is back at phase 0. w, h = stored (pre-transpose) size.
    An axis whose new origin is the stored far edge of dimension D has blocks starting at D mod 8
    (and MCUs at D mod 16): dropping D % m leading pixels puts them back at phase 0."""
    o = {2: ("w", None), 3: ("w", "h"), 4: (None, "h"), 5: (None, None),
         6: ("h", None), 7: ("h", "w"), 8: (None, "w")}.get(int(orient) if orient else 1, (None, None))
    dim = {"w": w, "h": h, None: 0}
    return dim[o[0]] % m, dim[o[1]] % m


def _to_rgb_array(im: Image.Image, cfg: GateCfg, strict_alpha: bool = True) -> np.ndarray:
    mode = im.mode
    if mode in ("I;16", "I;16B", "I;16L", "I;16N", "I"):
        a = np.asarray(im).astype(np.float64)
        a = np.clip(np.round(a / 257.0) if a.max() > 255 else a, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(np.repeat(a[..., None], 3, axis=2))
    if mode == "F":
        raise GateFail("mode:F")
    if mode == "P":
        im = im.convert("RGBA") if "transparency" in im.info else im.convert("RGB")
    elif mode in ("LA", "PA", "La", "RGBa"):
        im = im.convert("RGBA")
    elif mode not in ("RGB", "RGBA"):
        im = im.convert("RGB")       # L, 1, CMYK, YCbCr, LAB, HSV
    a = np.asarray(im)
    if a.ndim == 3 and a.shape[2] == 4:
        if strict_alpha and float(np.mean(a[..., 3] < 255)) > cfg.alpha_frac:
            raise GateFail("alpha")
        a = a[..., :3]
    return np.ascontiguousarray(a, dtype=np.uint8)


def _thumb(arr: np.ndarray, target: int = 256) -> np.ndarray:
    s = max(1, max(arr.shape[:2]) // target)
    return arr[::s, ::s]


def trim_borders(arr: np.ndarray, frac: float, tol: int, align: int = 1) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Remove constant-colour edge rows/cols when thicker than `frac` of that dimension. Non-zero
    top/left trims are rounded UP to `align` px, so the JPEG grid of the source keeps its phase
    relative to the 8-aligned crop positions (label-blind; at most align-1 px of content lost)."""
    h, w = arr.shape[:2]
    rng_rows = (arr.max(axis=1).astype(np.int16) - arr.min(axis=1)).max(axis=1) <= tol
    rng_cols = (arr.max(axis=0).astype(np.int16) - arr.min(axis=0)).max(axis=1) <= tol

    def lead(mask: np.ndarray) -> int:
        idx = np.flatnonzero(~mask)
        return int(idx[0]) if idx.size else int(mask.size)

    top, bottom = lead(rng_rows), lead(rng_rows[::-1])
    left, right = lead(rng_cols), lead(rng_cols[::-1])
    top = top if top > frac * h else 0
    bottom = bottom if bottom > frac * h else 0
    left = left if left > frac * w else 0
    right = right if right > frac * w else 0
    if align > 1:
        top, left = -(-top // align) * align, -(-left // align) * align
    if top + bottom >= h or left + right >= w:
        return arr[:0, :0], (top, bottom, left, right)
    return arr[top:h - bottom, left:w - right], (top, bottom, left, right)


def flat_block_fraction(arr: np.ndarray, var_thr: float) -> float:
    """Share of 8x8 luma blocks (full resolution, centre 1024x1024 at most) that are nearly
    constant. Screenshots, slides, flat graphics and text-on-background score high; photos
    and generated scenes score low."""
    h, w = arr.shape[:2]
    ch, cw = min(h, 1024), min(w, 1024)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    g = arr[y0:y0 + ch, x0:x0 + cw].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    g = g[: ch // 8 * 8, : cw // 8 * 8].reshape(ch // 8, 8, cw // 8, 8)
    return float((g.var(axis=(1, 3)) < var_thr).mean())


def _blank_checks(arr: np.ndarray, cfg: GateCfg) -> None:
    g = _thumb(arr).astype(np.float32).mean(axis=2)
    if float(g.std()) < cfg.blank_std:
        raise GateFail("blank")
    hist = np.bincount(np.clip(g, 0, 255).astype(np.uint8).ravel(), minlength=256)
    if float(np.sort(hist)[-2:].sum()) / float(hist.sum()) > cfg.top2_frac:
        raise GateFail("degenerate")
    if flat_block_fraction(arr, cfg.flat_block_var) > cfg.flat_block_frac:
        raise GateFail("graphic_flat")


def pixel_gates(arr: np.ndarray, info: DecodeInfo, cfg: GateCfg) -> tuple[np.ndarray, dict]:
    """Gates 6-10. Returns the (possibly border-trimmed) array and a record dict."""
    rec: dict = {}
    t = _thumb(arr)
    chroma = float(np.mean(t.max(axis=2).astype(np.int16) - t.min(axis=2)))
    if chroma < cfg.gray_chroma:
        raise GateFail("grayscale")
    h, w = arr.shape[:2]
    if min(h, w) < cfg.min_side:
        raise GateFail("too_small")
    if max(h, w) / min(h, w) > cfg.max_aspect:
        raise GateFail("aspect")
    _blank_checks(arr, cfg)                       # before trimming: a flat image is "blank"
    arr, trims = trim_borders(arr, cfg.border_frac, cfg.border_tol, cfg.grid_align)
    rec["border_trim"] = list(trims)
    if arr.size == 0 or min(arr.shape[:2]) < cfg.min_side:
        raise GateFail("too_small_after_trim")
    if max(arr.shape[:2]) / min(arr.shape[:2]) > cfg.max_aspect:
        raise GateFail("aspect_after_trim")
    if any(trims):
        _blank_checks(arr, cfg)
    if info.qf is not None and info.qf < cfg.min_qf:
        raise GateFail("low_qf")
    if cfg.drop_lossy_nonjpeg and not info.lossless and info.qf is None:
        raise GateFail(f"lossy_nonjpeg:{info.fmt.lower()}")
    return np.ascontiguousarray(arr), rec


# ---------------------------------------------------------------- watermarks (gates 11-12)

SDXL_WM_BITS = [int(b) for b in bin(0b101100111110110010010000011110111011000110011110)[2:]]


class InvisibleWatermark:
    """Detects the DWT-DCT watermark diffusers' SDXL pipelines embed. Record-only (gate 12)."""

    def __init__(self) -> None:
        from imwatermark import WatermarkDecoder  # noqa: F401  (import check)
        self._bits = np.array(SDXL_WM_BITS, dtype=np.uint8)

    def detect(self, arr: np.ndarray) -> bool:
        from imwatermark import WatermarkDecoder
        bgr = np.ascontiguousarray(arr[..., ::-1])
        try:
            dec = WatermarkDecoder("bits", len(self._bits))
            got = np.array(dec.decode(bgr, "dwtDct"), dtype=np.uint8)
        except Exception:
            return False
        return int((got == self._bits).sum()) >= len(self._bits) - 4


class VisibleWatermarkModel:
    """LAION-5B watermark detector (timm efficientnet_b3a, 2 classes, 256 px).
    Loaded lazily per worker process; if weights or torch are unavailable the gate is
    recorded as skipped rather than silently passing."""

    # weights live in the repo's models/ folder (example_use.py loads models/watermark_model_v1.pt);
    # tried in order: raw file, LFS media URL, release asset
    WEIGHTS_URLS = (
        "https://github.com/LAION-AI/LAION-5B-WatermarkDetection/raw/main/models/watermark_model_v1.pt",
        "https://media.githubusercontent.com/media/LAION-AI/LAION-5B-WatermarkDetection/main/models/watermark_model_v1.pt",
        "https://github.com/LAION-AI/LAION-5B-WatermarkDetection/releases/download/1.0/watermark_model_v1.pt",
    )
    WEIGHTS_URL = WEIGHTS_URLS[0]

    def __init__(self, weights_path: str | None = None) -> None:
        import timm  # type: ignore
        import torch  # type: ignore
        torch.set_num_threads(1)
        self.torch = torch
        m = timm.create_model("efficientnet_b3a", pretrained=False, num_classes=2)
        m.classifier = torch.nn.Sequential(torch.nn.Linear(in_features=1536, out_features=625),
                                           torch.nn.ReLU(), torch.nn.Dropout(p=0.3),
                                           torch.nn.Linear(in_features=625, out_features=256),
                                           torch.nn.ReLU(), torch.nn.Linear(in_features=256, out_features=2))
        if weights_path is None:
            sd = torch.hub.load_state_dict_from_url(self.WEIGHTS_URL, map_location="cpu", progress=False)
        else:
            sd = torch.load(weights_path, map_location="cpu", weights_only=False)
        m.load_state_dict(sd)
        self.model = m.eval()
        self.watermark_index = 0   # verified/flipped by self_test() in NB-0

    def self_test(self) -> dict:
        """Polarity check: a photo-like image with a large stamped text overlay must score
        higher than the same image without it. Flips the class index if inverted."""
        from PIL import ImageDraw
        rng = np.random.default_rng(0)
        base = (rng.normal(128, 40, (512, 512, 3)).clip(0, 255)).astype(np.uint8)
        base = np.asarray(Image.fromarray(base).resize((256, 256)).resize((512, 512)))
        marked = Image.fromarray(base.copy())
        d = ImageDraw.Draw(marked)
        for y in range(40, 480, 90):
            d.text((30, y), "SHUTTERSTOCK  watermark  (c) stock", fill=(255, 255, 255))
        marked = np.asarray(marked)
        s_clean, s_mark = self.score(base), self.score(marked)
        if s_clean - s_mark > 0.3:          # flip only on a clear inversion, never on noise
            self.watermark_index = 1 - self.watermark_index
            s_clean, s_mark = 1 - s_clean, 1 - s_mark
        return {"clean": s_clean, "marked": s_mark, "index": self.watermark_index}

    def score(self, arr: np.ndarray) -> float:
        torch = self.torch
        im = Image.fromarray(arr).resize((256, 256), Image.BILINEAR)   # = T.Resize((256, 256)) upstream
        x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        with torch.no_grad():
            p = torch.softmax(self.model(((x - mean) / std)[None]), dim=1)[0]
        return float(p[self.watermark_index])

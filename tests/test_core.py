import io
import json

import numpy as np
import pytest
from PIL import Image

from aigi_ingest import gates, hashing, transforms
from aigi_ingest.gates import GateFail
from conftest import encode, photo


# ------------------------------------------------------------------ gates

@pytest.mark.parametrize("q", [50, 60, 75, 85, 90, 95, 98])
def test_qf_estimate(q):
    raw = encode(photo(), "JPEG", quality=q)
    _, info = gates.decode_normalize(raw, gates.GateCfg())
    assert abs(info.qf - q) <= 1
    assert info.fmt == "JPEG" and not info.lossless


@pytest.mark.parametrize("sub", [0, 1, 2])
def test_subsampling_detected(sub):
    raw = encode(photo(), "JPEG", quality=90, subsampling=sub)
    _, info = gates.decode_normalize(raw, gates.GateCfg())
    assert info.subsampling == sub


def test_truncated_dropped():
    raw = encode(photo(), "JPEG", quality=90)
    with pytest.raises(GateFail) as e:
        gates.decode_normalize(raw[: len(raw) // 2], gates.GateCfg())
    assert e.value.reason.startswith("decode")


def test_garbage_dropped():
    with pytest.raises(GateFail):
        gates.decode_normalize(b"not an image at all", gates.GateCfg())


def test_alpha_rules():
    a = photo(300, 300)
    rgba = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
    arr, _ = gates.decode_normalize(encode(rgba), gates.GateCfg())   # opaque alpha: kept
    assert arr.shape[2] == 3
    rgba[:100, :100, 3] = 0
    with pytest.raises(GateFail, match="alpha"):
        gates.decode_normalize(encode(rgba), gates.GateCfg())


def test_cmyk_and_16bit():
    im = Image.fromarray(photo(300, 300)).convert("CMYK")
    buf = io.BytesIO(); im.save(buf, "JPEG"); arr, _ = gates.decode_normalize(buf.getvalue(), gates.GateCfg())
    assert arr.dtype == np.uint8 and arr.shape[2] == 3
    g16 = (np.linspace(0, 65535, 300 * 300).reshape(300, 300)).astype(np.uint16)
    buf = io.BytesIO(); Image.fromarray(g16).save(buf, "PNG")
    arr, _ = gates.decode_normalize(buf.getvalue(), gates.GateCfg())
    assert arr.max() > 200 and arr.dtype == np.uint8


def test_exif_orientation_applied():
    a = photo(300, 500)
    im = Image.fromarray(a)
    ex = im.getexif(); ex[0x0112] = 6
    buf = io.BytesIO(); im.save(buf, "JPEG", exif=ex, quality=95)
    arr, info = gates.decode_normalize(buf.getvalue(), gates.GateCfg())
    # v2.3: the transposed JPEG grid is realigned to phase 0 (stored height 300 -> 300 % 16 = 12 px dropped)
    assert info.exif_rotated and arr.shape[:2] == (500, 288) and (info.orig_h, info.orig_w) == (500, 300)
    arr2, _ = gates.decode_normalize(buf.getvalue(), gates.GateCfg(), realign_grid=False)
    assert arr2.shape[:2] == (500, 300)


def test_pixel_gates():
    c = gates.GateCfg()
    info = gates.DecodeInfo("PNG", True, None, None, 0, 0, False, False, 0)
    with pytest.raises(GateFail, match="grayscale"):
        g = photo(400, 400).mean(-1, keepdims=True).repeat(3, -1).astype(np.uint8)
        gates.pixel_gates(g, info, c)
    with pytest.raises(GateFail, match="too_small"):
        gates.pixel_gates(photo(200, 400), info, c)
    with pytest.raises(GateFail, match="aspect"):
        gates.pixel_gates(photo(300, 1000), info, c)
    with pytest.raises(GateFail, match="blank|degenerate"):
        flat = np.zeros((400, 400, 3), np.uint8); flat[..., 0] = 200; flat[..., 2] = 20
        gates.pixel_gates(flat, info, c)
    q = gates.DecodeInfo("JPEG", False, 40, 2, 0, 0, False, False, 0)
    with pytest.raises(GateFail, match="low_qf"):
        gates.pixel_gates(photo(400, 400), q, c)


def test_border_trim():
    a = photo(500, 500)
    a[:40] = 0; a[-5:] = 255             # 40 px black top (>3%) trimmed; 5 px (<3%) kept
    out, trims = gates.trim_borders(a, 0.03, 6)
    assert trims[0] == 40 and trims[1] == 0 and out.shape[0] == 460


def test_webp_lossless_flag():
    a = photo(300, 300)
    assert gates.webp_is_lossless(encode(a, "WEBP", lossless=True)) is True
    assert gates.webp_is_lossless(encode(a, "WEBP", quality=80)) is False
    assert gates.webp_is_lossless(encode(a, "PNG")) is None


# ------------------------------------------------------------------ transforms

def test_scale_label_independent_and_aligned_crops():
    from aigi_ingest.config import CropCfg, ScaleCfg
    a = photo(1200, 1600)
    t1 = transforms.draw_scale_target(ScaleCfg(), transforms.rng_for("k", "scale"))
    t2 = transforms.draw_scale_target(ScaleCfg(), transforms.rng_for("k", "scale"))
    assert t1 == t2
    arr, f = transforms.apply_scale(a, 400)
    assert min(arr.shape[:2]) == 400 and abs(f - 400 / 1200) < 1e-9
    boxes = transforms.place_crops(a, transforms.rng_for("k", "crop"), CropCfg(control_frac=0))
    assert len(boxes) == 2                       # short side 1200 > 1024
    for b in boxes:
        assert b.x % 8 == 0 and b.y % 8 == 0 and b.s == 256
        assert not (b.x + 256 > 1600 * 0.88 and b.y + 256 > 1200 * 0.88)   # corner avoided
    assert transforms._iou(boxes[0], boxes[1]) <= 0.25


def test_mask_overlap_rule():
    from aigi_ingest.config import CropCfg
    a = photo(512, 512)
    mask = [300, 300, 100, 100]
    for s in range(20):
        bs = transforms.place_crops(a, transforms.rng_for("m", s), CropCfg(control_frac=0, avoid_corner=0),
                                    mask_box=mask, n=1)
        b = bs[0]
        ix = max(0, min(b.x + 256, 400) - max(b.x, 300)); iy = max(0, min(b.y + 256, 400) - max(b.y, 300))
        assert ix * iy >= 0.3 * 100 * 100


def test_window_contains_crop():
    from aigi_ingest.config import CropCfg
    c = CropCfg()
    for s in range(50):
        rng = np.random.default_rng(s)
        h, w = int(rng.integers(300, 1500)), int(rng.integers(300, 1500))
        a = np.zeros((h, w, 3), np.uint8)
        b = transforms.Box(int(rng.integers(0, (w - 256) // 8 + 1)) * 8, int(rng.integers(0, (h - 256) // 8 + 1)) * 8, 256)
        x0, y0, ww, wh = transforms.window_around(b, w, h, c)
        assert x0 % 16 == 0 and y0 % 16 == 0 and ww % 16 == 0 and wh % 16 == 0
        assert x0 >= 0 and y0 >= 0 and x0 + ww <= w and y0 + wh <= h
        assert x0 <= b.x and y0 <= b.y and b.x + 256 <= x0 + ww and b.y + 256 <= y0 + wh, (h, w, b, x0, y0, ww, wh)


def test_jpeg_match_distribution():
    rng = transforms.rng_for("x")
    dist = [[80, 2, 1.0]]
    out, q, s = transforms.jpeg_match(photo(300, 300), dist, rng)
    assert q == 80 and s == 2
    _, info = gates.decode_normalize(encode(out, "PNG"), gates.GateCfg())
    assert info.lossless   # the re-encode returns pixels; storage is lossless


# ------------------------------------------------------------------ hashing

def test_phash_robust_and_index_exact_vs_bruteforce():
    a = photo(500, 500, seed=1)
    b = np.asarray(Image.open(io.BytesIO(encode(a, "JPEG", quality=70))))
    c = photo(500, 500, seed=2)
    assert hashing.hamming(hashing.phash(a), hashing.phash(b)) <= 6
    assert hashing.hamming(hashing.phash(a), hashing.phash(c)) > 6
    rng = np.random.default_rng(0)
    hs = [int(x) for x in rng.integers(0, 2**63, 3000, dtype=np.int64)]
    hs += [h ^ (1 << int(k)) ^ (1 << int(j)) for h, k, j in zip(hs[:300], rng.integers(0, 64, 300), rng.integers(0, 64, 300))]
    idx = hashing.PHashIndex(6)
    for i, h in enumerate(hs):
        idx.add(h, i)
    for qi in range(0, len(hs), 37):
        got = sorted(i for i, _ in idx.query(hs[qi]))
        brute = sorted(i for i, h in enumerate(hs) if hashing.hamming(h, hs[qi]) <= 6)
        assert got == brute

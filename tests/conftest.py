import io
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def photo(h=600, w=800, seed=0):
    """Photo-like synthetic image: smooth gradients + texture + noise (not blank/gray)."""
    rng = np.random.default_rng(seed)
    low = rng.uniform(20, 235, (6, 6, 3)).astype(np.uint8)          # distinct layout per seed
    base = np.asarray(Image.fromarray(low).resize((w, h), Image.BICUBIC), dtype=np.float32)
    tex = rng.normal(0, 18, (h // 4 + 1, w // 4 + 1, 3))
    tex = np.kron(tex, np.ones((4, 4, 1)))[:h, :w]
    arr = base + tex + rng.normal(0, 6, (h, w, 3))
    return np.clip(arr, 0, 255).astype(np.uint8)


def encode(arr, fmt="PNG", **kw):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt, **kw)
    return buf.getvalue()


@pytest.fixture
def cfg():
    from aigi_ingest.config import Config
    c = Config()
    c.gate.use_watermark_model = False
    c.gate.use_invisible_wm = False
    c.real_format_dist = {"B": [[90, 2, 0.6], [75, 2, 0.3], [None, None, 0.1]],
                          "C": [[85, 2, 1.0]]}
    c.run.workers = 2
    c.run.shard_bytes = 200_000
    return c

import glob
import os

import numpy as np
import pandas as pd
import pytest

from aigi_ingest import pipeline
from aigi_ingest.pipeline import Batch
from aigi_ingest.writer import Caps, ShardWriter
from conftest import encode, photo


def make_items(n, start=0, label="fake", fmt="PNG"):
    items = []
    for i in range(start, start + n):
        a = photo(560 + (i % 5) * 40, 700, seed=i)
        kw = {"quality": 88} if fmt == "JPEG" else {}
        items.append({"key": f"it{i}", "kind": "single", "raw": encode(a, fmt, **kw),
                      "meta": {"source": "s", "label": label, "block": "B", "stratum": f"B-{label}",
                               "gen": f"g{i % 3}", "role": "train"}})
    return items


def batches(items, bs=5):
    for i in range(0, len(items), bs):
        yield Batch(f"b{i // bs}", items[i:i + bs])


def run_once(cfg, out, items, crash_after=None):
    w = ShardWriter(out, "src", shard_bytes=cfg.run.shard_bytes, caps=Caps({"*": 10**9}),
                    code_version="test", cfg_json=cfg.to_json())
    src = base = batches(items)
    if crash_after is not None:
        def gen():
            for k, b in enumerate(base):
                if k == crash_after:
                    raise RuntimeError("simulated crash")
                yield b
        src = gen()
    return pipeline.run(src, w, cfg, log=lambda s: None)


def manifest(out):
    ps = sorted(glob.glob(os.path.join(out, "*.manifest.parquet")))
    return pd.concat([pd.read_parquet(p) for p in ps]).sort_values("sample").reset_index(drop=True)


def test_deterministic_and_resume_identical(tmp_path, cfg):
    items = make_items(30) + make_items(10, 30, label="real", fmt="JPEG")
    a = tmp_path / "a"; b = tmp_path / "b"
    s1 = run_once(cfg, str(a), items)
    assert s1["complete"] and sum(s1["counts"].values()) == 40
    with pytest.raises(RuntimeError):
        run_once(cfg, str(b), items, crash_after=4)
    s2 = run_once(cfg, str(b), items)
    assert s2["complete"]
    ma, mb = manifest(str(a)), manifest(str(b))
    cols = ["sample", "out_sha", "crop_box", "applied_qf", "scale_factor"]
    pd.testing.assert_frame_equal(ma[cols], mb[cols])
    # JPEG matching applied to lossless fakes only, never to reals
    assert ma.loc[ma.label == "real", "applied_qf"].isna().all()
    assert ma.loc[ma.label == "fake", "applied_qf"].notna().any()


def test_dedup_exact_and_near(tmp_path, cfg):
    items = make_items(6)
    dup = dict(items[0]); dup["key"] = "dupA"                          # exact copy, other key
    import io
    from PIL import Image
    near = dict(items[1]); near["key"] = "dupB"
    arr = np.asarray(Image.open(io.BytesIO(items[1]["raw"])))
    near["raw"] = encode(arr, "JPEG", quality=92)                       # near duplicate
    w = ShardWriter(str(tmp_path), "src", shard_bytes=10**9, caps=Caps({}), code_version="t",
                    cfg_json=cfg.to_json())
    s = pipeline.run(batches(items + [dup, near]), w, cfg, log=lambda s: None)
    assert s["drops"].get("dup_exact") == 1 and s["drops"].get("dup_near") == 1


def test_pairs_identical_boxes_and_exempt_from_dedup(tmp_path, cfg):
    from PIL import Image
    import io
    items = []
    for i in range(6):
        r = photo(640, 640, seed=100 + i)
        # "reconstruction": tiny perturbation -> near-identical phash, must NOT be deduped
        f = np.clip(r.astype(int) + np.random.default_rng(i).integers(-3, 4, r.shape), 0, 255).astype(np.uint8)
        items.append({"key": f"p{i}", "kind": "pair",
                      "raw_real": encode(r, "JPEG", quality=90), "raw_fake": encode(f, "PNG"),
                      "meta": {"source": "dda", "block": "A", "stratum": "A-pair", "pair_id": f"p{i}",
                               "gen": "sd-vae", "role": "train"}})
    w = ShardWriter(str(tmp_path), "pairs", shard_bytes=10**9, caps=Caps({}), code_version="t",
                    cfg_json=cfg.to_json())
    s = pipeline.run(batches(items, 3), w, cfg, log=lambda s: None)
    assert s["counts"]["A-pair"] == 6 and not s["drops"]
    m = manifest(str(tmp_path))
    for g, sub in m.groupby("group_id"):
        assert set(sub.member) == {"real", "fake"}
        assert sorted(sub[sub.member == "real"].crop_box) == sorted(sub[sub.member == "fake"].crop_box)


def test_caps_and_error_breaker(tmp_path, cfg):
    items = make_items(12)
    w = ShardWriter(str(tmp_path / "c"), "src", shard_bytes=10**9, caps=Caps({"B-fake": 5}),
                    code_version="t", cfg_json=cfg.to_json())
    s = pipeline.run(batches(items), w, cfg, log=lambda s: None)
    assert s["counts"]["B-fake"] == 5
    bad = [{"key": f"x{i}", "kind": "single", "raw": b"junk" * 10,
            "meta": {"stratum": "x"}} for i in range(250)]
    for it in bad:
        it["kind"] = "nonexistent_kind"          # forces worker errors, not gate drops
    w2 = ShardWriter(str(tmp_path / "d"), "src", shard_bytes=10**9, caps=Caps({}), code_version="t",
                     cfg_json=cfg.to_json())
    with pytest.raises(RuntimeError, match="error rate"):
        pipeline.run(batches(bad, 50), w2, cfg, log=lambda s: None)

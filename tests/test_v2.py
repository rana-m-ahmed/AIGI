"""Tests for the v2 QA fixes."""
import io
import os
import zipfile

import fsspec
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image, ImageDraw

from aigi_ingest import gates, jobs, sources
from aigi_ingest.gates import GateFail
from conftest import encode, photo
import fixtures


def test_hf_open_kwargs_are_seekable():
    """block_size=0 makes HfFileSystem return a non-seekable stream (pyarrow cannot read the
    footer). The Kaggle kwargs must request a normal random-access file."""
    from aigi_ingest.env import Endpoints, Env
    from huggingface_hub import hf_file_system as h
    kw = Env(Endpoints(), hf_token=None, fixture=False).hf_open_kw()
    assert kw.get("block_size") != 0 and kw.get("cache_type") == "none"
    captured = {}

    class Fake(h.HfFileSystemFile):
        def __init__(self, fs, path, **k):      # no network
            captured.update(k)
    fs = h.HfFileSystem(token=False)
    orig = h.HfFileSystemFile
    h.HfFileSystemFile = Fake
    try:
        f = fs._open("datasets/x/y/z.parquet", "rb", **kw)
        assert isinstance(f, Fake) and not isinstance(f, h.HfFileSystemStreamFile)
    finally:
        h.HfFileSystemFile = orig


def test_pyarrow_over_http_range_reads(tmp_path):
    """Same access pattern as on Kaggle: pyarrow on a remote random-access file, no cache."""
    rows = {"image": [{"bytes": os.urandom(50_000), "path": None} for _ in range(60)],
            "model": [f"g{i % 3}" for i in range(60)], "label": ["fake"] * 60}
    p = tmp_path / "d.parquet"
    pq.write_table(pa.table(rows), p, row_group_size=10)
    srv, port = fixtures.serve(str(tmp_path))
    try:
        fs = fsspec.filesystem("http")
        url = f"http://127.0.0.1:{port}/d.parquet"
        with fs.open(url, "rb", cache_type="none", block_size=8 << 20) as f:
            pf = pq.ParquetFile(f, pre_buffer=True)
            assert pf.read_row_group(3, columns=["model"]).num_rows == 10
        plan = pd.DataFrame({"path": [url] * 3, "row": [5, 31, 59]})
        out = [it for b in sources.parquet_batches(fs, plan, img_col="image", make_item=lambda r, raw: raw,
                                                    open_kw={"cache_type": "none", "block_size": 8 << 20})
               for it in b.items]
        assert out == [rows["image"][5]["bytes"], rows["image"][31]["bytes"], rows["image"][59]["bytes"]]
    finally:
        srv.shutdown()


def test_animated_dropped_and_eval_alpha_kept():
    frames = [Image.fromarray(photo(300, 300, seed=i)) for i in range(2)]
    buf = io.BytesIO()
    frames[0].save(buf, "GIF", save_all=True, append_images=frames[1:])
    with pytest.raises(GateFail, match="animated"):
        gates.decode_normalize(buf.getvalue(), gates.GateCfg())
    a = photo(300, 300)
    rgba = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
    rgba[:150, :, 3] = 0
    with pytest.raises(GateFail, match="alpha"):
        gates.decode_normalize(encode(rgba), gates.GateCfg())
    arr, _ = gates.decode_normalize(encode(rgba), gates.GateCfg(), strict_alpha=False)
    assert arr.shape[2] == 3


def test_graphic_flat_gate():
    c = gates.GateCfg()
    info = gates.DecodeInfo("PNG", True, None, None, 0, 0, False, False, 0)
    im = Image.new("RGB", (800, 600), (245, 245, 250))           # slide / screenshot
    d = ImageDraw.Draw(im)
    for y in range(40, 560, 28):
        d.text((40, y), "Quarterly results  revenue  growth  2025", fill=(20, 30, 120))
    d.rectangle([500, 100, 760, 300], fill=(200, 40, 40))
    with pytest.raises(GateFail, match="graphic_flat|degenerate"):
        gates.pixel_gates(np.asarray(im), info, c)
    # flat-colour illustration with many colours: only the flat-block gate catches it
    rng = np.random.default_rng(1)
    cart = np.zeros((600, 800, 3), np.uint8)
    for y in range(0, 600, 120):
        for x in range(0, 800, 160):
            cart[y:y + 120, x:x + 160] = rng.integers(0, 255, 3)
    with pytest.raises(GateFail, match="graphic_flat"):
        gates.pixel_gates(cart, info, c)
    gates.pixel_gates(photo(600, 800), info, c)                   # photo passes
    # a photo with a smooth (but noisy) studio background passes too
    p = photo(600, 800).astype(np.float32)
    p[:, :500] = 235 + np.random.default_rng(0).normal(0, 1.5, (600, 500, 1))
    gates.pixel_gates(np.clip(p, 0, 255).astype(np.uint8), info, c)


def test_eval_zip_with_unmatched_labels_raises(tmp_path):
    zp = tmp_path / "e.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for i in range(3):
            z.writestr(f"set/images/{i}.jpg", encode(photo(300, 300, seed=i), "JPEG"))
    srv, port = fixtures.serve(str(tmp_path))
    try:
        from aigi_ingest import httpio
        with pytest.raises(ValueError, match="label rules matched nothing"):
            list(jobs._zip_eval_batches(f"http://127.0.0.1:{port}/e.zip", httpio.session(), src="x", role="t3",
                                        rules={"real_regex": "0_real", "fake_regex": "1_fake"}, fixed_label=None,
                                        cap=10, prefix="x", done=set()))
    finally:
        srv.shutdown()


def test_parquet_missing_rows_are_reported(tmp_path):
    p = tmp_path / "d.parquet"
    pq.write_table(pa.table({"image": [b"a", b"b", b"c"]}), p)
    plan = pd.DataFrame({"path": [str(p)] * 2, "row": [1, 7]})        # row 7 does not exist
    logs = []
    out = [it for b in sources.parquet_batches(fsspec.filesystem("file"), plan, img_col="image",
                                                make_item=lambda r, raw: raw, log=logs.append) for it in b.items]
    assert out == [b"b"] and any("1 planned rows not found" in l for l in logs)


def test_seed_from_previous_only_same_plan_incomplete(tmp_path):
    from aigi_ingest.env import Endpoints, Env
    prev = tmp_path / "kin" / "aigi-src-cf"
    (prev / "cf-bfake").mkdir(parents=True)
    (prev / "cf-bfake" / "cf-bfake.resume.jsonl").write_text('{"shard": 0, "batches": ["a"]}\n')
    env = Env(Endpoints(kaggle_input=str(tmp_path / "kin")), hf_token=None, fixture=True)

    def summ(plan_id, complete):
        import json
        (prev / "summaries.json").write_text(json.dumps({"_meta": {"plan_id": plan_id, "complete": complete}}))
    for plan_id, complete, expect in [("P1", True, False), ("P2", False, False), ("P1", False, True)]:
        out = tmp_path / f"out-{plan_id}-{complete}"
        summ(plan_id, complete)
        jobs._seed_from_previous(str(out), "aigi-src-cf", "P1", env, lambda s: None)
        assert (out / "cf-bfake" / "cf-bfake.resume.jsonl").exists() == expect

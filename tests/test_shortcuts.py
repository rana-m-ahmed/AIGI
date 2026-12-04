"""Controlled validation of shortcut removal + the D3-D5 probes.

Reals and fakes come from the SAME image generator; the only difference is file format
(reals JPEG, fakes lossless PNG) - exactly the bias real datasets have. With JPEG-history
matching the probes must see nothing (<= thresholds); with matching switched off the
compression probe must catch the shortcut."""
import glob
import os

import numpy as np
import pandas as pd
import pytest

from aigi_ingest import merge, pipeline
from aigi_ingest.pipeline import Batch
from aigi_ingest.writer import Caps, ShardWriter
from conftest import encode, photo

N = 360


def _items(rng):
    items = []
    for i in range(2 * N):
        real = i % 2 == 0
        h, w = int(rng.integers(420, 760)), int(rng.integers(420, 760))
        a = photo(h, w, seed=5000 + i)
        if real:
            raw = encode(a, "JPEG", quality=int(rng.integers(70, 96)), subsampling=int(rng.choice([0, 2, 2])))
        else:
            raw = encode(a, "PNG")
        lab = "real" if real else "fake"
        items.append({"key": f"k{i}", "kind": "single", "raw": raw,
                      "meta": {"source": "s", "label": lab, "block": "B", "stratum": f"B-{lab}", "role": "train"}})
    return items


def _run(cfg, out, items):
    w = ShardWriter(out, "x", shard_bytes=10 ** 9, caps=Caps({}), code_version="t", cfg_json=cfg.to_json())
    pipeline.run((Batch(f"b{i}", items[i:i + 40]) for i in range(0, len(items), 40)), w, cfg, log=lambda s: None)
    m = pd.concat([pd.read_parquet(p) for p in glob.glob(os.path.join(out, "*.manifest.parquet"))])
    m["shard_dir"] = out
    return m


def _real_dist(items):
    from aigi_ingest.process import _survey
    from aigi_ingest.planning import format_distribution
    sv = [{**_survey(it).survey, "source": "s"} for it in items if it["meta"]["label"] == "real"]
    return format_distribution(sv)


@pytest.mark.slow
def test_matching_removes_compression_shortcut_and_probe_detects_it(tmp_path, cfg):
    rng = np.random.default_rng(0)
    items = _items(rng)
    cfg.crop.control_frac = 0.0
    cfg.real_format_dist = {"B": _real_dist(items)}
    m_on = _run(cfg, str(tmp_path / "on"), items)
    g_on = {g.name: g for g in merge.run_probes(m_on, per_block=N, seed=0)}
    d3_on = g_on["D3b compression pixel probe"].detail["acc"]["B"]
    d4_on = g_on["D4b sharpness/noise probe"].detail["acc"]["B"]
    assert g_on["D3 compression history"].passed

    cfg.real_format_dist = {"B": [[None, None, 1.0]]}           # matching OFF: fakes stay PNG
    m_off = _run(cfg, str(tmp_path / "off"), items)
    g_off = {g.name: g for g in merge.run_probes(m_off, per_block=N, seed=0)}
    d3_off = g_off["D3b compression pixel probe"].detail["acc"]["B"]
    assert g_off["D3 compression history"].passed is False
    print(f"D3 with matching {d3_on:.3f}, without {d3_off:.3f}; D4 with matching {d4_on:.3f}")
    assert d3_off > 0.75, "probe failed to detect a real JPEG-vs-PNG shortcut"
    assert d3_on <= 0.58, "JPEG-history matching did not remove the compression shortcut"
    assert d3_off - d3_on > 0.2

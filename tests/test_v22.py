"""v2.2 QA pass: regressions for every defect fixed in that pass (see docs/decisions.md)."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from aigi_train.testing import TINY_MODEL as TINY


# =============================================================================== Part 1 planning

def _cf_rows(n=20, fake_has_real_source=True):
    lab = ["1"] * (n // 2) + ["0"] * (n // 2)
    return pd.DataFrame({"path": "p", "rg": 0, "row": range(n), "rg_bytes": 1,
                         "model_name": ["a/b"] * (n // 2) + ["real"] * (n // 2), "label": lab,
                         "architecture": ["LatDiff"] * (n // 2) + ["real"] * (n // 2),
                         "real_source": ["LAION" if fake_has_real_source else None] * (n // 2) + ["coco"] * (n // 2),
                         "nsfw_flag": False, "format": "PNG"})


def test_cf_labels_follow_the_card_not_real_source():
    from aigi_ingest.jobs import _cf_norm
    from aigi_ingest.spec import SPEC
    out = _cf_norm(_cf_rows(), SPEC["cf"]["cols"], SPEC["cf"]["fake_label"])
    assert (out.label.iloc[:10] == "fake").all() and (out.label.iloc[10:] == "real").all()


def test_cf_label_architecture_disagreement_fails_loudly():
    from aigi_ingest.jobs import _cf_norm
    from aigi_ingest.spec import SPEC
    with pytest.raises(ValueError, match="disagree"):
        _cf_norm(_cf_rows(), SPEC["cf"]["cols"], fake_label="0")       # inverted mapping


@pytest.mark.parametrize("gen,fam", [
    ("imagenet_ai_0424_sdv5", "SD1.x/2.x"), ("stable_diffusion_v_1_5", "SD1.x/2.x"), ("imagen-3", "Imagen/Gemini"),
    ("reddit-upload", "unknown"), ("photo-edit-model", "unknown"), ("particle-art", "unknown"),
    ("revenge-xl", "unknown"), ("adm", "pixel-diffusion"), ("dit-xl-2", "pixel-diffusion"),
    ("vqdm", "autoregressive"), ("dall-e-3", "DALL-E/GPT-image"), ("openjourney-v4", "SD1.x/2.x")])
def test_family_rules_without_substring_false_hits(gen, fam):
    from aigi_ingest.planning import suggest_family
    assert suggest_family(gen)[0] == fam


def test_family_table_architecture_fallback():
    from aigi_ingest.planning import family_table
    g = pd.DataFrame({"source": "cf", "gen": ["alea/onimai", "x/odd-model", "foo/dall-e-3", "z/thing"], "n": 5,
                      "arch": ["LatDiff", "other", "LatDiff", "GAN"]})
    t = family_table(g, set()).set_index("gen")
    assert t.loc["alea/onimai", "family"] == "other-latent" and not t.loc["alea/onimai", "needs_review"]
    assert t.loc["alea/onimai", "role"] == "train" and pd.isna(t.loc["alea/onimai", "base"])   # no base cap
    assert t.loc["z/thing", "family"] == "GAN"
    assert t.loc["x/odd-model", "family"] == "unknown" and t.loc["x/odd-model", "needs_review"]
    assert t.loc["foo/dall-e-3", "family"] == "DALL-E/GPT-image" and t.loc["foo/dall-e-3", "role"] == "t2"


@pytest.mark.parametrize("rel,gen", [
    ("imagenet_ai_0508_adm/train/ai/1.png", "adm"), ("imagenet_glide/val/ai/2.png", "glide"),
    ("tiny_genimage_data/imagenet_ai_0424_sdv5/train/ai/3.png", "stable_diffusion_v_1_5"),
    ("imagenet_ai_0419_vqdm/train/ai/4.png", "vqdm"), ("ADM/train/ai/5.png", "adm"),
    ("imagenet_ai_0424_wukong/train/ai/6.png", "wukong"), ("readme/ai/7.png", None)])
def test_genimage_generator_names(rel, gen):
    from aigi_ingest.planning import genimage_generator
    from aigi_ingest.spec import SPEC
    assert genimage_generator(rel, SPEC["genimage"]["aliases"]) == gen


def test_index_files_optional_columns(tmp_path):
    import fsspec
    import pyarrow as pa
    import pyarrow.parquet as pq
    from aigi_ingest.planning import index_files
    p = str(tmp_path / "a.parquet")
    pq.write_table(pa.table({"model": ["m1", "m2"], "image": [b"x", b"y"]}), p)
    fs = fsspec.filesystem("file")
    df = index_files(fs, [p], ["model", "label", "prompt"], optional=["label", "prompt"])
    assert list(df.model) == ["m1", "m2"] and df.label.isna().all()
    with pytest.raises(KeyError):
        index_files(fs, [p], ["model", "label"])


def test_quota_zero_source_is_not_a_d1_target():
    from aigi_ingest.jobs import _quotas
    from aigi_ingest.spec import spec
    q = _quotas(spec({"openfake": {"quota": {"civitai-fake": 0}}}))
    assert "B-fake-civitai" not in q and q["B-fake-openfake"] > 0


# =============================================================================== Part 3 data

def _block_b(n_fake_fam=40, per_fam=5, n_real=60):
    rows = []
    for f in range(n_fake_fam):
        for k in range(per_fam):
            rows.append({"sample": f"f{f}_{k}.c0.webp", "label": "fake", "block": "B", "family": f"fam{f}",
                         "stratum": "B-fake-x", "group_id": f"f{f}_{k}"})
    for k in range(n_real):
        rows.append({"sample": f"r{k}.c0.webp", "label": "real", "block": "B", "family": None,
                     "stratum": "B-real-laion" if k % 2 else "B-real-cf", "group_id": f"r{k}"})
    df = pd.DataFrame(rows).assign(role="train", control=False)
    return df


def test_class_balance_within_block():
    from aigi_train.config import DataCfg
    from aigi_train.data import training_rows, unit_table
    u = unit_table(training_rows(_block_b()), DataCfg())
    mass = u.groupby("kind")["p"].sum()
    assert abs(mass["real"] - 0.5) < 1e-9 and abs(mass["fake"] - 0.5) < 1e-9
    u0 = unit_table(training_rows(_block_b()), DataCfg(class_balance=False))
    assert abs(u0.groupby("kind")["p"].sum()["fake"] - 200 / 260) < 1e-9


def test_sampler_follows_probabilities():
    from aigi_train.config import DataCfg
    from aigi_train.data import StepBatchSampler, training_rows, unit_table
    rows = training_rows(_block_b())
    u = unit_table(rows, DataCfg())
    s = StepBatchSampler(u, seed=1, rank=0, micro_batch=64, accum=1, start_step=0, total_steps=200)
    idx = [i for b in s for i, _ in b]
    fake_share = float((rows.loc[idx, "y"] == 1).mean())
    assert abs(fake_share - 0.5) < 0.02


def test_validation_split_holds_out_whole_groups():
    from aigi_train.config import DataCfg
    from aigi_train.data import split_validation, training_rows, unit_table
    rows = training_rows(_block_b())
    rows = pd.concat([rows, rows.assign(sample=rows["sample"].str.replace(".c0.", ".c1.", regex=False))],
                     ignore_index=True)        # two crops per image = same group
    rows = training_rows(rows)
    u = unit_table(rows, DataCfg())
    tr, va = split_validation(u, 0.2, seed=3)
    assert len(va) and not set(tr.group_id) & set(va.group_id)
    assert abs(tr.p.sum() - 1) < 1e-9
    tr2, va2 = split_validation(u, 0.2, seed=3)
    assert list(va2.unit) == list(va.unit)


# =============================================================================== Part 3 model

def test_lora_only_up_to_the_deepest_head_layer():
    from aigi_train.config import ModelCfg
    from aigi_train.model import Detector, LoRALinear
    m = Detector(ModelCfg(**{**TINY, "head_layers": [5]}))
    has = [any(isinstance(x, LoRALinear) for x in b.modules()) for b in m.backbone.blocks]
    assert all(has[:6]) and not any(has[6:])
    x = torch.randint(0, 256, (2, 3, 256, 256), dtype=torch.uint8)
    m(x).sum().backward()
    unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, unused[:5]                   # DDP would fail on these


def test_grad_checkpointing_trains_lora():
    reentrant = True     # Detector must switch timm back to non-reentrant
    import timm.layers
    from aigi_train.config import ModelCfg
    from aigi_train.model import Detector, LoRALinear
    if hasattr(timm.layers, "set_reentrant_ckpt"):
        timm.layers.set_reentrant_ckpt(reentrant)
    try:
        torch.manual_seed(0)
        m = Detector(ModelCfg(**{**TINY, "grad_checkpointing": True})).train()
        x = torch.randint(0, 256, (2, 3, 256, 256), dtype=torch.uint8)
        m(x).sum().backward()
        a = [mod.B.grad for mod in m.modules() if isinstance(mod, LoRALinear)]
        # B starts at zero, so dL/dB is the first gradient LoRA receives; every adapter must get one
        assert a and all(g is not None and float(g.abs().sum()) > 0 for g in a)
    finally:
        if hasattr(timm.layers, "set_reentrant_ckpt"):
            timm.layers.set_reentrant_ckpt(False)


def test_head_layers_out_of_range_rejected():
    from aigi_train.config import ModelCfg
    from aigi_train.model import Detector
    with pytest.raises(ValueError):
        Detector(ModelCfg(**{**TINY, "head_layers": [99]}))


# =============================================================================== Part 3 evaluation

def test_t3_look_counter_survives_a_new_session(tmp_path):
    from aigi_train.jobs import t3_looks
    prev = tmp_path / "input" / "old-eval-report"
    prev.mkdir(parents=True)
    (prev / "t3_looks.json").write_text(json.dumps({"looks": 2}))
    fresh = tmp_path / "working"
    fresh.mkdir()
    assert t3_looks(str(fresh), str(tmp_path / "input")) == 2


def test_unreadable_original_is_reported_not_fatal(tmp_path):
    from aigi_train.config import EvalCfg
    from aigi_train.evaluate import OriginalsDataset, evaluate_scores
    p = tmp_path / "bad.bin"
    p.write_bytes(b"not an image at all")
    rows = pd.DataFrame({"path": [str(p)], "offset": [0], "size": [p.stat().st_size]})
    x, meta = OriginalsDataset(rows, 256, 5, EvalCfg())[0]
    assert meta["failed"] and x.shape[1:] == (3, 256, 256)
    rng = np.random.default_rng(0)
    sc = pd.DataFrame({"role": ["rcal"] * 200 + ["t2"] * 41, "y": [0] * 220 + [1] * 21,
                       "score": np.r_[rng.normal(size=240), np.nan], "cond": "c", "gen": "g", "stratum": "s"})
    rep = evaluate_scores(sc, EvalCfg(bootstrap=20))
    assert rep["n_failed"] == {"t2": 1}


def test_nuisance_audit_pairs_openfake_reals_with_its_fakes():
    from aigi_train.features import nuisance_audit
    rng = np.random.default_rng(0)
    n = 200
    lab = np.where(np.arange(n) % 2, "fake", "real")
    df = pd.DataFrame({"label": lab, "role": "t2",
                       "stratum": np.where(lab == "fake", "T2-fake-openfake", "T2-real-laion"),
                       "fmt": np.where(lab == "fake", "PNG", "JPEG"), "qf": np.where(lab == "fake", None, 85),
                       "sub": 2, "w": 512, "h": 512, "size": rng.integers(50_000, 90_000, n)})
    a = nuisance_audit(df).set_index("source")
    assert "t2:openfake" in a.index and a.loc["t2:openfake", "meta_bacc"] > 0.95
    assert "t2:ALL" in a.index

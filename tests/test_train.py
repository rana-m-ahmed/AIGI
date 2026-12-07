"""aigi_train: unit tests (fast) and the CPU/gloo end-to-end Parts 2-3 run (slow).

The slow tests reuse one fixture world (the Part-1 e2e output). Set AIGI_TEST_FX to an existing
`run_e2e.py` output root to skip rebuilding it (~5 min)."""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from conftest import encode, photo

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
from aigi_train.testing import TINY_MODEL as TINY  # noqa: E402
from aigi_train.testing import vae_stub as _vae_stub  # noqa: E402


# =============================================================================== config

def test_config_overrides_and_unknown_keys(tmp_path):
    from aigi_train.config import TrainConfig, apply_overrides
    c = TrainConfig()
    apply_overrides(c, {"model": {"lora_rank": 8, "head_layers": [-1, -4]}, "optim": {"lr": 1e-4}})
    assert c.model.lora_rank == 8 and c.model.head_layers == (-1, -4) and c.optim.lr == 1e-4
    with pytest.raises(KeyError):
        apply_overrides(c, {"model": {"lora_rnak": 8}})
    p = str(tmp_path / "c.json")
    c.save(p)
    assert TrainConfig.load(p).to_json() == c.to_json()


# =============================================================================== conformal

def test_conformal_threshold_guarantee():
    from aigi_train.conformal import conformal_threshold
    rng = np.random.default_rng(0)
    fprs = []
    for _ in range(400):
        cal, test = rng.normal(size=200), rng.normal(size=2000)
        fprs.append(float((test > conformal_threshold(cal, 0.05)).mean()))
    assert np.mean(fprs) <= 0.05 + 0.004            # marginal guarantee (expected FPR <= eps)
    assert conformal_threshold(np.arange(10.0), 0.05) == float("inf")   # n too small: never flag


def test_mondrian_controls_every_condition_where_global_does_not():
    from aigi_train.conformal import apply_thresholds, conformal_threshold, mondrian_thresholds
    rng = np.random.default_rng(1)
    # condition "jpeg-low" reals score higher (compression looks "fake" to the detector)
    def draw(n):
        g = rng.choice(["lossless", "jpeg-hi", "jpeg-low"], n, p=[0.5, 0.35, 0.15])
        s = rng.normal(size=n) + np.where(g == "jpeg-low", 1.5, 0.0)
        return s, g
    te_s, te_g = draw(40000)
    fgs, fms = [], []
    for _ in range(40):                              # the guarantee is in expectation over calibration sets
        cal_s, cal_g = draw(4000)
        tg = conformal_threshold(cal_s, 0.05)
        tm = mondrian_thresholds(cal_s, cal_g, 0.05, min_n=60)
        fgs.append(pd.Series(te_s > tg).groupby(te_g).mean())
        fms.append(pd.Series(apply_thresholds(te_s, te_g, tm).astype(bool)).groupby(te_g).mean())
    fg, fm = pd.concat(fgs, axis=1).mean(axis=1), pd.concat(fms, axis=1).mean(axis=1)
    assert fg["jpeg-low"] > 0.15                     # pooled threshold over-flags the shifted condition
    assert fm.max() <= 0.05 + 0.005                  # Mondrian: every condition at the target
    assert not tm["_fallback"]


def test_mondrian_small_groups_fall_back_to_pooled():
    from aigi_train.conformal import apply_thresholds, mondrian_thresholds
    s = np.r_[np.random.default_rng(2).normal(size=500), [5.0] * 10]
    g = np.r_[["a"] * 500, ["tiny"] * 10]
    tm = mondrian_thresholds(s, g, 0.05, min_n=60)
    assert "tiny" in tm["_fallback"] and "tiny" not in tm
    flags = apply_thresholds(np.array([5.0]), np.array(["tiny"]), tm)
    assert flags[0] == (5.0 > tm["_pooled"])


# =============================================================================== data

def _rows():
    rows = []
    for k in range(30):
        rows.append({"sample": f"p{k}.c0.real.webp", "label": "real", "block": "A", "family": "vae", "stratum": "A-pair-dda", "group_id": f"p{k}"})
        rows.append({"sample": f"p{k}.c0.fake.webp", "label": "fake", "block": "A", "family": "vae", "stratum": "A-pair-dda", "group_id": f"p{k}"})
    for k in range(40):
        lab = "fake" if k % 2 else "real"
        fam = ("sd" if k % 4 == 1 else "mj") if lab == "fake" else None
        rows.append({"sample": f"s{k}.c0.webp", "label": lab, "block": "B", "family": fam, "stratum": f"B-{lab}-x", "group_id": f"s{k}"})
    rows.append({"sample": "w.win.webp", "label": "real", "block": "A", "family": None, "stratum": "A-win-x", "group_id": "w"})
    df = pd.DataFrame(rows)
    df["role"] = np.where(df["sample"].str.endswith("win.webp"), "gen-input", "train")
    df["control"] = False
    return df


def test_units_pairs_and_probabilities():
    from aigi_train.config import DataCfg
    from aigi_train.data import training_rows, unit_table
    tr = training_rows(_rows())
    assert len(tr) == 100 and not tr["sample"].str.contains("win").any()
    u = unit_table(tr, DataCfg())
    assert len(u) == 70 and abs(u["p"].sum() - 1) < 1e-9
    img = u["p"] * u["n_img"]
    pa = img[u.block == "A"].sum() / img.sum()
    assert abs(pa - 0.35 / 0.90) < 1e-9             # share of IMAGES, renormalised over present blocks
    assert (u[u.block == "A"]["n_img"] == 2).all()


def test_sampler_deterministic_resumable_and_keeps_pairs():
    from aigi_train.config import DataCfg
    from aigi_train.data import StepBatchSampler, training_rows, unit_table
    tr = training_rows(_rows())
    u = unit_table(tr, DataCfg())
    s1 = StepBatchSampler(u, seed=7, rank=0, micro_batch=8, accum=2, start_step=0, total_steps=5)
    s2 = StepBatchSampler(u, seed=7, rank=0, micro_batch=8, accum=2, start_step=3, total_steps=5)
    b1, b2 = list(s1), list(s2)
    assert b1[6:] == b2                               # resume at step 3 = same batches
    other = StepBatchSampler(u, seed=7, rank=1, micro_batch=8, accum=2, start_step=0, total_steps=5)
    assert list(other) != b1                          # ranks see different data
    for b in b1:
        assert len(b) == 8
        units = tr.loc[[i for i, _ in b], "unit"]
        for un, grp in pd.Series([sd for _, sd in b], index=units.values).groupby(level=0):
            if tr.loc[tr.unit == un, "block"].iloc[0] == "A" and len(grp) == 2:
                assert grp.nunique() == 1             # pair members share the augmentation seed


def test_augment_depends_only_on_seed():
    from aigi_train.config import DataCfg
    from aigi_train.data import augment
    cfg = DataCfg(p_jpeg=1.0, p_resize=1.0, p_blur=1.0, p_noise=1.0)
    a = photo(256, 256, seed=3)
    o1, o2 = augment(a, 11, cfg), augment(a, 11, cfg)
    assert np.array_equal(o1, o2) and o1.shape == a.shape
    assert not np.array_equal(augment(a, 12, cfg), o1)
    # identical ops for both members of a pair: the difference survives only where they differ
    b = a.copy()
    b[100:140, 100:140] = 0
    d = np.abs(augment(a, 5, cfg).astype(int) - augment(b, 5, cfg).astype(int))
    assert d[:60, :60].max() <= 2 and d[110:130, 110:130].mean() > 20


def test_tar_offsets_and_pread(tmp_path):
    import tarfile
    from aigi_train.tario import PReader, build_offsets
    p = str(tmp_path / "x-00000.wds")
    data = {f"k{i}.c0.webp": os.urandom(1000 + i) for i in range(5)}
    with tarfile.open(p, "w", format=tarfile.GNU_FORMAT) as t:
        for n, b in data.items():
            ti = tarfile.TarInfo(n)
            ti.size = len(b)
            t.addfile(ti, io.BytesIO(b))
    cache = str(tmp_path / "off.parquet")
    off = build_offsets([p], cache)
    off2 = build_offsets([p], cache)                  # served from cache
    pd.testing.assert_frame_equal(off.reset_index(drop=True), off2.reset_index(drop=True), check_dtype=False)
    r = PReader()
    for row in off.itertuples():
        assert r.read(row.path, row.offset, row.size) == data[row.sample]


def test_condition_of():
    from aigi_train.data import condition_of
    qb, rb = (0, 70, 85, 95, 101), (0, 512, 1024, 2048, 10 ** 6)
    assert condition_of("JPEG", 90, 2, 1200, 800, qb, rb) == "jpeg85-95:420|r512"
    assert condition_of("PNG", None, None, 300, 300, qb, rb) == "lossless|r0"
    assert condition_of("WEBP", None, None, 3000, 4000, qb, rb) == "webp|r2048"


# =============================================================================== model

def test_lora_starts_as_identity_and_state_roundtrip():
    from aigi_train.config import ModelCfg
    from aigi_train.model import Detector, LoRALinear
    torch.manual_seed(0)
    m = Detector(ModelCfg(**TINY)).eval()
    n_lora = sum(isinstance(x, LoRALinear) for x in m.modules())
    assert n_lora == 2 * len(m.backbone.blocks)
    # q_bias models must route qkv through the adapter
    assert all(b.attn.qkv_bias_separate for b in m.backbone.blocks if getattr(b.attn, "q_bias", None) is not None)
    x = torch.randint(0, 256, (2, 3, 256, 256), dtype=torch.uint8)
    t0 = m.tokens(x)
    for mod in m.modules():
        if isinstance(mod, LoRALinear):
            mod.B.data.normal_(0, 0.05)
    t1 = m.tokens(x)
    assert not torch.allclose(t0[0], t1[0])           # adapters are on the forward path
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    total = sum(p.numel() for p in m.parameters())
    assert trainable < 0.2 * total
    sd = m.trainable_state()
    m2 = Detector(ModelCfg(**TINY)).eval()
    m2.backbone.load_state_dict(m.backbone.state_dict(), strict=False)
    m2.load_trainable(sd)
    assert torch.allclose(m(x), m2(x), atol=1e-5)


def test_fp32_levels_preserve_the_function():
    from aigi_train.config import ModelCfg
    from aigi_train.model import Detector, set_fp32_level
    torch.manual_seed(0)
    m = Detector(ModelCfg(**TINY)).eval()
    x = torch.randint(0, 256, (2, 3, 256, 256), dtype=torch.uint8)
    ref = m(x)
    for lvl in (1, 2, 3, 0):
        set_fp32_level(m.backbone, lvl)
        assert torch.allclose(m(x), ref, atol=1e-5), lvl
    assert set(m.state_dict()) == set(Detector(ModelCfg(**TINY)).state_dict())   # keys unchanged


def test_pair_rank_loss():
    from aigi_train.train import lr_at, pair_rank_loss
    lg = torch.tensor([0.0, 3.0, 1.0, 0.5, 2.0])
    y = torch.tensor([0, 1, 0, 1, 1])
    u = torch.tensor([7, 7, 9, 9, 4])          # unit 4 has no partner
    v = pair_rank_loss(lg, y, u, margin=1.0)
    assert abs(float(v) - (0.0 + 1.5) / 2) < 1e-6
    assert lr_at(0, 100, 10, 0.02) == 0.1 and abs(lr_at(100, 100, 10, 0.02) - 0.02) < 1e-9


# =============================================================================== Part 2 helpers

def test_jpeg_history_matches_real_grid_unscaled():
    """fake == real content -> matched fake must reproduce the real's JPEG exactly (interior)."""
    from aigi_ingest.transforms import jpeg_reencode
    from aigi_train.gen import match_jpeg_history
    o = photo(600, 800, seed=4)
    trim = [8, 0, 24, 0]                               # t, b, l, r
    real_full = jpeg_reencode(o, 85, 2)[8:, 24:]       # JPEG in the original grid, then trimmed
    x0, y0, w, h = 48, 32, 384, 320
    real = real_full[y0:y0 + h, x0:x0 + w]
    fake = o[8:, 24:][y0:y0 + h, x0:x0 + w]            # "perfect reconstruction"
    m = match_jpeg_history(fake, 85, 2, 1.0, x0, y0, trim)
    d = np.abs(m.astype(int) - real.astype(int))[16:-16, 16:-16]
    assert d.max() <= 1
    wrong = match_jpeg_history(fake, 85, 2, 1.0, x0 + 4, y0, trim)   # misaligned phase differs
    assert np.abs(wrong.astype(int) - real.astype(int))[16:-16, 16:-16].mean() > 0.5


def test_composite_and_mask_box():
    from aigi_train.config import GenCfg
    from aigi_train.gen import composite, mask_box
    a, b = photo(320, 384, 1), photo(320, 384, 2)
    box = mask_box("k", 320, 384, GenCfg())
    assert box == mask_box("k", 320, 384, GenCfg())
    x, y, w, h = box
    c = composite(a, b, box, 6)
    out = np.ones((320, 384), bool)
    out[y:y + h, x:x + w] = False
    assert np.array_equal(c[out], a[out])
    assert np.array_equal(c[y + 8:y + h - 8, x + 8:x + w - 8], b[y + 8:y + h - 8, x + 8:x + w - 8])


def test_prescaled_pair_through_ingest(cfg):
    """A Part-2 pair is not rescaled again, keeps its mask in window coordinates and records the
    pre-applied JPEG on the fake and the window's own history on the real."""
    from aigi_ingest import process
    process.init_worker(cfg.to_json())
    real = photo(320, 384, 5)
    fake = np.clip(real.astype(int) + 3, 0, 255).astype(np.uint8)
    item = {"key": "gen:k|vae", "kind": "pair", "raw_real": encode(real, "WEBP", lossless=True),
            "raw_fake": encode(fake, "PNG"),
            "meta": {"block": "C", "stratum": "C-pair-gen", "pair_id": "gen:k|vae", "prescaled": True,
                     "window_scale_factor": 0.6, "mask_box": [100, 80, 120, 100], "paired_qf": None,
                     "pre_applied_qf": 85, "pre_applied_sub": 2, "window_fmt": "JPEG", "window_qf": 85,
                     "window_sub": 2, "label": "pair"}}
    r = process.run_item(item)
    assert r.status == "ok", r.reason
    o = [x for x in r.outputs if x.name.endswith(".fake")][0]
    assert o.meta["scale_factor"] == 0.6 and o.meta["scale_target"] is None
    assert o.meta["applied_qf"] == 85 and o.meta["real_qf"] == 85
    assert o.meta["mask_box_scaled"] == [100, 80, 120, 100]
    with Image.open(io.BytesIO(o.data)) as im:
        assert im.size == (256, 256)


def test_tta_boxes_aligned():
    from aigi_train.evaluate import crops_of, tta_boxes
    for h, w in [(300, 300), (1000, 777), (256, 256)]:
        bs = tta_boxes(h, w, 256, 5)
        assert all(y % 8 == 0 and x % 8 == 0 and y + 256 <= h and x + 256 <= w for y, x in bs)
        assert len(set(bs)) == len(bs)
    assert crops_of(photo(200, 300, 0), 256, 5).shape[1:] == (256, 256, 3)


def test_nuisance_audit_finds_width_shortcut():
    from aigi_train.features import matched_subset, nuisance_audit
    rng = np.random.default_rng(0)
    n = 400
    lab = np.where(np.arange(n) % 2, "fake", "real")
    df = pd.DataFrame({"label": lab, "stratum": "T3-x-chameleon", "fmt": "JPEG", "qf": rng.integers(80, 95, n),
                       "sub": 2, "w": np.where(lab == "real", 500, rng.integers(600, 1200, n)),
                       "h": rng.integers(400, 900, n), "size": rng.integers(50_000, 200_000, n)})
    a = nuisance_audit(df)
    assert a.iloc[0]["meta_bacc"] > 0.95 and a.iloc[0]["top_feature"] in ("log_w", "aspect")
    df["y"] = (df.label == "fake").astype(int)
    df["cond"] = np.where(df.w > 550, "big", "small")
    assert len(matched_subset(df)) == 0                 # nothing comparable survives matching


# =============================================================================== slow: CPU end-to-end

@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    pre = os.environ.get("AIGI_TEST_FX")
    if pre and os.path.exists(os.path.join(pre, "out", "aigi-manifest-v1", "train_index.parquet")):
        root = str(tmp_path_factory.mktemp("fx"))
        shutil.copytree(os.path.join(pre, "out"), os.path.join(root, "out"),
                        ignore=shutil.ignore_patterns("aigi-gen-v1", "aigi-train-*", "aigi-eval-report"))
        return root
    root = str(tmp_path_factory.mktemp("fx"))
    sys.path.insert(0, HERE)
    import run_e2e
    run_e2e.run_all(root, log=lambda *_: None)
    return root


def _roots(root):
    out = os.path.join(root, "out")
    return {d: os.path.join(out, d) for d in os.listdir(out)}


def _gen(root):
    from aigi_train import jobs
    out = os.path.join(root, "out")
    return jobs.nb7_generate(manifest_dir=os.path.join(out, "aigi-manifest-v1"), roots=_roots(root),
                             out_dir=os.path.join(out, "aigi-gen-v1"), plan_dir=os.path.join(out, "aigi-plan-v1"),
                             devices=[torch.device("cpu")], vae_loader=_vae_stub, publish=False, log=lambda *_: None)


def _train(root, out_dir, total=128, fault=None, extra=None):
    from aigi_train import jobs
    os.environ["AIGI_CPU_RANKS"] = "2"
    os.environ["PYTHONPATH"] = ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")
    ov = {"model": dict(TINY), "optim": {"total_images": total, "global_batch": 16, "micro_batch": 4},
          "data": {"val_frac": 0.15},
          "run": {"flags_every": 2, "log_every": 2, "ckpt_every_min": 0.0, "eval_every_images": 48}}
    for k, v in (extra or {}).items():
        ov.setdefault(k, {}).update(v)
    out = os.path.join(root, "out")
    lines = []
    r = jobs.nb8_train(manifest_dir=os.path.join(out, "aigi-manifest-v1"), gen_dir=os.path.join(out, "aigi-gen-v1"),
                       roots=_roots(root), out_dir=out_dir, overrides=ov, name="t", device="cpu", workers=0,
                       log=lines.append, _fault=fault)
    events = [json.loads(x) for x in lines if x.startswith("{")]
    return r, events, lines


@pytest.mark.slow
def test_parts_2_3_end_to_end_cpu(fx, tmp_path):
    from aigi_train import jobs
    g = _gen(fx)
    assert g["complete"] and g["integrity_ok"] and not g["blocking_failed"]
    gi = pd.read_parquet(os.path.join(fx, "out", "aigi-gen-v1", "gen_index.parquet"))
    assert set(gi["block"]) <= {"A", "C"} and (gi.groupby("group_id")["label"].nunique() == 2).all()
    again = _gen(fx)                                  # resume: nothing redone, nothing duplicated
    assert again["n_files"] == g["n_files"]

    out_dir = str(tmp_path / "train")
    r, ev, lines = _train(fx, out_dir, total=96)
    assert r["exit_code"] == 0 and r["complete"], "\n".join(lines[-30:])
    start = [e for e in ev if e.get("event") == "start"][0]
    assert start["rank_world"] == 2 and start["accum"] == 2
    assert os.path.exists(os.path.join(out_dir, "final_ema.pt"))
    vals = [e for e in ev if e.get("event") == "val"]
    assert vals and vals[-1]["n"] > 0 and start["val_units"] > 0, "held-out validation did not run"
    # continue the same run with a larger budget: resumes, does not restart
    r2, ev2, _ = _train(fx, out_dir, total=160)
    st2 = [e for e in ev2 if e.get("event") == "start"][0]
    assert r2["complete"] and st2["start_step"] == start["total_steps"] and st2["resumed_from"]

    rep = jobs.nb9_evaluate(model_paths=[os.path.join(out_dir, "final_ema.pt")],
                            manifest_dir=os.path.join(fx, "out", "aigi-manifest-v1"), roots=_roots(fx),
                            out_dir=str(tmp_path / "eval"), report_t3=True, robustness=("jpeg75",),
                            pretrained=False, log=lambda *_: None)
    m = rep["models"][rep["best"]]
    assert set(m["eps"]) == {"0.05", "0.01"}
    e5 = m["eps"]["0.05"]
    assert "t2" in e5 and "t3" in e5 and 0 <= e5["t2"]["global"]["auc"] <= 1
    assert "robustness" in rep and "jpeg75" in rep["robustness"]
    assert os.path.exists(str(tmp_path / "eval" / "EVAL.md"))
    looks = json.load(open(str(tmp_path / "eval" / "t3_looks.json")))["looks"]
    assert looks == 1


@pytest.mark.slow
def test_eval_real_captions_never_prompt_a_training_fake(fx):
    """v2.3: OpenFake fakes come from its reals' captions. T2/R-cal real captions are evaluation
    prompts: no training fake may use one, and they are in eval_prompt_keys (NB-6 D7)."""
    pd_ = os.path.join(fx, "out", "aigi-plan-v1")
    ep = set(pd.read_parquet(os.path.join(pd_, "eval_prompt_keys.parquet")).prompt_key)
    ev = set()
    for n in ("openfake_T2_real", "openfake_R_real"):
        ev |= set(pd.read_parquet(os.path.join(pd_, "plans", f"{n}.parquet")).prompt_key) - {""}
    assert ev <= ep
    for n in ("openfake_B_fake", "openfake_civitai_fake", "openfake_B_real", "openfake_A_win"):
        p = os.path.join(pd_, "plans", f"{n}.parquet")
        if os.path.exists(p):
            assert not (set(pd.read_parquet(p).prompt_key) & ev), n


@pytest.mark.slow
def test_training_recovers_from_oom_and_nonfinite(fx, tmp_path):
    if not os.path.exists(os.path.join(fx, "out", "aigi-gen-v1", "gen_index.parquet")):
        _gen(fx)
    out_dir = str(tmp_path / "oom")
    r, ev, lines = _train(fx, out_dir, total=128, fault={"oom_at_step": 3, "rank": 1})
    assert r["exit_code"] == 0 and r["complete"], "\n".join(lines[-40:])
    starts = [e for e in ev if e.get("event") == "start"]
    assert len(starts) == 2 and starts[1]["micro_batch"] == 2 and starts[1]["accum"] == 4
    assert starts[1]["start_step"] == 2                # resumed from the last checkpoint
    assert any("[rank1]" in x and '"oom"' in x for x in lines)

    out2 = str(tmp_path / "nan")
    r, ev, lines = _train(fx, out2, total=96, fault={"nan_at_step": 1})
    assert r["complete"], "\n".join(lines[-40:])
    esc = [e for e in ev if e.get("event") == "fp32_escalate"]
    assert esc and esc[0]["level"] == 1
    last = [e for e in ev if "loss" in e][-1]
    assert last["loss"] == last["loss"]                # finite again after escalation

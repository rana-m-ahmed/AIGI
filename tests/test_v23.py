"""v2.3 hardening pass: regressions for every defect fixed in that pass (see docs/decisions.md)."""
from __future__ import annotations

import io
import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from conftest import encode, photo


# =============================================================================== Part 1 planning

def test_cf_pixdiff_architecture_maps_to_pixel_diffusion_with_note():
    from aigi_ingest.planning import ARCH_FAMILY, family_table
    assert set(ARCH_FAMILY) == {"latdiff", "pixdiff", "gan"}
    g = pd.DataFrame({"source": "cf", "gen": ["some/pixel-model", "x/thing"], "n": 3, "arch": ["PixDiff", "LatDiff"]})
    t = family_table(g, set()).set_index("gen")
    assert t.loc["some/pixel-model", "family"] == "pixel-diffusion"
    assert t.loc["some/pixel-model", "role"] == "train" and not t.loc["some/pixel-model", "needs_review"]
    assert t.loc["some/pixel-model", "note"] == "family from architecture=pixdiff"   # reviewers see why


# =============================================================================== Part 2 generation

def _win_row(block, f, qf=85, key="gen:k|vae"):
    return SimpleNamespace(sample="k.win.webp", gblock=block, vae="stabilityai/sd-vae-ft-mse", key=key,
                           scale_factor=f, item_key="k", qf=qf, subsampling=2, fmt="JPEG",
                           window_box=[48, 32, 384, 320], border_trim=[0, 0, 0, 0])


def _decode(b):
    from aigi_train.data import decode_rgb
    return decode_rgb(b)


@pytest.mark.parametrize("block,f", [("A", 1.0), ("A", 0.75), ("A", 0.5), ("C", 1.0), ("C", 0.6)])
def test_generated_pair_members_share_every_nuisance(block, f):
    """Identity autoencoder: the fake IS the real, so after finish_pair both members must be
    pixel-identical in every branch. Before v2.3 only the fake went through the up/JPEG/down chain
    (an extra resample round trip): fakes were ~45 % lower in Laplacian variance when f < 1."""
    from aigi_train.config import GenCfg
    from aigi_train.gen import finish_pair
    from aigi_ingest.transforms import encode_webp_lossless
    real = photo(320, 384, 11)
    raw = encode_webp_lossless(real)
    for k in range(6):                           # several keys: both DDA branches of block A are hit
        it = finish_pair(_win_row(block, f, key=f"gen:k{k}|vae"), real, raw, real.copy(), GenCfg(), dda_p=0.5)
        a, b = _decode(it["raw_real"]), _decode(it["raw_fake"])
        assert a.shape == b.shape
        assert np.array_equal(a, b), (block, f, k, it["meta"].get("pre_applied_qf"))


def test_generated_c_pair_differs_only_inside_the_box():
    from aigi_train.config import GenCfg
    from aigi_train.gen import finish_pair
    from aigi_ingest.transforms import encode_webp_lossless
    real = photo(320, 384, 12)
    recon = np.clip(real.astype(int) + 40, 0, 255).astype(np.uint8)
    it = finish_pair(_win_row("C", 1.0), real, encode_webp_lossless(real), recon, GenCfg(), dda_p=0.5)
    a, b = _decode(it["raw_real"]).astype(int), _decode(it["raw_fake"]).astype(int)
    x, y, w, h = it["meta"]["mask_box"]
    out = np.ones(a.shape[:2], bool)
    out[max(0, y - 16):y + h + 16, max(0, x - 16):x + w + 16] = False     # JPEG blocks touching the box
    assert np.abs(a - b)[out].max() == 0
    assert np.abs(a - b)[y + 8:y + h - 8, x + 8:x + w - 8].mean() > 10


def test_max_windows_subset_is_hash_ordered_not_alphabetical():
    from aigi_train.config import GenCfg
    from aigi_train.gen import plan_windows
    w = pd.DataFrame({"sample": [f"{s}:{i:04d}.win.webp" for s in ("a-src", "z-src") for i in range(200)],
                      "stratum": "A-win-x"})
    p = plan_windows(w, GenCfg(max_windows=100))
    assert len(p) == 100 and p["sample"].str.startswith("z-src").sum() > 25


# =============================================================================== Part 3 evaluation

def _scored(n=400, shift=2.0, seed=0, cond=("jpeg85-95:420|r512",)):
    rng = np.random.default_rng(seed)
    rows = []
    for role in ("rcal", "t2"):
        for y in ((0,) if role == "rcal" else (0, 1)):
            s = rng.normal(shift * y, 1, n)
            rows.append(pd.DataFrame({"sample": [f"{role}{y}-{i}" for i in range(n)], "role": role, "y": y,
                                      "score": s, "cond": rng.choice(cond, n), "gen": "g", "source": "s",
                                      "stratum": f"{role.upper()}-{'fake' if y else 'real'}-s",
                                      "label": "fake" if y else "real"}))
    return pd.concat(rows, ignore_index=True)


def test_model_selection_uses_t2_only():
    from aigi_train.config import EvalCfg
    from aigi_train.evaluate import evaluate_scores
    from aigi_train.jobs import select_on_t2
    e = EvalCfg(bootstrap=10)
    reps = {"weak": evaluate_scores(_scored(shift=0.5), e), "strong": evaluate_scores(_scored(shift=3.0), e)}
    best, vals = select_on_t2(reps, e)
    assert best == "strong" and vals["strong"][0] > vals["weak"][0]
    assert all("t3" not in v for r in reps.values() for v in r["eps"].values())


def test_ensemble_puts_every_score_column_on_one_scale():
    from aigi_train.jobs import ensemble_scores
    a = _scored(seed=1)
    a["score@jpeg75"] = a["score"] - 0.3
    b = a.copy()
    b["score"], b["score@jpeg75"] = a["score"] * 50 + 7, a["score@jpeg75"] * 50 + 7   # same model, other scale
    e = ensemble_scores({"m1": a, "m0": b}, ["score", "score@jpeg75"])
    r = a[(a.role == "rcal") & (a.y == 0)]["score"]
    z = (a["score"] - r.mean()) / r.std()
    zp = (a["score@jpeg75"] - r.mean()) / r.std()
    np.testing.assert_allclose(e.set_index("sample").loc[a["sample"], "score"].to_numpy(), z.to_numpy(), atol=1e-6)
    np.testing.assert_allclose(e.set_index("sample").loc[a["sample"], "score@jpeg75"].to_numpy(), zp.to_numpy(), atol=1e-6)


def test_t3_look_counter_sees_other_outputs_in_this_session(tmp_path):
    from aigi_train.jobs import t3_looks
    other = tmp_path / "working" / "elsewhere"
    other.mkdir(parents=True)
    (other / "t3_looks.json").write_text(json.dumps({"looks": 2, "status": "started"}))
    assert t3_looks(str(tmp_path / "working" / "new"), str(tmp_path / "input"), str(tmp_path / "working")) == 2


def test_model_keys_are_unique_for_runs_sharing_a_name():
    from aigi_train.jobs import _model_keys
    k = _model_keys(["/kaggle/input/a/aigi-train-x/final_ema.pt", "/kaggle/input/b/aigi-train-x/final_ema.pt",
                     "/kaggle/input/b/aigi-train-x/final_ema.pt"])
    assert len(set(k)) == 3


def test_eval_json_is_standard():
    from aigi_train.jobs import _json_safe
    s = json.dumps(_json_safe({"t": float("inf"), "n": np.float32(np.nan), "k": [np.int64(3)]}))
    assert "Infinity" not in s and "NaN" not in s and '"k": [3]' in s


def test_unguaranteed_conditions_are_reported():
    from aigi_train.config import EvalCfg
    from aigi_train.evaluate import evaluate_scores
    sc = _scored()
    sc.loc[sc.role == "t2", "cond"] = np.where(np.arange((sc.role == "t2").sum()) % 2, "webp|r512", "jpeg85-95:420|r512")
    rep = evaluate_scores(sc, EvalCfg(bootstrap=10))
    assert rep["eps"]["0.05"]["unguaranteed_conditions"]["t2"] == ["webp|r512"]


def test_coverage_check_tests_groups_that_get_their_own_threshold():
    from aigi_train.conformal import coverage_check, mondrian_thresholds
    rng = np.random.default_rng(0)
    s = rng.normal(0, 1, 90)
    g = np.array(["a"] * 90)
    assert "a" in mondrian_thresholds(s, g, 0.05, 60)          # deployed with its own threshold
    cc = coverage_check(s, g, 0.05, 60, reps=50)
    assert cc["split_min_n"] == 30 and cc["mondrian_worst"] <= 0.12


def test_e2_probe_split_keeps_images_together():
    from aigi_train.features import group_split
    groups = np.repeat([f"g{i}" for i in range(300)], 2)
    te = group_split(len(groups), 0.3, 0, groups)
    assert pd.Series(te).groupby(groups).nunique().max() == 1 and 0.2 < te.mean() < 0.4


def test_training_path_never_imports_features():
    import subprocess
    import sys
    code = ("import sys, aigi_train.train, aigi_train.data, aigi_train.model; "
            "sys.exit(1 if 'aigi_train.features' in sys.modules else 0)")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert subprocess.run([sys.executable, "-c", code], cwd=root).returncode == 0


# =============================================================================== tooling

def test_preader_without_pread(tmp_path, monkeypatch):
    from aigi_train import tario
    p = tmp_path / "f.bin"
    p.write_bytes(bytes(range(256)) * 4)
    monkeypatch.delattr(tario.os, "pread", raising=False)
    r = tario.PReader()
    assert r.read(str(p), 300, 10) == (bytes(range(256)) * 4)[300:310]
    r.close()


def test_notebook_generator_is_deterministic_and_pins_commit(tmp_path, monkeypatch):
    import importlib.util
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    monkeypatch.setenv("AIGI_COMMIT", "0123456789ab")
    spec = importlib.util.spec_from_file_location("bn", os.path.join(root, "notebooks", "build_notebooks.py"))
    bn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bn)
    a = bn.build_nb("nb0_plan", bn.NBS["nb0_plan"])
    b = bn.build_nb("nb0_plan", bn.NBS["nb0_plan"])
    assert [c["id"] for c in a.cells] == [c["id"] for c in b.cells]
    assert 'COMMIT = "0123456789ab"' in a.cells[1]["source"]


# =============================================================================== Part 3 training

@pytest.mark.parametrize("gb,world,mb", [(128, 2, 32), (128, 2, 24), (128, 2, 12), (128, 2, 48), (128, 2, 1),
                                         (128, 2, 6), (96, 2, 20), (128, 1, 40)])
def test_step_geometry_always_gives_the_global_batch(gb, world, mb):
    from aigi_train.data import step_geometry
    m, a = step_geometry(gb, world, mb, 2)
    assert world * m * a == gb and m <= max(mb, 2) and m >= 2


def test_step_geometry_rejects_indivisible_world():
    from aigi_train.data import step_geometry
    with pytest.raises(ValueError):
        step_geometry(127, 2, 32)


def test_pairs_only_sampler_drops_a_random_member_not_always_the_real():
    from aigi_train.data import StepBatchSampler
    units = pd.DataFrame({"members": [[2 * i, 2 * i + 1] for i in range(50)], "p": 1 / 50, "n_img": 2})
    s = StepBatchSampler(units, seed=0, rank=0, micro_batch=3, accum=1)
    rows = [i for st in range(300) for i, _ in s.batch(st, 0)]
    odd = np.mean([i % 2 for i in rows])          # odd rows = second (fake) members
    assert 0.40 < odd < 0.60


def test_grid_phase_shift_is_seed_only_and_shared():
    from aigi_train.config import DataCfg
    from aigi_train.data import augment
    c = DataCfg(p_shift=1.0, p_flip=0, p_jpeg=0, p_webp=0, p_resize=0, p_blur=0, p_noise=0)
    a = photo(256, 256, 3)
    x1, x2 = augment(a, 7, c), augment(a.copy(), 7, c)
    assert np.array_equal(x1, x2) and x1.shape == a.shape
    assert any(not np.array_equal(augment(a, s, c), a) for s in range(5))


def test_is_oom_recognises_allocator_runtime_errors():
    import torch
    from aigi_train.train import is_oom
    assert is_oom(torch.cuda.OutOfMemoryError("x"))
    assert is_oom(RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate(handle)"))
    assert not is_oom(RuntimeError("shape mismatch"))


def test_read_only_offset_cache_callers_never_write(tmp_path):
    import tarfile
    from aigi_train.tario import build_offsets
    shard = tmp_path / "s.wds"
    with tarfile.open(shard, "w") as t:
        p = tmp_path / "a.webp"
        p.write_bytes(b"x" * 10)
        t.add(p, arcname="k.c0.webp")
    cache = tmp_path / "off.parquet"
    build_offsets([str(shard)], str(cache), write=False)
    assert not cache.exists()
    build_offsets([str(shard)], str(cache))
    m = cache.stat().st_mtime_ns
    build_offsets([str(shard)], str(cache))        # nothing new: not rewritten
    assert cache.stat().st_mtime_ns == m


# =============================================================================== Part 1 shortcuts / gates

def _grid_phase(arr):
    """Column phase (0-7) of the strongest 8-periodic luma discontinuity."""
    g = arr.astype(np.float32).mean(axis=2)
    d = np.abs(np.diff(g, axis=1)).mean(axis=0)
    prof = np.array([d[p::8].mean() for p in range(8)])
    return int((np.argmax(prof) + 1) % 8)


def test_border_trim_keeps_the_real_jpeg_grid_at_phase_zero(cfg):
    """A JPEG real (QF 60) with a 37-px constant left border: before v2.3 the trim was 31 px (JPEG
    ringing ends the constant run off the grid), leaving the source grid at phase 1 of the 8-aligned
    crops while matched fakes sit at phase 0 (a label shortcut)."""
    import io as _io
    from aigi_ingest.gates import decode_normalize, pixel_gates
    a = photo(512, 640, 21)
    a[:, :37] = 255
    b = _io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=60, subsampling=2)
    arr, info = decode_normalize(b.getvalue(), cfg.gate)
    out, rec = pixel_gates(arr, info, cfg.gate)
    assert rec["border_trim"][2] == 32
    assert _grid_phase(out) == 0


@pytest.mark.parametrize("orient", [1, 2, 3, 4, 5, 6, 7, 8])
def test_exif_transpose_realigns_the_jpeg_grid(orient):
    from aigi_ingest.gates import exif_grid_offset
    W, H = 203, 141
    m = {2: Image.FLIP_LEFT_RIGHT, 3: Image.ROTATE_180, 4: Image.FLIP_TOP_BOTTOM, 5: Image.TRANSPOSE,
         6: Image.ROTATE_270, 7: Image.TRANSVERSE, 8: Image.ROTATE_90}
    by = np.repeat((np.arange(H) // 16)[:, None], W, 1).astype(np.uint8)
    bx = np.repeat((np.arange(W) // 16)[None, :], H, 0).astype(np.uint8)
    ox, oy = exif_grid_offset(orient, W, H, 16)
    for t in (by, bx):
        t = np.asarray(Image.fromarray(t).transpose(m[orient])) if orient in m else t
        t = t[oy:, ox:]
        hh, ww = (t.shape[0] // 16) * 16, (t.shape[1] // 16) * 16
        tt = t[:hh, :ww].reshape(hh // 16, 16, ww // 16, 16)
        assert (tt == tt[:, :1, :, :1]).all()


def test_lossy_webp_is_not_a_training_image(cfg):
    from aigi_ingest import process
    process.init_worker(cfg.to_json())
    r = process.run_item({"key": "w", "kind": "single", "raw": encode(photo(400, 500, 2), "WEBP", quality=80),
                          "meta": {"label": "fake", "block": "B", "stratum": "B-fake-x"}})
    assert r.status == "drop" and r.reason.startswith("lossy_nonjpeg")


def test_unknown_source_subsampling_is_recorded_as_written(cfg):
    from aigi_ingest import process
    cfg.real_format_dist = {"B": [[80, None, 1.0]], "C": [[80, None, 1.0]]}
    process.init_worker(cfg.to_json())
    r = process.run_item({"key": "s", "kind": "single", "raw": encode(photo(400, 500, 3), "PNG"),
                          "meta": {"label": "fake", "block": "B", "stratum": "B-fake-x"}})
    assert r.status == "ok" and r.outputs[0].meta["applied_sub"] == 2


def test_format_distribution_drops_bins_below_the_qf_gate():
    from aigi_ingest.planning import format_distribution
    d = format_distribution([{"source": "a", "fmt": "JPEG", "qf": 40, "sub": 2},
                             {"source": "a", "fmt": "JPEG", "qf": 90, "sub": 2}], min_qf=50)
    assert d == [[90, 2, 1.0]]


def test_window_crop_always_inside_its_window():
    from aigi_ingest.config import CropCfg
    from aigi_ingest.transforms import Box, window_around
    c = CropCfg()
    bad = 0
    for w in range(256, 700, 13):
        for h in range(256, 700, 17):
            for x in range(0, w - 256 + 1, 16):
                for y in range(0, h - 256 + 1, 48):
                    x0, y0, ww, wh = window_around(Box(x, y, 256), w, h, c)
                    bad += not (x0 <= x and x + 256 <= x0 + ww and y0 <= y and y + 256 <= y0 + wh)
    assert bad == 0


def test_writer_discards_a_batch_cut_short_by_an_exception(tmp_path, cfg):
    from aigi_ingest.process import Output, Result
    from aigi_ingest.writer import Caps, ShardWriter

    def res(k):
        return Result(key=k, status="ok",
                      outputs=[Output("c0", k.encode() * 50, "webp", {"pixel_sha": k, "phash": f"{hash(k) & 0xFFFF:016x}"})],
                      image_hashes=[{"member": "single", "phash": hash(k) & 0xFFFF, "sha": k}],
                      item_meta={"stratum": "s"})
    mk = lambda: ShardWriter(str(tmp_path), "p", shard_bytes=10 ** 9, caps=Caps({}), code_version="t",  # noqa: E731
                             cfg_json="{}", dedup=False)
    w = mk()
    w.add(res("a"))
    w.end_batch("b0")
    w.add(res("b"))                 # batch b1 interrupted here
    w.close(complete=False)
    w = mk()
    assert w.done_batches == {"b0"}
    w.add(res("b"))
    w.add(res("c"))
    w.end_batch("b1")
    w.close(complete=True)
    m = pd.concat([pd.read_parquet(p) for p in sorted(tmp_path.glob("p-*.manifest.parquet"))])
    assert sorted(m["sample"]) == ["a.c0.webp", "b.c0.webp", "c.c0.webp"]


def test_d3_d4_fail_when_a_block_has_one_class_only():
    from aigi_ingest.merge import history_gates
    rows = pd.DataFrame({"sample": [f"k{i}.c0.webp" for i in range(30)], "block": "B", "label": "real",
                         "control": False, "fmt": "JPEG", "qf": 90, "subsampling": 2, "applied_qf": None,
                         "scale_factor": 1.0})
    gates = {g.name: g for g in history_gates(rows)}
    assert gates["D3 compression history"].passed is False and gates["D4 scaling applied"].passed is False
    both = pd.concat([rows, rows.assign(label="fake", sample=rows["sample"] + "x")], ignore_index=True)
    gates = {g.name: g for g in history_gates(both)}
    assert gates["D3 compression history"].passed and gates["D4 scaling applied"].passed


def test_integrity_flags_duplicate_samples(tmp_path):
    from aigi_ingest.merge import verify_integrity
    g = verify_integrity(pd.DataFrame({"sample": ["a", "a"], "out_sha": ["x", "x"]}), sample_frac=0.0)
    assert g.passed is False and g.detail["n_duplicate_samples"] == 1


def test_global_dedup_tolerates_missing_phash():
    from aigi_ingest.merge import global_dedup
    tr = pd.DataFrame({"group_id": ["g1", "g2"], "source": "cf", "item_key": ["g1", "g2"],
                       "pixel_sha": ["s1", "s2"], "phash": ["00ff00ff00ff00ff", None]})
    ev = pd.DataFrame({"group_id": ["e"], "pixel_sha": ["s2"], "phash": [float("nan")]})
    kept, drops = global_dedup(tr, ev, priority=["cf"])
    assert list(kept.group_id) == ["g1"] and drops.reason.tolist() == ["leak_eval_exact"]


def test_cf_without_architecture_column_does_not_crash():
    from aigi_ingest.jobs import _cf_norm
    from aigi_ingest.spec import SPEC
    df = pd.DataFrame({"path": "p", "rg": 0, "row": range(10), "rg_bytes": 1, "model_name": "m",
                       "label": ["1"] * 7 + ["0"] * 3, "architecture": None, "real_source": "x",
                       "nsfw_flag": False, "format": "PNG"})
    out = _cf_norm(df, SPEC["cf"]["cols"], "1")
    assert (out.label == "fake").sum() == 7


# =============================================================================== Part 1 leakage

@pytest.mark.parametrize("gen,base,expect", [
    ("Flux.2 Klein", "Flux.2 Klein 9B", "exact"), ("Flux.2 Klein", None, "overlap"),
    ("Z Image Turbo", None, "exact"), ("black-forest-labs/FLUX.2-klein-9B", None, "overlap"),
    ("SDXL 1.0", "SDXL 1.0", None)])
def test_t3_generators_are_caught_under_other_spellings(gen, base, expect):
    from aigi_ingest.planning import family_table, t3_match, norm_gen
    t3 = {"flux.2-klein-9b", "z-image-turbo"}
    kind, _ = t3_match([gen, base], {norm_gen(g) for g in t3})
    assert kind == expect
    t = family_table(pd.DataFrame({"source": ["openfake-civitai"], "gen": [gen], "n": [5], "gen_base": [base]}), t3)
    assert (t.role.iloc[0] == "t3") == (expect is not None)
    if expect == "overlap":
        assert t.needs_review.iloc[0]


def test_reviewed_table_keeps_odd_generator_names(tmp_path):
    from aigi_ingest.planning import load_reviewed_table
    p = tmp_path / "t.csv"
    pd.DataFrame({"source": ["x", "x"], "gen": ["None", "1.5"], "family": "f", "base": ["", "sd1"],
                  "vae": "", "role": "train", "reviewed": "True"}).to_csv(p, index=False)
    t = load_reviewed_table(str(p))
    assert t.gen.tolist() == ["None", "1.5"] and t.base.iloc[0] is None


def test_stream_refuses_http_error_pages(tmp_path):
    import http.server
    import threading
    import requests
    from aigi_ingest.httpio import stream

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(401)
            self.end_headers()
            self.wfile.write(b"<html>unauthorized</html>")

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with pytest.raises(IOError):
            list(stream(f"http://127.0.0.1:{srv.server_port}/x", requests.Session(), retries=0))
    finally:
        srv.shutdown()


def test_pipeline_deadline_is_session_wide():
    from aigi_ingest import jobs
    from aigi_ingest.config import Config
    c = Config()
    c.run.max_hours = 1.0
    assert abs(jobs.session_deadline(c) - (jobs._SESSION_T0 + 3600)) < 1e-6


def test_scratch_requirement_from_config_and_waived_in_fixture_world():
    from types import SimpleNamespace
    from aigi_ingest.config import Config
    from aigi_ingest.jobs import scratch_need
    cfg = Config()
    assert scratch_need(SimpleNamespace(fixture=False), cfg, "pairs") == cfg.run.scratch_gb_pairs == 20.0
    assert scratch_need(SimpleNamespace(fixture=False), cfg, "eval") == cfg.run.scratch_gb_eval == 30.0
    assert scratch_need(SimpleNamespace(fixture=True), cfg, "pairs") == 0.0


def test_t3_local_eval_group_required_only_when_a_local_set_is_attached(tmp_path):
    from types import SimpleNamespace
    from aigi_ingest.jobs import expected_eval_groups
    from aigi_ingest.spec import spec
    S = spec()
    env = SimpleNamespace(endpoints=SimpleNamespace(kaggle_input=str(tmp_path)))
    assert expected_eval_groups(env, S) == ["t2", "t3-openfake", "t3-bench"]
    (tmp_path / "datasets" / "someone" / "wildrf").mkdir(parents=True)     # newer mount layout
    assert expected_eval_groups(env, S)[-1] == "t3-local"


def test_auto_review_conservative_never_trains_a_flagged_generator(tmp_path):
    from aigi_ingest.jobs import auto_review_conservative
    from aigi_ingest.planning import load_reviewed_table
    d = pd.DataFrame({"source": ["openfake"] * 4, "gen": ["sdxl", "Recraft V3", "odd-thing", "None"],
                      "family": ["sd", "recraft", "", "x"], "base": ["sdxl", "None", "", ""],
                      "vae": ["sdxl", "", "", ""], "role": ["train", "t3", "train", "train"],
                      "needs_review": ["False", "True", "True", "False"], "reviewed": ["False"] * 4,
                      "note": ["", "t3 overlap", "", ""]})
    d.to_csv(tmp_path / "draft.csv", index=False)
    excl = auto_review_conservative(str(tmp_path / "draft.csv"), str(tmp_path / "rev.csv"))
    assert excl["gen"].tolist() == ["odd-thing"]
    t = load_reviewed_table(str(tmp_path / "rev.csv"))                 # passes validation
    roles = dict(zip(t["gen"], t["role"]))
    assert roles == {"sdxl": "train", "Recraft V3": "t3", "odd-thing": "excluded", "None": "train"}


def test_bfree_disabled_is_not_planned_probed_or_a_d1_target():
    from aigi_ingest.jobs import _quotas, bfree_enabled
    from aigi_ingest.spec import spec
    S = spec()
    assert not bfree_enabled(S) and "C-pair-bfree" not in _quotas(S)
    S2 = spec({"bfree": {"enabled": True}})
    assert bfree_enabled(S2) and _quotas(S2)["C-pair-bfree"] == 12500
    assert not bfree_enabled(spec({"bfree": {"enabled": True, "quota": {"C-pair": 0}}}))


def test_hf_token_is_sent_to_hugging_face_hosts_only():
    import requests
    from aigi_ingest import httpio
    s = httpio.session("hf_secret")
    auth = lambda u: s.prepare_request(requests.Request("GET", u)).headers.get("Authorization")  # noqa: E731
    assert auth("https://huggingface.co/datasets/x/resolve/main/a.zip") == "Bearer hf_secret"
    assert auth("https://cdn-lfs.hf.co/x") == "Bearer hf_secret"
    for u in ("https://storage.googleapis.com/openimages/x.csv",          # answered 401 on Kaggle
              "https://open-images-dataset.s3.amazonaws.com/train/a.jpg",  # 400
              "https://www.grip.unina.it/x", "https://huggingface.co.evil.example/x"):
        assert auth(u) is None, u


def test_probe_fails_fast_on_a_rejected_endpoint():
    from aigi_ingest import httpio

    class R:
        def __init__(self, c):
            self.status_code = c

        def close(self):
            pass

    class S:
        def __init__(self, c):
            self.c = c

        def get(self, *a, **k):
            return R(self.c)
    assert httpio.probe("http://x", S(206)) == 206
    with pytest.raises(IOError, match="HTTP 401"):
        httpio.probe("http://x", S(401))


def test_bench_rows_spreads_the_survey_over_row_groups():
    from aigi_ingest.planning import bench_rows
    df = pd.DataFrame([{"path": f"f{f}", "rg": g, "row": r} for f in range(20) for g in range(30) for r in range(70)])
    s = bench_rows(df, 120, max_rg=8, seed=1)
    assert len(s) == 120                                   # was ~6 with sample-then-keep-6-groups
    per = s.groupby(["path", "rg"]).size()
    assert len(per) == 8 and per.max() == 15
    assert (s.groupby(["path", "rg"]).row.max() < 15).all()    # lowest rows: a streamed read stops early
    assert bench_rows(df, 120, max_rg=8, seed=1).equals(s)
    assert len(bench_rows(df.head(5), 120)) == 5 and bench_rows(df.iloc[:0], 10).empty


def test_zip_directory_reads_members_by_offset_including_zip64(tmp_path):
    import zipfile
    from aigi_ingest import sources
    p = tmp_path / "a.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("set/real/", b"")
        z.writestr(zipfile.ZipInfo("set/real/1.png"), b"R" * 1000)                       # stored
        z.writestr("set/sd2.0/1.png", b"F" * 5000, compress_type=zipfile.ZIP_DEFLATED)
        with z.open("set/sd2.0/2.png", "w", force_zip64=True) as f:                     # zip64 extra
            f.write(b"G" * 300)
    opener = lambda i: open(p, "rb")  # noqa: E731
    ents = {e["name"]: e for e in sources.zip_directory(opener, 1)}
    assert set(ents) == {"set/real/", "set/real/1.png", "set/sd2.0/1.png", "set/sd2.0/2.png"}
    assert sources.read_zip_member(opener, 1, ents["set/real/1.png"]) == b"R" * 1000
    assert sources.read_zip_member(opener, 1, ents["set/sd2.0/1.png"]) == b"F" * 5000
    assert sources.read_zip_member(opener, 1, ents["set/sd2.0/2.png"]) == b"G" * 300


def test_d1_override_lowers_only_listed_strata_and_never_raises_a_target():
    from aigi_ingest.jobs import _quotas
    from aigi_ingest.spec import spec
    S = spec()
    q = _quotas(S)
    ov = {k: v for k, v in S["d1_quota_overrides"].items() if k in q and v < q[k]}
    assert ov == {"B-fake-civitai": 800, "B-real-cf": 4300} and q["B-fake-civitai"] == 3000
    assert all(v < q[k] for k, v in ov.items())


def test_merge_matches_jpeg_history_between_classes_without_touching_pairs():
    """NB-6 on Kaggle: fakes followed the NB-0 survey, delivered reals did not (median QF 77 vs 84)."""
    from aigi_ingest import merge
    from aigi_ingest.config import JpegCfg

    def rows(n, label, qf, block="B", member="single", role="train", start=0):
        return [{"group_id": f"{block}-{label}-{qf}-{member}-{i}", "block": block, "label": label, "role": role,
                 "member": member, "stratum": f"{block}-{label}", "gen": f"g{i % 3}",
                 "qf": qf if label == "real" else np.nan, "subsampling": 2 if label == "real" else np.nan,
                 "applied_qf": np.nan if label == "real" else qf, "applied_sub": np.nan if label == "real" else 2}
                for i in range(start, start + n)]

    df = pd.DataFrame(rows(60, "real", 75) + rows(20, "real", 95) + rows(30, "fake", 75) + rows(50, "fake", 95)
                      + rows(5, "real", 75, block="C", role="gen-input")
                      + rows(7, "real", 75, block="A", member="real") + rows(7, "fake", 75, block="A", member="fake"))
    out, dropped, rep = merge.match_history(df, JpegCfg().history_qf_edges)
    b = out[out.block == "B"]
    assert b.groupby(["label"]).size().to_dict() == {"real": 50, "fake": 50}
    h = merge._jpeg_history(b)
    assert h.qf[b.label == "real"].median() == h.qf[b.label == "fake"].median()
    assert (out.block != "B").sum() == 19 and rep["B"]["before"] == {"real": 80, "fake": 80}
    assert len(dropped) == 60
    assert merge.match_history(df, JpegCfg().history_qf_edges)[1] == dropped          # deterministic


def test_roots_resolve_in_every_kaggle_mount_layout(tmp_path):
    """Real Kaggle mounts datasets at input/datasets/<owner>/<slug>: NB-7/8 looked one level deep."""
    from aigi_train.data import resolve_roots
    for rel in ("datasets/me/aigi-src-reals", "notebooks/me/aigi-nb7/aigi-gen-v1", "aigi-flat"):
        (tmp_path / rel).mkdir(parents=True)
    r = resolve_roots(["aigi-src-reals", "aigi-gen-v1", "aigi-flat"], None, str(tmp_path))
    assert [os.path.relpath(v, tmp_path).replace(os.sep, "/") for v in r.values()] == [
        "datasets/me/aigi-src-reals", "notebooks/me/aigi-nb7/aigi-gen-v1", "aigi-flat"]


def test_block_weights_are_shares_of_images_not_of_sampling_units():
    """A pair unit delivers two images: weighting units gave the paired blocks twice their share."""
    from aigi_train.config import DataCfg
    from aigi_train.data import unit_table
    rows = []
    for i in range(40):
        rows += [{"unit": f"a{i}", "block": "A", "family": "v", "stratum": "s", "group_id": f"a{i}", "y": y}
                 for y in (0, 1)]
        rows.append({"unit": f"b{i}", "block": "B", "family": "f", "stratum": "s", "group_id": f"b{i}", "y": i % 2})
    u = unit_table(pd.DataFrame(rows), DataCfg(block_weights={"A": 0.4, "B": 0.6}))
    img = (u.p * u.n_img) / (u.p * u.n_img).sum()
    assert img[u.block == "A"].sum() == pytest.approx(0.4) and img[u.block == "B"].sum() == pytest.approx(0.6)


def test_data_audit_excludes_broken_groups_from_pixels_only_and_nb8_applies_it(tmp_path):
    """The contact sheets showed crops of pure static among the fakes: no gate looked for them."""
    from aigi_train import dataaudit, jobs
    from aigi_train.config import AuditCfg
    rng = np.random.default_rng(0)
    pic = np.asarray(Image.fromarray(photo(256, 256, 1)).convert("RGB"))
    # fine monochrome texture (fabric, asphalt): the first rule (neighbour correlation) threw it out
    weave = np.clip(120 + rng.normal(0, 30, (256, 256, 1)) + rng.normal(0, 3, (256, 256, 3)), 0, 255).astype(np.uint8)
    static = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    flat = np.full((256, 256, 3), 90, np.uint8)
    cfg = AuditCfg()
    stats = []
    for gid, label, arr in (("ok", "fake", pic), ("noise", "fake", static), ("noise-r", "real", static),
                            ("pair", "real", pic), ("pair", "fake", static), ("blank", "real", flat),
                            ("weave", "real", weave)):
        c, low, s = dataaudit.pixel_stats(arr)
        stats.append({"group_id": gid, "label": label, "chroma": c, "lowfreq": low, "std": s})
    bad = dataaudit.broken_groups(pd.DataFrame(stats), cfg.static_chroma, cfg.static_lowfreq, cfg.flat_std)
    assert dict(zip(bad.group_id, bad.reason)) == {"noise": "static", "noise-r": "static", "pair": "static",
                                                   "blank": "flat"}
    bad.to_parquet(tmp_path / "audit_exclude.parquet")
    idx = tmp_path / "train_index.parquet"
    pd.DataFrame({"group_id": ["ok", "ok", "noise", "pair", "pair"], "sample": list("abcde")}).to_parquet(idx)
    out = jobs.apply_audit([str(idx)], str(tmp_path), str(tmp_path), log=lambda *a: None)
    assert list(pd.read_parquet(out[0]).group_id) == ["ok", "ok"]
    assert jobs.apply_audit([str(idx)], None, str(tmp_path), log=lambda *a: None) == [str(idx)]


def test_data_audit_runs_end_to_end_on_real_shards(tmp_path):
    import io
    import tarfile

    from aigi_train import dataaudit
    root = tmp_path / "aigi-src-x"
    root.mkdir()
    rows, rng = [], np.random.default_rng(0)
    with tarfile.open(root / "s.tar", "w") as t:
        def add(sample, arr, **meta):
            b = io.BytesIO()
            Image.fromarray(arr).save(b, "WEBP", lossless=True)
            ti = tarfile.TarInfo(sample)
            ti.size = len(b.getvalue())
            t.addfile(ti, io.BytesIO(b.getvalue()))
            rows.append({"sample": sample, "dataset": "aigi-src-x", "shard_rel": "s.tar", "role": "train",
                         "control": False, "family": None, "gen": "g", **meta})
        for i in range(120):
            lab = "fake" if i % 2 else "real"
            arr = np.asarray(Image.fromarray(photo(256, 256, i)).convert("RGB"))
            if i == 5:
                arr = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
            add(f"b{i}.c0.webp", arr, label=lab, block="B", stratum=f"B-{lab}-x", source="x", group_id=f"b{i}")
    pd.DataFrame(rows).to_parquet(tmp_path / "train_index.parquet")
    ev = [{"group_id": f"{r}{i}", "role": r, "label": "fake" if i % 2 else "real", "stratum": f"{r.upper()}-x-set",
           "fmt": "JPEG", "qf": 75 if r == "rcal" else 95, "subsampling": 2, "orig_w": 500 + i,
           "orig_h": 600, "bytes_len": 40000} for r in ("rcal", "t2") for i in range(60)]
    pd.DataFrame(ev).to_parquet(tmp_path / "eval_manifest.parquet")
    res = dataaudit.run_audit([str(tmp_path / "train_index.parquet")], str(tmp_path / "eval_manifest.parquet"),
                              {"aigi-src-x": str(root)}, str(tmp_path / "out"),
                              overrides={"audit": {"workers": 2, "probe_units": 110}}, log=lambda *a: None)
    assert res["excluded_groups"] == 1 and res["excluded_by_source_label"] == {"x/fake": 1}
    assert res["crops_after"] == 119 and res["pixel_probes"]["B"]["stats_augmented"] == res["pixel_probes"]["B"]["stats_augmented"]
    assert res["eval"]["calibration"]["t2"]["calibrated_share"] == 0.0
    for f in ("AUDIT.md", "audit.json", "audit_exclude.parquet", "excluded.png", "kept_lowest_chroma.png", "crop_stats.parquet"):
        assert os.path.exists(tmp_path / "out" / f), f


def test_calibration_copies_fill_only_conditions_the_genuine_reals_miss():
    """Only 15 % of T2 had own-condition calibration: R-cal is JPEG 70-85, tests are 95+ or lossless."""
    from aigi_ingest.config import GateCfg
    from aigi_ingest.gates import decode_normalize
    from aigi_train.config import EvalCfg
    from aigi_train.data import condition_of
    from aigi_train.evaluate import evaluate_scores, recode
    b = io.BytesIO()
    Image.fromarray(photo(300, 400, 2)).save(b, "JPEG", quality=75)
    e = EvalCfg(bootstrap=10)
    for spec, want in (("jpeg96:420", "jpeg95-101:420"), ("jpeg96:444", "jpeg95-101:444"), ("png", "lossless")):
        _, info = decode_normalize(recode(b.getvalue(), spec), GateCfg())
        assert condition_of(info.fmt, info.qf, info.subsampling, 400, 300, e.qf_bands, e.res_bands).startswith(want)

    rng = np.random.default_rng(0)

    def rows(n, role, y, cond, mean, derived=False):
        return pd.DataFrame({"role": role, "y": y, "cond": cond, "score": rng.normal(mean, 1, n),
                             "derived_cal": derived, "gen": "g", "stratum": "s"})

    base = pd.concat([rows(200, "rcal", 0, "a", 0.0), rows(100, "t2", 0, "b", 5.0), rows(100, "t2", 1, "b", 9.0)])
    with_copies = pd.concat([base, rows(200, "rcal", 0, "b", 5.0, True), rows(200, "rcal", 0, "a", 50.0, True)])
    r0, r1 = evaluate_scores(base, e)["eps"]["0.05"], evaluate_scores(with_copies, e)["eps"]["0.05"]
    assert r1["global_threshold"] == r0["global_threshold"]                 # copies never move the pooled one
    assert r1["mondrian_groups"]["a"] == r0["mondrian_groups"]["a"]         # genuine reals win where present
    assert r1["derived_calibration_groups"] == ["b"] and r0["derived_calibration_groups"] == []
    assert r0["t2"]["mondrian"]["fpr"] > 0.8 and r1["t2"]["mondrian"]["fpr"] < 0.15
    assert r1["t2"]["global"]["n_real"] == 100


def test_selection_does_not_reward_a_model_that_only_wins_through_size_and_format():
    from aigi_train.config import EvalCfg
    from aigi_train.jobs import select_on_t2

    def rep(tpr, auc=0.9):
        return {"eps": {"0.05": {"t2": {"mondrian": {"tpr": tpr}, "global": {"auc": auc}}}}}

    reports = {"cue": rep(0.99), "real": rep(0.80)}
    matched = {"cue": rep(0.20)["eps"], "real": rep(0.75)["eps"]}
    assert select_on_t2(reports, EvalCfg())[0] == "cue"
    assert select_on_t2(reports, EvalCfg(), matched)[0] == "real"


def test_nb9_single_model_scoring_partitions_rows_across_available_gpus():
    from aigi_train.jobs import _score_rows_parallel

    rows = pd.DataFrame({"sample": [f"sample-{i:02}" for i in range(9)], "value": range(9)})
    seen = []

    def scorer(model, part, device, log, workers):
        seen.append((device, len(part), workers))
        return part.assign(scored_by=device)

    scored = _score_rows_parallel(rows, ["gpu0", "gpu1"], ["model0", "model1"], scorer,
                                  log=lambda *_: None)
    assert sorted(seen) == [("gpu0", 5, 0), ("gpu1", 4, 0)]
    assert scored["sample"].tolist() == rows["sample"].tolist()
    assert scored["scored_by"].value_counts().to_dict() == {"gpu0": 5, "gpu1": 4}


def test_nb9_flow_with_calibration_copies_ensemble_and_t3(tmp_path, monkeypatch):
    from aigi_train import evaluate, jobs
    rng = np.random.default_rng(1)

    def rows(role, label, n, cond):
        return pd.DataFrame({"role": role, "label": label, "cond": cond, "gen": "g", "stratum": "s",
                             "sample": [f"{role}-{label}-{i}" for i in range(n)], "path": "p",
                             "fmt": "jpeg", "w": 512, "h": 512, "qf": 75, "sub": "420", "size": 1000})

    allr = pd.concat([rows("rcal", "real", 120, "a"), *(rows(r, lab, 120, "b")
                      for r in ("t2", "t3") for lab in ("real", "fake"))], ignore_index=True)

    def fake_scores(model, sub, ecfg, device, perturb_spec=None, recode_spec=None, log=print, **kw):
        res = sub.reset_index(drop=True).copy()
        res["y"] = (res["label"] == "fake").astype(int)
        res["score"] = rng.normal(0, 1, len(res)) + 4 * res["y"]
        if recode_spec:
            res["cond"] = "b"
        return res

    monkeypatch.setattr(evaluate, "load_detector", lambda *a, **k: object())
    monkeypatch.setattr(evaluate, "score_originals", fake_scores)
    monkeypatch.setattr(jobs, "_eval_rows",
                        lambda md, roots, out, roles, m=None: allr[allr.role.isin(roles)].reset_index(drop=True))
    monkeypatch.setattr(jobs, "_manifest_dir", lambda d: str(tmp_path))
    rep = jobs.nb9_evaluate(model_paths=["a/final_ema.pt", "b/final_ema.pt"], out_dir=str(tmp_path / "e"),
                            report_t3=True, robustness=("jpeg75",), input_dir=str(tmp_path / "none"),
                            working_dir=str(tmp_path / "none"), eval_overrides={"bootstrap": 10}, log=lambda *_: None)
    e5 = rep["models"][rep["best"]]["eps"]["0.05"]
    assert e5["derived_calibration_groups"] == ["b"]
    assert e5["t2"]["global"]["n_real"] == 120 and e5["t3"]["global"]["n_real"] == 120
    assert "t2_condition_matched" in rep and "t3_condition_matched" in rep and "jpeg75" in rep["robustness"]


def test_fp32_extra_blocks_and_audit_choose_a_hybrid_instead_of_all_fp32():
    """The real model has ONE block MLP near the fp16 limit; the audit used to answer 'level 3'
    (everything fp32, ~3x slower). It now runs just that MLP in fp32."""
    import torch
    from aigi_train.audit import activation_audit
    from aigi_train.config import ModelCfg
    from aigi_train.model import Detector, set_fp32_level
    from tests.test_train import TINY
    torch.manual_seed(0)
    m = Detector(ModelCfg(**TINY)).eval()
    x = torch.randint(0, 256, (2, 3, 256, 256), dtype=torch.uint8)
    ref = m(x)
    set_fp32_level(m.backbone, 0, extra=(0,))
    assert torch.allclose(m(x), ref, atol=1e-5)
    assert getattr(m.backbone.blocks[0].forward, "__func__", None).__name__ == "_fwd_l2"
    assert m.backbone.blocks[1].forward == m.backbone.blocks[1]._orig_forward      # others untouched
    set_fp32_level(m.backbone, 0, extra=())
    # the audit: a stub whose block-0 MLP emits fp16 values near the limit unless it runs in fp32
    import torch.nn as nn
    import aigi_train.audit as au

    class Blk(nn.Module):
        def __init__(self, hot=True):
            super().__init__()
            self.attn, self.mlp = nn.Identity(), nn.Identity()
            self.fp32, self.hot = False, hot

        def forward(self, x):
            self.attn(x)
            y = x.half() * (4e4 if self.hot and not self.fp32 else 1.0)
            self.mlp(y.float() if self.fp32 else y)
            return x

    class Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Module()
            self.backbone.blocks = nn.ModuleList([Blk(), Blk(hot=False)])

        def forward(self, x):
            for b in self.backbone.blocks:
                x = b(x)
            return x.float().mean(dim=(1, 2, 3))

    def fake_set(bb, level, extra=None):
        for i, b in enumerate(bb.blocks):
            b.fp32 = level == 3 or i in (extra or ())

    # mlp outputs are the identity of y: hooks see y's dtype
    orig = au.set_fp32_level
    au.set_fp32_level = fake_set
    try:
        r = au.activation_audit(Stub(), [torch.ones(1, 1, 2, 2)], torch.device("cpu"), margin=0.5)
    finally:
        au.set_fp32_level = orig
    assert r["chosen_level"] == 0 and r["extra"] == [0], r["levels"]

"""Notebook entry points for Parts 2-3: nb7_generate, nb8_train, nb9_evaluate.

Each function is restartable: re-running the same notebook (with its previous output attached on
Kaggle) continues where the last session stopped."""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time

import pandas as pd

from .config import TrainConfig, apply_overrides
from .data import attach_paths

Log = callable


# ------------------------------------------------------------------ shared helpers

def gpus() -> int:
    import torch
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def find_input(name: str, input_dir: str = "/kaggle/input") -> str | None:
    """Directory of an attached dataset or notebook output containing `name` (file or folder)."""
    for p in sorted(glob.glob(os.path.join(input_dir, "**", name), recursive=True)):
        return os.path.dirname(p) if os.path.isfile(p) else p
    return None


def _manifest_dir(manifest_dir: str | None) -> str:
    d = manifest_dir or find_input("train_index.parquet")
    if not d or not os.path.exists(os.path.join(d, "train_index.parquet")):
        raise FileNotFoundError("attach aigi-manifest-v1 (train_index.parquet not found)")
    return d


def _save_json(path: str, obj) -> None:
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(path + ".tmp", path)


# ------------------------------------------------------------------ NB-7

def nb7_generate(*, manifest_dir: str | None = None, roots: dict | None = None, out_dir: str | None = None,
                 plan_dir: str | None = None, overrides: dict | None = None, devices=None, vae_loader=None,
                 publish: bool = True, slug: str = "aigi-gen-v1", log=print) -> dict:
    from aigi_ingest import env as aenv
    from aigi_ingest import merge, pipeline
    from aigi_ingest.config import Config, code_version
    from aigi_ingest.writer import Caps, ShardWriter

    from .gen import VAEBank, gen_batches, plan_windows
    import torch

    cfg = TrainConfig()
    if overrides:
        apply_overrides(cfg, overrides)
    md = _manifest_dir(manifest_dir)
    out_dir = out_dir or os.path.join("/kaggle/working", slug)
    os.makedirs(out_dir, exist_ok=True)
    idx = pd.read_parquet(os.path.join(md, "train_index.parquet"))
    man = pd.read_parquet(os.path.join(md, "train_manifest.parquet"))
    win = idx[idx["role"] == "gen-input"]
    keep = [c for c in ("sample", "fmt", "qf", "subsampling", "border_trim") if c in man.columns]
    win = win.merge(man[keep].drop_duplicates("sample"), on="sample", how="left")
    win = attach_paths(win, roots or {}, os.path.join(out_dir, "..", "gen_offsets.parquet"), log=log)
    plan = plan_windows(win, cfg.gen)
    log(f"windows: {len(plan)} ({plan['gblock'].value_counts().to_dict()}), VAEs {plan['vae'].value_counts().to_dict()}")

    # Part-1 config (JPEG rule, crop geometry, gates). Watermark models are off: the windows
    # already passed them in Part 1 and the fakes are their reconstructions.
    pj = os.path.join(plan_dir or find_input("plan.json") or "", "plan.json")
    icfg = Config.from_dict(json.load(open(pj))["config"]) if os.path.exists(pj) else Config()
    icfg.gate.use_watermark_model = False
    icfg.gate.use_invisible_wm = False
    icfg.code_version = code_version()
    if devices is None:
        devices = [torch.device(f"cuda:{i}") for i in range(gpus())] or [torch.device("cpu")]
    bank = VAEBank(sorted(plan["vae"].unique()), devices, loader=vae_loader)
    sub = os.path.join(out_dir, "gen")
    w = ShardWriter(sub, "gen", shard_bytes=icfg.run.shard_bytes, caps=Caps({"*": 10 ** 12}),
                    code_version=icfg.code_version, cfg_json=icfg.to_json(), phash_dist=icfg.gate.phash_ham)
    summ = pipeline.run(gen_batches(plan, bank, cfg.gen, done=w.done_batches, dda_p=icfg.jpeg.dda_p, log=log), w, icfg, log=log)
    m = merge.load_manifests({slug: out_dir})
    res = {"complete": bool(summ.get("complete")), "summary": summ, "n_files": int(len(m))}
    if len(m):
        gates = merge.run_probes(m.assign(control=m.get("control", False)), per_block=2000,
                                 dda_p=icfg.jpeg.dda_p)
        res["gates"] = {g.name: {"passed": g.passed, "blocking": g.blocking, **g.detail} for g in gates}
        integ = merge.verify_integrity(m, sample_frac=0.05)
        res["integrity_ok"] = bool(integ.passed)
        gi = m.assign(dataset=slug, shard_rel=[os.path.relpath(os.path.join(sd, sh), out_dir)
                                               for sd, sh in zip(m["shard_dir"], m["shard"])])
        cols = [c for c in ("sample", "dataset", "shard_rel", "label", "block", "role", "stratum", "source", "gen",
                            "family", "group_id", "member", "crop_box", "control", "applied_qf", "scale_factor",
                            "pixel_sha", "out_sha") if c in gi.columns]
        gi[cols].astype({c: str for c in ("crop_box",) if c in cols}).to_parquet(
            os.path.join(out_dir, "gen_index.parquet"), index=False)
        blocking = [n for n, g in res["gates"].items() if g["blocking"] and g["passed"] is False]
        res["blocking_failed"] = blocking
        log(f"gen output: {len(m)} files; blocking gates failed: {blocking or 'none'}")
    _save_json(os.path.join(out_dir, "gen_summary.json"), res)
    if publish and res["complete"] and not res.get("blocking_failed") and aenv.on_kaggle():
        aenv.publish_dataset(out_dir, slug, "AIGI Part-2 generated pairs", log=log)
    return res


# ------------------------------------------------------------------ NB-8

def resume_dirs(input_dir: str = "/kaggle/input") -> list[str]:
    """Previous training outputs attached as inputs (any folder holding ckpt-*.pt)."""
    hits = glob.glob(os.path.join(input_dir, "**", "ckpt", "ckpt-*.pt"), recursive=True)
    return sorted({os.path.dirname(os.path.dirname(h)) for h in hits})


def preflight(cfg: TrainConfig, index_paths: list[str], roots: dict | None, out_dir: str, *,
              hours_left: float, n_gpu: int, log=print) -> dict:
    """fp16 activation audit, micro-batch probe and throughput on GPU 0 (skipped on CPU)."""
    import torch

    from .audit import activation_audit, batch_probe, budget, random_batch_fn, real_batches, throughput
    from .data import CropDataset, training_rows
    from .model import Detector
    dev = torch.device("cuda:0" if n_gpu else "cpu")
    idx = pd.concat([pd.read_parquet(p) for p in index_paths], ignore_index=True)
    rows = attach_paths(training_rows(idx, cfg.data.blocks), roots or {}, os.path.join(out_dir, "offsets.parquet"), log=log)
    ds = CropDataset(rows, cfg.data, cfg.model.img_size, augment_on=False)
    model = Detector(cfg.model).to(dev)
    rep: dict = {"device": str(dev)}
    rep["audit"] = activation_audit(model, real_batches(ds, 3, 8), dev)
    log(f"fp16 audit: level {rep['audit']['chosen_level']} {rep['audit']['levels'][-1]}")
    mk = random_batch_fn(cfg.model.img_size)
    rep["probe"] = batch_probe(model, mk, dev)
    mb = rep["probe"].get("micro_batch") or cfg.optim.micro_batch
    rep["img_s_per_gpu"] = round(throughput(model, mk, dev, mb, steps=3 if dev.type == "cpu" else 8), 2)
    rep["reachable_images_this_session"] = budget(rep["img_s_per_gpu"], max(1, n_gpu), hours_left)
    rep["sessions_needed"] = round(cfg.optim.total_images / max(1, rep["reachable_images_this_session"]), 2)
    log(f"micro-batch {mb}, {rep['img_s_per_gpu']} img/s/GPU, ~{rep['reachable_images_this_session']:,} images "
        f"this session; {rep['sessions_needed']} sessions for {cfg.optim.total_images:,}")
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return rep


def launch(spec_path: str, nproc: int, *, attempts: int = 4, log=print, env_extra: dict | None = None) -> int:
    """torchrun in a subprocess, output streamed to the notebook. A failed group (OOM ceiling
    written, hang watchdog, NCCL timeout, crash) is relaunched as a FRESH torchrun (new rendezvous,
    new ports) up to `attempts` times; every attempt resumes from the last checkpoint. This is
    more robust than torchrun's in-place --max_restarts, whose re-rendezvous can fail on some
    hosts. Returns the last exit code."""
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}",
           "--max_restarts=0", "-m", "aigi_train.train", "--spec", spec_path]
    env = {**os.environ, "OMP_NUM_THREADS": "2", "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
           "PYTHONUNBUFFERED": "1", **(env_extra or {})}
    code = -1
    for a in range(attempts):
        log(f"launch attempt {a + 1}/{attempts}: " + " ".join(cmd[2:]))
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in p.stdout:
            line = line.rstrip()
            if line and "socket.cpp" not in line:
                log(line)
        code = p.wait()
        if code == 0:
            return 0
        log(f"training group exited with code {code}; relaunching from the last checkpoint")
        time.sleep(3)
    return code


def nb8_train(*, manifest_dir: str | None = None, gen_dir: str | None = None, roots: dict | None = None,
              out_dir: str | None = None, overrides: dict | None = None, name: str = "dinov3l-lora",
              session_hours: float = 11.5, do_preflight: bool = True, device: str | None = None,
              workers: int | None = None, log=print, _fault: dict | None = None) -> dict:
    t0 = time.time()
    cfg = TrainConfig(name=name)
    if overrides:
        apply_overrides(cfg, overrides)
    md = _manifest_dir(manifest_dir)
    index = [os.path.join(md, "train_index.parquet")]
    gd = gen_dir or find_input("gen_index.parquet")
    if gd and os.path.exists(os.path.join(gd, "gen_index.parquet")):
        index.append(os.path.join(gd, "gen_index.parquet"))
    else:
        log("NOTE: no gen_index.parquet attached: training on Part-1 data only")
    out_dir = out_dir or os.path.join("/kaggle/working", f"aigi-train-{name}")
    os.makedirs(out_dir, exist_ok=True)
    n_gpu = gpus()
    device = device or ("cuda" if n_gpu else "cpu")
    rdirs = resume_dirs()
    pf_path = os.path.join(out_dir, "preflight.json")
    prev_pf = [p for p in (os.path.join(d, "preflight.json") for d in rdirs) if os.path.exists(p)]
    if not os.path.exists(pf_path) and prev_pf:
        with open(prev_pf[-1]) as f:
            _save_json(pf_path, json.load(f))
    pf = json.load(open(pf_path)) if os.path.exists(pf_path) else None
    if pf is None and do_preflight:
        pf = preflight(cfg, index, roots, out_dir, hours_left=session_hours - 0.5, n_gpu=n_gpu, log=log)
        _save_json(pf_path, pf)
    if pf:
        if cfg.model.fp32_level < 0:
            cfg.model.fp32_level = int(pf["audit"]["chosen_level"])
        if pf.get("probe", {}).get("micro_batch"):
            cfg.optim.micro_batch = min(cfg.optim.micro_batch, int(pf["probe"]["micro_batch"]))
    cfg.model.fp32_level = max(0, cfg.model.fp32_level)
    # Build the shard offset cache HERE, in one process, before torchrun starts: inside the group,
    # rank 0 scanning hundreds of shards while rank 1 waits at a barrier can exceed the NCCL timeout
    # (every new Kaggle session starts with an empty cache).
    from .data import training_rows
    _idx = pd.concat([pd.read_parquet(p) for p in index], ignore_index=True)
    attach_paths(training_rows(_idx, cfg.data.blocks), roots or {}, os.path.join(out_dir, "offsets.parquet"), log=log)
    del _idx
    cfg.run.max_hours = max(0.05, min(cfg.run.max_hours, session_hours - (time.time() - t0) / 3600 - 0.4))
    spec = {"cfg": json.loads(cfg.to_json()), "index": index, "roots": roots or {}, "out_dir": out_dir,
            "resume_dirs": rdirs, "device": device}
    if workers is not None:
        spec["workers"] = workers
    if _fault:
        spec["_fault"] = _fault
    sp = os.path.join(out_dir, "run_spec.json")
    _save_json(sp, spec)
    cfg.save(os.path.join(out_dir, "config.json"))
    code = launch(sp, max(1, n_gpu) if device == "cuda" else int(os.environ.get("AIGI_CPU_RANKS", 2)), log=log)
    st = json.load(open(os.path.join(out_dir, "STATUS.json"))) if os.path.exists(os.path.join(out_dir, "STATUS.json")) else {}
    res = {"exit_code": code, **st, "out_dir": out_dir, "preflight": pf}
    if code == 0 and not st.get("complete"):
        log("Session budget reached: save this version, then run the notebook again with this output attached.")
    return res


# ------------------------------------------------------------------ NB-9

def _eval_rows(manifest_dir: str, roots: dict | None, out_dir: str, roles=("rcal", "t2", "t3"), max_per_role=None):
    e = pd.read_parquet(os.path.join(manifest_dir, "eval_index.parquet"))
    e = e[e["role"].isin(roles)]
    if max_per_role:
        e = pd.concat([g.sample(min(len(g), max_per_role), random_state=0) for _, g in e.groupby("role")],
                      ignore_index=True)
    return attach_paths(e, roots or {}, os.path.join(out_dir, "eval_offsets.parquet"))


def t3_looks(out_dir: str, input_dir: str = "/kaggle/input") -> int:
    """T3 looks so far: the highest count in this output OR any attached previous NB-9 output.
    Each Kaggle session starts with an empty /kaggle/working, so a counter kept only there would
    reset and the 3-look limit could be bypassed by simply re-running the notebook."""
    paths = [os.path.join(out_dir, "t3_looks.json")] + glob.glob(os.path.join(input_dir, "**", "t3_looks.json"),
                                                                  recursive=True)
    n = 0
    for p in paths:
        try:
            n = max(n, int(json.load(open(p))["looks"]))
        except Exception:  # noqa: BLE001
            pass
    return n


def nb9_evaluate(*, model_paths: list[str] | None = None, manifest_dir: str | None = None, roots: dict | None = None,
                 out_dir: str | None = None, report_t3: bool = False, robustness: tuple = (),
                 pretrained: bool | None = None, max_per_role: int | None = None, input_dir: str = "/kaggle/input",
                 log=print) -> dict:
    import threading

    import torch

    from .config import EvalCfg
    from .evaluate import evaluate_scores, load_detector, save_report, score_originals, zscore_by_rcal
    from .features import matched_subset, nuisance_audit

    md = _manifest_dir(manifest_dir)
    out_dir = out_dir or "/kaggle/working/aigi-eval-report"
    os.makedirs(out_dir, exist_ok=True)
    if not model_paths:
        model_paths = sorted(glob.glob("/kaggle/input/**/final_ema.pt", recursive=True))
    if not model_paths:
        raise FileNotFoundError("attach a training output with final_ema.pt")
    looks_p = os.path.join(out_dir, "t3_looks.json")
    looks = t3_looks(out_dir, input_dir)
    if report_t3 and looks >= 3:
        raise RuntimeError("T3 has been looked at 3 times: it is no longer a clean hold-out")
    roles = ("rcal", "t2", "t3") if report_t3 else ("rcal", "t2")
    rows = _eval_rows(md, roots, out_dir, roles, max_per_role)
    ecfg = EvalCfg()
    n_gpu = gpus()
    devs = [torch.device(f"cuda:{i}") for i in range(n_gpu)] or [torch.device("cpu")]
    scored: dict = {}

    def work(i, p):
        dev = devs[i % len(devs)]
        m = load_detector(p, dev, pretrained=pretrained)
        sc = score_originals(m, rows, ecfg, dev, log=log)
        for spec in robustness:
            r2 = score_originals(m, rows[rows.role.isin(["rcal", "t2"])], ecfg, dev, perturb_spec=spec, log=log)
            sc = sc.merge(r2[["sample", "score"]].rename(columns={"score": f"score@{spec}"}), on="sample", how="left")
        scored[os.path.basename(os.path.dirname(p)) or f"m{i}"] = sc
        del m

    th = [threading.Thread(target=work, args=(i, p)) for i, p in enumerate(model_paths)]
    for k in range(0, len(th), len(devs)):          # one model per device at a time
        for t in th[k:k + len(devs)]:
            t.start()
        for t in th[k:k + len(devs)]:
            t.join()
    if len(scored) != len(model_paths):
        raise RuntimeError("a scoring thread failed; see the log above")
    reports = {}
    names = list(scored)
    for nm in names:
        reports[nm] = evaluate_scores(scored[nm], ecfg, report_t3=report_t3)
    if len(names) > 1:
        base = scored[names[0]].copy()
        base["score"] = sum(zscore_by_rcal(scored[n]).to_numpy() for n in names) / len(names)
        scored["ensemble"] = base
        reports["ensemble"] = evaluate_scores(base, ecfg, report_t3=report_t3)
    best = "ensemble" if "ensemble" in scored else names[0]
    sc = scored[best]
    sc = sc[sc["score"].notna()]           # unreadable images are counted in the report, not audited
    extra = {"nuisance_audit": nuisance_audit(sc[sc.role.isin(["t2", "t3"])]).to_dict("records")}
    for role in ("t2", "t3"):
        d = sc[sc.role == role]
        if len(d) and d.y.nunique() == 2:
            mt = matched_subset(d, "cond")
            if len(mt) and mt.y.nunique() == 2:
                extra[f"{role}_condition_matched"] = evaluate_scores(mt.assign(role=role).pipe(
                    lambda x: pd.concat([x, sc[sc.role == "rcal"]])), ecfg, report_t3=(role == "t3"))["eps"]
    for spec in robustness:
        col = f"score@{spec}"
        if col in sc:
            d = sc[sc.role == "t2"].dropna(subset=[col])
            r = d[d.y == 0]
            extra.setdefault("robustness", {})[spec] = {
                "real_score_shift": float((r[col] - r["score"]).mean()),
                "t2": evaluate_scores(pd.concat([d.assign(score=d[col]), sc[sc.role == "rcal"]]), ecfg)["eps"]}
    for nm, d in scored.items():
        d.drop(columns=[c for c in ("path",) if c in d]).to_parquet(os.path.join(out_dir, f"scores_{nm}.parquet"), index=False)
    full = {"models": reports, "best": best, **extra}
    save_report(reports[best], out_dir, f"Evaluation ({best})" + (" incl. T3" if report_t3 else ""))
    _save_json(os.path.join(out_dir, "eval_full.json"), full)
    if report_t3:
        _save_json(looks_p, {"looks": looks + 1, "t": time.time()})
    return full


# ------------------------------------------------------------------ E2 (optional, NB-8)

def e2_bias_probe(*, manifest_dir: str | None = None, roots: dict | None = None, out_dir: str,
                  n: int = 4000, model_overrides: dict | None = None, kinds=("jpeg", "resample"),
                  log=print) -> pd.DataFrame:
    """Frozen backbone (no LoRA), linear probes on biased vs nuisance-null versions of the same
    single crops (block B). ~20-40 min on one T4 for n=4000 with ViT-L. See features.py."""
    import torch

    from .config import ModelCfg
    from .data import decode_rgb, training_rows
    from .features import bias_injection_probe
    from .model import Detector
    from .tario import PReader
    md = _manifest_dir(manifest_dir)
    idx = pd.read_parquet(os.path.join(md, "train_index.parquet"))
    rows = training_rows(idx, ("B",))
    rows = pd.concat([g.sample(min(len(g), n // 2), random_state=0) for _, g in rows.groupby("y")],
                     ignore_index=True)
    rows = attach_paths(rows, roots or {}, os.path.join(out_dir, "e2_offsets.parquet"), log=log)
    rd = PReader()
    arrs = [decode_rgb(rd.read(p, o, s)) for p, o, s in zip(rows["path"], rows["offset"], rows["size"])]
    mc = ModelCfg(lora_rank=0, grad_checkpointing=False, fp32_level=1, head_layers=(-1, -8))
    if model_overrides:
        apply_overrides(mc, model_overrides)
    dev = torch.device("cuda:0" if gpus() else "cpu")
    model = Detector(mc).to(dev)
    res = bias_injection_probe(model, arrs, rows["y"].to_numpy().astype(int), dev, kinds=kinds)
    os.makedirs(out_dir, exist_ok=True)
    res.to_csv(os.path.join(out_dir, "e2_bias_probe.csv"), index=False)
    log(res.round(3).to_string(index=False))
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res

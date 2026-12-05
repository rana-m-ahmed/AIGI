"""DDP fine-tuning entry point:  torchrun --nproc_per_node=2 -m aigi_train.train --spec run_spec.json

Safety layers (all exercised by tests on CPU/gloo):
- fp16 autocast + GradScaler (growth interval 500); non-finite steps are skipped by the scaler and
  counted; a burst escalates the fp32 level on every rank at the next flag sync.
- global flags every `flags_every` steps: all_reduce(MAX) of [stop, nonfinite burst, ckpt due], so
  every rank takes the same decision at the same step (no rank waits on a collective alone).
- OOM: the failing rank writes an OOM ceiling (half its micro-batch) and exits non-zero; the
  launcher (jobs.launch) starts a fresh group, which resumes from the last checkpoint with the smaller micro-batch and more
  accumulation (same global batch).
- hang watchdog thread: no step progress for `hang_timeout_min` -> exit -> relaunch.
- wall-clock deadline (`max_hours`): clean stop with a final checkpoint.
- rank-0 atomic checkpoints every `ckpt_every_min`; trainable tensors only (a few MB)."""
from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import math
import os
import sys
import threading
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from . import ckpt
from .config import TrainConfig
from .data import (CropDataset, StepBatchSampler, attach_paths, h64, split_validation, step_geometry, training_rows,
                   unit_table)
from .model import EMA, Detector, set_fp32_level

EXIT_OOM, EXIT_HANG = 3, 4


def lr_at(step: int, total: int, warm: int, min_frac: float) -> float:
    if step < warm:
        return (step + 1) / max(1, warm)
    p = (step - warm) / max(1, total - warm)
    return min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def pair_rank_loss(logits: torch.Tensor, y: torch.Tensor, unit: torch.Tensor, margin: float) -> torch.Tensor:
    """Hinge on aligned pairs present in the micro-batch: logit(fake) - logit(real) >= margin."""
    u, yy = unit.tolist(), y.tolist()
    real, fake = {}, {}
    for i, (k, l) in enumerate(zip(u, yy)):
        (fake if l == 1 else real).setdefault(k, i)
    ks = [k for k in fake if k in real]
    if not ks:
        return logits.sum() * 0.0
    fi = torch.tensor([fake[k] for k in ks], device=logits.device)
    ri = torch.tensor([real[k] for k in ks], device=logits.device)
    return F.relu(margin - (logits[fi] - logits[ri])).mean()


class Heartbeat:
    def __init__(self, timeout_s: float, log) -> None:
        self.t = time.time()
        self.timeout, self.log = timeout_s, log
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True, name="hang-watchdog").start()

    def beat(self) -> None:
        self.t = time.time()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(10):
            if time.time() - self.t > self.timeout:
                self.log(f"HANG: no progress for {self.timeout:.0f}s; exiting so the launcher relaunches", True)
                sys.stdout.flush()
                os._exit(EXIT_HANG)


def _log_fn(path: str | None, rank: int):
    def log(msg, force: bool = False) -> None:
        line = msg if isinstance(msg, str) else json.dumps(msg, default=float)
        if force and rank != 0:
            print(f"[rank{rank}] {line}", flush=True)
        if rank == 0:
            print(line, flush=True)
            if path:
                with open(path, "a") as f:
                    f.write(line + "\n")
    return log


def run(spec: dict) -> dict:
    cfg = TrainConfig.from_dict(spec["cfg"])
    out = spec["out_dir"]
    os.makedirs(out, exist_ok=True)
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    use_cuda = spec.get("device", "cuda") == "cuda" and torch.cuda.is_available()
    dev = torch.device(f"cuda:{local}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(dev)
    distributed = world > 1
    if distributed and not dist.is_initialized():
        dist.init_process_group("nccl" if use_cuda else "gloo",
                                timeout=datetime.timedelta(minutes=cfg.run.nccl_timeout_min))
    log = _log_fn(os.path.join(out, "train_log.jsonl"), rank)
    t0 = time.time()
    # the SESSION deadline is absolute (nb8_train): a relaunch after an OOM/hang at hour 6 must not get
    # a fresh max_hours budget and run into Kaggle's hard 12 h kill without a final checkpoint
    deadline = min(t0 + cfg.run.max_hours * 3600, float(spec.get("deadline_epoch") or float("inf")))

    # ---------------- data (rank 0 scans shard offsets first, the others read its cache)
    import pandas as pd
    idx = pd.concat([pd.read_parquet(p) for p in spec["index"]], ignore_index=True)
    cache = os.path.join(out, "offsets.parquet")
    if rank == 0:
        rows = attach_paths(training_rows(idx, cfg.data.blocks), spec.get("roots") or {}, cache, log=log)
    if distributed:
        dist.barrier()
    if rank != 0:          # read-only: only rank 0 writes (AGENTS rule 2)
        rows = attach_paths(training_rows(idx, cfg.data.blocks), spec.get("roots") or {}, cache,
                            log=lambda *_: None, write_cache=False)
    units, val_units = split_validation(unit_table(rows, cfg.data), cfg.data.val_frac, cfg.data.seed)
    val_rows = _val_rows(val_units, cfg.data.val_max, cfg.data.seed)

    # ---------------- resume state, batch geometry
    st = ckpt.latest([out] + list(spec.get("resume_dirs") or []), cfg.name)
    mb = cfg.optim.micro_batch
    ceil = ckpt.read_ceiling(out)
    if ceil:
        mb = min(mb, ceil)
    if st and st.get("micro_batch"):        # a later session must not undo an OOM reduction or change
        mb = min(mb, int(st["micro_batch"]))  # the step geometry the run was started with
    mb, accum = step_geometry(cfg.optim.global_batch, world, mb, cfg.run.min_micro_batch)
    per_step = world * mb * accum                       # == global_batch, whatever the micro-batch
    total = max(1, cfg.optim.total_images // per_step)
    warm = int(cfg.optim.warmup_frac * total)
    start = int(st["step"]) if st else 0
    if st and st.get("per_step") and int(st["per_step"]) != per_step:     # older checkpoints: keep images seen
        start = int(st.get("images_seen", start * int(st["per_step"]))) // per_step
    level = int(st.get("fp32_level", max(0, cfg.model.fp32_level))) if st else max(0, cfg.model.fp32_level)
    log({"event": "start", "rank_world": world, "micro_batch": mb, "accum": accum, "global_batch": per_step,
         "total_steps": total, "start_step": start, "fp32_level": level, "units": len(units),
         "val_units": len(val_units), "val_images": len(val_rows),
         "images": len(rows), "resumed_from": st.get("_path") if st else None, "device": str(dev)})
    if start >= total:
        log({"event": "already_complete", "step": start})
        _finish(cfg, out, None, None, rank, distributed, log, done=True, step=start, total=total)
        return {"complete": True, "step": start}

    # ---------------- model
    torch.manual_seed(cfg.data.seed)                    # identical LoRA/head init on every rank and run
    model = Detector(cfg.model).to(dev)
    set_fp32_level(model.backbone, level)
    if st:
        model.load_trainable(st["model"])
    ema = EMA(model, cfg.optim.ema_decay, cfg.optim.ema_warmup)
    if st and st.get("ema"):
        ema.load_state_dict(st["ema"], dev)
    groups = model.param_groups(cfg.optim.lr, cfg.optim.lr_head_mult, cfg.optim.weight_decay)
    opt = torch.optim.AdamW(groups, betas=tuple(cfg.optim.betas))
    scaler = torch.amp.GradScaler("cuda", init_scale=cfg.optim.scaler_init,
                                  growth_interval=cfg.optim.scaler_growth_interval, enabled=use_cuda)
    if st:
        opt.load_state_dict(st["opt"])
        if st.get("scaler") and use_cuda:
            scaler.load_state_dict(st["scaler"])
    ddp = model
    if distributed:
        ddp = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local] if use_cuda else None)

    ds = CropDataset(rows, cfg.data, cfg.model.img_size, augment_on=True)
    vds = CropDataset(rows, cfg.data, cfg.model.img_size, augment_on=False)
    sampler = StepBatchSampler(units, seed=cfg.data.seed, rank=rank, micro_batch=mb, accum=accum,
                               start_step=start, total_steps=total)
    nw = int(spec.get("workers", cfg.data.workers))
    dl = torch.utils.data.DataLoader(ds, batch_sampler=sampler, num_workers=nw, pin_memory=use_cuda,
                                     persistent_workers=nw > 0, prefetch_factor=cfg.data.prefetch if nw else None)
    it = iter(dl)

    hb = Heartbeat(cfg.run.hang_timeout_min * 60, log)
    last_ck = time.time()
    nonfinite, skips_since_flag, step = 0, 0, start
    bad_loss, bad_loss_since_flag = 0, 0
    stop_file = os.path.join(out, "STOP")
    stats = {"loss": 0.0, "rank": 0.0, "n": 0, "t": time.time()}
    amp = torch.autocast(device_type="cuda", dtype=torch.float16) if use_cuda else contextlib.nullcontext()
    fault = spec.get("_fault") or {}     # test hooks: {"oom_at_step": k, "nan_at_step": k}

    try:
        while step < total:
            f = lr_at(step, total, warm, cfg.optim.min_lr_frac)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * f
            for a in range(accum):
                x, y, unit, _ = next(it)
                x = x.to(dev, non_blocking=True)
                y = y.to(dev, non_blocking=True).float()
                unit = unit.to(dev)
                sync = contextlib.nullcontext() if (a == accum - 1 or not distributed) else ddp.no_sync()
                with sync:
                    if fault.get("oom_at_step") == step and rank == int(fault.get("rank", 0)) and not ceil:
                        raise torch.cuda.OutOfMemoryError("injected OOM (test)")
                    with amp:
                        logits = ddp(x).float()
                    if fault.get("nan_at_step") is not None and step >= fault["nan_at_step"] and level < 1:
                        logits = logits * float("nan")
                    ys = y * (1 - cfg.optim.label_smoothing) + 0.5 * cfg.optim.label_smoothing
                    loss = F.binary_cross_entropy_with_logits(logits, ys)
                    rl = pair_rank_loss(logits, y, unit, cfg.optim.pair_rank_margin)
                    tot = loss + cfg.optim.pair_rank_weight * rl
                    if not bool(torch.isfinite(tot.detach())):
                        # a non-finite FORWARD (fp16 activation overflow) is what an fp32 level fixes;
                        # a gradient overflow alone is the GradScaler's normal job and is not counted here
                        bad_loss += 1
                        bad_loss_since_flag += 1
                    scaler.scale(tot / accum).backward()
                stats["loss"] += float(loss.detach())
                stats["rank"] += float(rl.detach())
                stats["n"] += 1
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                cfg.optim.grad_clip)
            finite = bool(torch.isfinite(gn))
            if use_cuda:
                scaler.step(opt)                 # skips the step itself when grads are non-finite
                scaler.update()
            elif finite:
                opt.step()
            opt.zero_grad(set_to_none=True)
            if finite:
                ema.update(model, step)
            else:
                nonfinite += 1
                skips_since_flag += 1
            step += 1
            hb.beat()

            if step % cfg.run.log_every == 0 or step == total:
                n = max(1, stats["n"])
                dt = time.time() - stats["t"]
                log({"step": step, "of": total, "loss": round(stats["loss"] / n, 4),
                     "pair_rank": round(stats["rank"] / n, 4), "lr": opt.param_groups[0]["lr"],
                     "gnorm": float(gn) if finite else None, "scale": scaler.get_scale() if use_cuda else 1.0,
                     "img_s": round(per_step * (stats["n"] / accum) / max(dt, 1e-6), 1),
                     "nonfinite": nonfinite, "bad_loss": bad_loss, "fp32_level": level,
                     "mem_gb": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2) if use_cuda else 0.0})
                stats = {"loss": 0.0, "rank": 0.0, "n": 0, "t": time.time()}

            if step % cfg.run.flags_every == 0 or step == total:
                burst = bad_loss_since_flag >= max(1, int(cfg.run.flags_every * cfg.run.nonfinite_loss_burst_frac))
                if skips_since_flag >= max(1, int(cfg.run.flags_every * cfg.run.nonfinite_burst_frac)):
                    log({"event": "overflow_skips", "step": step, "skipped": skips_since_flag}, force=True)
                flags = torch.tensor([float(time.time() > deadline or os.path.exists(stop_file)),
                                      float(burst),
                                      float(rank == 0 and time.time() - last_ck > cfg.run.ckpt_every_min * 60)],
                                     device=dev)
                if distributed:
                    dist.all_reduce(flags, op=dist.ReduceOp.MAX)
                stop, burst, due = (bool(v) for v in flags.tolist())
                skips_since_flag = bad_loss_since_flag = 0
                if burst and level < 3:
                    level += 1
                    set_fp32_level(model.backbone, level)
                    if use_cuda:     # the overflow burst halved the scale ~once per bad step: start over
                        scaler.update(float(cfg.optim.scaler_init))
                    log({"event": "fp32_escalate", "step": step, "level": level})
                if use_cuda and scaler.get_scale() < cfg.optim.scaler_floor:
                    log({"event": "scale_floor", "step": step, "scale": scaler.get_scale()}, force=True)
                    scaler.update(float(cfg.optim.scaler_floor))
                if (due or stop) and rank == 0 and step < total:     # the final save is _finish's
                    _save(out, step, model, ema, opt, scaler, cfg, level, mb, accum, use_cuda, log)
                    last_ck = time.time()
                if stop:
                    log({"event": "stopped", "step": step, "reason": "deadline or STOP file"})
                    break
            ev = cfg.run.eval_every_images
            if len(val_rows) and ev and (step * per_step // ev > (step - 1) * per_step // ev or step == total):
                validate(model, ema, vds, val_rows, rank=rank, world=world, dev=dev, mb=mb, use_cuda=use_cuda,
                         distributed=distributed, step=step, log=log, blocks=rows["block"].to_numpy())
                hb.beat()
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if not is_oom(e):
            raise
        new, _ = step_geometry(cfg.optim.global_batch, world, max(1, mb // 2), cfg.run.min_micro_batch)
        ckpt.write_ceiling(out, rank, new)
        log({"event": "oom", "rank": rank, "step": step, "micro_batch": mb, "next_micro_batch": new,
             "err": str(e)[:200]}, force=True)
        hb.stop()
        sys.stdout.flush()
        os._exit(EXIT_OOM)
    hb.stop()
    done = step >= total
    _finish(cfg, out, model, ema, rank, distributed, log, done=done, step=step, total=total,
            extra=(opt, scaler, level, mb, accum, use_cuda))
    return {"complete": done, "step": step, "total": total, "fp32_level": level, "nonfinite": nonfinite}


def is_oom(e: BaseException) -> bool:
    """CUDA OOM in all its spellings: OutOfMemoryError, but also RuntimeErrors raised from cuBLAS /
    cuDNN / NCCL workspace allocation, which would otherwise relaunch at the same micro-batch forever."""
    if isinstance(e, torch.cuda.OutOfMemoryError):
        return True
    m = str(e).lower()
    return any(k in m for k in ("out of memory", "cublas_status_alloc_failed", "cudnn_status_alloc_failed",
                                "cuda error: out of memory"))


def _val_rows(val_units, n_max: int, seed: int) -> np.ndarray:
    """Row indices of held-out units in a fixed hash order, whole units only, about n_max images."""
    if not len(val_units):
        return np.zeros(0, np.int64)
    order = np.argsort([h64(seed, "val-order", u) for u in val_units["unit"]])
    out: list[int] = []
    for i in order:
        if len(out) >= n_max:
            break
        out.extend(int(r) for r in val_units["members"].iloc[i])
    return np.asarray(out, np.int64)


@torch.no_grad()
def validate(model, ema, vds, val_rows, *, rank, world, dev, mb, use_cuda, distributed, step, log,
             blocks=None) -> dict | None:
    """Score held-out crops with the EMA weights (what is shipped), each rank a slice, gathered on
    every rank. Every rank must call this at the same step (it contains a collective)."""
    params = {n: p for n, p in model.named_parameters() if n in ema.shadow}
    backup = {n: p.detach().clone() for n, p in params.items()}
    for n, p in params.items():
        p.copy_(ema.shadow[n].to(p.dtype))
    model.eval()
    mine = val_rows[rank::world]
    res = []
    amp = torch.autocast(device_type="cuda", dtype=torch.float16) if use_cuda else contextlib.nullcontext()
    for i in range(0, len(mine), mb):
        items = [vds[(int(r), 0)] for r in mine[i:i + mb]]
        x = torch.stack([it[0] for it in items]).to(dev)
        with amp:
            lg = model(x).float().cpu().numpy()
        res += [(int(it[3]), int(it[1]), int(it[2]), float(v)) for it, v in zip(items, lg)]
    for n, p in params.items():
        p.copy_(backup[n])
    model.train()
    if distributed:
        allres: list = [None] * world
        dist.all_gather_object(allres, res)
        res = [r for part in allres for r in part]
    if rank != 0 or not res:
        return None
    _, y, unit, s = (np.array(c) for c in zip(*res))
    rep = {"event": "val", "step": step, "n": len(y), "loss": float(np.mean(np.logaddexp(0, s) - y * s)),
           "acc": float(np.mean((s > 0) == (y == 1)))}
    if len(np.unique(y)) == 2:
        from sklearn.metrics import roc_auc_score
        rep["auc"] = float(roc_auc_score(y, s))
        rep["bacc"] = float(np.mean([(s[y == 1] > 0).mean(), (s[y == 0] <= 0).mean()]))
    pairs = {}
    for yy, u, v in zip(y, unit, s):
        pairs.setdefault(u, {})[yy] = v
    pv = [d[1] > d[0] for d in pairs.values() if len(d) == 2]
    if pv:
        rep["pair_acc"] = float(np.mean(pv))      # fake member scored above its own real
    if blocks is not None:                        # per block: a shortcut in one source shows up here first
        from sklearn.metrics import roc_auc_score
        rows_i = np.array([r[0] for r in res])
        bl = np.asarray(blocks)[rows_i]
        for b in sorted(set(bl)):
            m = bl == b
            if len(np.unique(y[m])) == 2:
                rep[f"auc_{b}"] = float(roc_auc_score(y[m], s[m]))
    log(rep)
    return rep


def _save(out, step, model, ema, opt, scaler, cfg, level, mb, accum, use_cuda, log) -> None:
    per_step = mb * accum * (dist.get_world_size() if dist.is_initialized() else 1)
    p = ckpt.save(out, step, {"model": model.trainable_state(), "ema": ema.state_dict(),
                              "opt": opt.state_dict(), "scaler": scaler.state_dict() if use_cuda else None,
                              "fp32_level": level, "micro_batch": mb, "accum": accum, "cfg": cfg.to_json(),
                              "per_step": per_step, "images_seen": step * per_step})
    log({"event": "checkpoint", "step": step, "path": p})


def _finish(cfg, out, model, ema, rank, distributed, log, *, done, step, total, extra=None) -> None:
    if rank == 0 and model is not None:
        opt, scaler, level, mb, accum, use_cuda = extra
        _save(out, step, model, ema, opt, scaler, cfg, level, mb, accum, use_cuda, log)
        if done:
            for tag, sd in (("final_ema", ema.as_trainable_state()), ("final_raw", model.trainable_state())):
                tmp = os.path.join(out, f"{tag}.pt.tmp")
                torch.save({"model": sd, "cfg": cfg.to_json(), "fp32_level": level, "step": step}, tmp)
                with open(tmp, "ab") as f:      # writable: fsync needs it on Windows
                    os.fsync(f.fileno())
                os.replace(tmp, os.path.join(out, f"{tag}.pt"))
    if rank == 0:
        tmp = os.path.join(out, "STATUS.json.tmp")
        with open(tmp, "w") as f:
            json.dump({"complete": bool(done), "step": int(step), "total": int(total), "t": time.time()}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, os.path.join(out, "STATUS.json"))
        log({"event": "finish", "complete": bool(done), "step": step})
    if distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    a = ap.parse_args(argv)
    with open(a.spec) as f:
        spec = json.load(f)
    torch.backends.cuda.matmul.allow_tf32 = True
    np.seterr(all="ignore")
    run(spec)


if __name__ == "__main__":
    main()

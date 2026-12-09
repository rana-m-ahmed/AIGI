"""NB-8 pre-flight on one GPU: fp16 activation audit, micro-batch probe, throughput -> budget."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from .model import Detector, set_fp32_level

FP16_MAX = 65504.0


def _amp(dev):
    return torch.autocast(device_type=dev.type, dtype=torch.float16 if dev.type == "cuda" else torch.bfloat16)


@torch.no_grad()
def activation_audit(model: Detector, batches: list[torch.Tensor], dev, *, margin: float = 0.5,
                     max_extra: int = 6) -> dict:
    """Max |activation| of every block output and sub-layer output at each fp32 level; picks the
    lowest level where nothing is non-finite and the residual stream stays under margin*65504
    wherever it is still fp16."""
    rows, chosen, extra = [], None, ()
    attempts = [(lv, ()) for lv in range(4)]
    while attempts:
        level, ex = attempts.pop(0)
        set_fp32_level(model.backbone, level, ex)
        stats: dict = {}
        hooks = []

        def mk(name):
            def h(_m, _i, o):
                o = o[0] if isinstance(o, tuple) else o
                if torch.is_tensor(o):
                    v = float(o.detach().float().abs().nan_to_num(posinf=1e30).max())
                    fin = bool(torch.isfinite(o).all())
                    a, f, dt = stats.get(name, (0.0, True, str(o.dtype)))
                    stats[name] = (max(a, v), f and fin, str(o.dtype))
            return h
        for i, blk in enumerate(model.backbone.blocks):
            hooks.append(blk.register_forward_hook(mk(f"block{i}")))
            hooks.append(blk.attn.register_forward_hook(mk(f"block{i}.attn")))
            hooks.append(blk.mlp.register_forward_hook(mk(f"block{i}.mlp")))
        logit_ok = True
        for x in batches:
            with _amp(dev):
                lg = model(x.to(dev))
            logit_ok &= bool(torch.isfinite(lg).all())
        for h in hooks:
            h.remove()
        bad = [k for k, (_, fin, _) in stats.items() if not fin]
        risky = [k for k, (a, _, dt) in stats.items() if "float16" in dt and a > margin * FP16_MAX]
        worst = max(stats.items(), key=lambda kv: kv[1][0])
        rows.append({"level": level, "extra": list(ex), "nonfinite": bad[:8], "near_overflow_fp16": risky[:8],
                     "max_abs": round(worst[1][0], 1), "max_at": worst[0], "logits_finite": logit_ok})
        if not bad and not risky and logit_ok:
            chosen, extra = level, ex
            break
        # only a few MLPs near the limit (the outlier blocks): fp32 for just those, fp16 elsewhere,
        # tried before the next level (and before the all-fp32 level 3, 3x slower)
        mlps = sorted({int(k[5:].split(".")[0]) for k in risky if k.endswith(".mlp") and k.startswith("block")})
        if (level < 3 and not ex and not bad and logit_ok and mlps and len(mlps) <= max_extra
                and all(k.endswith(".mlp") for k in risky)):
            attempts.insert(0, (level, tuple(mlps)))
    set_fp32_level(model.backbone, chosen if chosen is not None else 3, extra)
    return {"chosen_level": chosen if chosen is not None else 3, "extra": list(extra), "levels": rows}


def _step(model, x, y, dev):
    with _amp(dev):
        lg = model(x).float()
    loss = F.binary_cross_entropy_with_logits(lg, y)
    loss.backward()
    model.zero_grad(set_to_none=True)


def batch_probe(model: Detector, make_batch, dev, candidates=(64, 48, 40, 32, 24, 16, 12, 8, 4),
                headroom: float = 0.82) -> dict:
    """Largest micro-batch whose fwd+bwd peak stays under headroom x device memory."""
    if dev.type != "cuda":
        return {"micro_batch": None, "note": "cpu: probe skipped"}
    total = torch.cuda.get_device_properties(dev).total_memory
    model.train()
    tried = []
    for mb in candidates:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        try:
            x, y = make_batch(mb)
            _step(model, x.to(dev), y.to(dev), dev)
            torch.cuda.synchronize(dev)
            peak = torch.cuda.max_memory_allocated(dev)
            tried.append({"mb": mb, "peak_gb": round(peak / 2 ** 30, 2)})
            if peak < headroom * total:
                return {"micro_batch": mb, "tried": tried, "total_gb": round(total / 2 ** 30, 2)}
        except torch.cuda.OutOfMemoryError:
            tried.append({"mb": mb, "oom": True})
            model.zero_grad(set_to_none=True)
    return {"micro_batch": candidates[-1], "tried": tried, "note": "nothing fitted with headroom"}


def throughput(model: Detector, make_batch, dev, mb: int, steps: int = 6) -> float:
    """Images/s for fwd+bwd on one device (the first step is warm-up)."""
    model.train()
    x, y = make_batch(mb)
    x, y = x.to(dev), y.to(dev)
    _step(model, x, y, dev)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t = time.time()
    for _ in range(steps):
        _step(model, x, y, dev)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return mb * steps / (time.time() - t)


def budget(img_s_per_gpu: float, n_gpu: int, hours: float, efficiency: float = 0.85) -> int:
    """Images reachable in `hours` (data-loader and sync losses folded into `efficiency`)."""
    return int(img_s_per_gpu * n_gpu * efficiency * hours * 3600)


def random_batch_fn(size: int):
    def make(mb):
        g = torch.Generator().manual_seed(mb)
        return (torch.randint(0, 256, (mb, 3, size, size), dtype=torch.uint8, generator=g),
                (torch.arange(mb) % 2).float())
    return make


def real_batches(ds, n: int, mb: int, seed: int = 0) -> list[torch.Tensor]:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), min(len(ds), n * mb), replace=len(ds) < n * mb)
    xs = [ds[(int(i), 0)][0] for i in idx]
    return [torch.stack(xs[k:k + mb]) for k in range(0, len(xs), mb)]

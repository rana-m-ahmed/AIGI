"""Scoring evaluation originals and reporting (NB-9).

Originals are scored at native resolution: K aligned 256 px crops (no resize, which would erase
traces and reintroduce the size shortcut), logits averaged. Conditions for Mondrian calibration
are read from the bytes themselves (format, JPEG QF/subsampling, size), never from labels."""
from __future__ import annotations

import io
import json
import os

import numpy as np
import pandas as pd
import torch

from .config import EvalCfg, TrainConfig
from .conformal import (apply_thresholds, conformal_threshold, coverage_check, mondrian_thresholds,
                        per_condition_fpr)
from .data import condition_of, decode_rgb
from .model import Detector, set_fp32_level
from .tario import PReader


# ------------------------------------------------------------------ model loading

def load_detector(path: str, device, pretrained: bool | None = None, overrides: dict | None = None) -> Detector:
    st = torch.load(path, map_location="cpu", weights_only=False)
    cfg = TrainConfig.from_dict(json.loads(st["cfg"]))
    if pretrained is not None:
        cfg.model.pretrained = pretrained
    if overrides:
        from .config import apply_overrides
        apply_overrides(cfg.model, overrides)
    cfg.model.grad_checkpointing = False
    m = Detector(cfg.model)
    m.load_trainable(st["model"])
    set_fp32_level(m.backbone, int(st.get("fp32_level", 0)))
    return m.to(device).eval()


# ------------------------------------------------------------------ crops

def tta_boxes(h: int, w: int, s: int, k: int, align: int = 8) -> list[tuple[int, int]]:
    """Up to k distinct crop origins (y, x), 8-aligned from the image origin so JPEG grid
    phase is preserved; centre first, then the four quadrant centres."""
    def al(v, hi):
        return int(min(max(0, (v // align) * align), max(0, (hi // align) * align)))
    cands = [(h // 2, w // 2), (h // 4, w // 4), (h // 4, 3 * w // 4), (3 * h // 4, w // 4), (3 * h // 4, 3 * w // 4)]
    out = []
    for cy, cx in cands:
        o = (al(cy - s // 2, h - s), al(cx - s // 2, w - s))
        if o not in out:
            out.append(o)
        if len(out) >= k:
            break
    return out


def crops_of(arr: np.ndarray, s: int, k: int) -> np.ndarray:
    h, w = arr.shape[:2]
    if h < s or w < s:      # small originals: reflect-pad, never upscale
        arr = np.pad(arr, ((0, max(0, s - h)), (0, max(0, s - w)), (0, 0)), mode="reflect")
        h, w = arr.shape[:2]
    return np.stack([arr[y:y + s, x:x + s] for y, x in tta_boxes(h, w, s, k)])


def perturb(arr: np.ndarray, spec: str | None) -> np.ndarray:
    """Robustness grid (applied identically to both classes): 'jpeg75', 'webp80', 'resize0.5',
    'blur1.0', 'resize0.75+jpeg75' (chained with '+')."""
    if not spec:
        return arr
    from PIL import Image, ImageFilter
    for op in spec.split("+"):
        im = Image.fromarray(arr)
        if op.startswith("jpeg") or op.startswith("webp"):
            b = io.BytesIO()
            im.save(b, "JPEG" if op.startswith("jpeg") else "WEBP", quality=int(op[4:]))
            arr = np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))
        elif op.startswith("resize"):
            f = float(op[6:])
            arr = np.asarray(im.resize((max(8, round(im.width * f)), max(8, round(im.height * f))), Image.BICUBIC))
        elif op.startswith("blur"):
            arr = np.asarray(im.filter(ImageFilter.GaussianBlur(float(op[4:]))))
        else:
            raise ValueError(op)
    return arr


def recode(raw: bytes, spec: str) -> bytes:
    """A calibration copy of an image as NEW FILE BYTES: 'png' or 'jpeg96:420' / 'jpeg96:444'."""
    from PIL import Image
    arr = decode_rgb(raw)
    b = io.BytesIO()
    if spec == "png":
        Image.fromarray(arr).save(b, "PNG", compress_level=1)
    else:
        q, sub = spec[4:].split(":")
        Image.fromarray(arr).save(b, "JPEG", quality=int(q), subsampling={"444": 0, "420": 2}[sub])
    return b.getvalue()


class OriginalsDataset:
    def __init__(self, rows: pd.DataFrame, s: int, k: int, ecfg: EvalCfg, perturb_spec: str | None = None,
                 recode_spec: str | None = None) -> None:
        self.rows = rows.reset_index(drop=True)
        self.s, self.k, self.ecfg, self.pspec, self.recode = s, k, ecfg, perturb_spec, recode_spec
        self.reader = PReader()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i):
        from aigi_ingest.config import GateCfg
        from aigi_ingest.gates import decode_normalize
        r = self.rows.iloc[i]
        meta = {"i": i, "err": None, "failed": False}
        try:
            raw = self.reader.read(r["path"], r["offset"], r["size"])
            if self.recode:                     # unlike `perturb`, the condition is that of the copy
                raw = recode(raw, self.recode)
            try:
                arr, info = decode_normalize(raw, GateCfg(max_pixels=200_000_000), strict_alpha=False)
                meta.update(fmt=info.fmt, qf=info.qf, sub=info.subsampling, w=arr.shape[1], h=arr.shape[0])
            except Exception as e:  # noqa: BLE001  (undecodable by the gate: plain decode, still scored)
                arr = decode_rgb(raw)
                meta.update(fmt=None, qf=None, sub=None, w=arr.shape[1], h=arr.shape[0], err=str(e)[:80])
            meta["cond"] = condition_of(meta["fmt"], meta["qf"], meta["sub"], meta["w"], meta["h"],
                                        self.ecfg.qf_bands, self.ecfg.res_bands)
            arr = perturb(arr, self.pspec)      # conditions describe the ORIGINAL bytes
            x = crops_of(arr, self.s, self.k)
        except Exception as e:  # noqa: BLE001  one unreadable image must not kill a multi-hour run
            meta.update(fmt=None, qf=None, sub=None, w=0, h=0, cond="failed", failed=True, err=str(e)[:120])
            x = np.zeros((1, self.s, self.s, 3), np.uint8)
        return torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).contiguous(), meta


def _collate(b):
    return [x for x, _ in b], [m for _, m in b]


@torch.no_grad()
def score_originals(model: Detector, rows: pd.DataFrame, ecfg: EvalCfg, device, *, batch: int = 64,
                    workers: int = 2, amp: bool = True, perturb_spec: str | None = None,
                    recode_spec: str | None = None, log=print) -> pd.DataFrame:
    ds = OriginalsDataset(rows, model.cfg.img_size, ecfg.crops, ecfg, perturb_spec, recode_spec)
    dl = torch.utils.data.DataLoader(ds, batch_size=max(1, batch // ecfg.crops), num_workers=workers,
                                     collate_fn=_collate)
    use_amp = amp and device.type == "cuda"
    out = []
    for j, (xs, metas) in enumerate(dl):
        n = [len(x) for x in xs]
        x = torch.cat(xs).to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            lg = model(x).float().cpu().numpy()
        o = 0
        for m, k in zip(metas, n):
            v = lg[o:o + k]
            o += k
            m["score"] = float("nan") if m["failed"] else float(v.mean() if ecfg.agg == "mean" else v.max())
            m["score_c0"] = float("nan") if m["failed"] else float(v[0])
            out.append(m)
        if (j + 1) % 50 == 0:
            log(f"  scored {len(out)}/{len(ds)}")
    sc = pd.DataFrame(out).set_index("i").sort_index()
    res = rows.reset_index(drop=True).join(sc)
    res["y"] = (res["label"] == "fake").astype(int)
    return res


# ------------------------------------------------------------------ metrics

def _auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def _ap(y, s) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def metrics_at(df: pd.DataFrame, thr: float, score: str = "score") -> dict:
    y, s = df["y"].to_numpy(), df[score].to_numpy()
    pred = s > thr
    tpr = float(pred[y == 1].mean()) if (y == 1).any() else float("nan")
    fpr = float(pred[y == 0].mean()) if (y == 0).any() else float("nan")
    return {"n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()), "auc": _auc(y, s), "ap": _ap(y, s),
            "tpr": tpr, "fpr": fpr, "bacc": float(np.nanmean([tpr, 1 - fpr]))}


def per_generator(df: pd.DataFrame, thr: float, score: str = "score") -> pd.DataFrame:
    f = df[df.y == 1]
    g = f.groupby(f["gen"].fillna(f["stratum"]))[score].apply(lambda s: float((s > thr).mean()))
    return g.rename("tpr").reset_index().sort_values("tpr")


def bootstrap_ci(df: pd.DataFrame, fn, reps: int, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    r, f = df[df.y == 0], df[df.y == 1]
    vals = []
    for _ in range(reps):
        b = pd.concat([r.iloc[rng.integers(0, len(r), len(r))], f.iloc[rng.integers(0, len(f), len(f))]])
        vals.append(fn(b))
    vals = np.array(vals, dtype=float)
    return float(np.nanquantile(vals, alpha / 2)), float(np.nanquantile(vals, 1 - alpha / 2))


def fit_temperature(scores: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Platt-style a*s + b minimising NLL (b absorbs the threshold shift); returns (T=1/a, b)."""
    s = torch.tensor(scores, dtype=torch.float64)
    t = torch.tensor(y, dtype=torch.float64)
    a = torch.ones(1, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=0.5, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(a * s + b, t)
        loss.backward()
        return loss
    opt.step(closure)
    return float(1 / a.detach().clamp_min(1e-3)), float(b.detach())


def derived_mask(df: pd.DataFrame) -> pd.Series:
    """Rows that are re-saved calibration copies (`recode`), not images as collected."""
    return df["derived_cal"].eq(True) if "derived_cal" in df else pd.Series(False, index=df.index)


def zscore_by_rcal(df: pd.DataFrame, score: str = "score") -> pd.Series:
    r = df[(df.role == "rcal") & (df.y == 0)][score]
    return (df[score] - r.mean()) / (r.std() + 1e-8)


# ------------------------------------------------------------------ report

def evaluate_scores(scored: pd.DataFrame, ecfg: EvalCfg, *, report_t3: bool = False, score: str = "score") -> dict:
    """Thresholds from R-cal reals only; metrics on T2 (and T3 once). Images that could not be
    read or scored are reported and left out (never silently counted as real or fake)."""
    bad = scored[score].isna()
    n_failed = {k: int(v) for k, v in scored[bad].role.value_counts().items()}
    scored = scored[~bad]
    cal = scored[(scored.role == "rcal") & (scored.y == 0)]
    rcal, copies = cal[~derived_mask(cal)], cal[derived_mask(cal)]
    scored = scored[~derived_mask(scored)]
    rep: dict = {"n": {k: int(v) for k, v in scored.role.value_counts().items()}, "n_failed": n_failed, "eps": {}}
    roles = ["t2"] + (["t3"] if report_t3 else [])
    for eps in ecfg.eps:
        tg = conformal_threshold(rcal[score].to_numpy(), eps)
        tm = mondrian_thresholds(rcal[score].to_numpy(), rcal["cond"].to_numpy(), eps, ecfg.mondrian_min_n)
        # conditions the genuine reals do not fill: threshold from re-saved copies (approximate).
        # The pooled and global thresholds never use copies.
        derived = []
        for g, sg in copies.groupby("cond"):
            t = conformal_threshold(sg[score].dropna().to_numpy(), eps)
            if str(g) not in tm and sg[score].notna().sum() >= ecfg.mondrian_min_n and np.isfinite(t):
                tm[str(g)] = t
                derived.append(str(g))
        tm["_fallback"] = [g for g in tm["_fallback"] if g not in derived]
        e = {"derived_calibration_groups": derived, "global_threshold": tg, "mondrian_groups": {k: v for k, v in tm.items() if not k.startswith("_")},
             "mondrian_fallback": tm["_fallback"],
             "coverage_check": coverage_check(rcal[score].to_numpy(), rcal["cond"].to_numpy(), eps,
                                              ecfg.mondrian_min_n, reps=100)}
        calibrated = {k for k in tm if not k.startswith("_")}
        for role in roles:
            d = scored[scored.role == role]
            if d.empty:
                continue
            # test conditions with no own R-cal threshold (absent from R-cal, or too small): pooled, unguaranteed
            e.setdefault("unguaranteed_conditions", {})[role] = sorted(set(map(str, d["cond"])) - calibrated)
            mg = metrics_at(d, tg, score)
            fm = apply_thresholds(d[score].to_numpy(), d["cond"].to_numpy(), tm)
            fg = (d[score].to_numpy() > tg).astype(np.int8)
            cg = per_condition_fpr(d[score].to_numpy(), d["cond"].to_numpy(), d["y"].to_numpy(), fg)
            cm = per_condition_fpr(d[score].to_numpy(), d["cond"].to_numpy(), d["y"].to_numpy(), fm)
            y = d["y"].to_numpy()
            e[role] = {
                "global": mg,
                "mondrian": {"tpr": float(fm[y == 1].mean()) if (y == 1).any() else None,
                             "fpr": float(fm[y == 0].mean()) if (y == 0).any() else None},
                "worst_condition_fpr": {"global": float(cg["fpr"].max()) if cg["fpr"].notna().any() else None,
                                        "mondrian": float(cm["fpr"].max()) if cm["fpr"].notna().any() else None},
                "by_condition": cg.merge(cm, on="g", suffixes=("_global", "_mondrian")).to_dict("records"),
                "per_generator": per_generator(d, tg, score).to_dict("records"),
                "auc_ci": bootstrap_ci(d, lambda b: _auc(b["y"], b[score]), min(ecfg.bootstrap, 300)),
            }
        rep["eps"][str(eps)] = e
    t2 = scored[scored.role == "t2"]
    if t2["y"].nunique() == 2:
        T, b = fit_temperature(t2[score].to_numpy(), t2["y"].to_numpy())
        rep["temperature"] = {"T": T, "bias": b, "fit_on": "t2"}
    return rep


def markdown_report(rep: dict, title: str) -> str:
    L = [f"# {title}", ""]
    for eps, e in rep["eps"].items():
        L += [f"## Target FPR {float(eps):.0%}", "",
              f"Global threshold {e['global_threshold']:.4f}; Mondrian groups {len(e['mondrian_groups'])}, "
              f"pooled fallback for {len(e['mondrian_fallback'])}.",
              f"{len(e.get('derived_calibration_groups', []))} of the groups are calibrated on re-saved copies of "
              "R-cal reals (approximate, no formal guarantee).",
              f"Coverage check (R-cal splits): worst-condition FPR global {e['coverage_check']['global_worst']:.3f}, "
              f"Mondrian {e['coverage_check']['mondrian_worst']:.3f}.", "",
              "| set | AUC | AP | TPR | FPR | bAcc | worst-cond FPR (global) | worst-cond FPR (Mondrian) |",
              "|---|---|---|---|---|---|---|---|"]
        for role in ("t2", "t3"):
            if role in e:
                g = e[role]["global"]
                w = e[role]["worst_condition_fpr"]
                L.append(f"| {role} | {g['auc']:.4f} | {g['ap']:.4f} | {g['tpr']:.3f} | {g['fpr']:.3f} | "
                         f"{g['bacc']:.3f} | {w['global'] if w['global'] is None else round(w['global'], 3)} | "
                         f"{w['mondrian'] if w['mondrian'] is None else round(w['mondrian'], 3)} |")
        L.append("")
        for role in ("t2", "t3"):
            if role in e and e[role]["per_generator"]:
                worst = e[role]["per_generator"][:5]
                L.append(f"{role} weakest generators: " + ", ".join(f"{d[list(d)[0]]} {d['tpr']:.2f}" for d in worst))
        L.append("")
    if "temperature" in rep:
        L.append(f"Temperature (fit on T2): T={rep['temperature']['T']:.3f}, bias={rep['temperature']['bias']:.3f}")
    return "\n".join(L) + "\n"


def save_report(rep: dict, out_dir: str, title: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "eval_report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    with open(os.path.join(out_dir, "EVAL.md"), "w") as f:
        f.write(markdown_report(rep, title))

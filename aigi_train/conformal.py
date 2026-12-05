"""Real-only decision thresholds with finite-sample false-positive guarantees (contribution C3).

Split conformal (global): with n exchangeable real calibration scores, the threshold
t = s_(k), k = ceil((n + 1)(1 - eps)), gives P(score_new_real > t) <= eps.

Mondrian (condition-conditional): the same rule inside each condition g observable at test time
(JPEG quality band, chroma subsampling, resolution band). If real images of condition g are
exchangeable with test reals of condition g, FPR <= eps holds *within every condition*, not just
pooled. Groups too small for a finite threshold (n < 1/eps - 1) or below `min_n` fall back to the
pooled threshold and are reported as unguaranteed."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def conformal_threshold(real_scores: np.ndarray, eps: float) -> float:
    s = np.sort(np.asarray(real_scores, dtype=np.float64))
    n = len(s)
    if n == 0:
        return float("inf")
    k = math.ceil((n + 1) * (1 - eps))
    return float("inf") if k > n else float(s[k - 1])


def mondrian_thresholds(real_scores: np.ndarray, groups: np.ndarray, eps: float, min_n: int) -> dict:
    """Returns {"_pooled": t, "<group>": t, ...} and the set of groups that fell back."""
    real_scores, groups = np.asarray(real_scores), np.asarray(groups)
    pooled = conformal_threshold(real_scores, eps)
    out, fallback = {"_pooled": pooled}, []
    for g in np.unique(groups):
        s = real_scores[groups == g]
        t = conformal_threshold(s, eps)
        if len(s) < min_n or not np.isfinite(t):
            fallback.append(str(g))
            continue
        out[str(g)] = t
    out["_fallback"] = fallback
    return out


def apply_thresholds(scores: np.ndarray, groups: np.ndarray, thr: dict) -> np.ndarray:
    """1 = flagged as generated."""
    pooled = thr["_pooled"]
    t = np.array([thr.get(str(g), pooled) for g in groups], dtype=np.float64)
    return (np.asarray(scores) > t).astype(np.int8)


def per_condition_fpr(scores, groups, labels, flags) -> pd.DataFrame:
    df = pd.DataFrame({"g": groups, "y": labels, "f": flags, "s": scores})
    r = df[df.y == 0].groupby("g").agg(n_real=("f", "size"), fpr=("f", "mean"))
    f = df[df.y == 1].groupby("g").agg(n_fake=("f", "size"), tpr=("f", "mean"))
    return r.join(f, how="outer").reset_index()


def coverage_check(real_scores, groups, eps, min_n, reps: int = 200, seed: int = 0) -> dict:
    """Empirical check of the guarantee on calibration reals alone: random 50/50 splits,
    calibrate on one half, measure FPR on the other, per group. Mean FPR should be <= eps."""
    rng = np.random.default_rng(seed)
    real_scores, groups = np.asarray(real_scores), np.asarray(groups)
    res_g, res_m = [], []
    half_n = max(1, min_n // 2)    # halves are half as big: same groups get their own threshold as deployed
    for _ in range(reps):
        m = rng.random(len(real_scores)) < 0.5
        tg = conformal_threshold(real_scores[m], eps)
        tm = mondrian_thresholds(real_scores[m], groups[m], eps, half_n)
        fg = (real_scores[~m] > tg).astype(float)
        fm = apply_thresholds(real_scores[~m], groups[~m], tm).astype(float)
        dg = pd.Series(fg).groupby(groups[~m]).mean()
        dm = pd.Series(fm).groupby(groups[~m]).mean()
        res_g.append(dg)
        res_m.append(dm)
    g = pd.concat(res_g, axis=1).mean(axis=1)
    m = pd.concat(res_m, axis=1).mean(axis=1)
    return {"eps": eps, "split_min_n": half_n, "global_fpr_by_group": g.round(4).to_dict(), "mondrian_fpr_by_group": m.round(4).to_dict(),
            "global_worst": float(g.max()), "mondrian_worst": float(m.max())}

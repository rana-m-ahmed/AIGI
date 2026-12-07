"""NB-6: merge all source shards, resolve cross-source and train-vs-evaluation duplicates,
trim to quota with generator-balanced selection, run the dataset-level QA gates D1-D12 and
write the report. Nothing here modifies shard files; the output is a keep-list manifest."""
from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import tarfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from PIL import Image

from .hashing import PHashIndex

REQUIRED = ["sample", "shard", "item_key", "group_id", "stratum", "source", "label", "block",
            "role", "pixel_sha", "phash", "out_sha", "code_version"]


# ------------------------------------------------------------------ loading

def load_manifests(dirs: dict[str, str]) -> pd.DataFrame:
    parts = []
    for name, d in dirs.items():
        for p in sorted(glob.glob(os.path.join(d, "**", "*.manifest.parquet"), recursive=True)):
            m = pd.read_parquet(p)
            m["dataset"] = name
            m["shard_dir"] = os.path.dirname(p)
            parts.append(m)
    if not parts:
        return pd.DataFrame(columns=REQUIRED + ["dataset", "shard_dir"])
    return pd.concat(parts, ignore_index=True)


def load_drops(dirs: dict[str, str]) -> pd.DataFrame:
    parts = []
    for name, d in dirs.items():
        for p in sorted(glob.glob(os.path.join(d, "**", "*.drops.parquet"), recursive=True)):
            m = pd.read_parquet(p)
            m["dataset"] = name
            parts.append(m)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# ------------------------------------------------------------------ dedup + leakage

def global_dedup(train: pd.DataFrame, evals: pd.DataFrame, *, priority: list[str],
                 max_dist: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluation images always win. Among training groups, earlier `priority` sources win;
    ties are broken by item_key so the result is deterministic. Members of the same group
    (pair) never match each other. Returns (kept_train, dropped[group_id, reason, match])."""
    idx = PHashIndex(max_dist)
    sha_owner: dict[str, str] = {}
    def _ph(v):            # a missing phash (NaN/None) is matched by exact sha only, never crashes
        return int(v, 16) if isinstance(v, str) and v else None
    for g, sub in evals.groupby("group_id", sort=True):
        for sha, ph in zip(sub["pixel_sha"], sub["phash"]):
            if sha not in sha_owner:
                sha_owner[sha] = f"EVAL:{g}"
                if _ph(ph) is not None:
                    idx.add(_ph(ph), f"EVAL:{g}")
    order = {s: i for i, s in enumerate(priority)}
    img = (train.drop_duplicates(["group_id", "pixel_sha"])
           [["group_id", "source", "item_key", "pixel_sha", "phash"]])
    img = img.assign(_p=img["source"].map(lambda s: order.get(s, len(order))))
    drops = []
    kept_groups = set()
    for g, sub in img.sort_values(["_p", "item_key"]).groupby("group_id", sort=False):
        bad = None
        for sha, ph in zip(sub["pixel_sha"], sub["phash"]):
            o = sha_owner.get(sha)
            if o is not None and o != g:
                bad = ("leak_eval_exact" if o.startswith("EVAL:") else "dup_exact", o)
                break
            hits = [(i, d) for i, d in idx.query(_ph(ph)) if i != g] if _ph(ph) is not None else []
            if hits:
                o, d = hits[0]
                bad = ("leak_eval_near" if str(o).startswith("EVAL:") else "dup_near", f"{o}:{d}")
                break
        if bad:
            drops.append({"group_id": g, "reason": bad[0], "match": bad[1]})
            continue
        kept_groups.add(g)
        for sha, ph in zip(sub["pixel_sha"], sub["phash"]):
            if sha not in sha_owner:
                sha_owner[sha] = g
                if _ph(ph) is not None:
                    idx.add(_ph(ph), g)
    return train[train["group_id"].isin(kept_groups)], pd.DataFrame(drops, columns=["group_id", "reason", "match"])


def trim_to_quota(train: pd.DataFrame, quotas: dict[str, int]) -> tuple[pd.DataFrame, dict]:
    """Per stratum, keep `quota` groups chosen round-robin across generators (rarest first),
    in a deterministic hash order inside each generator."""
    keep, short = [], {}
    for st, sub in train.groupby("stratum", sort=True):
        q = quotas.get(st)
        groups = sub.drop_duplicates("group_id")[["group_id", "gen"]].copy()
        if q is None or len(groups) <= q:
            keep.extend(groups["group_id"])
            if q is not None and len(groups) < q:
                short[st] = {"have": int(len(groups)), "quota": int(q)}
            continue
        groups["_h"] = groups["group_id"].map(lambda g: hashlib.sha1(str(g).encode()).hexdigest())
        per = {g: list(s.sort_values("_h")["group_id"]) for g, s in groups.fillna({"gen": "?"}).groupby("gen")}
        order = sorted(per, key=lambda g: (len(per[g]), str(g)))
        taken, ptr = [], {g: 0 for g in order}
        while len(taken) < q:
            progressed = False
            for g in order:
                if ptr[g] < len(per[g]) and len(taken) < q:
                    taken.append(per[g][ptr[g]])
                    ptr[g] += 1
                    progressed = True
            if not progressed:
                break
        keep.extend(taken)
    return train[train["group_id"].isin(set(keep))], short


def match_history(train: pd.DataFrame, qf_edges: list) -> tuple[pd.DataFrame, list[str], dict]:
    """Trim so that, per block, real and fake single images have the SAME compression history
    (no JPEG / QF bin, 4:2:0 or not): each bin keeps min(n_real, n_fake) groups per class, chosen
    like trim_to_quota (generator round-robin, hash order). Class-aware by design: NB-0 draws the
    fakes' JPEG from a small survey of reals, and the reals actually delivered can differ.
    Pairs, gen-input rows and blocks without single images of both classes are not touched.
    Returns (kept_train, dropped group_ids, report)."""
    single = train["member"].fillna("single") == "single" if "member" in train else pd.Series(True, train.index)
    img = train[single & (train["role"] != "gen-input")].drop_duplicates("group_id")
    img = img[img["block"].map(img.groupby("block")["label"].nunique()) == 2]
    if not len(img):
        return train, [], {}
    h = _jpeg_history(img)
    qbin = np.where(h["has_jpeg"], np.searchsorted(np.asarray(qf_edges), h["qf"].fillna(0), side="left"), -1)
    key = [f"{b}|{q}|{int(s == 2)}" for b, q, s in zip(img["block"], qbin, h["sub"])]
    img = img.assign(_bin=key)
    n = img.groupby(["_bin", "label"]).size().unstack(fill_value=0).min(axis=1)
    cells = img.assign(stratum=[f"{k}|{lab}" for k, lab in zip(img["_bin"], img["label"])])
    kept, _ = trim_to_quota(cells, {f"{k}|{lab}": int(v) for k, v in n.items() for lab in ("real", "fake")})
    dropped = sorted(set(img["group_id"]) - set(kept["group_id"]))
    after = img[~img["group_id"].isin(set(dropped))]
    rep = {b: {"before": {k: int(v) for k, v in sub_["label"].value_counts().items()},
               "after": {k: int(v) for k, v in after[after["block"] == b]["label"].value_counts().items()},
               "dropped_by_stratum": {k: int(v) for k, v in
                                      sub_[sub_["group_id"].isin(set(dropped))]["stratum"].value_counts().items()}}
           for b, sub_ in img.groupby("block")}
    return train[~train["group_id"].isin(set(dropped))], dropped, rep


# ------------------------------------------------------------------ probe features

def _ycbcr(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float32)
    y = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    cb = 128 - 0.168736 * a[..., 0] - 0.331264 * a[..., 1] + 0.5 * a[..., 2]
    cr = 128 + 0.5 * a[..., 0] - 0.418688 * a[..., 1] - 0.081312 * a[..., 2]
    return np.stack([y, cb, cr], -1)


def _phase_profile(ch: np.ndarray, period: int) -> np.ndarray:
    dh = np.abs(np.diff(ch, axis=1)).mean(axis=0)
    dv = np.abs(np.diff(ch, axis=0)).mean(axis=1)
    ph = np.array([dh[i::period].mean() for i in range(period)])
    pv = np.array([dv[i::period].mean() for i in range(period)])
    eps = 1e-6
    return np.concatenate([ph / (ph.mean() + eps), pv / (pv.mean() + eps)])


def features(arr: np.ndarray, nbytes: int) -> dict[str, np.ndarray]:
    ycc = _ycbcr(arr)
    y = ycc[..., 0]
    f_comp = np.concatenate([_phase_profile(y, 8), _phase_profile(y, 4),
                             _phase_profile(ycc[..., 1], 2), _phase_profile(ycc[..., 2], 2)])
    lap = 4 * y[1:-1, 1:-1] - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:]
    hp = y[1:, 1:] - y[:-1, 1:] - y[1:, :-1] + y[:-1, :-1]
    f_scale = np.array([np.log1p(lap.var()), np.log1p(np.median(np.abs(hp)) * 1.4826)])
    a = arr.astype(np.float32)
    mx, mn = a.max(-1), a.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    f_stats = np.array([y.mean(), y.std(), sat.mean(), np.log(nbytes)])
    return {"comp": f_comp, "scale": f_scale, "stats": f_stats}


def probe_accuracy(X: np.ndarray, y: np.ndarray, seed: int = 0) -> float:
    """5-fold CV accuracy of a standardised logistic regression on a class-balanced sample."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    i0, i1 = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    n = min(len(i0), len(i1))
    if n < 50:
        return float("nan")
    sel = np.concatenate([rng.choice(i0, n, replace=False), rng.choice(i1, n, replace=False)])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return float(cross_val_score(clf, X[sel], y[sel], cv=cv, scoring="accuracy").mean())


def read_samples(rows: pd.DataFrame) -> dict[str, bytes]:
    """Read selected tar members; one pass per shard."""
    out: dict[str, bytes] = {}
    for (shard_dir, shard), sub in rows.groupby(["shard_dir", "shard"]):
        want = set(sub["sample"])
        with tarfile.open(os.path.join(shard_dir, shard)) as t:
            for m in t:
                if m.name in want:
                    out[m.name] = t.extractfile(m).read()
    return out


def compute_features(rows: pd.DataFrame) -> pd.DataFrame:
    data = read_samples(rows)
    recs = []
    for r in rows.itertuples(index=False):
        b = data.get(getattr(r, "sample"))
        if b is None:
            continue
        with Image.open(io.BytesIO(b)) as im:
            arr = np.asarray(im.convert("RGB"))
        f = features(arr, len(b))
        recs.append({"sample": r.sample, **{k: v for k, v in f.items()}})
    return pd.DataFrame(recs)


# ------------------------------------------------------------------ gates

@dataclass
class Gate:
    name: str
    passed: bool | None          # None = report-only
    blocking: bool
    detail: dict = field(default_factory=dict)


def _jpeg_history(df: pd.DataFrame) -> pd.DataFrame:
    """Effective JPEG history per crop: (has_jpeg, qf, subsampling).
    single crops: matched QF if applied, else the source's own JPEG QF;
    pair members: real -> the real's own QF; fake -> applied QF if any, else its own QF."""
    def num(col):
        return pd.to_numeric(df[col], errors="coerce") if col in df else pd.Series(np.nan, index=df.index)
    member = df["member"] if "member" in df else pd.Series("single", index=df.index)
    own_q = num("qf").where(member == "single", np.nan)
    own_s = num("subsampling").where(member == "single", np.nan)
    own_q = own_q.where(member != "real", num("real_qf")).where(member != "fake", num("fake_qf"))
    own_s = own_s.where(member != "real", num("real_subsampling")).where(member != "fake", num("fake_subsampling"))
    app_q = num("applied_qf").where(member != "real", np.nan)
    app_s = num("applied_sub").where(member != "real", np.nan)
    q = app_q.where(app_q.notna(), own_q)
    sub = app_s.where(app_q.notna(), own_s)
    return pd.DataFrame({"has_jpeg": q.notna(), "qf": q, "sub": sub}, index=df.index)


def history_gates(main: pd.DataFrame, dda_p: float = 1.0) -> list[Gate]:
    """D3 + D4 (blocking): what was DONE to each class, per block, from manifest metadata only.
    `main` = non-control crop rows. A block holding one class only FAILS (never a silent pass)."""
    gates: list[Gate] = []
    # ---- D3: compression history (single crops in blocks B/C; pairs use paired QF by design)
    hist = _jpeg_history(main)
    d3, ok3 = {}, True
    for b in sorted(main["block"].unique()):
        sel = main["block"] == b
        r, f = hist[sel & (main["label"] == "real")], hist[sel & (main["label"] == "fake")]
        if (len(r) == 0) != (len(f) == 0):          # a block with one class only cannot be compared:
            d3[b] = {"error": f"one class missing (real {len(r)}, fake {len(f)})", "ok": False}
            ok3 = False                              # never a silent pass
            continue
        if len(r) < 20 or len(f) < 20:
            continue
        share = (float(r.has_jpeg.mean()), float(f.has_jpeg.mean()))
        qmed = (float(r.qf.median()), float(f.qf.median()))
        s420 = (float((r["sub"] == 2).mean()), float((f["sub"] == 2).mean()))
        ok = (abs(share[0] - share[1]) <= 0.05 and (np.isnan(qmed[0]) or abs(qmed[0] - qmed[1]) <= 3)
              and abs(s420[0] - s420[1]) <= 0.10)
        report_only = b == "A" and dda_p < 1.0
        d3[b] = {"jpeg_share_real_fake": share, "qf_median_real_fake": qmed,
                 "subsampling420_share_real_fake": s420, "ok": ok, "report_only": report_only}
        ok3 &= ok or report_only
    gates.append(Gate("D3 compression history", ok3, True,
                      {"blocks": d3, "rule": "JPEG share within 5 pts, median QF within 3, 4:2:0 share within 10 pts",
                       "note": "Block A pairs use the DDA paired-QF rule (p<1 by design) and are report-only"
                       if dda_p < 1.0 else ""}))

    # ---- D4: scaling applied per class
    sf = pd.to_numeric(main.get("scale_factor", 1.0), errors="coerce").fillna(1.0)
    d4, ok4, warn4 = {}, True, False
    for b in sorted(main["block"].unique()):
        sel = main["block"] == b
        r, f = sf[sel & (main["label"] == "real")], sf[sel & (main["label"] == "fake")]
        if (len(r) == 0) != (len(f) == 0):
            d4[b] = {"error": f"one class missing (real {len(r)}, fake {len(f)})"}
            ok4 = False
            continue
        if len(r) < 20 or len(f) < 20:
            continue
        diff = abs(float((r < 0.999).mean()) - float((f < 0.999).mean()))
        d4[b] = {"downscaled_share_real_fake": (round(float((r < 0.999).mean()), 3), round(float((f < 0.999).mean()), 3)),
                 "mean_log_scale_real_fake": (round(float(np.log(r).mean()), 3), round(float(np.log(f).mean()), 3))}
        ok4 &= diff <= 0.25
        warn4 |= diff > 0.10
    gates.append(Gate("D4 scaling applied", ok4, True,
                      {"blocks": d4, "rule": "downscaled-share difference <= 0.25 (warning above 0.10)",
                       "warning": warn4}))

    return gates


def run_probes(train: pd.DataFrame, *, per_block: int = 6000, seed: int = 0,
               dda_p: float = 1.0) -> list[Gate]:
    """D3 (compression history, blocking) and D4 (scaling, blocking) compare what was DONE to
    each class, which is exact and not confounded with genuine generator traces. D3b/D4b/D5
    are pixel-level linear probes: diagnostic only, because genuine fingerprints (e.g. a
    latent decoder's 8-px upsampling grid, generator smoothness) also move them."""
    gates: list[Gate] = []
    rng = np.random.default_rng(seed)
    crops = train[train["sample"].str.contains(r"\.c\d+(?:\.(?:real|fake))?\.webp$", regex=True)]
    if crops.empty:
        return [Gate("D3-D5", False, True, {"error": "no crops to probe"})]
    is_ctl_all = crops["control"].astype(str).isin(["True", "true", "1"])
    main = crops[~is_ctl_all]

    gates.extend(history_gates(main, dda_p))

    # ---- pixel probes (diagnostic)
    sample_rows = []
    for blk, sub in crops.groupby("block"):
        for lab in ("real", "fake"):
            s = sub[(sub["label"] == lab) & ~is_ctl_all.loc[sub.index]]
            if len(s):
                sample_rows.append(s.iloc[rng.choice(len(s), min(per_block, len(s)), replace=False)])
        ctl = sub[is_ctl_all.loc[sub.index]]
        if len(ctl):
            sample_rows.append(ctl)
    rows = pd.concat(sample_rows).drop_duplicates("sample")
    feats = compute_features(rows).merge(rows, on="sample")
    feats["y"] = (feats["label"] == "fake").astype(int)
    is_ctl = feats["control"].astype(str).isin(["True", "true", "1"])

    def acc(mask, key):
        sub = feats[mask & ~is_ctl]
        if len(sub) < 100:
            return float("nan")
        return probe_accuracy(np.stack(sub[key].to_list()), sub["y"].to_numpy(), seed)

    blocks = sorted(feats["block"].unique())
    d3b = {b: acc(feats["block"] == b, "comp") for b in blocks}
    gates.append(Gate("D3b compression pixel probe", None, False,
                      {"acc": d3b, "warn_above": 0.65, "warning": any(v == v and v > 0.65 for v in d3b.values()),
                       "note": "high values with D3 passing usually mean genuine generator grids, not format"}))
    d4b = {b: acc(feats["block"] == b, "scale") for b in blocks}
    gates.append(Gate("D4b sharpness/noise probe", None, False, {"acc": d4b}))
    d5 = {b: acc(feats["block"] == b, "stats") for b in blocks}
    ctl = feats[is_ctl]
    ctl_acc = (probe_accuracy(np.stack(ctl["stats"].to_list()), ctl["y"].to_numpy(), seed)
               if len(ctl) >= 100 else float("nan"))
    sel_acc = acc(pd.Series(True, index=feats.index), "stats")
    warn5 = any(v == v and v > 0.65 for v in d5.values()) or (ctl_acc == ctl_acc and sel_acc - ctl_acc > 0.03)
    gates.append(Gate("D5 simple pixel statistics", None, False,
                      {"acc": d5, "texture_selected": sel_acc, "random_control": ctl_acc,
                       "warn_above": 0.65, "warning": warn5}))
    return gates


def contact_sheet(rows: pd.DataFrame, path: str, n: int = 100, thumb: int = 96, seed: int = 0) -> None:
    if rows.empty:
        return
    rng = np.random.default_rng(seed)
    pick = rows.iloc[rng.choice(len(rows), min(n, len(rows)), replace=False)]
    data = read_samples(pick)
    k = int(np.ceil(np.sqrt(len(pick))))
    sheet = Image.new("RGB", (k * thumb, k * thumb), (255, 255, 255))
    for i, s in enumerate(pick["sample"]):
        if s in data:
            with Image.open(io.BytesIO(data[s])) as im:
                sheet.paste(im.convert("RGB").resize((thumb, thumb)), ((i % k) * thumb, (i // k) * thumb))
    sheet.save(path)


def verify_integrity(rows: pd.DataFrame, sample_frac: float = 1.0, seed: int = 0) -> Gate:
    missing_cols = [c for c in REQUIRED if c not in rows.columns]
    nulls = {c: int(rows[c].isna().sum()) for c in REQUIRED if c in rows.columns and rows[c].isna().any()}
    dup = rows["sample"][rows["sample"].duplicated()].unique().tolist() if "sample" in rows else []
    chk = rows if sample_frac >= 1 else rows.sample(frac=sample_frac, random_state=seed)
    data = read_samples(chk) if len(chk) else {}
    bad = [s for s, h in zip(chk["sample"], chk["out_sha"])
           if s not in data or hashlib.sha256(data[s]).hexdigest() != h]
    ok = not missing_cols and not nulls and not bad and not dup
    return Gate("D11 manifest integrity", ok, True,
                {"missing_cols": missing_cols, "nulls": nulls, "duplicate_samples": dup[:20],
                 "n_duplicate_samples": len(dup), "checked": int(len(chk)),
                 "bad": bad[:20], "n_bad": len(bad)})


def pairs_intact(train: pd.DataFrame) -> Gate:
    p = train[train["member"].isin(["real", "fake"])]
    bad = []
    for g, sub in p.groupby("group_id"):
        boxes = sub.groupby("member")["crop_box"].apply(lambda s: sorted(map(str, s)))
        if set(boxes.index) != {"real", "fake"} or boxes["real"] != boxes["fake"]:
            bad.append(g)
    return Gate("D9 pairs intact", not bad, True, {"pairs": int(p["group_id"].nunique()),
                                                   "broken": bad[:20], "n_broken": len(bad)})


def write_report(path: str, gates: list[Gate], extra: dict) -> None:
    lines = ["# Data-quality report", ""]
    lines.append("| Gate | Result | Blocking |")
    lines.append("| --- | --- | --- |")
    for g in gates:
        res = "report" if g.passed is None else ("PASS" if g.passed else "FAIL")
        lines.append(f"| {g.name} | {res} | {'yes' if g.blocking else 'no'} |")
    lines.append("")
    for g in gates:
        lines.append(f"## {g.name}")
        lines.append("```json")
        lines.append(json.dumps(g.detail, indent=1, default=str)[:20000])
        lines.append("```")
    lines.append("## Summary")
    lines.append("```json")
    lines.append(json.dumps(extra, indent=1, default=str)[:50000])
    lines.append("```")
    with open(path, "w") as f:
        f.write("\n".join(lines))

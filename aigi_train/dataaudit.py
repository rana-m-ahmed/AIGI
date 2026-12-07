"""Final data audit before training (NB-7b), over the exact crops NB-8 will read (Part 1 + NB-7).

1. every crop is measured; broken ones (pure static, flat) are listed for exclusion by a rule that
   reads PIXELS ONLY, and the whole group goes (all crops, both pair members);
2. composition: what the sampler will really feed the model (share of images, repeats per image);
3. linear pixel probes on crops drawn by the sampler, before and after augmentation;
4. evaluation fairness from metadata: calibration coverage per condition, metadata-only separability,
   size of the condition-matched subsets.

Outputs: audit_exclude.parquet (read by NB-8), audit.json, AUDIT.md, two contact sheets."""
from __future__ import annotations

import io
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

from .config import TrainConfig
from .data import attach_paths, augment, condition_of, decode_rgb, h64, training_rows, unit_table
from .tario import PReader

_READER: PReader | None = None


def pixel_stats(arr: np.ndarray) -> tuple[float, float]:
    """(neighbour correlation, std) of the luma. Natural and generated pictures are strongly
    correlated between adjacent pixels; static from a failed generation or a broken file is not.
    A flat crop has std ~0 (correlation reported as 1: it is judged by std)."""
    y = arr[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    y = y - y.mean()
    var = float((y * y).mean())
    if var < 1e-6:
        return 1.0, 0.0
    c = 0.5 * float((y[:, 1:] * y[:, :-1]).mean() + (y[1:] * y[:-1]).mean())
    return c / var, var ** 0.5


def _stat_one(job) -> tuple[float, float]:
    global _READER
    if _READER is None:
        _READER = PReader()
    return pixel_stats(decode_rgb(_READER.read(*job)))


def crop_stats(rows: pd.DataFrame, workers: int, log=print) -> pd.DataFrame:
    jobs = list(zip(rows["path"], rows["offset"], rows["size"]))
    if workers > 1:
        with Pool(workers) as pool:
            out = pool.map(_stat_one, jobs, chunksize=256)
    else:
        out = [_stat_one(j) for j in jobs]
    log(f"measured {len(out):,} crops")
    return rows.assign(corr=[c for c, _ in out], std=[s for _, s in out])


def broken_groups(stats: pd.DataFrame, static_corr: float, flat_std: float) -> pd.DataFrame:
    """group_id + reason for every group with at least one broken crop. Never looks at the label."""
    reason = np.where(stats["std"] < flat_std, "flat",
                      np.where(stats["corr"] < static_corr, "static", ""))
    bad = stats.assign(reason=reason)
    bad = bad[bad["reason"] != ""]
    return bad.drop_duplicates("group_id")[["group_id", "reason"]].reset_index(drop=True)


def composition(rows: pd.DataFrame, cfg: TrainConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(units with their sampling probability, table per block/kind/source: images, share of the
    images seen in training, mean times each image is seen over optim.total_images)."""
    u = unit_table(rows, cfg.data)
    first = rows.loc[[m[0] for m in u["members"]]]
    u["source"] = first["source"].to_numpy()
    img = u["p"] * u["n_img"]
    share = img / img.sum()
    t = u.assign(share=share).groupby(["block", "kind", "source"]).agg(images=("n_img", "sum"), share=("share", "sum"))
    t["repeats"] = t["share"] * cfg.optim.total_images / t["images"]
    return u, t.reset_index()


def pixel_probes(rows: pd.DataFrame, units: pd.DataFrame, cfg: TrainConfig, log=print) -> dict:
    """Linear probes (compression / sharpness-noise / simple statistics) on crops drawn like the
    sampler draws them, as stored and after the training augmentation. 0.5 = no cheap cue."""
    from aigi_ingest import merge

    reader = PReader()
    rng = np.random.default_rng(cfg.data.seed)
    out: dict = {}
    for blk, sub in units.groupby("block"):
        p = sub["p"].to_numpy() / sub["p"].sum()
        pick = rng.choice(len(sub), size=min(cfg.audit.probe_units, len(sub)), replace=False, p=p)
        feats: dict = {(k, s): [] for k in ("comp", "scale", "stats") for s in ("stored", "augmented")}
        y = []
        for i in pick:
            members = sub["members"].iloc[int(i)]
            seed = h64(cfg.data.seed, "audit", sub["unit"].iloc[int(i)])
            for m in members:
                r = rows.loc[m]
                raw = reader.read(r["path"], r["offset"], r["size"])
                arr = decode_rgb(raw)
                for name, a in (("stored", arr), ("augmented", augment(arr, seed, cfg.data))):
                    f = merge.features(a, len(raw))
                    for k in ("comp", "scale", "stats"):
                        feats[(k, name)].append(f[k])
                y.append(int(r["y"]))
        y = np.asarray(y)
        out[blk] = {f"{k}_{s}": round(float(merge.probe_accuracy(np.stack(v), y, cfg.data.seed)), 3)
                    for (k, s), v in feats.items()}
        log(f"  probes block {blk}: {out[blk]}")
    return out


def eval_fairness(ev: pd.DataFrame, cfg: TrainConfig) -> dict:
    """From eval_manifest metadata only (what NB-9 observes at test time)."""
    from . import features

    e = ev.drop_duplicates("group_id").copy()
    num = lambda c: pd.to_numeric(e[c], errors="coerce")  # noqa: E731
    e["w"], e["h"], e["sub"], e["size"], e["qf"] = (num("orig_w"), num("orig_h"), num("subsampling"),
                                                    num("bytes_len"), num("qf"))
    e["cond"] = [condition_of(f, q, s, w, h, cfg.eval.qf_bands, cfg.eval.res_bands)
                 for f, q, s, w, h in zip(e["fmt"], e["qf"], e["sub"], e["w"].fillna(1), e["h"].fillna(1))]
    cal = e[e["role"] == "rcal"]["cond"].value_counts()
    cov = {}
    for role, g in e[e["role"] != "rcal"].groupby("role"):
        has = g["cond"].map(lambda k: cal.get(k, 0) >= cfg.eval.mondrian_min_n)
        cov[role] = {"calibrated_share": round(float(has.mean()), 3),
                     "uncalibrated_top": g[~has]["cond"].value_counts().head(6).to_dict()}
    audit = features.nuisance_audit(e[e["role"] != "rcal"])
    matched = {}
    t = e[e["role"] != "rcal"]
    name = t["role"] + ":" + t["stratum"].str.split("-").str[-1].replace(features.SET_ALIASES)
    for k, g in t.groupby(name):
        r, f = g[g["label"] == "real"]["cond"].value_counts(), g[g["label"] == "fake"]["cond"].value_counts()
        matched[k] = int(sum(min(r.get(c, 0), f.get(c, 0)) for c in set(r.index) | set(f.index)))
    return {"calibration": cov, "matched_per_class": matched,
            "metadata_only": audit[["source", "n_real", "n_fake", "meta_bacc", "top_feature"]].round(3)
            .to_dict("records") if len(audit) else []}


def _sheet(rows: pd.DataFrame, path: str, n: int = 100, thumb: int = 128) -> None:
    if not len(rows):
        return
    reader = PReader()
    rows = rows.head(n)
    cols = 10
    im = Image.new("RGB", (cols * thumb, ((len(rows) - 1) // cols + 1) * thumb), "white")
    for i, r in enumerate(rows.itertuples(index=False)):
        tile = Image.open(io.BytesIO(reader.read(r.path, r.offset, r.size))).convert("RGB")
        im.paste(tile.crop((0, 0, thumb, thumb)), ((i % cols) * thumb, (i // cols) * thumb))   # native pixels
    im.save(path)


def _table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n| " + " | ".join("---" for _ in df.columns) + " |\n"
    return head + "".join("| " + " | ".join(str(v) for v in r) + " |\n" for r in df.itertuples(index=False))


def run_audit(index: list[str], eval_manifest: str, roots: dict | None, out_dir: str, *,
              overrides: dict | None = None, log=print) -> dict:
    from .config import apply_overrides

    cfg = TrainConfig()
    if overrides:
        apply_overrides(cfg, overrides)
    os.makedirs(out_dir, exist_ok=True)
    idx = pd.concat([pd.read_parquet(p) for p in index], ignore_index=True)
    rows = training_rows(idx, cfg.data.blocks)
    rows = attach_paths(rows, roots or {}, os.path.join(out_dir, "offsets.parquet"), log=log)
    log(f"training crops: {len(rows):,}, blocks {rows['block'].value_counts().to_dict()}")
    stats = crop_stats(rows, cfg.audit.workers, log=log)
    bad = broken_groups(stats, cfg.audit.static_corr, cfg.audit.flat_std)
    bad.to_parquet(os.path.join(out_dir, "audit_exclude.parquet"), index=False)
    hit = stats[stats["group_id"].isin(set(bad["group_id"]))]
    by = hit.drop_duplicates("group_id").groupby(["source", "label"]).size()
    by_gen = hit.drop_duplicates("group_id").groupby(["source", "gen"]).size().sort_values(ascending=False).head(12)
    log(f"broken groups excluded: {len(bad)} {bad['reason'].value_counts().to_dict()}")
    # the two sheets that verify the threshold: what goes, and the closest crops that stay
    _sheet(stats[stats["group_id"].isin(set(bad["group_id"])) & (stats["corr"] < cfg.audit.static_corr)]
           .sort_values("corr"), os.path.join(out_dir, "excluded.png"))
    kept = stats[~stats["group_id"].isin(set(bad["group_id"]))]
    _sheet(kept.sort_values("corr"), os.path.join(out_dir, "kept_lowest_correlation.png"))
    kept = kept.drop(columns=["corr", "std"]).reset_index(drop=True)      # unit members are positions
    units, comp = composition(kept, cfg)
    log("sampler composition:\n" + comp.round(3).to_string(index=False))
    probes = pixel_probes(kept, units, cfg, log=log)
    ev = eval_fairness(pd.read_parquet(eval_manifest), cfg)
    warn = [f"block {b}: {k} = {v}" for b, d in probes.items() for k, v in d.items()
            if k.endswith("augmented") and v > cfg.audit.probe_warn]
    warn += [f"{r}: only {d['calibrated_share']:.0%} of test images have own-condition calibration"
             for r, d in ev["calibration"].items() if d["calibrated_share"] < cfg.audit.min_calibrated]
    warn += [f"{r['source']}: metadata alone separates the classes ({r['meta_bacc']:.2f})"
             for r in ev["metadata_only"] if r["meta_bacc"] == r["meta_bacc"] and r["meta_bacc"] > cfg.audit.meta_warn]
    res = {"crops": int(len(rows)), "excluded_groups": int(len(bad)),
           "excluded_by_source_label": {f"{s}/{l}": int(v) for (s, l), v in by.items()},
           "excluded_top_generators": {f"{s}/{g}": int(v) for (s, g), v in by_gen.items()},
           "crops_after": int(len(kept)), "composition": comp.round(4).to_dict("records"),
           "pixel_probes": probes, "eval": ev, "warnings": warn}
    with open(os.path.join(out_dir, "audit.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    with open(os.path.join(out_dir, "AUDIT.md"), "w") as f:
        f.write("# Final data audit\n\n## Warnings\n" + "".join(f"- {w}\n" for w in warn or ["none"]))
        f.write(f"\n## Excluded as broken\n{res['excluded_groups']} groups: {res['excluded_by_source_label']}\n"
                f"Top generators: {res['excluded_top_generators']}\n")
        f.write("\n## What the model will see\n" + _table(comp.round(3)))
        f.write("\n## Pixel probes (0.5 = no cue)\n" + _table(
            pd.DataFrame([{"block": b, **d} for b, d in probes.items()])))
        f.write("\n## Evaluation fairness\n```json\n" + json.dumps(ev, indent=1, default=str) + "\n```\n")
    return res

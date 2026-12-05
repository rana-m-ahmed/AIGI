"""Experiments E1/E2 and shortcut-controlled evaluation (contributions C1, C4).

E1 `nuisance_audit`: how well do metadata-only features (format, JPEG QF, subsampling, size,
bytes per pixel) separate real from fake in a set? Chance (~0.5) = no format/size shortcut.
Run on every evaluation source; Chameleon's width shortcut shows up here as ~1.0.

E2 `bias_injection_probe`: frozen-backbone features of the SAME nuisance-null crops, with a
nuisance injected into one class only (the usual dataset bias, made controllable). A probe
trained on the biased version is tested on aligned, clean and flipped versions; the gap
aligned - flipped measures how much the detector bought the shortcut.
NOTE: `inject_bias` is label-dependent ON PURPOSE and exists only for this control arm; it is
never used by the training data path (aigi_train.data)."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import torch
from PIL import Image

SET_ALIASES = {"laion": "openfake"}     # T2-real-laion is the real half of the OpenFake T2 set
META_COLS = ["is_jpeg", "qf", "sub", "log_w", "log_h", "aspect", "bpp", "is_png", "is_webp"]


# ------------------------------------------------------------------ E1

def meta_features(df: pd.DataFrame) -> np.ndarray:
    fmt = df["fmt"].fillna("?").str.upper()
    w = pd.to_numeric(df["w"], errors="coerce").fillna(1).clip(lower=1)
    h = pd.to_numeric(df["h"], errors="coerce").fillna(1).clip(lower=1)
    nb = pd.to_numeric(df.get("size", pd.Series(1, index=df.index)), errors="coerce").fillna(1)
    X = np.stack([fmt.isin(["JPEG", "MPO"]).astype(float),
                  pd.to_numeric(df["qf"], errors="coerce").fillna(101).to_numpy(),
                  pd.to_numeric(df["sub"], errors="coerce").fillna(-1).to_numpy(),
                  np.log(w), np.log(h), np.log(w / h), np.log(nb * 8 / (w * h)),
                  (fmt == "PNG").astype(float), (fmt == "WEBP").astype(float)], 1)
    return X.astype(np.float64)


def _cv_acc(X: np.ndarray, y: np.ndarray, seed: int = 0, model: str = "tree") -> float:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if len(np.unique(y)) < 2 or min(np.bincount(y)) < 5:
        return float("nan")
    clf = (HistGradientBoostingClassifier(max_iter=100, random_state=seed) if model == "tree"
           else make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)))
    cv = StratifiedKFold(n_splits=min(5, int(min(np.bincount(y)))), shuffle=True, random_state=seed)
    # balanced accuracy: an unbalanced source must not look "biased" just from its class ratio
    return float(cross_val_score(clf, X, y, cv=cv, scoring="balanced_accuracy").mean())


def nuisance_audit(scored: pd.DataFrame, by: str = "stratum_src") -> pd.DataFrame:
    """scored: rows with label + fmt/qf/sub/w/h (+size). Per source with both classes:
    metadata-only balanced accuracy and the single most separating fact."""
    d = scored.copy()
    d["y"] = (d["label"] == "fake").astype(int)
    if by == "stratum_src":
        # a test SET = role + source; OpenFake's reals are stored as "laion" but belong with its fakes
        src = d["stratum"].str.split("-").str[-1].replace(SET_ALIASES)
        d[by] = (d["role"].astype(str) + ":" + src) if "role" in d else src
        if "role" in d:              # pooled per role too: shortcuts that only appear across sources
            d = pd.concat([d, d.assign(**{by: d["role"].astype(str) + ":ALL"})], ignore_index=True)
    out = []
    for src, sub in d.groupby(by):
        if sub["y"].nunique() < 2:
            continue
        X = meta_features(sub)
        y = sub["y"].to_numpy()
        accs = {c: _cv_acc(X[:, [i]], y) for i, c in enumerate(META_COLS)}
        top = max(accs, key=lambda k: -1 if accs[k] != accs[k] else accs[k])
        out.append({"source": src, "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
                    "meta_bacc": _cv_acc(X, y), "top_feature": top, "top_feature_bacc": accs[top],
                    "jpeg_share_real_fake": (float(X[y == 0, 0].mean()), float(X[y == 1, 0].mean())),
                    "median_short_side_real_fake": (float(np.median(np.minimum(np.exp(X[y == 0, 3]), np.exp(X[y == 0, 4])))),
                                                    float(np.median(np.minimum(np.exp(X[y == 1, 3]), np.exp(X[y == 1, 4])))))})
    return pd.DataFrame(out).sort_values("meta_bacc", ascending=False) if out else pd.DataFrame()


def matched_subset(df: pd.DataFrame, by: str = "cond", seed: int = 0) -> pd.DataFrame:
    """Coarsened exact matching: within each condition keep min(n_real, n_fake) of each class.
    Metrics on this subset cannot be earned from condition (format/quality/size band) alone."""
    rng = np.random.default_rng(seed)
    parts = []
    for _, g in df.groupby(by):
        r, f = g[g.y == 0], g[g.y == 1]
        k = min(len(r), len(f))
        if k:
            parts += [r.iloc[rng.choice(len(r), k, replace=False)], f.iloc[rng.choice(len(f), k, replace=False)]]
    return pd.concat(parts) if parts else df.iloc[:0]


# ------------------------------------------------------------------ E2

def inject_bias(arr: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Apply one nuisance (the caller decides which class gets it)."""
    if kind == "none":
        return arr
    im = Image.fromarray(arr)
    if kind == "jpeg":
        b = io.BytesIO()
        im.save(b, "JPEG", quality=int(rng.integers(75, 96)), subsampling=2)
        return np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))
    if kind == "resample":
        h, w = arr.shape[:2]
        f = rng.uniform(0.5, 0.9)
        return np.asarray(im.resize((int(w * f), int(h * f)), Image.BICUBIC).resize((w, h), Image.BICUBIC))
    raise ValueError(kind)


@torch.no_grad()
def extract(model, arrs: list[np.ndarray], dev, batch: int = 64) -> np.ndarray:
    """Pooled frozen features per selected layer: [CLS, mean(patch)] concatenated."""
    model.eval()
    out = []
    for i in range(0, len(arrs), batch):
        x = torch.from_numpy(np.stack(arrs[i:i + batch])).permute(0, 3, 1, 2).to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            toks = model.tokens(x)
        npre = model.backbone.num_prefix_tokens
        f = [torch.cat([t[:, 0], t[:, npre:].mean(1)], -1).float() for t in toks]
        out.append(torch.cat(f, -1).cpu().numpy().astype(np.float16))
    return np.concatenate(out) if out else np.zeros((0, 1), np.float16)


def group_split(n: int, test_frac: float, seed: int, groups=None) -> np.ndarray:
    """Test mask. With groups (group_id per crop) whole images go to one side: several crops of
    one image on both sides would inflate every probe accuracy."""
    if groups is None:
        return np.random.default_rng(seed).random(n) < test_frac
    import hashlib
    u = np.array([int.from_bytes(hashlib.blake2b(f"{seed}|{g}".encode(), digest_size=8).digest(), "little") / 2.0 ** 64
                  for g in groups])
    return u < test_frac


def bias_injection_probe(model, arrs: list[np.ndarray], y: np.ndarray, dev, kinds=("jpeg", "resample"),
                         seed: int = 0, test_frac: float = 0.3, groups=None) -> pd.DataFrame:
    """For each nuisance: train a linear probe on (reals biased) features; test on aligned
    (reals biased), clean (nobody biased) and flipped (fakes biased) held-out crops. Also the
    nuisance-null baseline (train clean, test the same three)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    te = group_split(len(y), test_frac, seed, groups)
    clean = extract(model, arrs, dev).astype(np.float32)
    rows = []
    for kind in kinds:
        r = np.random.default_rng([seed, len(kind), sum(map(ord, kind))])
        real_b = extract(model, [inject_bias(a, kind, r) if yy == 0 else a for a, yy in zip(arrs, y)], dev).astype(np.float32)
        fake_b = extract(model, [inject_bias(a, kind, r) if yy == 1 else a for a, yy in zip(arrs, y)], dev).astype(np.float32)
        tests = {"aligned": real_b, "clean": clean, "flipped": fake_b}
        for train_name, Xtr in (("biased", real_b), ("null", clean)):
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
            clf.fit(Xtr[~te], y[~te])
            rec = {"nuisance": kind, "train": train_name}
            for tn, Xte in tests.items():
                p = clf.predict(Xte[te])
                rec[f"bacc_{tn}"] = float(np.mean([(p[y[te] == c] == c).mean() for c in (0, 1)]))
            rec["shortcut_gap"] = rec["bacc_aligned"] - rec["bacc_flipped"]
            rows.append(rec)
    return pd.DataFrame(rows)

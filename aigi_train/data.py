"""Training data: index resolution, deterministic resumable sampling, label-independent augmentation.

Units. A sampling unit is one crop position of one item: a single crop (`<key>.c0.webp`) or an
aligned pair (`<key>.c0.real.webp` + `<key>.c0.fake.webp`). Pair members always land in the
same micro-batch and get identical augmentation, so the only real/fake difference the model
can use is the generation itself.

Determinism. The micro-batch for (step, accum, rank) is a pure function of the seed, so a run
resumed from a checkpoint at step s sees exactly the batches it would have seen."""
from __future__ import annotations

import hashlib
import glob
import io
import os
import re

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from .config import DataCfg
from .tario import PReader, build_offsets

CROP_RE = re.compile(r"^(?P<unit>.+\.c\d+)(?:\.(?P<member>real|fake))?\.webp$")


def h64(*parts) -> int:
    d = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return int.from_bytes(d, "little")


# ------------------------------------------------------------------ index

def resolve_roots(datasets, roots: dict | None = None, input_dir: str = "/kaggle/input") -> dict:
    """dataset slug -> directory. Explicit roots win; otherwise the shallowest folder of that name
    under /kaggle/input: <slug>, datasets/<owner>/<slug>, or inside an attached notebook output
    (notebooks/<owner>/<kernel>/<slug>)."""
    out = {}
    for ds in datasets:
        if roots and ds in roots:
            out[ds] = roots[ds]
            continue
        hits: list = []
        for depth in range(5):
            hits = [h for h in sorted(glob.glob(os.path.join(input_dir, *["*"] * depth, ds))) if os.path.isdir(h)]
            if hits:
                break
        out[ds] = hits[0] if hits else os.path.join(input_dir, ds)
    return out


def step_geometry(global_batch: int, world: int, micro_batch: int, min_mb: int = 2) -> tuple[int, int]:
    """(micro_batch, accum) with world * micro_batch * accum == global_batch EXACTLY: the largest
    divisor of global_batch / world that is <= micro_batch (and >= min_mb when possible). A step then
    always means the same number of images, so a resume with a smaller micro-batch (OOM ceiling,
    different probe) keeps the LR schedule, the image budget and the validation cadence."""
    if global_batch % world:
        raise ValueError(f"global_batch {global_batch} is not divisible by world size {world}")
    per = global_batch // world
    divs = [d for d in range(1, per + 1) if per % d == 0]
    ok = [d for d in divs if min(min_mb, per) <= d <= max(micro_batch, min(min_mb, per))]
    mb = max(ok) if ok else min(divs)
    return mb, per // mb


def attach_paths(df: pd.DataFrame, roots: dict, offsets_cache: str | None = None, log=print,
                 write_cache: bool = True) -> pd.DataFrame:
    df = df.copy()
    root = resolve_roots(df["dataset"].unique(), roots)
    df["path"] = [os.path.join(root[d], s) for d, s in zip(df["dataset"], df["shard_rel"])]
    missing = sorted({p for p in df["path"].unique() if not os.path.exists(p)})
    if missing:
        raise FileNotFoundError(f"{len(missing)} shard(s) missing, e.g. {missing[:3]}; attach the datasets")
    off = build_offsets(sorted(df["path"].unique()), offsets_cache, log=log, write=write_cache)
    df = df.merge(off[["sample", "path", "offset", "size"]], on=["sample", "path"], how="left")
    bad = df["offset"].isna().sum()
    if bad:
        raise KeyError(f"{bad} index rows not found in their shards (stale index?)")
    df["offset"] = df["offset"].astype(np.int64)
    df["size"] = df["size"].astype(np.int64)
    return df


def training_rows(index: pd.DataFrame, blocks=("A", "B", "C")) -> pd.DataFrame:
    """Crops used for training: role train, not control, blocks selected."""
    ctl = index.get("control", pd.Series(False, index=index.index)).astype(str).isin(["True", "true", "1"])
    m = (index["role"] == "train") & ~ctl & index["block"].isin(blocks)
    df = index[m].copy()
    parsed = df["sample"].str.extract(CROP_RE)
    ok = parsed["unit"].notna()
    df = df[ok].copy()
    df["unit"] = parsed.loc[ok, "unit"].to_numpy()
    df["y"] = (df["label"] == "fake").astype(np.int8)
    return df.reset_index(drop=True)


def unit_table(rows: pd.DataFrame, cfg: DataCfg) -> pd.DataFrame:
    """One row per unit with its member row indices and sampling probability.

    share(unit) = w_block * p(kind | block) * p(family | block, kind) / n_units(family) is the unit's
    share of the IMAGES seen, where kind is real single / fake single / pair; the sampler draws units,
    so p = share / n_images(unit) (a pair delivers two images). With class_balance the singles' share of a block is split
    equally between real and fake, so the many fake families (or the few real strata) cannot tilt
    the class prior the detector learns; pairs are balanced by construction."""
    g = rows.groupby("unit", sort=True)
    u = pd.DataFrame({"members": g.indices.values()}, index=list(g.indices.keys()))
    first = rows.loc[[m[0] for m in u["members"]]]
    u["block"] = first["block"].to_numpy()
    fam = first["family"].astype(object).where(first["family"].notna(), first["stratum"])
    u["family"] = fam.astype(str).to_numpy()
    u["n_img"] = u["members"].map(len)
    u["group_id"] = first["group_id"].to_numpy()
    y = first["y"].to_numpy() if "y" in first else (first["label"] == "fake").to_numpy().astype(int)
    u["kind"] = np.where(u["n_img"].to_numpy() > 1, "pair", np.where(y == 1, "fake", "real"))
    w = np.zeros(len(u))
    bw = {b: cfg.block_weights.get(b, 0.0) for b in u["block"].unique()}
    tot = sum(bw.values()) or 1.0
    for b, sub in u.groupby("block"):
        kinds = sub["kind"].value_counts()
        n_single = int(kinds.get("real", 0) + kinds.get("fake", 0))
        n_pair_img = int(sub.loc[sub["kind"] == "pair", "n_img"].sum())
        share = {"pair": n_pair_img / int(sub["n_img"].sum())}
        singles = [k for k in ("real", "fake") if kinds.get(k, 0)]
        for k in singles:
            share[k] = ((1 - share["pair"]) / len(singles) if cfg.class_balance
                        else (1 - share["pair"]) * kinds[k] / max(1, n_single))
        for k, sk in sub.groupby("kind"):
            nf = sk.groupby("family").size()
            pf = nf.astype(float) ** cfg.family_temperature
            pf /= pf.sum()
            w[u.index.get_indexer(sk.index)] = (bw[b] / tot) * share[k] * sk["family"].map(pf / nf).to_numpy()
    w = w / u["n_img"].to_numpy()
    u["p"] = w / w.sum()
    return u.reset_index(names="unit")


def split_validation(units: pd.DataFrame, frac: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out whole GROUPS (every crop and both pair members of an image), by hash: the same
    split on every rank and every session. Returns (train_units renormalised, val_units)."""
    if frac <= 0:
        return units, units.iloc[:0]
    hv = np.array([h64(seed, "val", g) / 2.0 ** 64 for g in units["group_id"]])
    val = units[hv < frac].reset_index(drop=True)
    tr = units[hv >= frac].reset_index(drop=True)
    tr = tr.assign(p=tr["p"] / tr["p"].sum())
    return tr, val


class StepBatchSampler:
    """Yields micro-batches of (row index, aug seed) for steps start_step.. on this rank."""

    def __init__(self, units: pd.DataFrame, *, seed: int, rank: int, micro_batch: int, accum: int,
                 start_step: int = 0, total_steps: int | None = None) -> None:
        self.members = list(units["members"])
        self.p = units["p"].to_numpy()
        self.cdf = np.cumsum(self.p)
        self.n_img = units["n_img"].to_numpy()
        self.single = np.flatnonzero(self.n_img == 1)
        self.single_cdf = np.cumsum(self.p[self.single]) if len(self.single) else None
        self.seed, self.rank, self.mb, self.accum = seed, rank, micro_batch, accum
        self.start, self.total = start_step, total_steps

    @staticmethod
    def _draw(cdf: np.ndarray, rng) -> int:            # O(log n), not O(n) like rng.choice(p=...)
        return int(min(np.searchsorted(cdf, rng.random() * cdf[-1], side="right"), len(cdf) - 1))

    def batch(self, step: int, a: int) -> list[tuple[int, int]]:
        rng = np.random.default_rng([self.seed, step, a, self.rank])
        out: list[tuple[int, int]] = []
        while len(out) < self.mb:
            k = self._draw(self.cdf, rng)
            mem = self.members[k]
            room = self.mb - len(out)
            if len(mem) > room:                 # a pair does not fit: a single instead, else one member
                if self.single_cdf is not None:
                    k = int(self.single[self._draw(self.single_cdf, rng)])
                    mem = self.members[k]
                else:   # which member survives is a coin flip, never "always the first (real) one"
                    mem = list(rng.permutation(mem))[: room]
            s = h64(self.seed, step, a, self.rank, k)
            out.extend((int(i), s) for i in mem)
        return out

    def __iter__(self):
        step = self.start
        while self.total is None or step < self.total:
            for a in range(self.accum):
                yield self.batch(step, a)
            step += 1

    def __len__(self) -> int:
        return (self.total - self.start) * self.accum if self.total is not None else 10 ** 9


# ------------------------------------------------------------------ augmentation

def augment(arr: np.ndarray, seed: int, cfg: DataCfg) -> np.ndarray:
    """Label-independent: every draw depends only on `seed` (shared by a pair's members)."""
    rng = np.random.default_rng(seed)
    u = rng.random(8)
    h, w = arr.shape[:2]
    if u[7] < cfg.p_shift and cfg.shift_max > 0:
        # grid-phase shift (reflect pad + crop back): the JPEG/latent grid of the stored 8-aligned crop
        # moves off the patch grid, as in arbitrarily cropped test images. Same shift for pair members.
        dx, dy = (int(v) for v in rng.integers(0, cfg.shift_max + 1, 2))
        if dx or dy:
            arr = np.pad(arr, ((dy, 0), (dx, 0), (0, 0)), mode="reflect")[:h, :w]
    im = Image.fromarray(np.ascontiguousarray(arr))
    if u[0] < cfg.p_resize:
        f = rng.uniform(*cfg.resize_f)
        flt = [Image.BILINEAR, Image.BICUBIC, Image.LANCZOS][int(rng.integers(3))]
        im = im.resize((max(8, round(w * f)), max(8, round(h * f))), flt).resize((w, h), flt)
    if u[1] < cfg.p_blur:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(*cfg.blur_sigma)))
    if u[2] < cfg.p_noise:
        a = np.asarray(im, dtype=np.float32) + rng.normal(0, rng.uniform(*cfg.noise_sigma), (h, w, 3))
        im = Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8))
    if u[3] < cfg.p_jpeg:
        b = io.BytesIO()
        im.save(b, "JPEG", quality=int(rng.integers(cfg.jpeg_q[0], cfg.jpeg_q[1] + 1)),
                subsampling=0 if u[5] < cfg.p_jpeg444 else 2)
        im = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    elif u[4] < cfg.p_webp:
        b = io.BytesIO()
        im.save(b, "WEBP", quality=int(rng.integers(cfg.webp_q[0], cfg.webp_q[1] + 1)))
        im = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    out = np.asarray(im)
    if u[6] < cfg.p_flip:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


def fit_size(arr: np.ndarray, s: int) -> np.ndarray:
    """Centre crop / reflect-pad to s x s (stored crops already are s x s; this is a guard)."""
    h, w = arr.shape[:2]
    if h > s or w > s:
        y, x = max(0, (h - s) // 2), max(0, (w - s) // 2)
        arr = arr[y:y + s, x:x + s]
    h, w = arr.shape[:2]
    if h < s or w < s:
        arr = np.pad(arr, ((0, s - h), (0, s - w), (0, 0)), mode="reflect")
    return np.ascontiguousarray(arr)


def decode_rgb(b: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(b)) as im:
        return np.array(im.convert("RGB"))          # writable copy


class CropDataset:
    """Map-style dataset; index = (row, aug seed). Returns uint8 CHW, label, unit id, row."""

    def __init__(self, rows: pd.DataFrame, cfg: DataCfg, img_size: int, augment_on: bool = True) -> None:
        self.path = rows["path"].to_numpy()
        self.off = rows["offset"].to_numpy()
        self.size = rows["size"].to_numpy()
        self.y = rows["y"].to_numpy()
        self.unit_code = pd.factorize(rows["unit"])[0].astype(np.int64)
        self.cfg, self.s, self.aug = cfg, img_size, augment_on
        self.reader = PReader()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx):
        import torch
        i, seed = idx if isinstance(idx, tuple) else (idx, 0)
        arr = decode_rgb(self.reader.read(self.path[i], self.off[i], self.size[i]))
        arr = fit_size(arr, self.s)
        if self.aug:
            arr = augment(arr, seed, self.cfg)
        return (torch.from_numpy(np.array(arr)).permute(2, 0, 1).contiguous(), int(self.y[i]),
                int(self.unit_code[i]), int(i))


# ------------------------------------------------------------------ conditions (evaluation)

def condition_of(fmt: str | None, qf, sub, w, h, qf_bands, res_bands) -> str:
    """Observable-at-test-time condition used by Mondrian calibration."""
    fmt = (fmt or "?").upper()
    if fmt in ("JPEG", "MPO") and qf is not None and qf == qf:
        i = int(np.searchsorted(qf_bands, float(qf), side="right")) - 1
        c = f"jpeg{qf_bands[i]}-{qf_bands[i + 1]}"
        c += {2: ":420", 1: ":422", 0: ":444"}.get(int(sub) if sub is not None and sub == sub else -1, "")
    elif fmt in ("PNG", "WEBP", "BMP", "TIFF"):
        c = "lossless" if fmt != "WEBP" else "webp"
    else:
        c = fmt.lower()
    short = min(int(w), int(h))
    j = int(np.searchsorted(res_bands, short, side="right")) - 1
    return f"{c}|r{res_bands[j]}"

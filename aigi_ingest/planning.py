"""NB-0 logic: metadata-only indexing, the generator-to-family table, the row-group-first
planner, the real-format survey and the throughput benchmark."""
from __future__ import annotations

import hashlib
import heapq
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

T2_FAMILIES = ("Midjourney", "DALL-E/GPT-image")


def prompt_key(p: object) -> str:
    """Normalised prompt fingerprint used by gate 15 (prompt overlap with T2/T3)."""
    if not isinstance(p, str) or not p.strip():
        return ""
    s = re.sub(r"[^a-z0-9]+", " ", p.lower()).strip()
    return hashlib.sha1(s.encode()).hexdigest()[:16] if s else ""


# ------------------------------------------------------------------ indexing

def index_files(fs, files: list[str], meta_cols: list[str], *, threads: int = 8,
                open_kw: dict | None = None, log: Callable[[str], None] = print,
                optional: Iterable[str] = ()) -> pd.DataFrame:
    """Read Parquet footers + small metadata columns only. Adds path, rg, row (file-level),
    rg_rows, rg_bytes. Fails loudly, with the real schema, if a required column is missing;
    columns listed in `optional` are read when present and filled with None otherwise."""
    open_kw = open_kw or {}
    optional = set(optional)

    def one(path: str) -> pd.DataFrame:
        with fs.open(path, "rb", **open_kw) as f:
            pf = pq.ParquetFile(f, pre_buffer=True)
            names = pf.schema_arrow.names
            missing = [c for c in meta_cols if c not in names and c not in optional]
            if missing:
                raise KeyError(f"{path}: columns {missing} not in schema {names}")
            present = [c for c in meta_cols if c in names]
            md = pf.metadata
            parts, off = [], 0
            for rg in range(md.num_row_groups):
                n = md.row_group(rg).num_rows
                df = pf.read_row_group(rg, columns=present).to_pandas()
                for c in meta_cols:
                    if c not in present:
                        df[c] = None
                df["path"], df["rg"] = path, rg
                df["row"] = np.arange(off, off + n)
                df["rg_rows"], df["rg_bytes"] = n, md.row_group(rg).total_byte_size
                parts.append(df)
                off += n
            return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    out = []
    with ThreadPoolExecutor(threads) as ex:
        for i, df in enumerate(ex.map(one, files)):
            out.append(df)
            if (i + 1) % 20 == 0:
                log(f"  indexed {i + 1}/{len(files)} files")
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def unique_values(fs, files: list[str], col: str, *, threads: int = 8, open_kw: dict | None = None) -> set:
    open_kw = open_kw or {}

    def one(path: str) -> set:
        with fs.open(path, "rb", **open_kw) as f:
            return set(pq.ParquetFile(f, pre_buffer=True).read(columns=[col]).column(0).to_pylist())
    s: set = set()
    with ThreadPoolExecutor(threads) as ex:
        for part in ex.map(one, files):
            s |= part
    return s


def bench_rows(df: pd.DataFrame, n: int, *, max_rg: int = 8, seed: int = 0) -> pd.DataFrame:
    """<= n rows spread over <= max_rg hash-chosen row groups, the lowest row numbers inside each
    (a streamed read stops early). Sampling n rows and THEN keeping a few row groups left ~1 row per
    group: the NB-0 survey of OpenFake reals had 6 images instead of 120."""
    if df.empty or n <= 0:
        return df.iloc[:0]
    keys = df[["path", "rg"]].drop_duplicates()
    h = [hashlib.sha1(f"bench:{seed}:{p}:{g}".encode()).hexdigest() for p, g in zip(keys.path, keys.rg)]
    keys = keys.assign(_h=h).sort_values("_h").head(max_rg)
    per = -(-n // len(keys))
    sub = df.merge(keys[["path", "rg", "_h"]], on=["path", "rg"])
    sub = sub.sort_values(["_h", "row"]).groupby(["path", "rg"], sort=False).head(per)
    return sub.drop(columns="_h").head(n).reset_index(drop=True)


def sample_files(files: list[str], frac: float, seed: int) -> list[str]:
    if frac >= 1:
        return list(files)
    rng = np.random.default_rng(seed)
    k = max(1, int(round(len(files) * frac)))
    return sorted(rng.choice(sorted(files), size=k, replace=False).tolist())


# ------------------------------------------------------------------ family table

_RULES: list[tuple[str, str, str, object]] = [
    # (regex, family, base model, VAE-or-not). Order matters: first match wins. Short tokens are
    # word-bounded: "dit" must not hit "reddit"/"edit", "imagen" must not hit "imagenet".
    (r"openjourney|midjourney-?style|mdjrny", "SD1.x/2.x", "sd1", True),   # SD fine-tunes, NOT Midjourney
    (r"midjourney|\bmj[-_ ]?v?\d", "Midjourney", "midjourney", None),
    (r"gpt[-_ ]?image|gpt[-_ ]?4o|dall[-_ ·]?e|dalle", "DALL-E/GPT-image", "openai", None),
    (r"flux", "FLUX", "flux", True),
    (r"sd[-_ ]?3|stable[-_ ]?diffusion[-_ ]?3", "SD3/3.5", "sd3", True),
    (r"sdxl|xl[-_ ]?base|xl[-_ ]?turbo|playground|pony", "SDXL", "sdxl", True),
    (r"stable[-_ ]?diffusion|\bsd[-_ ]?(v)?(1|2)|\bsd[-_]?\d\.\d|sdv[45]\b|runwayml|compvis|wukong",
     "SD1.x/2.x", "sd1", True),
    (r"imagen(?!et)|gemini|nano[-_ ]?banana", "Imagen/Gemini", "google", False),
    (r"biggan|stylegan|progan|gigagan|\bgan\b|cyclegan|stargan", "GAN", "gan", False),
    (r"llamagen|\bvar\b|janus|infinity|autoregressive|emu3|lumina[-_ ]?mgpt|vqgan|vqdm|\bparti\b",
     "autoregressive", "ar", False),
    (r"\badm\b|glide|guided[-_ ]?diffusion|\bdit\b|deepfloyd|\bif[-_ ]i\b", "pixel-diffusion", "pixel", False),
    (r"pixart|hunyuan|kandinsky|wurstchen|kolors|\bsana\b|cogview|lumina|qwen[-_ ]?image|hidream|z[-_ ]?image",
     "other-latent", "other", True),
    (r"ideogram|recraft|leonardo|firefly|seedream|grok|aurora|\breve\b", "closed-other", "closed", None),
]

# Community Forensics `architecture` values -> family, used when no name rule matches. Its 4,800
# open generators are mostly Hugging Face fine-tunes with free-form names; without this fallback
# nearly all of them would land in "unknown" (excluded) or in the manual review queue.
ARCH_FAMILY = {"latdiff": ("other-latent", None, True),     # no base cap: free-form fine-tunes
               "pixdiff": ("pixel-diffusion", "pixel", False),
               "gan": ("GAN", "gan", False)}


def norm_gen(s: object) -> str:
    """Generator-name key across naming schemes: "Flux.2 Klein" / "flux.2-klein-9b" /
    "black-forest-labs/FLUX.2-klein-9B" -> lowercase alphanumerics only."""
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def t3_match(names: Iterable[object], t3_keys: set[str], min_len: int = 6) -> tuple[str | None, str]:
    """('exact' | 'overlap' | None, matched T3 key). exact = a normalised name equals a T3 key;
    overlap = a T3 key (>= min_len) occurs inside the name, or the name (>= min_len) is a prefix of
    a T3 key ("flux2klein" vs "flux2klein9b"). Overlaps are T3 BY DEFAULT and flagged for review:
    a held-out generator must never reach training because two datasets spell it differently."""
    ks = [norm_gen(n) for n in names if norm_gen(n)]
    for k in ks:
        if k in t3_keys:
            return "exact", k
    for k in ks:
        for t in t3_keys:
            if (len(t) >= min_len and t in k) or (len(k) >= min_len and t.startswith(k)):
                return "overlap", t
    return None, ""


def suggest_family(gen: str) -> tuple[str, str, object, bool]:
    g = str(gen).lower()
    for rx, fam, base, vae in _RULES:
        if re.search(rx, g):
            return fam, base, vae, vae is None
    return "unknown", "unknown", None, True


def family_table(gens: pd.DataFrame, t3_gens: set[str], core_sources: tuple = ("openfake", "openfake-test")
                 ) -> pd.DataFrame:
    """gens: columns source, gen, n (+ optional arch, gen_base). Produces the DRAFT table a person
    must review. A name rule wins; otherwise a known architecture (CF) gives the family, unflagged:
    commercial T2 families always come from name rules, which run first. Rows of other sources
    (Civitai, CF, GenImage) whose name or base model matches a T3 generator under a different
    spelling are T3 (exact normalised match) or T3 + flagged (overlap)."""
    rows = []
    has_arch = "arch" in gens.columns
    has_base = "gen_base" in gens.columns
    t3_keys = {norm_gen(g) for g in t3_gens if norm_gen(g)}
    for r in gens.itertuples(index=False):
        fam, base, vae, needs = suggest_family(r.gen)
        arch = str(getattr(r, "arch", "") or "").lower() if has_arch else ""
        note = ""
        if fam == "unknown" and arch in ARCH_FAMILY:
            fam, base, vae = ARCH_FAMILY[arch]
            needs, note = False, f"family from architecture={arch}"
        gbase = getattr(r, "gen_base", None) if has_base else None
        fuzzy, hit = (None, "") if r.source in core_sources else t3_match([r.gen, gbase], t3_keys)
        # T3 membership wins: e.g. midjourney-7 is test-only, so it stays out of T2 and training
        role = "t3" if (r.gen in t3_gens or fuzzy) else ("t2" if fam in T2_FAMILIES else "train")
        if fuzzy:
            note = f"T3 generator under another name ({fuzzy}: {hit})"
            needs = needs or fuzzy == "overlap"
        if fam == "unknown" and role != "t3":
            role = "excluded"
        rows.append({"source": r.source, "gen": r.gen, "n_indexed": int(r.n), "family": fam,
                     "base": base, "vae": vae, "role": role, "needs_review": bool(needs),
                     "reviewed": False, "note": note,
                     "gen_base": None if gbase is None or gbase != gbase else str(gbase)})
    df = pd.DataFrame(rows).sort_values(["needs_review", "family", "gen"], ascending=[False, True, True])
    return df.reset_index(drop=True)


def load_reviewed_table(path: str) -> pd.DataFrame:
    # all strings, no NA parsing: generator names such as "None", "NA" or "1.5" must stay names
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["base"] = df["base"].where(~df["base"].isin(["", "None", "nan"]), None)
    req = {"source", "gen", "family", "base", "vae", "role", "reviewed"}
    if not req <= set(df.columns):
        raise ValueError(f"family table missing columns {req - set(df.columns)}")
    if not df["reviewed"].astype(str).str.lower().isin(["true", "1", "yes"]).all():
        bad = df.loc[~df["reviewed"].astype(str).str.lower().isin(["true", "1", "yes"]), "gen"].head(10).tolist()
        raise ValueError(f"family table has unreviewed rows (e.g. {bad}); review every row, "
                         "set reviewed=True, and re-upload before ingesting")
    if not df["role"].isin(["train", "t2", "t3", "excluded"]).all():
        raise ValueError("role must be one of train/t2/t3/excluded")
    if df.duplicated(["source", "gen"]).any():
        raise ValueError("duplicate (source, gen) rows in family table")
    return df


def genimage_generator(relpath: str, aliases: dict[str, str]) -> str | None:
    """Canonical GenImage generator for a file path, whatever the mirror's folder naming
    (`ADM/...`, `imagenet_ai_0508_adm/...`, `tiny_genimage_data/imagenet_ai_0424_sdv5/...`).
    aliases: canonical name -> regex (SPEC['genimage']['aliases']). None = not recognised."""
    parts = [p.lower() for p in relpath.replace("\\", "/").split("/")[:-1]]
    for part in parts:
        for name, rx in aliases.items():
            if re.search(rx, part, re.I):
                return name
    return None


# ------------------------------------------------------------------ planner

def plan_greedy(idx: pd.DataFrame, need: int, *, cap_gen: int, cap_base: int | None = None,
                seed: int = 0, gen_col: str = "gen", base_col: str | None = "base") -> pd.DataFrame:
    """Row-group-first selection. Picks row groups in order of how many still-allowed rows they
    add (lazy greedy with a heap), then rows inside them, honouring per-generator and
    per-base-model caps. Returns selected rows with a 'pick' order column."""
    if need <= 0 or idx.empty:
        return idx.iloc[:0].assign(pick=pd.Series(dtype=int))
    rng = np.random.default_rng(seed)
    idx = idx.assign(_r=rng.random(len(idx))).sort_values(["path", "rg", "_r"])
    groups: dict[tuple, dict[str, list[int]]] = {}
    for (path, rg), sub in idx.groupby(["path", "rg"], sort=True):
        per: dict[str, list[int]] = defaultdict(list)
        for i, g in zip(sub.index, sub[gen_col]):
            per[g].append(i)
        groups[(path, rg)] = per
    base_of = ({k: v for k, v in idx[base_col].items()
                if v is not None and not (isinstance(v, float) and v != v) and str(v) not in ("", "None", "nan")}
               if base_col and base_col in idx else {})          # NaN/None = no base cap
    taken_gen: Counter = Counter()
    taken_base: Counter = Counter()

    def score(per: dict[str, list[int]]) -> int:
        return sum(min(len(v), max(0, cap_gen - taken_gen[g])) for g, v in per.items())

    heap = [(-score(per), i, key) for i, (key, per) in enumerate(groups.items())]
    heapq.heapify(heap)
    chosen: list[int] = []
    while heap and len(chosen) < need:
        neg, i, key = heapq.heappop(heap)
        s = score(groups[key])
        if s == 0:
            continue
        if heap and s < -heap[0][0]:           # stale score: push back with the true value
            heapq.heappush(heap, (-s, i, key))
            continue
        for g in sorted(groups[key]):
            for ridx in groups[key][g]:
                if len(chosen) >= need or taken_gen[g] >= cap_gen:
                    break
                b = base_of.get(ridx)
                if cap_base is not None and b is not None and taken_base[b] >= cap_base:
                    continue
                chosen.append(ridx)
                taken_gen[g] += 1
                if b is not None:
                    taken_base[b] += 1
        groups.pop(key)
    out = idx.loc[chosen].drop(columns=["_r"]).copy()
    out["pick"] = np.arange(len(out))
    return out


def plan_cost(plan: pd.DataFrame) -> dict:
    """Bytes that will actually be fetched: every touched row group's image column (upper
    bound: total_byte_size of the row group)."""
    rg = plan.drop_duplicates(["path", "rg"])
    return {"rows": int(len(plan)), "row_groups": int(len(rg)),
            "files": int(plan["path"].nunique()),
            "est_bytes_read": int(rg["rg_bytes"].sum()) if "rg_bytes" in rg else None,
            "rows_per_rg": float(len(plan) / max(1, len(rg)))}


def split_by_hash(df: pd.DataFrame, key_col: str, counts: dict[str, int]) -> dict[str, pd.DataFrame]:
    """Deterministic, EXACT split into named parts (e.g. B-reals vs A-reals): rows are ordered
    by a hash of the key, then cut into consecutive blocks of the requested sizes. If there
    are fewer rows than requested, every part shrinks proportionally."""
    order = df.assign(_h=df[key_col].map(lambda k: hashlib.sha1(str(k).encode()).hexdigest())).sort_values("_h")
    tot = sum(counts.values())
    scale = min(1.0, len(order) / tot) if tot else 0.0
    out, pos = {}, 0
    names = list(counts)
    for i, name in enumerate(names):
        n = int(round(counts[name] * scale)) if i < len(names) - 1 else len(order) - pos if scale < 1 else counts[name]
        out[name] = order.iloc[pos:pos + n].drop(columns="_h")
        pos += n
    return out


# ------------------------------------------------------------------ survey / benchmark

def format_distribution(surveys: Iterable[dict], weights: dict[str, float] | None = None,
                        min_qf: int = 0) -> list[list]:
    """surveys: dicts with source, fmt, qf, sub, lossless. Returns [[qf|None, sub|None, w], ...]
    where each source contributes in proportion to `weights` (its share of the block's reals).
    Survey only reals that PASSED the gates, and give min_qf = the QF gate: a bin no stored real can
    have (QF below the gate, grayscale JPEG with no chroma) must not be given to fakes."""
    by_src: dict[str, list[dict]] = defaultdict(list)
    for s in surveys:
        by_src[s["source"]].append(s)
    acc: Counter = Counter()
    for src, lst in by_src.items():
        w = (weights or {}).get(src, 1.0) / len(lst)
        for s in lst:
            if s.get("fmt") in ("JPEG", "MPO") and s.get("qf") is not None:
                if int(s["qf"]) < min_qf:
                    continue
                acc[(int(s["qf"]), s.get("sub"))] += w
            elif s.get("lossless"):
                acc[(None, None)] += w
            # lossy non-JPEG reals (rare) carry no usable JPEG history: ignored
    tot = sum(acc.values()) or 1.0
    return [[q, sb, round(v / tot, 6)] for (q, sb), v in sorted(acc.items(), key=lambda kv: (kv[0][0] is None, kv[0][0] or 0, kv[0][1] or 0))]

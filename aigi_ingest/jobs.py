"""The seven notebook jobs. Each notebook is a few cells that call one function here, so all
logic is version-controlled, unit-tested and identical between fixture tests and Kaggle."""
from __future__ import annotations

import csv
import glob
import hashlib
import io
import json
import os
import re
import struct
import time
from collections import Counter
from typing import Callable

import numpy as np
import pandas as pd

from . import env as envmod
from . import httpio, merge, pipeline, planning, sources
from .config import Config, code_version
from .process import init_worker, run_item
from .spec import spec as make_spec
from .writer import Caps, ShardWriter

Log = Callable[[str], None]

# The 11 h watchdog is per SESSION (one notebook kernel), not per job: NB-1 runs 5 jobs and NB-5
# 4 groups, and a fresh max_hours per job would run into Kaggle's hard 12 h kill without a clean stop.
_SESSION_T0 = float(os.environ.get("AIGI_SESSION_T0") or time.time())


def session_deadline(cfg: Config) -> float:
    return _SESSION_T0 + cfg.run.max_hours * 3600


def scratch_need(env, cfg: Config, job: str) -> float:
    """Free scratch GB a job refuses to start without (config.RunCfg); none in the fixture world."""
    return 0.0 if env.fixture else float(getattr(cfg.run, f"scratch_gb_{job}"))


def _h01(s: str) -> float:
    return int(hashlib.sha1(s.encode()).hexdigest()[:12], 16) / float(16 ** 12)


def _save_json(path: str, obj) -> None:
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=str)
    os.replace(path + ".tmp", path)


def _find_input(env: envmod.Env, slug: str, required: bool = True) -> str | None:
    """Locate an attached Kaggle dataset (handles both /kaggle/input/<slug> and the newer
    /kaggle/input/datasets/<owner>/<slug> layouts)."""
    root = env.endpoints.kaggle_input
    for c in [os.path.join(root, slug)] + glob.glob(os.path.join(root, "*", slug)) + \
            glob.glob(os.path.join(root, "datasets", "*", slug)):
        if os.path.isdir(c):
            return c
    if required:
        raise FileNotFoundError(f"attach the Kaggle dataset '{slug}' (Add Input) — not found under {root}")
    return None


def _make_cfg(plan: dict | None = None) -> Config:
    c = Config.from_dict(plan["config"]) if plan else Config()
    c.code_version = code_version()
    return c


# =============================================================================== helpers for notebooks

def make_logger(path: str | None = None) -> Log:
    """print + append to a run log (kept with the notebook output for later diagnosis)."""
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        if path:
            with open(path, "a") as f:
                f.write(line + "\n")
    return log


def find_reviewed_table(env: envmod.Env | None = None) -> str | None:
    """A reviewed family table: family_table_REVIEWED.csv anywhere in the inputs, or the CSV
    inside an attached dataset named aigi-family-table."""
    root = env.endpoints.kaggle_input if env else envmod.KAGGLE_INPUT
    hits = sorted(glob.glob(os.path.join(root, "**", "family_table_REVIEWED.csv"), recursive=True))
    if not hits:
        d = _find_input(env, "aigi-family-table", required=False) if env else None
        if d:
            hits = sorted(glob.glob(os.path.join(d, "**", "*.csv"), recursive=True))
    if len(hits) > 1:
        raise RuntimeError(f"several reviewed tables attached: {hits}; attach exactly one")
    return hits[0] if hits else None


def approve_unflagged(draft_csv: str, out_csv: str) -> pd.DataFrame:
    """Marks rows that matched an exact rule as reviewed; rows flagged needs_review stay
    unreviewed, so NB-0 phase B refuses to run until a person has fixed them."""
    d = pd.read_csv(draft_csv)
    d["reviewed"] = ~d["needs_review"].astype(bool)
    d.to_csv(out_csv, index=False)
    return d[d["needs_review"].astype(bool)]


def auto_review_conservative(draft_csv: str, out_csv: str) -> pd.DataFrame:
    """Unattended review (overnight chain): rule-matched rows are accepted as drafted; every row
    flagged needs_review that would TRAIN is excluded instead (never trained on, never evaluated),
    flagged t2/t3 rows stay held out. Cannot leak a held-out generator into training; costs only
    training diversity. Returns the rows it excluded (review them later)."""
    d = pd.read_csv(draft_csv, dtype=str, keep_default_na=False)
    flagged = d["needs_review"].str.lower().isin(["true", "1", "yes"])
    to_excl = flagged & (d["role"] == "train")
    d.loc[to_excl, "role"] = "excluded"
    d.loc[to_excl, "note"] = (d.loc[to_excl, "note"] + "; " if "note" in d else "") + "auto-excluded (flagged)"
    d["reviewed"] = "True"
    d.to_csv(out_csv, index=False)
    return d[to_excl]


# =============================================================================== NB-0

def _of_norm(df: pd.DataFrame, cols: dict, source: str) -> pd.DataFrame:
    out = pd.DataFrame({"path": df["path"], "rg": df["rg"], "row": df["row"],
                        "rg_bytes": df["rg_bytes"], "gen": df[cols["gen"]].astype(str),
                        "label": df[cols["label"]].astype(str).str.lower(),
                        "sha": df[cols["sha"]].astype(str) if cols.get("sha") in df else None,
                        "prompt_key": df[cols["prompt"]].map(planning.prompt_key) if cols.get("prompt") in df else "",
                        "date": df[cols["date"]].astype(str) if cols.get("date") in df else ""})
    out["source"] = source
    return out


def _cf_norm(df: pd.DataFrame, cols: dict, fake_label: str = "1") -> pd.DataFrame:
    """Community Forensics label: the dataset card defines label 1 = fake, 0 = real. Fake rows also
    carry real_source (the real set their prompts came from), so real_source cannot identify reals.
    Cross-checked against architecture == "real" when that column exists."""
    lab = df[cols["label"]].astype(str).str.strip().str.lower()
    vals = set(lab.unique())
    if not vals <= {"0", "1", "real", "fake"}:
        raise ValueError(f"Community Forensics: unexpected label values {sorted(vals)[:10]}")
    is_fake = lab.isin([str(fake_label).lower(), "fake"])
    if cols.get("arch") in df and df[cols["arch"]].notna().any():     # absent column = filled with None
        arch_real = df[cols["arch"]].astype(str).str.strip().str.lower().eq("real")
        disagree = float((arch_real == is_fake).mean())
        if disagree > 0.01:
            raise ValueError(f"Community Forensics: label and architecture=='real' disagree on {disagree:.1%} "
                             "of rows; check SPEC['cf']['fake_label']")
    out = pd.DataFrame({"path": df["path"], "rg": df["rg"], "row": df["row"], "rg_bytes": df["rg_bytes"],
                        "gen": df[cols["gen"]].astype(str),
                        "label": np.where(is_fake, "fake", "real"),
                        "arch": df[cols["arch"]].fillna("").astype(str) if cols.get("arch") in df else "",
                        # reals: real_source is "N/A" in the release; the real dataset (FFHQ, VISION, COCO,
                        # LandscapesHQ) is their model_name. Fakes: real_source = the prompt source.
                        "real_src": np.where(is_fake, df[cols["real_src"]].astype(str), df[cols["gen"]].astype(str)),
                        "nsfw": df[cols["nsfw"]].astype(str).str.lower().isin(["true", "1", "yes"])
                        if cols.get("nsfw") in df else False,
                        "fmt": df[cols["fmt"]].astype(str) if cols.get("fmt") in df else ""})
    out["source"] = "cf"
    return out


def _civitai_index(fs, files: list[str], of: dict, okw: dict, log: Log) -> pd.DataFrame:
    """OpenFake supplement/civitai: its own schema. The generator column is the first of
    SPEC civitai_gen_cols present; every row is a fake when no label column exists."""
    import pyarrow.parquet as pq
    with fs.open(files[0], "rb", **okw) as f:
        names = pq.ParquetFile(f).schema_arrow.names
    gen = next((c for c in of["civitai_gen_cols"] if c in names), None)
    if gen is None:
        raise KeyError(f"no generator column {of['civitai_gen_cols']} in {names}")
    cols = {**of["cols"], "gen": gen}
    # the other name columns (e.g. base_model) travel along: T3 matching checks every spelling
    alt = [c for c in of["civitai_gen_cols"] if c != gen and c in names]
    want = [cols[k] for k in ("gen", "label", "sha", "prompt", "date")] + alt
    df = planning.index_files(fs, files, want, open_kw=okw, log=log,
                              optional=[cols[k] for k in ("label", "sha", "prompt", "date")] + alt)
    df[cols["label"]] = df[cols["label"]].fillna("fake")
    out = _of_norm(df, cols, "openfake-civitai")
    out["gen_base"] = df[alt[0]].astype(str).where(df[alt[0]].notna(), None) if alt else None
    return out


def _clean_obj(df: pd.DataFrame) -> pd.DataFrame:
    """Parquet needs one type per column: object columns become str (None stays None)."""
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype) == "str":
            df[c] = df[c].map(lambda v: None if v is None or (isinstance(v, float) and v != v) else str(v))
    return df


def _local_files(root: str, pattern: str) -> list[str]:
    exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".JPEG", ".JPG", ".PNG")
    files = sorted(glob.glob(os.path.join(root, pattern), recursive=True))
    return [f for f in files if f.endswith(exts) and not _hidden(os.path.relpath(f, root))]


def _eocd_entries(part_url: str, sess) -> int | None:
    """Total entries from the (zip64) end-of-central-directory of the LAST part."""
    try:
        f = httpio.open_remote(part_url, sess)
        size = f.raw.size
        n = min(size, 1 << 16)
        f.seek(size - n)
        tail = f.read(n)
        i = tail.rfind(b"PK\x05\x06")
        if i < 0:
            return None
        total = struct.unpack("<H", tail[i + 10:i + 12])[0]
        if total == 0xFFFF:
            j = tail.rfind(b"PK\x06\x06")
            if j >= 0:
                total = struct.unpack("<Q", tail[j + 32:j + 40])[0]
        return int(total)
    except Exception:
        return None


def _peek_zip_names(part_urls: list[str], sess, max_names: int, max_bytes: int,
                    want_fake_samples: int, fake_rx: str, real_rx: str = r"real"
                    ) -> tuple[list[str], list[bytes], list[bytes]]:
    from stream_unzip import stream_unzip
    names, fakes, reals, got = [], [], [], 0

    def limited():
        nonlocal got
        for c in sources._strip_split_marker(c for u in part_urls for c in httpio.stream(u, sess)):
            got += len(c)
            yield c
            if got > max_bytes:
                return
    try:
        for name, _s, data in stream_unzip(limited()):
            nm = name.decode("utf-8", "replace")
            body = b"".join(data)
            names.append(nm)
            if not nm.endswith("/"):
                if re.search(fake_rx, nm, re.I) and len(fakes) < want_fake_samples:
                    fakes.append(body)
                elif re.search(real_rx, nm, re.I) and len(reals) < want_fake_samples:
                    reals.append(body)
            if len(names) >= max_names and len(fakes) >= want_fake_samples and len(reals) >= want_fake_samples:
                break
    except Exception:
        pass               # truncated peek ends mid-member: expected
    return names, fakes, reals


_IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")


def _dda_directory_sample(part_urls: list[str], sess, d: dict, k: int) -> tuple[list[str], list[bytes], list[bytes]]:
    """All image member names from the split zip's central directory + k evenly spaced real and fake
    members read by offset (seconds, not a 600 MB stream that only ever reaches reals)."""
    opener = lambda i: httpio.open_remote(part_urls[i], sess)    # noqa: E731
    ents = [e for e in sources.zip_directory(opener, len(part_urls)) if e["name"].lower().endswith(_IMG_EXT)]
    fk = sorted((e for e in ents if re.search(d["fake_regex"], e["name"], re.I)), key=lambda e: e["name"])
    rl = sorted((e for e in ents if re.search(d["real_regex"], e["name"], re.I)
                 and not re.search(d["fake_regex"], e["name"], re.I)), key=lambda e: e["name"])
    pick = lambda xs: xs[:: max(1, len(xs) // k)][:k]             # noqa: E731
    read = lambda xs: [sources.read_zip_member(opener, len(part_urls), e) for e in pick(xs)]  # noqa: E731
    return [e["name"] for e in ents], read(fk), read(rl)


def blockiness(arr: np.ndarray) -> float:
    """Peak of the 8-pixel phase profile of luma differences (1.0 = no 8x8 grid)."""
    y = arr.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    p = merge._phase_profile(y, 8)
    return float(max(p[:8].max(), p[8:].max()))


def _greedy(df: pd.DataFrame, need: int, cap_gen: int, cap_base: int | None, seed: int,
            base_col: str | None = None) -> pd.DataFrame:
    if base_col and base_col in df:
        df = df.assign(base=df[base_col])
    elif "base" not in df:
        df = df.assign(base=None)
    return planning.plan_greedy(df, need, cap_gen=cap_gen, cap_base=cap_base, seed=seed)


def bfree_enabled(S: dict) -> bool:
    """B-Free is planned, surveyed and probed only when enabled with a non-zero C-pair quota."""
    return bool(S["bfree"].get("enabled", True)) and S["bfree"]["quota"]["C-pair"] > 0


def _need(target: int, pass_rate: float, overproduce: float) -> int:
    return int(np.ceil(target * overproduce / max(0.2, pass_rate)))


def nb0_plan(plan_dir: str, *, spec_overrides: dict | None = None, reviewed_table: str | None = None,
             auto_approve: bool = False, log: Log = print, publish: bool = True) -> dict:
    """Phase A (no reviewed table): index metadata, draft the family table, stop for review.
    Phase B (reviewed table given): survey, benchmark, plan everything, save + publish."""
    S = make_spec(spec_overrides)
    env = envmod.load_env()
    os.makedirs(plan_dir, exist_ok=True)
    cfg = _make_cfg()
    seed = cfg.run.seed
    fs, okw = env.hf_fs(), env.hf_open_kw()
    of, cf = S["openfake"], S["cf"]
    sess = httpio.session(env.hf_token)

    log("== preflight")
    envmod.preflight(env, urls=[env.hf_url(of["repo"], "README.md"), env.hf_url(cf["repo"], "README.md"),
                                env.hf_url(S["dda"]["repo"], "README.md")]
                         + ([env.endpoints.bfree_index] if bfree_enabled(S) else []), log=log)
    for u in [env.endpoints.openimages_ids] + ([env.endpoints.bfree_index] if bfree_enabled(S) else []):
        log(f"  probe {u}: HTTP {httpio.probe(u, sess)}")     # with the job's own session and auth

    # ---------------------------------------------------------------- indices (cached in plan_dir)
    def cached(name: str, build):
        p = os.path.join(plan_dir, f"{name}.parquet")
        for cand in [p] + glob.glob(os.path.join(env.endpoints.kaggle_input, "**", f"{name}.parquet"), recursive=True):
            if os.path.exists(cand):
                log(f"  {name}: reusing {cand}")
                return pd.read_parquet(cand)
        t = time.time()
        df = build()
        df.to_parquet(p, index=False)
        log(f"  {name}: {len(df):,} rows in {time.time() - t:.0f}s")
        return df

    log("== indexing metadata (no images are downloaded)")
    of_cols = of["cols"]
    meta_of = [of_cols[k] for k in ("gen", "label", "sha", "prompt", "date")]
    of_opt = [of_cols[k] for k in ("sha", "prompt", "date")]        # provenance extras: never fatal
    tr_files = sorted(fs.glob(env.hf_path(of["repo"], of["train_glob"])))
    te_files = sorted(fs.glob(env.hf_path(of["repo"], of["test_glob"])))
    cv_files = sorted(fs.glob(env.hf_path(of["repo"], of["civitai_glob"])))
    rd_files = sorted(fs.glob(env.hf_path(of["repo"], of["reddit_glob"])))
    cf_files = sorted(fs.glob(env.hf_path(cf["repo"], cf["glob"])))
    log(f"  files: openfake train={len(tr_files)} test={len(te_files)} civitai={len(cv_files)} "
        f"reddit={len(rd_files)}; cf={len(cf_files)}")
    if not (tr_files and te_files and cf_files):
        raise RuntimeError("expected parquet files not found: check the globs in SPEC against the repos")
    of_tr = cached("idx_openfake_train", lambda: _of_norm(planning.index_files(
        fs, planning.sample_files(tr_files, of["train_index_frac"], seed), meta_of, open_kw=okw, log=log,
        optional=of_opt), of_cols, "openfake"))
    of_te = cached("idx_openfake_test", lambda: _of_norm(planning.index_files(
        fs, te_files, meta_of, open_kw=okw, log=log, optional=of_opt), of_cols, "openfake-test"))
    of_cv = pd.DataFrame(columns=of_tr.columns)
    if cv_files:
        try:
            of_cv = cached("idx_openfake_civitai", lambda: _civitai_index(
                fs, planning.sample_files(cv_files, of["civitai_index_frac"], seed), of, okw, log))
        except Exception as e:  # noqa: BLE001  (supplement schema is not the core schema)
            log(f"  WARNING: Civitai supplement could not be indexed ({type(e).__name__}: {str(e)[:300]}); "
                "its quota is set to 0")
    if of_cv.empty:
        S["openfake"]["quota"]["civitai-fake"] = 0
    of_rd = cached("idx_openfake_reddit", lambda: _of_norm(planning.index_files(
        fs, rd_files, meta_of, open_kw=okw, log=log, optional=of_opt),
        of_cols, "openfake-reddit")) if rd_files else pd.DataFrame(columns=of_tr.columns)
    cf_idx = cached("idx_cf_v2", lambda: _cf_norm(planning.index_files(
        fs, cf_files, [v for k, v in cf["cols"].items() if k != "img"], open_kw=okw, log=log,
        optional=[cf["cols"][k] for k in ("arch", "subset", "nsfw", "fmt")]), cf["cols"], cf.get("fake_label", "1")))
    train_models = cached("openfake_train_models", lambda: pd.DataFrame(
        {"gen": sorted(map(str, planning.unique_values(fs, tr_files, of_cols["gen"], open_kw=okw)))}))
    train_set = set(train_models["gen"])

    # ---------------------------------------------------------------- family table
    t3_gens = set(of_te.loc[of_te.label != of["real_label"], "gen"]) - train_set
    civ_test_only = set()   # civitai date folders are all train-side here; T3 civitai = test-only models
    gens = pd.concat([
        of_tr[of_tr.label != of["real_label"]].groupby("gen").size().rename("n").reset_index().assign(source="openfake"),
        of_te[of_te.label != of["real_label"]].groupby("gen").size().rename("n").reset_index().assign(source="openfake-test"),
        (of_cv[of_cv.label != of["real_label"]].assign(gen_base=of_cv.get("gen_base"))
         .groupby("gen").agg(n=("gen", "size"), gen_base=("gen_base", "first")).reset_index()
         .assign(source="openfake-civitai")),
        cf_idx[cf_idx.label == "fake"].groupby("gen").agg(n=("gen", "size"), arch=("arch", "first"))
        .reset_index().assign(source="cf"),
    ], ignore_index=True)
    gi_root = _find_input(env, S["genimage"]["slug"], required=False)
    gi_files = pd.DataFrame(columns=["file", "gen"])
    if gi_root:
        g = S["genimage"]
        rels = [os.path.relpath(p, gi_root) for p in _local_files(gi_root, "**/*")]
        rels = [r for r in rels if re.search(g["fake_dir_regex"], r.replace(os.sep, "/"), re.I)]
        gi_files = pd.DataFrame({"file": rels, "gen": [planning.genimage_generator(r, g["aliases"]) for r in rels]})
        unknown = gi_files[gi_files.gen.isna()]
        if len(unknown):
            log(f"  WARNING: {len(unknown)} GenImage fake files match no generator alias, e.g. "
                f"{unknown.file.head(3).tolist()}; fix SPEC['genimage']['aliases']")
        gi_files = gi_files.dropna(subset=["gen"])
        log(f"  GenImage fakes per generator: {gi_files.gen.value_counts().to_dict()}")
        gens = pd.concat([gens, gi_files.groupby("gen").size().rename("n").reset_index().assign(source="genimage")],
                         ignore_index=True)
    draft = planning.family_table(gens, t3_gens | civ_test_only)
    draft_path = os.path.join(plan_dir, "family_table_DRAFT.csv")
    draft.to_csv(draft_path, index=False)
    log(f"== family table draft: {len(draft)} generators, {int(draft.needs_review.sum())} flagged -> {draft_path}")

    if reviewed_table is None and auto_approve:
        draft = draft.assign(reviewed=True)
        reviewed_table = os.path.join(plan_dir, "family_table_REVIEWED.csv")
        draft.to_csv(reviewed_table, index=False)
        log("  [fixture mode] draft auto-approved")
    if reviewed_table is None:
        log("STOP: review family_table_DRAFT.csv (every row: family, base, vae, role; set reviewed=True),\n"
            "      upload it as a Kaggle dataset 'aigi-family-table', attach it, and re-run NB-0.")
        if publish and not env.fixture:
            envmod.publish_dataset(plan_dir, "aigi-plan-draft", "AIGI plan draft (indices + family table)", log=log)
        return {"status": "needs_review", "draft": draft_path}
    fam = planning.load_reviewed_table(reviewed_table)
    fam.to_csv(os.path.join(plan_dir, "family_table.csv"), index=False)
    role_of = {(r.source, r.gen): r.role for r in fam.itertuples()}
    famcol = {(r.source, r.gen): r.family for r in fam.itertuples()}
    basecol = {(r.source, r.gen): r.base for r in fam.itertuples()}
    vaecol = {(r.source, r.gen): r.vae for r in fam.itertuples()}

    def attach(df: pd.DataFrame, src: str) -> pd.DataFrame:
        k = list(zip([src] * len(df), df["gen"]))
        return df.assign(role=[role_of.get(x, "excluded") for x in k], family=[famcol.get(x) for x in k],
                         base=[basecol.get(x) for x in k], vae=[vaecol.get(x) for x in k])

    # ---------------------------------------------------------------- evaluation selections first
    log("== evaluation selections (chosen first, so training can exclude their prompts)")
    q = of["quota"]
    of_tr_f = attach(of_tr[of_tr.label != of["real_label"]], "openfake")
    t2_parts = []
    for famname in planning.T2_FAMILIES:
        pool = of_tr_f[(of_tr_f.role == "t2") & (of_tr_f.family == famname)]
        t2_parts.append(_greedy(pool, q["T2-fake-per-family"], q["T2-fake-per-family"], None, seed))
    t2_fake = pd.concat(t2_parts, ignore_index=True)
    of_te_f = attach(of_te[of_te.label != of["real_label"]], "openfake-test")
    t3_fake = _greedy(of_te_f[of_te_f.role == "t3"], 10 ** 9, q["T3-fake-per-gen"], None, seed)
    t3_real = _greedy(of_te[of_te.label == of["real_label"]], q["T3-real"], 10 ** 9, None, seed)
    t3_reddit = _greedy(of_rd, q["T3-reddit"], 10 ** 9, None, seed) if len(of_rd) else of_rd.iloc[:0]
    eval_prompts = set(t2_fake.prompt_key) | set(of_te.prompt_key) | set(of_rd.prompt_key)
    eval_prompts.discard("")
    log(f"  T2 fakes {len(t2_fake)}, T3 fakes {len(t3_fake)} over {t3_fake.gen.nunique()} gens, "
        f"T3 reals {len(t3_real)}, reddit {len(t3_reddit)}; eval prompt keys {len(eval_prompts):,}")

    # ---------------------------------------------------------------- watermark model (before the
    # benchmark, so its per-image cost and its drops are part of the measured pass rates)
    cfg.gate.use_watermark_model, wm_report = _setup_watermark(
        plan_dir, cfg, log, env=env, required=not env.fixture and not S.get("allow_no_watermark_model", False))

    # ---------------------------------------------------------------- survey + benchmark
    log("== real-format survey and throughput benchmark")
    init_worker(cfg.to_json())
    bench: dict = {}
    surveys: list[dict] = []

    def fetch_parquet_sample(df: pd.DataFrame, n: int, img_col: str, src: str) -> list[bytes]:
        if df.empty:
            return []
        smp = planning.bench_rows(df, n, max_rg=S["bench_max_rg"], seed=seed)
        out = []
        for b in sources.parquet_batches(fs, smp, img_col=img_col, make_item=lambda r, raw: raw,
                                         open_kw=okw, batch_size=10 ** 6):
            out.extend(b.items)
        return out

    def run_sample(raws: list[bytes], src: str, label: str, block: str) -> None:
        okn, ms, reasons = 0, [], Counter()
        for i, raw in enumerate(raws):
            r = run_item({"key": f"bench-{src}-{i}", "kind": "single", "raw": raw,
                          "meta": {"source": src, "label": label, "block": block}})
            ms.append(r.ms)
            okn += r.status == "ok"
            reasons[r.reason or "ok"] += 1
            if label == "real" and r.status == "ok":     # survey only reals that can be stored
                s = run_item({"key": f"sv-{src}-{i}", "kind": "survey", "raw": raw, "meta": {}})
                if s.survey:
                    surveys.append({**s.survey, "source": src, "block": block})
        if raws:
            bench[src] = {"n": len(raws), "pass_rate": round(okn / len(raws), 3),
                          "ms_median": round(float(np.median(ms)), 1), "reasons": dict(reasons)}
            log(f"  {src}: pass {okn}/{len(raws)}, {np.median(ms):.0f} ms/img, {dict(reasons)}")

    cfg_tmp = cfg
    cfg_tmp.real_format_dist = {"B": [[None, None, 1.0]], "C": [[None, None, 1.0]]}   # survey not known yet
    init_worker(cfg_tmp.to_json())
    of_re = of_tr[(of_tr.label == of["real_label"]) & (of_tr.gen.isin(of["real_models_allowed"]))]
    of_re = of_re[(of_re.date == "") | (of_re.date < of["real_date_max"]) | of_re.date.isin(["None", "nan"])]
    bn = S["bench_n"]
    run_sample(fetch_parquet_sample(of_re, bn["openfake-real"], of_cols["img"], "openfake-real"), "openfake-real", "real", "B")
    run_sample(fetch_parquet_sample(of_tr_f[of_tr_f.role == "train"], bn["openfake-fake"], of_cols["img"], "openfake-fake"),
               "openfake-fake", "fake", "B")
    cf_cols = cf["cols"]
    cf_a = attach(cf_idx, "cf")
    cf_fake_pool = cf_a[(cf_a.label == "fake") & (cf_a.role == "train") & (~cf_a.nsfw)]
    cf_real_pool = cf_a[(cf_a.label == "real") & (~cf_a.nsfw)]
    run_sample(fetch_parquet_sample(cf_real_pool[~cf_real_pool.real_src.str.contains(cf["vision_rcal_regex"], case=False)],
                                    bn["cf-real"], cf_cols["img"], "cf-real"), "cf-real", "real", "B")
    run_sample(fetch_parquet_sample(cf_fake_pool, bn["cf-fake"], cf_cols["img"], "cf-fake"), "cf-fake", "fake", "B")

    # Open Images: deterministic ID sample from the public ID list (streamed, never stored whole)
    oi = S["openimages"]
    oi_ids = cached("openimages_ids", lambda: _openimages_ids(env, sess, oi["id_hash_frac"], log))
    oi_bench = []
    for i in oi_ids["ImageID"].head(S["bench_n"]["openimages"]):
        try:                          # one dead ID must not end a 40-minute NB-0 run
            oi_bench.append(httpio.get_bytes(env.endpoints.openimages_img.format(id=i), sess))
        except Exception as e:  # noqa: BLE001
            log(f"  Open Images benchmark: skipped {i} ({type(e).__name__})")
    run_sample(oi_bench, "openimages", "real", "B")
    wa_root = _find_input(env, S["wikiart"]["slug"], required=False)
    wa_files = _local_files(wa_root, S["wikiart"]["glob"]) if wa_root else []
    run_sample([open(p, "rb").read() for p in wa_files[:bn["wikiart"]]], "wikiart", "real", "B")

    # B-Free (block C reals for the survey) + listing
    if bfree_enabled(S):
        bf = _bfree_listing(env, sess, S["bfree"], log)
    else:
        bf = {"pairs": [], "mask_url": None, "disabled": True}
        log("  B-Free: DISABLED in SPEC (no C-pair quota; block C reals = Open Images C-windows)")
    bf_real_raw = []
    if bf["pairs"]:
        import zipfile
        rz = zipfile.ZipFile(httpio.open_remote(bf["pairs"][0]["real_url"], sess))
        for p in bf["pairs"][:bn["bfree-real"]]:
            bf_real_raw.append(rz.read(p["real_member"]))
    run_sample(bf_real_raw, "bfree-real", "real", "C")

    w = {"openfake-real": 15, "openimages": 20, "cf-real": 5, "wikiart": 5}
    dist_b = planning.format_distribution([s for s in surveys if s["block"] == "B"], w, min_qf=cfg.gate.min_qf)
    wc = {"bfree-real": 12.5, "openimages": 2.5} if bfree_enabled(S) else {"openimages": 2.5}
    dist_c = planning.format_distribution([s for s in surveys if s["source"] in wc], wc, min_qf=cfg.gate.min_qf)
    if not dist_b or not dist_c:
        raise RuntimeError("real-format survey produced no data")
    cfg.real_format_dist = {"B": dist_b, "C": dist_c}
    log(f"  block B real formats: {len(dist_b)} (qf, subsampling) bins; lossless share "
        f"{sum(x[2] for x in dist_b if x[0] is None):.1%}")


    # ---------------------------------------------------------------- training plans
    log("== training plans (row groups first)")
    pr = lambda k: bench.get(k, {}).get("pass_rate", S["pass_rate_default"])  # noqa: E731
    ov = S["overproduce"]
    plans: dict[str, pd.DataFrame] = {}
    # reals FIRST: OpenFake fakes were generated from the captions of its reals, so the captions of
    # evaluation-side reals (T2 reals, R-cal reals) are evaluation prompts too. A training fake made
    # from a T2 real's caption is a content-matched copy of a test image (I6).
    reals_need = {k: _need(q[k], pr("openfake-real"), ov) for k in ("B-real", "A-win", "R-real", "T2-real")}
    of_re2 = of_re[~of_re.prompt_key.isin(eval_prompts)]
    allr = _greedy(of_re2, sum(reals_need.values()), 10 ** 9, None, seed)
    parts = planning.split_by_hash(allr.assign(k=allr.path + ":" + allr.row.astype(str)), "k", reals_need)
    eval_prompts |= set(parts["T2-real"].prompt_key) | set(parts["R-real"].prompt_key)
    eval_prompts.discard("")
    for k, dfp in parts.items():
        if k in ("B-real", "A-win"):       # training-side reals with an evaluation real's caption: out
            dfp = dfp[~dfp.prompt_key.isin(eval_prompts)]
        plans[f"openfake_{k.replace('-', '_')}"] = dfp.drop(columns=["k"])
    of_train_f = of_tr_f[(of_tr_f.role == "train") & (~of_tr_f.prompt_key.isin(eval_prompts))]
    need = _need(q["B-fake"], pr("openfake-fake"), ov)
    plans["openfake_B_fake"] = _greedy(of_train_f, need, max(of["cap_gen_min"], need // max(1, of_train_f.gen.nunique()) * 2),
                                       None, seed)
    cv_f = attach(of_cv[of_cv.label != of["real_label"]], "openfake-civitai")
    cv_f = cv_f[(cv_f.role == "train") & (~cv_f.prompt_key.isin(eval_prompts))]
    plans["openfake_civitai_fake"] = _greedy(cv_f, _need(q["civitai-fake"], pr("openfake-fake"), ov), of["civitai_cap_gen"],
                                             None, seed)
    plans["openfake_T2_fake"] = t2_fake
    plans["openfake_T3_fake"], plans["openfake_T3_real"], plans["openfake_T3_reddit"] = t3_fake, t3_real, t3_reddit

    cfq = cf["quota"]
    # base cap = the reviewed base model (sd1, sdxl, ...). NOT the architecture column: nearly all CF
    # fakes are "LatDiff", which would cap the whole latent-diffusion pool at cap_base.
    cf_train = cf_fake_pool
    need = _need(cfq["B-fake"], pr("cf-fake"), ov)
    plans["cf_B_fake"] = planning.plan_greedy(cf_train, need, cap_gen=cf["cap_gen"], cap_base=cf["cap_base"], seed=seed)
    vis = cf_real_pool.real_src.str.contains(cf["vision_rcal_regex"], case=False)
    nonvis = cf_real_pool[~vis].assign(gen=cf_real_pool[~vis].real_src)      # cap per real source
    need = _need(cfq["B-real"], pr("cf-real"), ov)
    ffhq_cap = int(need * cf["ffhq_max_share"])
    plans["cf_B_real"] = planning.plan_greedy(nonvis.assign(base=nonvis.real_src.str.lower().where(
        nonvis.real_src.str.lower().str.contains("ffhq"), None)), need, cap_gen=10 ** 9, cap_base=ffhq_cap, seed=seed)
    plans["cf_R_real"] = _greedy(cf_real_pool[vis], _need(cfq["R-real"], pr("cf-real"), ov), 10 ** 9, None, seed)

    oq = oi["quota"]
    oi_need = {k: _need(oq[k], pr("openimages"), ov) for k in ("B-real", "A-win", "C-win", "R-social")}
    oi_sel = oi_ids.iloc[S["bench_n"]["openimages"]:]   # benchmark images excluded
    if len(oi_sel) < sum(oi_need.values()):
        raise RuntimeError(f"only {len(oi_sel)} Open Images IDs sampled; raise SPEC openimages.id_hash_frac")
    oi_sel = oi_sel.head(sum(oi_need.values()))
    for k, dfp in planning.split_by_hash(oi_sel, "ImageID", oi_need).items():
        plans[f"openimages_{k.replace('-', '_')}"] = dfp

    if wa_files:
        wq = S["wikiart"]["quota"]
        wsel = [p for p in wa_files[bn["wikiart"]:] if _h01("wa" + p) < 1.0]
        wneed = {k: _need(wq[k], pr("wikiart"), ov) for k in wq}
        wdf = pd.DataFrame({"file": [os.path.relpath(p, wa_root) for p in wsel]})
        wdf = wdf.assign(_h=wdf.file.map(lambda s: _h01("wa2" + s))).sort_values("_h").head(sum(wneed.values()))
        for k, dfp in planning.split_by_hash(wdf, "file", wneed).items():
            plans[f"wikiart_{k.replace('-', '_')}"] = dfp.drop(columns=["_h"], errors="ignore")
    else:
        log("  WARNING: WikiArt dataset not attached: art reals will be missing (attach it and re-run)")
    if len(gi_files):
        g = S["genimage"]
        gdf = attach(gi_files[gi_files.gen.isin(g["keep_generators"])], "genimage")
        gdf = gdf[gdf.role == "train"]
        gdf = gdf.assign(path=gdf.gen, rg=0, row=range(len(gdf)), rg_bytes=0)
        pa = S["pass_rate_assumed"]
        plans["genimage_B_fake"] = _greedy(gdf, _need(g["quota"]["B-fake"], pa, ov),
                                           max(1, _need(g["quota"]["B-fake"], pa, ov) // max(1, gdf.gen.nunique()) + 1), None, seed)
    else:
        log("  WARNING: tiny-genimage not attached: its non-SD generators (ADM, GLIDE, VQDM) will be missing")

    # ---------------------------------------------------------------- DDA + B-Free plans
    d = S["dda"]
    part_urls = [env.hf_url(d["repo"], p) for p in d["parts"]]
    try:     # central directory: exact counts, samples of BOTH classes (reals come first in the archive)
        names, fake_samples, real_samples = _dda_directory_sample(part_urls, sess, d, 40)
        n_real = sum(bool(re.search(d["real_regex"], n, re.I)) for n in names)
        n_fake = sum(bool(re.search(d["fake_regex"], n, re.I)) for n in names)
        total_pairs = min(n_real, n_fake) or d["total_pairs_hint"]
        entries = len(names)
    except Exception as e:  # noqa: BLE001
        log(f"  DDA central directory unreadable ({type(e).__name__}: {str(e)[:200]}); streamed peek instead")
        entries = _eocd_entries(part_urls[-1], sess)
        total_pairs = (entries // 2) if entries else d["total_pairs_hint"]
        names, fake_samples, real_samples = _peek_zip_names(part_urls, sess, 400, 600 << 20, 40,
                                                            d["fake_regex"], d["real_regex"])
        n_real = sum(bool(re.search(d["real_regex"], n, re.I)) for n in names)
        n_fake = sum(bool(re.search(d["fake_regex"], n, re.I)) for n in names)
    if not fake_samples or not real_samples:
        log(f"  WARNING: DDA blockiness check has {len(real_samples)} real / {len(fake_samples)} fake samples: "
            "already_aligned falls back to False (fakes get the DDA JPEG rule)")
    from .transforms import decode_any

    def _bk(bs):
        v = []
        for b in bs:
            try:
                v.append(blockiness(decode_any(b)))
            except Exception:
                pass
        return float(np.median(v)) if v else float("nan")
    bk_real, bk_fake = _bk(real_samples), _bk(fake_samples)
    # "already aligned" = the released fakes carry most of their reals' 8x8 grid strength
    already_aligned = bool(bk_real == bk_real and bk_fake == bk_fake and bk_real > 1.02
                           and (bk_fake - 1) >= 0.7 * (bk_real - 1))
    aligned = f"blockiness real {bk_real:.3f} / fake {bk_fake:.3f}"
    dda_frac = min(1.0, _need(d["quota"]["A-pair"], S["pass_rate_assumed"], ov) / max(1, total_pairs))
    dda_plan = {"part_urls": part_urls, "frac": dda_frac, "real_regex": d["real_regex"],
                "fake_regex": d["fake_regex"], "already_aligned": already_aligned,
                "peek_names": names[:40], "peek_real": n_real, "peek_fake": n_fake, "blockiness": aligned,
                "entries": entries, "total_pairs": total_pairs}
    log(f"  DDA: ~{total_pairs:,} pairs, take {dda_frac:.1%}; peek real/fake names {n_real}/{n_fake}; "
        f"fakes already JPEG-aligned: {already_aligned} ({aligned})")
    if names and (n_real == 0 or n_fake == 0):
        log("  WARNING: DDA real/fake name rules matched nothing in the peek; fix SPEC['dda'] regexes:\n    "
            + "\n    ".join(names[:15]))
    need = _need(S["bfree"]["quota"]["C-pair"], S["pass_rate_assumed"], ov)
    bfp = pd.DataFrame(bf["pairs"])
    if len(bfp):
        bfp["_h"] = bfp.key.map(lambda s: _h01("bf" + s))
        share = S["bfree"]["origbg_share"]
        o = bfp[bfp.origbg].sort_values("_h").drop_duplicates("stem").head(int(need * share))
        r = (bfp[(~bfp.origbg) & (~bfp.stem.isin(o.stem))].sort_values("_h")
             .drop_duplicates("stem").head(need - len(o)))     # one pair per real image
        plans["bfree_C_pair"] = pd.concat([o, r]).drop(columns=["_h"])
    log(f"  B-Free: {len(bfp):,} candidate pairs listed; mask zip: {bf.get('mask_url')}")

    # ---------------------------------------------------------------- save
    log("== saving plan")
    os.makedirs(os.path.join(plan_dir, "plans"), exist_ok=True)
    costs = {}
    for k, dfp in plans.items():
        dfp = _clean_obj(dfp)
        dfp.to_parquet(os.path.join(plan_dir, "plans", f"{k}.parquet"), index=False)
        costs[k] = planning.plan_cost(dfp) if {"path", "rg"} <= set(dfp.columns) and "rg_bytes" in dfp else {"rows": len(dfp)}
    pd.DataFrame({"prompt_key": sorted(eval_prompts)}).to_parquet(os.path.join(plan_dir, "eval_prompt_keys.parquet"))
    plan = {"config": json.loads(cfg.to_json()), "spec": S, "bench": bench, "dda": dda_plan,
            "bfree": {k: v for k, v in bf.items() if k != "pairs"}, "costs": costs,
            "watermark": wm_report, "t3_gens": sorted(t3_gens), "code_version": code_version(),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    _save_json(os.path.join(plan_dir, "plan.json"), plan)
    for k, v in costs.items():
        log(f"  {k:28s} {v}")
    if publish and not env.fixture:
        envmod.publish_dataset(plan_dir, S["plan_dataset"], "AIGI ingest plan", log=log)
    return {"status": "planned", "plan": plan}


def _openimages_ids(env: envmod.Env, sess, frac: float, log: Log) -> pd.DataFrame:
    """Stream the Open Images ID list and keep a deterministic hash-selected train subset."""
    keep, n, n_rot = [], 0, 0
    buf = b""
    header = None
    ri = None
    def chunks():
        yield from httpio.stream(env.endpoints.openimages_ids, sess)
        yield b"\n"                      # the last line has no trailing newline
    for chunk in chunks():
        buf += chunk
        *lines, buf = buf.split(b"\n")
        for ln in lines:
            if not ln.strip():
                continue
            if header is None:
                header = ln.decode().strip().split(",")
                ii, si = header.index("ImageID"), header.index("Subset")
                ri = header.index("Rotation") if "Rotation" in header else None
                continue
            parts = next(csv.reader([ln.decode("utf-8", "replace").rstrip("\r")]), [])   # quoted titles hold commas
            n += 1
            rot = parts[ri].strip().lower() if ri is not None and len(parts) > ri else ""
            if rot not in ("", "0", "0.0", "nan"):
                n_rot += 1
                continue          # rotation direction is not documented reliably: exclude, never guess
            if len(parts) > max(ii, si) and parts[si] == "train" and _h01("oi" + parts[ii]) < frac:
                keep.append(parts[ii])
    df = pd.DataFrame({"ImageID": keep})
    df = df.assign(_h=df.ImageID.map(lambda s: _h01("oi-order" + s))).sort_values("_h").drop(columns="_h")
    log(f"  Open Images: {len(df):,} train IDs sampled from {n:,} ({n_rot:,} rotated images excluded)")
    return df.reset_index(drop=True)


def _bfree_listing(env: envmod.Env, sess, b: dict, log: Log) -> dict:
    import zipfile
    html = httpio.get_bytes(env.endpoints.bfree_index, sess).decode("utf-8", "replace")
    zips = sorted(set(re.findall(r'href="([^"?]+\.zip)"', html)))
    base = env.endpoints.bfree_index.rstrip("/") + "/"
    out = {"zips": zips, "pairs": [], "mask_url": None}
    real_zips = [z for z in zips if re.search(b["real_zip_regex"], z, re.I)]
    mask_zips = [z for z in zips if re.search(b["mask_zip_regex"], z, re.I)]
    fake_zips = [z for z in zips if z not in real_zips and z not in mask_zips
                 and not re.search(b["skip_zip_regex"], z)]
    if mask_zips:
        out["mask_url"] = base + mask_zips[0]
    if not real_zips or not fake_zips:
        log(f"  WARNING: B-Free zips not recognised ({zips}); fix SPEC['bfree'] regexes")
        return out
    stem = lambda n: os.path.splitext(os.path.basename(n))[0].split("_")[0]  # noqa: E731
    real_map = {}
    for z in real_zips:
        zf = zipfile.ZipFile(httpio.open_remote(base + z, sess))
        for n in zf.namelist():
            if not n.endswith("/"):
                real_map.setdefault(stem(n), (base + z, n))
    for z in fake_zips:
        zf = zipfile.ZipFile(httpio.open_remote(base + z, sess))
        ob = bool(re.search(b["origbg_regex"], z, re.I))
        for n in zf.namelist():
            if n.endswith("/") or stem(n) not in real_map:
                continue
            ru, rm = real_map[stem(n)]
            out["pairs"].append({"key": f"bfree:{os.path.basename(z)}:{n}", "real_url": ru, "real_member": rm,
                                 "fake_url": base + z, "fake_member": n, "origbg": ob, "stem": stem(n),
                                 "variant": os.path.splitext(os.path.basename(z))[0]})
    log(f"  B-Free: {len(zips)} zips ({len(real_zips)} real, {len(fake_zips)} fake, {len(mask_zips)} mask)")
    return out


def _setup_watermark(plan_dir: str, cfg: Config, log: Log, *, env: envmod.Env | None = None,
                     required: bool = False) -> tuple[bool, dict]:
    """LAION watermark detector: weights from an attached dataset (any file named
    watermark_model_v1.pt under /kaggle/input) or downloaded once; polarity self-tested.
    On Kaggle the gate is REQUIRED: stock-photo watermarks sit on reals only, so skipping it
    would leave a label shortcut. Opt out explicitly with SPEC['allow_no_watermark_model']."""
    if not cfg.gate.use_watermark_model:
        return False, {"status": "disabled"}
    path = os.path.join(plan_dir, "watermark_model_v1.pt")
    try:
        import shutil
        import torch  # noqa: F401
        from .gates import VisibleWatermarkModel
        if not os.path.exists(path):
            root = env.endpoints.kaggle_input if env else envmod.KAGGLE_INPUT
            found = glob.glob(os.path.join(root, "**", "watermark_model_v1.pt"), recursive=True)
            if found:
                shutil.copy(found[0], path)
            else:
                import urllib.request
                last = None
                for u in VisibleWatermarkModel.WEIGHTS_URLS:
                    try:
                        urllib.request.urlretrieve(u, path + ".tmp")
                        with open(path + ".tmp", "rb") as fh:
                            head = fh.read(200)
                        if b"git-lfs" in head or os.path.getsize(path + ".tmp") < 1_000_000:
                            raise IOError(f"{u} returned an LFS pointer or a tiny file")
                        os.replace(path + ".tmp", path)
                        break
                    except Exception as e:  # noqa: BLE001
                        last = e
                if not os.path.exists(path):
                    raise last or IOError("no weights URL worked")
        m = VisibleWatermarkModel(path)
        rep = m.self_test()
        cfg.gate.watermark_weights = path
        cfg.gate.watermark_index = m.watermark_index
        log(f"  watermark model ready: self-test {rep}")
        if rep["marked"] - rep["clean"] < 0.2:
            log("  WARNING: watermark self-test separation is weak; inspect D6 and the contact sheets")
        return True, {"status": "on", **rep}
    except Exception as e:  # noqa: BLE001
        msg = (f"visible-watermark model unavailable ({type(e).__name__}: {e}). Attach a dataset containing "
               f"watermark_model_v1.pt (from {VisibleWatermarkModel_url()}) or enable Internet")
        if required:
            raise RuntimeError(msg + "; or set SPEC['allow_no_watermark_model']=True to accept the risk") from None
        log("  WARNING: " + msg + "; gate 11 disabled")
        return False, {"status": f"unavailable:{type(e).__name__}"}


def VisibleWatermarkModel_url() -> str:  # noqa: N802
    from .gates import VisibleWatermarkModel
    return VisibleWatermarkModel.WEIGHTS_URL


# =============================================================================== NB-1 .. NB-5

def load_plan(env: envmod.Env, plan_dir: str | None = None, log: Log = print) -> tuple[str, dict, Config]:
    d = plan_dir or _find_input(env, make_spec()["plan_dataset"])
    raw = open(os.path.join(d, "plan.json"), "rb").read()
    plan = json.loads(raw)
    plan["_plan_id"] = hashlib.sha1(raw).hexdigest()[:12]
    cfg = _make_cfg(plan)
    if plan.get("code_version") and plan["code_version"] != cfg.code_version:
        log(f"WARNING: plan was made with code {plan['code_version']}, this notebook runs "
            f"{cfg.code_version}. Pin the same COMMIT in every notebook so processing is identical.")
    if cfg.gate.use_watermark_model:
        w = os.path.join(d, "watermark_model_v1.pt")
        if os.path.exists(w):
            cfg.gate.watermark_weights = w
        else:
            raise FileNotFoundError("the plan enables the watermark gate but watermark_model_v1.pt is "
                                    f"missing from {d}; re-run NB-0 or attach the weights")
    return d, plan, cfg


def _seed_from_previous(out_dir: str, slug: str, plan_id: str, env: envmod.Env, log: Log) -> None:
    """Cross-session resume: if this notebook's previous run (attached as input) stopped early
    for the SAME plan, copy its committed shards so the writer resumes after them. A complete
    run or one from another plan is never reused."""
    if glob.glob(os.path.join(out_dir, "**", "*.resume.jsonl"), recursive=True):
        return                                                  # already have local state
    root = env.endpoints.kaggle_input
    for cand in sorted(glob.glob(os.path.join(root, "**", "summaries.json"), recursive=True)):
        base = os.path.dirname(cand)
        if os.path.basename(base) != slug and slug not in base:
            continue
        try:
            prev = json.load(open(cand))
        except Exception:
            continue
        meta = prev.get("_meta", {})
        if meta.get("plan_id") != plan_id or meta.get("complete"):
            continue
        import shutil
        shutil.copytree(base, out_dir, dirs_exist_ok=True)
        log(f"resuming from previous incomplete output {base} ({envmod.dir_size_gb(out_dir):.2f} GB copied)")
        return


def plan_df(plan_dir: str, name: str) -> pd.DataFrame:
    p = os.path.join(plan_dir, "plans", f"{name}.parquet")
    return pd.read_parquet(p) if os.path.exists(p) else pd.DataFrame()


def _meta(src: str, r: dict, *, label: str, block: str, role: str, stratum: str, **extra) -> dict:
    m = {"source": src, "path": os.path.basename(str(r.get("path", ""))), "row": int(r.get("row", 0)),
         "label": label, "block": block, "role": role, "stratum": stratum, "gen": r.get("gen"),
         "family": r.get("family"), "base": r.get("base"), "vae": r.get("vae"),
         "prompt_key": r.get("prompt_key", "")}
    m.update(extra)
    return m


def _parquet_job(env, fs, df, img_col, *, src, kind, label, block, role, stratum, extra=None):
    okw = env.hf_open_kw()

    def mk(r, raw):
        lab = label if label != "from_row" else ("real" if str(r.get("label")).lower() == "real" else "fake")
        st = stratum.replace("{label}", lab)
        m = _meta(src, r, label=lab, block=block, role=role, stratum=st, **(extra or {}))
        return {"key": f"{src}:{m['path']}:{m['row']}", "kind": kind, "raw": raw, "meta": m}
    return lambda done: sources.parquet_batches(fs, df, img_col=img_col, make_item=mk, done=done, open_kw=okw)


def _run_jobs(out_dir: str, jobs: list[tuple[str, Callable, int | None]], cfg: Config, log: Log,
              plan_id: str = "", dedup: bool = True) -> dict:
    """jobs: (prefix, batches_fn(done) -> iterator, safety_cap). Each prefix writes into its
    own subfolder (keeps every dataset far below Kaggle's 50 top-level files). Caps are safety
    nets only; fair trimming to quota happens in NB-6."""
    os.makedirs(out_dir, exist_ok=True)
    summaries: dict = {}
    complete = True
    for prefix, fn, cap in jobs:
        sub = os.path.join(out_dir, prefix)
        w = ShardWriter(sub, prefix, shard_bytes=cfg.run.shard_bytes, caps=Caps({"*": cap or 10 ** 12}),
                        code_version=cfg.code_version, cfg_json=cfg.to_json(), phash_dist=cfg.gate.phash_ham,
                        dedup=dedup)
        log(f"== {prefix}: resuming after {len(w.done_batches)} committed batches" if w.done_batches else f"== {prefix}")
        try:
            summaries[prefix] = pipeline.run(fn(w.done_batches), w, cfg, log=log, deadline=session_deadline(cfg))
        finally:
            summaries["_meta"] = {"plan_id": plan_id, "complete": False, "code_version": cfg.code_version}
            _save_json(os.path.join(out_dir, "summaries.json"), summaries)
        if not summaries[prefix]["complete"]:
            complete = False
            log(f"!! {prefix} stopped before completion (watchdog): re-run this notebook to resume")
            break
    summaries["_meta"] = {"plan_id": plan_id, "complete": complete, "code_version": cfg.code_version}
    _save_json(os.path.join(out_dir, "summaries.json"), summaries)
    return summaries


def _run_source(out: str, J: list, cfg: Config, plan: dict, env: envmod.Env, log: Log, dedup: bool = True) -> dict:
    _seed_from_previous(out, os.path.basename(out.rstrip("/")), plan["_plan_id"], env, log)
    return _run_jobs(out, J, cfg, log, plan_id=plan["_plan_id"], dedup=dedup)


def _finish(out_dir: str, slug: str, title: str, summaries: dict, env: envmod.Env, log: Log, publish: bool,
            verify_frac: float = 0.05) -> dict:
    complete = all(v.get("complete") for k, v in summaries.items() if not k.startswith("_"))
    size = envmod.dir_size_gb(out_dir)
    log(f"output {out_dir}: {size:.2f} GB, complete={complete}")
    # self-check before publishing: re-read a sample of what was written, byte for byte
    m = merge.load_manifests({slug: out_dir})
    if len(m):
        g = merge.verify_integrity(m, sample_frac=verify_frac, seed=0)
        log(f"self-check: {g.detail['checked']} files re-read, {g.detail['n_bad']} bad, "
            f"missing columns {g.detail['missing_cols']}, nulls {g.detail['nulls']}")
        if not g.passed:
            raise RuntimeError(f"self-check failed for {out_dir}: {g.detail}")
    if publish and complete and not env.fixture:
        envmod.publish_dataset(out_dir, slug, title, log=log)
    return {"complete": complete, "gb": round(size, 2), "summaries": summaries}


def _out_dir(slug: str, need_gb: float = 18.0) -> str:
    """Outputs up to ~18 GB go to /kaggle/working (persisted with the notebook version);
    larger ones to scratch, published with the Kaggle API."""
    if envmod.on_kaggle() and need_gb <= 18:
        return os.path.join(envmod.KAGGLE_WORKING, slug)
    return os.path.join(envmod.pick_scratch(), slug)


def nb1_openfake(*, plan_dir=None, out_dir=None, log: Log = print, publish=True) -> dict:
    env = envmod.load_env()
    d, plan, cfg = load_plan(env, plan_dir, log)
    S = plan["spec"]
    of = S["openfake"]
    fs, img = env.hf_fs(), of["cols"]["img"]
    out = out_dir or _out_dir("aigi-src-openfake")
    J = [("of-bfake", _parquet_job(env, fs, plan_df(d, "openfake_B_fake"), img, src="openfake", kind="single",
                                   label="fake", block="B", role="train", stratum="B-fake-openfake"), None),
         ("of-civitai", _parquet_job(env, fs, plan_df(d, "openfake_civitai_fake"), img, src="openfake-civitai",
                                     kind="single", label="fake", block="B", role="train", stratum="B-fake-civitai"), None),
         ("of-breal", _parquet_job(env, fs, plan_df(d, "openfake_B_real"), img, src="openfake", kind="single",
                                   label="real", block="B", role="train", stratum="B-real-laion"), None),
         ("of-awin", _parquet_job(env, fs, plan_df(d, "openfake_A_win"), img, src="openfake", kind="window",
                                  label="real", block="A", role="gen-input", stratum="A-win-laion"), None),
         ("of-rcal", _parquet_job(env, fs, plan_df(d, "openfake_R_real"), img, src="openfake", kind="original",
                                  label="real", block="R", role="rcal", stratum="R-real-laion"), None)]
    return _finish(out, "aigi-src-openfake", "AIGI source: OpenFake", _run_source(out, J, cfg, plan, env, log), env, log, publish)


def nb2_cf(*, plan_dir=None, out_dir=None, log: Log = print, publish=True) -> dict:
    env = envmod.load_env()
    d, plan, cfg = load_plan(env, plan_dir, log)
    cf = plan["spec"]["cf"]
    fs, img = env.hf_fs(), cf["cols"]["img"]
    out = out_dir or _out_dir("aigi-src-cf")
    J = [("cf-bfake", _parquet_job(env, fs, plan_df(d, "cf_B_fake"), img, src="cf", kind="single", label="fake",
                                   block="B", role="train", stratum="B-fake-cf"), None),
         ("cf-breal", _parquet_job(env, fs, plan_df(d, "cf_B_real"), img, src="cf", kind="single", label="real",
                                   block="B", role="train", stratum="B-real-cf"), None),
         ("cf-rcal", _parquet_job(env, fs, plan_df(d, "cf_R_real"), img, src="cf", kind="original", label="real",
                                  block="R", role="rcal", stratum="R-real-vision"), None)]
    return _finish(out, "aigi-src-cf", "AIGI source: Community Forensics", _run_source(out, J, cfg, plan, env, log), env, log, publish)


def nb3_reals(*, plan_dir=None, out_dir=None, log: Log = print, publish=True) -> dict:
    env = envmod.load_env()
    d, plan, cfg = load_plan(env, plan_dir, log)
    S = plan["spec"]
    out = out_dir or _out_dir("aigi-src-reals")
    tok = None

    def oi_job(name, kind, block, role, stratum, extra=None):
        df = plan_df(d, f"openimages_{name}")
        ents = [{"key": f"oi:{i}", "url": env.endpoints.openimages_img.format(id=i), "id": i} for i in df.get("ImageID", [])]

        def mk(e, raw):
            m = {"source": "openimages", "path": e["id"], "row": 0, "label": "real", "block": block, "role": role,
                 "stratum": stratum, "gen": "openimages", **(extra or {})}
            return {"key": e["key"], "kind": kind, "raw": raw, "meta": m}
        return lambda done: sources.http_batches(ents, url_key="url", make_item=mk, prefix=f"oi-{name}",
                                                 done=done, token=tok)

    J = [("oi-breal", oi_job("B_real", "single", "B", "train", "B-real-openimages"), None),
         ("oi-awin", oi_job("A_win", "window", "A", "gen-input", "A-win-openimages"), None),
         ("oi-cwin", oi_job("C_win", "window", "C", "gen-input", "C-win-openimages"), None),
         ("oi-rsocial", oi_job("R_social", "original", "R", "rcal", "R-social-openimages",
                               {"social_reencode": True}), None)]
    wa_root = _find_input(env, S["wikiart"]["slug"], required=False)
    for name, kind, block, role, stratum in [("B_real", "single", "B", "train", "B-real-wikiart"),
                                             ("R_real", "original", "R", "rcal", "R-real-wikiart")]:
        df = plan_df(d, f"wikiart_{name}")
        if wa_root and len(df):
            ents = [{"key": f"wa:{f}", "path": os.path.join(wa_root, f), "file": f} for f in df.file]
            mk = (lambda block, role, stratum, kind: (lambda e, raw: {
                "key": e["key"], "kind": kind, "raw": raw,
                "meta": {"source": "wikiart", "path": e["file"], "row": 0, "label": "real", "block": block,
                         "role": role, "stratum": stratum, "gen": "wikiart"}}))(block, role, stratum, kind)
            J.append((f"wa-{name.lower().replace('_', '')}",
                      (lambda ents, mk, name: lambda done: sources.file_batches(ents, path_key="path", make_item=mk,
                                                                                prefix=f"wa-{name}", done=done))(ents, mk, name), None))
    gi_root = _find_input(env, S["genimage"]["slug"], required=False)
    gdf = plan_df(d, "genimage_B_fake")
    if gi_root and len(gdf):
        fam_of = (gdf.drop_duplicates("gen").set_index("gen")["family"].to_dict() if "family" in gdf else {})
        ents = [{"key": f"gi:{f}", "path": os.path.join(gi_root, f), "file": f, "gen": g}
                for f, g in zip(gdf.file, gdf.gen)]

        def mk_gi(e, raw):
            return {"key": e["key"], "kind": "single", "raw": raw,
                    "meta": {"source": "genimage", "path": e["file"], "row": 0, "label": "fake", "block": "B",
                             "role": "train", "stratum": "B-fake-genimage", "gen": e["gen"],
                             "family": fam_of.get(e["gen"])}}
        J.append(("gi-bfake", lambda done: sources.file_batches(ents, path_key="path", make_item=mk_gi,
                                                                prefix="gi", done=done), None))
    return _finish(out, "aigi-src-reals", "AIGI source: Open Images, WikiArt, GenImage",
                   _run_source(out, J, cfg, plan, env, log), env, log, publish)


def _coco_qf_lookup(env: envmod.Env, S: dict, log: Log) -> Callable[[str], tuple]:
    root = _find_input(env, S["coco"]["slug"], required=False)
    if not root:
        log("  WARNING: COCO mirror not attached: DDA paired QF falls back to the block-B real distribution")
        return lambda stem: (None, None)
    paths = {}
    for p in glob.glob(os.path.join(root, S["coco"]["train_glob"]), recursive=True):
        digits = re.sub(r"\D", "", os.path.basename(p))
        if digits:
            paths[int(digits)] = p
    log(f"  COCO lookup: {len(paths):,} originals")
    from PIL import Image, JpegImagePlugin
    from .gates import estimate_jpeg_qf

    def look(stem: str):
        digits = re.findall(r"\d{6,}", stem)
        p = paths.get(int(digits[-1])) if digits else None
        if not p:
            return None, None
        with Image.open(p) as im:
            q = im.quantization.get(0) if getattr(im, "quantization", None) else None
            s = int(JpegImagePlugin.get_sampling(im))
        return (estimate_jpeg_qf(q) if q is not None else None), (None if s < 0 else s)
    return look


def _bfree_masks(url: str | None, scratch: str, log: Log) -> dict[str, list[int]]:
    """stem -> [x, y, w, h] from the B-Free mask archive (JSON boxes or mask images)."""
    import zipfile
    from PIL import Image
    if not url:
        return {}
    path = os.path.join(scratch, "bfree_masks.zip")
    if not os.path.exists(path):
        sess = httpio.session()
        with open(path + ".tmp", "wb") as f:
            for c in httpio.stream(url, sess):
                f.write(c)
        os.replace(path + ".tmp", path)
    boxes: dict[str, list[int]] = {}
    with zipfile.ZipFile(path) as z:
        # the archive holds mask/<id>.png AND bbox/<id>.png under the same name: the real mask is
        # read LAST so it wins (the bbox variant is the diffcat box, a few px larger)
        names = sorted(z.namelist(), key=lambda n: ("/mask/" in "/" + n.lower(), n))
        for n in names:
            if n.endswith("/"):
                continue
            stem = os.path.splitext(os.path.basename(n))[0].split("_")[0]
            b = z.read(n)
            if n.lower().endswith(".json"):
                try:
                    obj = json.loads(b)
                except Exception:
                    continue
                items = obj.items() if isinstance(obj, dict) else enumerate(obj)
                for k, v in items:
                    bb = v.get("bbox") if isinstance(v, dict) else v
                    key = str(v.get("id", k)) if isinstance(v, dict) else str(k)
                    if isinstance(bb, (list, tuple)) and len(bb) == 4:
                        boxes[key.split("_")[0]] = [int(x) for x in bb]
            elif n.lower().endswith((".png", ".jpg", ".bmp")):
                with Image.open(io.BytesIO(b)) as im:
                    a = np.asarray(im.convert("L")) > 0
                ys, xs = np.nonzero(a)
                if len(xs):
                    boxes[stem] = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
    log(f"  B-Free masks: {len(boxes):,} boxes")
    return boxes


def nb4_pairs(*, plan_dir=None, out_dir=None, log: Log = print, publish=True) -> dict:
    env = envmod.load_env()
    d, plan, cfg = load_plan(env, plan_dir, log)
    S = plan["spec"]
    out = out_dir or _out_dir("aigi-src-pairs")
    scratch = envmod.pick_scratch(min_gb=scratch_need(env, cfg, "pairs"))
    dd = plan["dda"]
    look = _coco_qf_lookup(env, S, log)
    from .transforms import rng_for, sample_format

    def wanted(name: str):
        if name.endswith("/") or not name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            return None                      # e.g. .vscode/settings.json inside each folder
        stem = os.path.splitext(os.path.basename(name))[0]
        if _h01("dda" + stem) >= dd["frac"]:
            return None
        member = "real" if re.search(dd["real_regex"], name, re.I) else (
            "fake" if re.search(dd["fake_regex"], name, re.I) else None)
        if member is None:
            return None
        return stem, member, {"stem": stem}

    def mk_dda(meta, rb, fb):
        stem = meta["stem"]
        q, s = look(stem)
        src = "coco-original"
        if q is None:
            q, s = sample_format(cfg.real_format_dist["B"], rng_for("dda-qf", stem))
            src = "block-B-sample"
        m = {"source": "dda", "path": stem, "row": 0, "block": "A", "role": "train", "stratum": "A-pair-dda",
             "gen": "dda-vae", "pair_id": f"dda:{stem}", "paired_qf": q, "paired_sub": s, "paired_qf_src": src,
             "already_aligned": bool(dd.get("already_aligned"))}
        return {"key": f"dda:{stem}", "kind": "pair", "raw_real": rb, "raw_fake": fb, "meta": m}

    J = [("dda-pairs", lambda done: sources.split_zip_pair_batches(
        dd["part_urls"], wanted, spool_dir=os.path.join(scratch, "dda_spool"), prefix="dda",
        make_item=mk_dda, done=done, token=env.hf_token, log=log), None)]
    bfp = plan_df(d, "bfree_C_pair")
    if len(bfp):
        masks = _bfree_masks(plan.get("bfree", {}).get("mask_url"), scratch, log)

        def mk_bf(p, rb, fb):
            mb = masks.get(p["stem"]) if p.get("origbg") in (True, "True") else None
            m = {"source": "bfree", "path": p["fake_member"], "row": 0, "block": "C", "role": "train",
                 "stratum": "C-pair-bfree", "gen": f"bfree-{p['variant']}", "pair_id": p["key"],
                 "mask_box": mb, "origbg": p.get("origbg") in (True, "True")}
            if m["origbg"] and mb is None:
                return {"key": p["key"], "kind": "fetch_error", "meta": m, "error": "no_mask"}
            return {"key": p["key"], "kind": "pair", "raw_real": rb, "raw_fake": fb, "meta": m}
        J.append(("bf-pairs", lambda done: sources.remote_zip_pair_batches(
            bfp.to_dict("records"), prefix="bf", make_item=mk_bf, done=done), None))
    return _finish(out, "aigi-src-pairs", "AIGI source: aligned pairs (DDA, B-Free)",
                   _run_source(out, J, cfg, plan, env, log), env, log, publish)


def _label_by_regex(path: str, rules: dict) -> str | None:
    if re.search(rules["fake_regex"], path, re.I):
        return "fake"
    if re.search(rules["real_regex"], path, re.I):
        return "real"
    return None


_LABEL_DIR = re.compile(r"^(0_real|1_fake|real|fake|ai|reals?|fakes?)$", re.I)


def _hidden(name: str) -> bool:
    """Hidden files/folders (.ipynb_checkpoints, __MACOSX, .DS_Store): never evaluation images."""
    return any(p.startswith(".") or p == "__MACOSX" for p in name.replace("\\", "/").split("/"))


def _eval_gen(name: str, src: str) -> str:
    """Generator of an evaluation archive member: the first folder below the archive root that is
    not a label folder (AIGI-Now/<gen>/<subset>/1_fake/x.jpg -> <gen>; EvalGEN/<gen>/x.jpg -> <gen>)."""
    dirs = [d for d in name.replace("\\", "/").split("/")[:-1] if d and not _LABEL_DIR.match(d)]
    if len(dirs) >= 2:
        return dirs[1]
    return dirs[0] if dirs else src


def _zip_eval_batches(url: str, sess, *, src: str, role: str, rules: dict | None, fixed_label: str | None,
                      cap: int, prefix: str, done: set, extra_fn=None):
    import zipfile
    z = zipfile.ZipFile(httpio.open_remote(url, sess))
    exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
    names = [n for n in z.namelist() if n.lower().endswith(exts) and not _hidden(n)]
    rows = []
    for n in names:
        lab = fixed_label or _label_by_regex(n, rules)
        if lab:
            rows.append((n, lab))
    labs = {lab for _, lab in rows}
    if not rows or (fixed_label is None and labs != {"real", "fake"}):
        raise ValueError(f"{src}: label rules matched {sorted(labs) or 'nothing'} in {len(names)} images; "
                         f"fix SPEC['eval'] regexes. Example names: {names[:12]}")
    rows.sort(key=lambda x: _h01(prefix + x[0]))
    per_label: Counter = Counter()
    chosen = []
    for n, lab in rows:
        if per_label[lab] < cap:
            chosen.append((n, lab))
            per_label[lab] += 1
    chosen.sort()
    for ci in range(0, len(chosen), 48):
        k = f"{prefix}#{ci // 48}"
        if k in done:
            continue
        items = []
        for n, lab in chosen[ci:ci + 48]:
            m = {"source": src, "path": n, "row": 0, "label": lab, "block": role.upper(), "role": role,
                 "stratum": f"{role.upper()}-{lab}-{src}", "gen": _eval_gen(n, src)}
            if extra_fn:
                m.update(extra_fn(n))
            items.append({"key": f"{src}:{n}", "kind": "original", "raw": z.read(n), "meta": m})
        yield pipeline.Batch(k, items)


def _tar_eval_batches(url: str, sess, *, src: str, role: str, rules: dict, cap: int, prefix: str, done: set,
                      per_gen_cap: int = 3000):
    import tarfile

    class _Stream(io.RawIOBase):
        def __init__(self, it):
            self.it, self.buf = it, b""

        def readable(self):
            return True

        def readinto(self, b):
            while not self.buf:
                try:
                    self.buf = next(self.it)
                except StopIteration:
                    return 0
            n = min(len(b), len(self.buf))
            b[:n], self.buf = self.buf[:n], self.buf[n:]
            return n
    raw = io.BufferedReader(_Stream(httpio.stream(url, sess)), buffer_size=8 << 20)
    per_label: Counter = Counter()
    batch, ci = [], 0
    with tarfile.open(fileobj=raw, mode="r|*") as t:
        for m in t:
            if not m.isfile() or not m.name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")) or _hidden(m.name):
                continue
            lab = _label_by_regex(m.name, rules)
            gen = _eval_gen(m.name, src)
            # per-(label, generator) cap: archives are usually ordered by generator folder, so a
            # plain first-N would keep only the first generators
            if lab is None or per_label[(lab, gen)] >= per_gen_cap or sum(
                    v for (l2, _g), v in per_label.items() if l2 == lab) >= cap:
                continue
            data = t.extractfile(m).read()
            per_label[(lab, gen)] += 1
            batch.append({"key": f"{src}:{m.name}", "kind": "original", "raw": data,
                          "meta": {"source": src, "path": m.name, "row": 0, "label": lab, "block": role.upper(),
                                   "role": role, "stratum": f"{role.upper()}-{lab}-{src}",
                                   "gen": gen}})
            if len(batch) == 48:
                k = f"{prefix}#{ci}"
                if k not in done:
                    yield pipeline.Batch(k, batch)
                batch, ci = [], ci + 1
    if batch and f"{prefix}#{ci}" not in done:
        yield pipeline.Batch(f"{prefix}#{ci}", batch)


def nb5_eval(*, plan_dir=None, out_dir=None, log: Log = print, publish=True) -> dict:
    env = envmod.load_env()
    d, plan, cfg = load_plan(env, plan_dir, log)
    S = plan["spec"]
    E = S["eval"]
    of = S["openfake"]
    fs, img = env.hf_fs(), of["cols"]["img"]
    # each group is published and deleted before the next: ~30 GB covers the largest group
    out = out_dir or os.path.join(envmod.pick_scratch(min_gb=scratch_need(env, cfg, "eval")), "aigi-eval-v1")
    sess = httpio.session(env.hf_token)
    J = [("t2-of-fake", _parquet_job(env, fs, plan_df(d, "openfake_T2_fake"), img, src="openfake", kind="original",
                                     label="fake", block="T2", role="t2", stratum="T2-fake-openfake"), None),
         ("t2-of-real", _parquet_job(env, fs, plan_df(d, "openfake_T2_real"), img, src="openfake", kind="original",
                                     label="real", block="T2", role="t2", stratum="T2-real-laion"), None),
         ("t2-evalgen-real", _parquet_job(env, fs, plan_df(d, "openfake_T2_real"), img, src="openfake-q96",
                                          kind="original", label="real", block="T2", role="t2",
                                          stratum="T2-real-evalgen", extra={"reencode_q": E["evalgen"]["real_q"]}), None),
         ("t3-of-fake", _parquet_job(env, fs, plan_df(d, "openfake_T3_fake"), img, src="openfake-test", kind="original",
                                     label="fake", block="T3", role="t3", stratum="T3-fake-openfake"), None),
         ("t3-of-real", _parquet_job(env, fs, plan_df(d, "openfake_T3_real"), img, src="openfake-test", kind="original",
                                     label="real", block="T3", role="t3", stratum="T3-real-openfake"), None),
         ("t3-of-reddit", _parquet_job(env, fs, plan_df(d, "openfake_T3_reddit"), img, src="openfake-reddit",
                                       kind="original", label="from_row", block="T3", role="t3",
                                       stratum="T3-{label}-reddit"), None)]
    eg = E["evalgen"]
    seen_rx = eg["seen_family_regex"]
    J.append(("t2-evalgen", lambda done: _zip_eval_batches(
        env.hf_url(eg["repo"], eg["file"]), sess, src="evalgen", role="t2", rules=None, fixed_label="fake",
        cap=E["max_per_set"], prefix="evalgen", done=done,
        extra_fn=lambda n: {"seen_family": bool(re.search(seen_rx, n, re.I))}), None))
    an = E["aigi_now"]
    J.append(("t2-aiginow", lambda done: _tar_eval_batches(
        env.hf_url(an["repo"], an["file"]), sess, src="aigi-now", role="t2",
        rules={"real_regex": an["real_regex"], "fake_regex": an["fake_regex"]},
        cap=E["max_per_set"], prefix="aiginow", done=done, per_gen_cap=an["per_gen_cap"]), None))
    ab = E["aigibench"]
    for f in ab["files"]:
        nm = os.path.splitext(os.path.basename(f))[0].lower()
        J.append((f"t3-aigibench-{nm}", (lambda f, nm: lambda done: _zip_eval_batches(
            env.hf_url(ab["repo"], f), sess, src=f"aigibench-{nm}", role="t3",
            rules={"real_regex": ab["real_regex"], "fake_regex": ab["fake_regex"]},
            fixed_label=None, cap=E["max_per_set"], prefix=f"ab-{nm}", done=done))(f, nm), None))
    for slug, rules in E["local_sets"].items():
        root = _find_input(env, slug, required=False)
        if not root:
            log(f"  (local set '{slug}' not attached: skipped)")
            continue
        files = _local_files(root, "**/*")
        ents = []
        for p in sorted(files, key=lambda p: _h01(slug + p)):
            lab = _label_by_regex(os.path.relpath(p, root), rules)
            if lab:
                ents.append({"key": f"{slug}:{os.path.relpath(p, root)}", "path": p, "label": lab,
                             "rel": os.path.relpath(p, root)})
        cnt: Counter = Counter()
        ents2 = []
        for e in ents:
            if cnt[e["label"]] < E["max_per_set"]:
                ents2.append(e)
                cnt[e["label"]] += 1
        mk = (lambda slug: lambda e, raw: {"key": e["key"], "kind": "original", "raw": raw, "meta": {
            "source": slug, "path": e["rel"], "row": 0, "label": e["label"], "block": "T3", "role": "t3",
            "stratum": f"T3-{e['label']}-{slug}", "gen": slug}})(slug)
        J.append((f"t3-{slug}", (lambda ents2, mk, slug: lambda done: sources.file_batches(
            ents2, path_key="path", make_item=mk, prefix=f"t3-{slug}", done=done))(ents2, mk, slug), None))
    # Evaluation sets total 50-70 GB, more than a CPU session's scratch may hold. Each group is
    # written, published as its own private dataset (aigi-eval-v1-<group>) and deleted before
    # the next group starts, so peak disk = the largest group. Writer dedup is off: evaluation
    # images are never deduplicated against each other.
    groups: dict[str, list] = {}
    for j in J:
        g = ("t2" if j[0].startswith("t2") else "t3-openfake" if j[0].startswith("t3-of")
             else "t3-bench" if j[0].startswith("t3-aigibench") else "t3-local")
        groups.setdefault(g, []).append(j)
    results = {}
    for g, jobs_g in groups.items():
        slug_g = f"aigi-eval-v1-{g}"
        out_g = os.path.join(out, g) if env.fixture else os.path.join(os.path.dirname(out), slug_g)
        done_g = _eval_group_done(env, g, slug_g, plan["_plan_id"])
        if done_g:     # published in an earlier session with this plan: never redone / re-published
            log(f"== {g}: already complete for this plan ({done_g}); skipped")
            results[g] = {"complete": True, "gb": 0.0, "skipped": done_g, "failed_sources": {}}
            continue
        guarded = []
        for prefix, fn, cap in jobs_g:     # one failing evaluation source must not sink the rest
            def safe(done, fn=fn, prefix=prefix):
                try:
                    yield from fn(done)
                except Exception as e:  # noqa: BLE001
                    log(f"!! {prefix} source failed: {type(e).__name__}: {str(e)[:500]}")
                    failures[prefix] = f"{type(e).__name__}: {str(e)[:500]}"
            guarded.append((prefix, safe, cap))
        failures: dict = {}
        summaries = _run_source(out_g, guarded, cfg, plan, env, log, dedup=False)
        for prefix, err in failures.items():
            summaries[prefix]["source_error"] = err
        empty = [k for k, v in summaries.items() if not k.startswith("_") and not sum(v.get("counts", {}).values())]
        if empty:
            log(f"WARNING: evaluation sources with ZERO images: {empty} (see the errors above)")
        _save_json(os.path.join(out_g, "summaries.json"), summaries)
        results[g] = _finish(out_g, slug_g, f"AIGI evaluation sets: {g}", summaries, env, log, publish)
        results[g]["failed_sources"] = failures
        if publish and not env.fixture and results[g]["complete"]:
            import shutil
            os.makedirs(os.path.join(envmod.KAGGLE_WORKING, "eval-summaries"), exist_ok=True)
            shutil.copy(os.path.join(out_g, "summaries.json"),
                        os.path.join(envmod.KAGGLE_WORKING, "eval-summaries", f"{g}.json"))
            shutil.rmtree(out_g)                       # free scratch before the next group
    complete = all(r["complete"] for r in results.values())
    return {"complete": complete, "groups": results, "gb": sum(r["gb"] for r in results.values())}


def _eval_group_done(env: envmod.Env, g: str, slug_g: str, plan_id: str) -> str | None:
    """Where a COMPLETE summaries.json of evaluation group g for this plan_id exists: this
    session's /kaggle/working/eval-summaries, an attached previous NB-5 output, or the attached
    published dataset itself. None if the group still has to run."""
    cands = [os.path.join(envmod.KAGGLE_WORKING, "eval-summaries", f"{g}.json")]
    root = env.endpoints.kaggle_input
    cands += glob.glob(os.path.join(root, "**", "eval-summaries", f"{g}.json"), recursive=True)
    cands += glob.glob(os.path.join(root, slug_g, "**", "summaries.json"), recursive=True)
    for c in cands:
        try:
            with open(c) as f:
                meta = json.load(f).get("_meta", {})
        except Exception:  # noqa: BLE001
            continue
        if meta.get("plan_id") == plan_id and meta.get("complete"):
            return c
    return None


# =============================================================================== NB-6

def expected_eval_groups(env: envmod.Env, S: dict) -> list[str]:
    """Eval groups NB-6 must see for D7. t2/t3-openfake/t3-bench always exist (built from HF);
    t3-local exists only when local evaluation sets are available, so it is required only when one
    of SPEC.eval.local_sets is attached here too (a user without local sets must still pass D7)."""
    groups = ["t2", "t3-openfake", "t3-bench"]
    if any(_find_input(env, s, required=False) for s in S["eval"]["local_sets"]):
        groups.append("t3-local")
    return groups


def nb6_merge(*, inputs: dict[str, str] | None = None, plan_dir=None, out_dir=None, log: Log = print,
              publish=True, integrity_frac: float = 1.0, eval_integrity_frac: float = 0.1,
              probe_per_block: int = 6000) -> dict:
    env = envmod.load_env(require_hf=False)
    d, plan, cfg = load_plan(env, plan_dir, log)
    S = plan["spec"]
    missing_eval: list[str] = []
    if inputs is None:
        inputs = {s: _find_input(env, s) for s in
                  ("aigi-src-openfake", "aigi-src-cf", "aigi-src-reals", "aigi-src-pairs")}
        for g in expected_eval_groups(env, S):
            p = _find_input(env, f"aigi-eval-v1-{g}", required=False)
            if p:
                inputs[f"aigi-eval-v1-{g}"] = p
            else:
                missing_eval.append(f"aigi-eval-v1-{g}")
                log(f"  WARNING: aigi-eval-v1-{g} not attached: D7 will FAIL (eval look-alikes cannot be "
                    "removed from training without it)")
    out = out_dir or (os.path.join(envmod.KAGGLE_WORKING, "aigi-manifest-v1") if envmod.on_kaggle()
                      else os.path.join(envmod.pick_scratch(), "aigi-manifest-v1"))
    os.makedirs(out, exist_ok=True)
    allm = merge.load_manifests(inputs)
    drops_src = merge.load_drops(inputs)
    log(f"loaded {len(allm):,} manifest rows from {len(inputs)} datasets")
    is_eval = allm["role"].isin(["t2", "t3", "rcal"])
    evals, train = allm[is_eval], allm[~is_eval]
    gates: list[merge.Gate] = []

    # D7 leakage: generators, prompts
    fam = pd.read_csv(os.path.join(d, "family_table.csv"))
    t3g = set(fam.loc[fam.role == "t3", "gen"]) | set(plan.get("t3_gens", []))
    t2f = set(planning.T2_FAMILIES)
    tr_fake = train[train.label == "fake"]
    t3k = {planning.norm_gen(g) for g in t3g if planning.norm_gen(g)}
    leak_gen = sorted(g for g in set(tr_fake.gen.dropna()) if g in t3g or planning.norm_gen(g) in t3k)
    leak_fam = sorted(set(tr_fake.family.dropna()) & t2f)
    ep = set(pd.read_parquet(os.path.join(d, "eval_prompt_keys.parquet")).prompt_key)
    leak_prompt = int(train.get("prompt_key", pd.Series(dtype=str)).fillna("").isin(ep - {""}).sum())

    # dedup (eval wins) + fair trim
    priority = ["dda", "bfree", "openfake", "openfake-civitai", "cf", "genimage", "openimages", "wikiart"]
    train, dd_drops = merge.global_dedup(train, evals, priority=priority, max_dist=cfg.gate.phash_ham)
    quotas = _quotas(S)
    ovq = {k: v for k, v in make_spec()["d1_quota_overrides"].items() if k in quotas and v < quotas[k]}
    if ovq:
        log(f"  D1 quota overrides (pool of the frozen plan was smaller than its target): {ovq}")
        quotas = {**quotas, **ovq}
    train, short = merge.trim_to_quota(train, quotas)
    log(f"after dedup + trim: {train.group_id.nunique():,} groups, {len(train):,} files; "
        f"dedup drops {dd_drops.reason.value_counts().to_dict() if len(dd_drops) else {}}")

    # D1 counts what acquisition delivered; the JPEG-history match below trims on purpose
    have = train.drop_duplicates("group_id").groupby("stratum").size().to_dict()
    hm: dict = {}
    if cfg.jpeg.merge_match_history:
        train, unmatched, hm = merge.match_history(train, cfg.jpeg.history_qf_edges)
        for b, v in hm.items():
            log(f"  JPEG-history match, block {b}: {v['before']} -> {v['after']}")
        if unmatched:
            dd_drops = pd.concat([dd_drops, pd.DataFrame({"group_id": unmatched, "reason": "history_match",
                                                          "match": ""})], ignore_index=True)

    # D1 counts / D2 spread
    d1 = {st: {"have": int(have.get(st, 0)), "quota": q} for st, q in quotas.items()}
    ok1 = all(v["have"] >= 0.95 * v["quota"] for v in d1.values())
    blk = train[train["sample"].str.contains(r"\.c\d+(?:\.(?:real|fake))?\.webp$")]
    bal = blk.groupby(["block", "label"]).size().unstack(fill_value=0)
    gates.append(merge.Gate("D1 counts", ok1, True, {"strata": d1, "short": short, "quota_overrides": ovq,
                                                     "crops_by_block_label": bal.to_dict()}))
    fk = train[(train.label == "fake") & (~train.role.isin(["gen-input"]))].drop_duplicates("group_id")
    per_gen = fk.groupby("gen").size()
    cfcap = S["cf"]["cap_gen"]
    over = per_gen[(per_gen > cfcap) & per_gen.index.isin(fk[fk.source == "cf"].gen)].to_dict()
    fams_present = sorted(fk.family.dropna().unique())
    gates.append(merge.Gate("D2 generator spread", not over and not leak_fam, True,
                            {"n_generators": int(per_gen.size), "families": fams_present,
                             "cf_over_cap": over, "t2_family_in_train": leak_fam}))
    gates.extend(merge.run_probes(train, per_block=probe_per_block, seed=cfg.run.seed, dda_p=cfg.jpeg.dda_p))
    inv = train.get("inv_wm")
    d6 = {}
    if inv is not None:
        d6 = train.assign(inv=train.inv_wm.astype(str).str.lower() == "true").groupby("label")["inv"].mean().round(4).to_dict()
    vis_drops = drops_src[drops_src.reason == "watermark_visible"].groupby("label").size().to_dict() if len(drops_src) else {}
    gates.append(merge.Gate("D6 watermarks", None, False, {"invisible_rate_by_label": d6,
                                                           "visible_drops_by_label": vis_drops,
                                                           "visible_model": plan.get("watermark")}))
    leak_img = dd_drops[dd_drops.reason.str.startswith("leak")] if len(dd_drops) else dd_drops
    gates.append(merge.Gate("D7 leakage", not leak_gen and not leak_fam and leak_prompt == 0 and not missing_eval,
                            True,
                            {"missing_eval_datasets": missing_eval,
                             "t3_generators_in_train": leak_gen, "t2_families_in_train": leak_fam,
                             "prompt_overlap_rows": leak_prompt,
                             "eval_lookalikes_removed_from_train": int(len(leak_img))}))
    reals = train[train.label == "real"]
    bad_src = sorted(set(reals.source) - {"openfake", "cf", "openimages", "wikiart", "dda", "bfree"})
    fakes_unmapped = int(train[(train.label == "fake") & train.family.isna() & ~train.source.isin(["dda", "bfree", "genimage"])].shape[0])
    gates.append(merge.Gate("D8 label provenance", not bad_src and fakes_unmapped == 0, True,
                            {"unapproved_real_sources": bad_src, "fakes_without_family": fakes_unmapped}))
    gates.append(merge.pairs_intact(train))
    sheets = os.path.join(out, "contact_sheets")
    os.makedirs(sheets, exist_ok=True)
    for (src, lab), sub in blk.groupby(["source", "label"]):
        merge.contact_sheet(sub, os.path.join(sheets, f"{src}_{lab}_random.png"), seed=cfg.run.seed)
        low = sub.assign(lv=pd.to_numeric(sub.lap_var, errors="coerce")).nsmallest(100, "lv")
        merge.contact_sheet(low, os.path.join(sheets, f"{src}_{lab}_lowtexture.png"), seed=cfg.run.seed)
    gates.append(merge.Gate("D10 human spot check", None, True,
                            {"todo": f"open {sheets}: under 3% bad crops per sheet, then set HUMAN_OK=True"}))
    gi = merge.verify_integrity(train, sample_frac=integrity_frac, seed=cfg.run.seed)       # every training file
    ge = merge.verify_integrity(evals, sample_frac=min(integrity_frac, eval_integrity_frac), seed=cfg.run.seed)
    gates.append(merge.Gate("D11 manifest integrity", bool(gi.passed and ge.passed), True,
                            {"train": gi.detail, "eval": ge.detail}))
    d12 = {}
    for b, sub in blk.groupby("block"):
        d12[b] = {lab: {"est_qf_median": float(pd.to_numeric(g.get("qf", g.get("real_qf")), errors="coerce").median())
                        if ("qf" in g or "real_qf" in g) else None,
                        "scale_factor_mean": float(pd.to_numeric(g.scale_factor, errors="coerce").mean()),
                        "downscaled_share": float((pd.to_numeric(g.scale_factor, errors="coerce") < 0.999).mean())}
                  for lab, g in sub.groupby("label")}
    gates.append(merge.Gate("D12 format report", None, False, d12))

    # outputs
    _clean_obj(train).to_parquet(os.path.join(out, "train_manifest.parquet"), index=False)
    _clean_obj(evals).to_parquet(os.path.join(out, "eval_manifest.parquet"), index=False)
    dd_drops.to_parquet(os.path.join(out, "merge_drops.parquet"), index=False)
    shutil_copy(os.path.join(d, "family_table.csv"), os.path.join(out, "family_table.csv"))
    # drop reasons by label: a gate that removes one class far more often than the other
    # reshapes that class's distribution and must be looked at
    by_label = {}
    if len(drops_src):
        t = drops_src.assign(r=drops_src.reason.str.split(":").str[0]).groupby(["r", "label"]).size().unstack(fill_value=0)
        by_label = {r: {str(k): int(v) for k, v in row.items()} for r, row in t.iterrows()}
    eval_counts = evals.drop_duplicates("group_id").groupby("stratum").size().to_dict()
    extra = {"inputs": inputs, "train_groups": int(train.group_id.nunique()), "train_files": int(len(train)),
             "eval_files": int(len(evals)), "drop_reasons_by_label": by_label, "history_match": hm,
             "eval_images_by_stratum": {k: int(v) for k, v in eval_counts.items()},
             "code_version": code_version(), "plan_id": plan["_plan_id"]}
    # training index for Part 2/3: dataset slug + path relative to the dataset root, so it
    # resolves under any /kaggle/input mount layout
    def rel(df):
        roots = {name: os.path.abspath(p) for name, p in inputs.items()}
        return df.assign(shard_rel=[os.path.relpath(os.path.join(sd, sh), roots[ds])
                                    for sd, sh, ds in zip(df.shard_dir, df.shard, df.dataset)])
    idx_cols = ["sample", "dataset", "shard_rel", "label", "block", "role", "stratum", "source", "gen",
                "family", "group_id", "member", "crop_box", "window_box", "crop_in_window", "control",
                "applied_qf", "scale_factor", "pixel_sha", "out_sha"]
    tr_idx = rel(train)
    tr_idx = tr_idx[[c for c in idx_cols if c in tr_idx.columns]]
    tr_idx = tr_idx[~tr_idx["control"].astype(str).isin(["True", "true", "1"])] if "control" in tr_idx else tr_idx
    _clean_obj(tr_idx).to_parquet(os.path.join(out, "train_index.parquet"), index=False)
    ev_idx = rel(evals)
    _clean_obj(ev_idx[[c for c in idx_cols + ["seen_family", "derived"] if c in ev_idx.columns]]).to_parquet(
        os.path.join(out, "eval_index.parquet"), index=False)
    merge.write_report(os.path.join(out, "REPORT.md"), gates, extra)
    blocking_failed = [g.name for g in gates if g.blocking and g.passed is False]
    res = {"gates": {g.name: g.passed for g in gates}, "blocking_failed": blocking_failed, "out": out, **extra}
    _save_json(os.path.join(out, "gates.json"), res)
    for g in gates:
        log(f"  {'PASS' if g.passed else ('report' if g.passed is None else 'FAIL'):6s} {g.name}")
    return res


def shutil_copy(a: str, b: str) -> None:
    import shutil
    shutil.copyfile(a, b)


def _quotas(S: dict) -> dict[str, int]:
    of, cf, oi = S["openfake"]["quota"], S["cf"]["quota"], S["openimages"]["quota"]
    q = {"B-fake-openfake": of["B-fake"], "B-fake-civitai": of["civitai-fake"], "B-real-laion": of["B-real"],
         "A-win-laion": of["A-win"], "B-fake-cf": cf["B-fake"], "B-real-cf": cf["B-real"],
         "B-real-openimages": oi["B-real"], "A-win-openimages": oi["A-win"], "C-win-openimages": oi["C-win"],
         "B-real-wikiart": S["wikiart"]["quota"]["B-real"], "B-fake-genimage": S["genimage"]["quota"]["B-fake"],
         "A-pair-dda": S["dda"]["quota"]["A-pair"],
         "C-pair-bfree": S["bfree"]["quota"]["C-pair"] if bfree_enabled(S) else 0}
    return {k: v for k, v in q.items() if v}        # a source switched off in NB-0 (quota 0) is not a D1 target


def publish_manifest(out: str, *, human_ok: bool, log: Log = print) -> str:
    with open(os.path.join(out, "gates.json")) as f:
        g = json.load(f)
    if g["blocking_failed"]:
        raise RuntimeError(f"blocking gates failed: {g['blocking_failed']} — fix the named sources first")
    if not human_ok:
        raise RuntimeError("look at the contact sheets first, then call with human_ok=True")
    return envmod.publish_dataset(out, "aigi-manifest-v1", "AIGI training manifest v1", log=log)

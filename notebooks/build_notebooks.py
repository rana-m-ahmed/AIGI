"""Generates the ten Kaggle notebooks (run: python notebooks/build_notebooks.py).
NB-0..6: data (CPU). NB-7..9: generation, training, evaluation (GPU T4 x2)."""
from __future__ import annotations

import hashlib
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
# Commit every generated notebook installs. Default "main" (prints a loud warning in the notebook);
# for a real run: AIGI_COMMIT=<sha> python notebooks/build_notebooks.py, then upload those notebooks.
COMMIT_PIN = os.environ.get("AIGI_COMMIT", "main")
NB9_REPORT_T3 = os.environ.get("AIGI_NB9_REPORT_T3", "").strip().lower() in {"1", "true", "yes"}

SETUP = r'''# ---- SETUP (identical in every notebook) -----------------------------------------------
# Kaggle settings for this notebook: Accelerator = __ACCEL__, Internet = ON, Persistence = files.
# Secrets (Add-ons > Secrets, tick each for this notebook):
#   GITHUB_TOKEN     fine-grained, read-only "Contents" on the private rana-m-ahmed/AIGI repo
#   HF_TOKEN         Hugging Face read token (DINOv3/AIGI-Now terms accepted on the website)
#   KAGGLE_USERNAME, KAGGLE_KEY   from kaggle.json, used to publish private output datasets
REPO = "rana-m-ahmed/AIGI"              # private repo (fine-grained read-only token in GITHUB_TOKEN)
COMMIT = "__COMMIT__"                   # pinned at build time: AIGI_COMMIT=<sha> python notebooks/build_notebooks.py
HF_WHEEL_REPO = ""                      # optional fallback: "user/aigi-ingest" model repo holding the wheel

import os, sys, subprocess, glob
NB_NAME = "__NB_NAME__"
FIXTURE = bool(os.environ.get("AIGI_FIXTURES"))          # local end-to-end tests only

def _secret(k):
    if os.environ.get(k):
        return os.environ[k]
    try:
        from kaggle_secrets import UserSecretsClient
        v = UserSecretsClient().get_secret(k)
        if v:
            os.environ[k] = v
        return v
    except Exception:
        return None

def _pip(args, secret=""):
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input", *args],
                       capture_output=True, text=True)
    if r.returncode:
        out = (r.stdout + r.stderr)[-3000:]
        raise RuntimeError(out.replace(secret, "***") if secret else out)

def _attached(slug):
    for c in [f"/kaggle/input/{slug}"] + glob.glob(f"/kaggle/input/*/{slug}") + glob.glob(f"/kaggle/input/datasets/*/{slug}"):
        if os.path.isdir(c):
            return c
    return None

_whl = []
if not FIXTURE:
    # Overnight chain: credentials from the private dataset aigi-creds (Kaggle unlinks notebook
    # Secrets on every API push) and the code from the private dataset aigi-code (wheel + COMMIT).
    _creds = _attached("aigi-creds")
    if _creds:
        import json as _cj
        for _k, _v in _cj.load(open(os.path.join(_creds, "creds.json"))).items():
            os.environ.setdefault(_k, str(_v))           # never printed
    for k in ("GITHUB_TOKEN", "HF_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        _secret(k)
    _code = _attached("aigi-code")
    _whl = sorted(glob.glob(os.path.join(_code, "*.whl"))) if _code else []
if _whl:
    COMMIT = open(os.path.join(_code, "COMMIT")).read().strip()
    _pip(["--no-deps", "--force-reinstall", _whl[-1]])
elif not FIXTURE:
    tok = os.environ.get("GITHUB_TOKEN", "")
    try:
        url = (f"git+https://x-access-token:{tok}@github.com/{REPO}.git@{COMMIT}" if tok
               else f"git+https://github.com/{REPO}.git@{COMMIT}")
        _pip(["--no-deps", "--force-reinstall", url], secret=tok)          # never prints the token
    except Exception as e:
        if not HF_WHEEL_REPO:
            raise
        print("GitHub install failed, using the Hugging Face wheel:", str(e)[:300])
        from huggingface_hub import hf_hub_download, list_repo_files
        whl = sorted(f for f in list_repo_files(HF_WHEEL_REPO, token=os.environ.get("HF_TOKEN")) if f.endswith(".whl"))[-1]
        _pip(["--no-deps", "--force-reinstall", hf_hub_download(HF_WHEEL_REPO, whl, token=os.environ.get("HF_TOKEN"))])
if not FIXTURE:
    # extras only, no dependency resolution: Kaggle's numpy/pandas/torch stay untouched
    _pip(["--no-deps", *__EXTRAS__])
    # record the EXACT commit that was installed (a branch name like "main" is not reproducible)
    import json as _json
    from importlib.metadata import distribution
    try:
        _du = _json.loads(distribution("aigi-ingest").read_text("direct_url.json") or "{}")
        os.environ["AIGI_CODE_VERSION"] = _du.get("vcs_info", {}).get("commit_id", COMMIT)[:12]
    except Exception:
        os.environ["AIGI_CODE_VERSION"] = COMMIT
    import re as _re
    if not _re.fullmatch(r"[0-9a-f]{7,40}", COMMIT):
        print("=" * 78)
        print("WARNING: COMMIT =", repr(COMMIT), "is a branch, not a SHA. Notebooks of one run may")
        print("install DIFFERENT code. Pin the SHA", os.environ["AIGI_CODE_VERSION"], "in every notebook.")
        print("=" * 78)
    if not os.environ.get("KAGGLE_USERNAME") or not (os.environ.get("KAGGLE_KEY") or os.environ.get("KAGGLE_API_TOKEN")):
        print("NOTE: Kaggle credentials missing: outputs cannot be published automatically")

import importlib, aigi_ingest
from aigi_ingest import jobs, env as aenv__TRAIN_IMPORT__
print("aigi_ingest", aigi_ingest.__version__, "| code", os.environ.get("AIGI_CODE_VERSION", "local"),
      "| fixture" if FIXTURE else "| kaggle")
PLAN_DIR = os.environ.get("AIGI_PLAN_DIR")          # None on Kaggle: the attached aigi-plan-v1 is used
OUT_ROOT = os.environ.get("AIGI_OUT_ROOT")          # None on Kaggle: /kaggle/working or scratch
PUBLISH = not FIXTURE
LOG = jobs.make_logger(os.path.join(OUT_ROOT or "/kaggle/working", "logs", f"{NB_NAME}.log"))
'''

NBS = {
    "nb0_plan": {
        "title": "NB-0 · Plan (metadata only)",
        "time": "~1-1.5 h (phase A ~40 min, then phase B after your review)",
        "inputs": "Attach: `tiny-genimage`, a WikiArt mirror (slug `wikiart`), `coco-2017-dataset`; "
                  "after review also your `aigi-family-table` dataset.",
        "body": [
            ("md", "**Phase A** (no reviewed table attached): indexes Parquet metadata over HTTP, drafts the "
                   "generator-to-family table and stops. Download `family_table_DRAFT.csv` from the output, "
                   "review every row (family, base, vae, role; `reviewed=True`), upload it as a private dataset "
                   "named `aigi-family-table`, attach it and run again.\n\n**Phase B** (reviewed table attached): "
                   "survey, benchmark, plans; publishes `aigi-plan-v1`."),
            ("code", '''import json, pandas as pd
SPEC_OVERRIDES = {}      # e.g. {"openfake": {"quota": {"B-fake": 12000}}}
if FIXTURE:
    SPEC_OVERRIDES = json.load(open(os.path.join(os.environ["AIGI_FIXTURES"], "spec_overrides.json")))
plan_dir = PLAN_DIR or "/kaggle/working/aigi-plan-v1"
reviewed = None if FIXTURE else jobs.find_reviewed_table()
print("reviewed family table:", reviewed)
res = jobs.nb0_plan(plan_dir, spec_overrides=SPEC_OVERRIDES, reviewed_table=reviewed,
                    auto_approve=FIXTURE, publish=PUBLISH, log=LOG)
print(res["status"])'''),
            ("code", '''draft = pd.read_csv(os.path.join(plan_dir, "family_table_DRAFT.csv"))
print(len(draft), "generators;", int(draft.needs_review.sum()), "flagged for review")
# Optional time-saver: mark rule-matched rows reviewed, leave flagged rows for you to fix.
# Still skim every row: a wrong role (train / t2 / t3) is the most likely source of leakage.
flagged = jobs.approve_unflagged(os.path.join(plan_dir, "family_table_DRAFT.csv"),
                                 os.path.join(plan_dir, "family_table_REVIEWED_partial.csv"))
print(len(flagged), "rows still need a decision (family, base, vae, role, reviewed=True)")
flagged.head(60)'''),
            ("code", '''if res["status"] == "planned":
    p = res["plan"]
    print(json.dumps(p["bench"], indent=1))
    print(json.dumps(p["costs"], indent=1))
    print("DDA:", {k: v for k, v in p["dda"].items() if k != "part_urls" and k != "peek_names"})
    print("watermark model:", p["watermark"])'''),
        ],
    },
    "nb1_openfake": {"title": "NB-1 · Ingest OpenFake", "time": "~2-3 h",
                     "inputs": "Attach `aigi-plan-v1`.", "fn": "nb1_openfake", "slug": "aigi-src-openfake"},
    "nb2_cf": {"title": "NB-2 · Ingest Community Forensics", "time": "~2-3 h",
               "inputs": "Attach `aigi-plan-v1`.", "fn": "nb2_cf", "slug": "aigi-src-cf"},
    "nb3_reals": {"title": "NB-3 · Ingest Open Images, WikiArt, GenImage-tiny", "time": "~1.5-3 h",
                  "inputs": "Attach `aigi-plan-v1`, `tiny-genimage`, the WikiArt mirror (`wikiart`).",
                  "fn": "nb3_reals", "slug": "aigi-src-reals"},
    "nb4_pairs": {"title": "NB-4 · Ingest aligned pairs (DDA stream, B-Free range reads)", "time": "~2-3 h",
                  "inputs": "Attach `aigi-plan-v1`, `coco-2017-dataset`. Needs ~20 GB scratch for the pair spool.",
                  "fn": "nb4_pairs", "slug": "aigi-src-pairs"},
    "nb5_eval": {"title": "NB-5 · Evaluation sets (original bytes)", "time": "~1-3 h",
                 "inputs": "Attach `aigi-plan-v1` and any local evaluation sets you have (`chameleon`, `wildrf`, "
                           "`synthwildx`, `so-fake-ood`). Each group is published as `aigi-eval-v1-<group>` and "
                           "deleted locally before the next, so disk peaks at the largest group.",
                 "fn": "nb5_eval", "slug": "aigi-eval-v1"},
}


def ingest_body(fn: str, slug: str) -> list:
    return [
        ("code", f'''out_dir = os.path.join(OUT_ROOT, "{slug}") if OUT_ROOT else None
aenv.preflight(aenv.load_env(require_hf=False), log=LOG)
res = jobs.{fn}(plan_dir=PLAN_DIR, out_dir=out_dir, publish=PUBLISH, log=LOG)
print("complete:", res["complete"], "| GB:", res["gb"])'''),
        ("md", "If `complete` is False the 11-hour watchdog stopped the run cleanly: **re-run the notebook** "
               "(attach this notebook's previous output if the session ended) and it resumes from the last "
               "committed shard. Drop reasons per source are in the `*.drops.parquet` files."),
        ("code", '''import json
summ = res.get("summaries") or {g: r for g, r in res.get("groups", {}).items()}
print(json.dumps({k: {kk: v.get(kk) for kk in ("complete", "counts", "drops", "elapsed_s", "failed_sources")}
                  for k, v in summ.items() if not k.startswith("_") and isinstance(v, dict)},
                 indent=1, default=str)[:6000])'''),
    ]


CPU_EXTRAS = ["stream-unzip", "stream-inflate", "pycryptodome", "invisible-watermark", "PyWavelets"]
GPU_EXTRAS = ["timm>=1.0.20"]


AUDIT_RUN = '''from aigi_train import dataaudit
roots = {d: os.path.join(OUT_ROOT, d) for d in os.listdir(OUT_ROOT)} if FIXTURE else None
MANIFEST = os.path.join(OUT_ROOT, "aigi-manifest-v1") if FIXTURE else tjobs.find_input("train_index.parquet")
GEN = os.path.join(OUT_ROOT, "aigi-gen-v1") if FIXTURE else tjobs.find_input("gen_index.parquet")
assert GEN, "attach the NB-7 output: the audit must cover the generated pairs too"
OVERRIDES = {"audit": {"workers": 1, "probe_units": 200}} if FIXTURE else {}
res = dataaudit.run_audit([os.path.join(MANIFEST, "train_index.parquet"), os.path.join(GEN, "gen_index.parquet")],
                          os.path.join(MANIFEST, "eval_manifest.parquet"), roots,
                          os.path.join(OUT_ROOT, "aigi-audit-v1") if FIXTURE else "/kaggle/working/aigi-audit-v1",
                          overrides=OVERRIDES, log=LOG)'''

AUDIT_SHOW = '''from IPython.display import Markdown, display
OUT = os.path.join(OUT_ROOT, "aigi-audit-v1") if FIXTURE else "/kaggle/working/aigi-audit-v1"
display(Markdown(open(os.path.join(OUT, "AUDIT.md")).read()))'''

AUDIT_NBS = {
    "nb7b_audit": {
        "title": "NB-7b · Final data audit (the data NB-8 will train on)",
        "time": "~30-60 min (CPU)",
        "inputs": "Attach `aigi-manifest-v1`, every `aigi-src-*` dataset and the NB-7 output.",
        "body": [("code", AUDIT_RUN), ("code", AUDIT_SHOW)],
    },
}


def setup_cell(name: str, gpu: bool, extras: list | None = None) -> str:
    ex = extras if extras is not None else (GPU_EXTRAS if gpu else CPU_EXTRAS)
    return (SETUP.replace("__NB_NAME__", name).replace("__COMMIT__", COMMIT_PIN)
            .replace("__ACCEL__", "GPU T4 x2" if gpu else "None (CPU)")
            .replace("__EXTRAS__", repr(ex))
            .replace("__TRAIN_IMPORT__", "\nfrom aigi_train import jobs as tjobs, testing as ttest"
                     if gpu or name in AUDIT_NBS else ""))


def build_nb(name: str, d: dict) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}
    gpu = d.get("gpu", False)
    cells = [nbf.v4.new_markdown_cell(
        f"# {d['title']}\n\n**Expected time:** {d['time']}  \n**Inputs:** {d['inputs']}  \n"
        "**Run as:** *Save Version → Save & Run All (Commit)*, Internet ON, "
        + ("accelerator **GPU T4 x2**." if gpu else "no accelerator."))]
    cells.append(nbf.v4.new_code_cell(setup_cell(name, gpu, d.get("extras"))))
    body = d.get("body") or ingest_body(d["fn"], d["slug"])
    for kind, src in body:
        cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    for i, c in enumerate(cells):   # stable ids: regenerating an unchanged notebook gives identical bytes
        c["id"] = hashlib.sha1(f"{name}:{i}".encode()).hexdigest()[:8]
    nb.cells = cells
    return nb


NB6 = {
    "title": "NB-6 · Merge, verify, report",
    "time": "~1.5-2 h + ~30 min human spot check",
    "inputs": "Attach `aigi-plan-v1`, `aigi-src-openfake`, `aigi-src-cf`, `aigi-src-reals`, `aigi-src-pairs` and "
              "every `aigi-eval-v1-*` dataset.",
    "body": [
        ("code", '''import json
inputs = None
if FIXTURE:
    inputs = {s: os.path.join(OUT_ROOT, s) for s in
              ("aigi-src-openfake", "aigi-src-cf", "aigi-src-reals", "aigi-src-pairs", "aigi-eval-v1")}
out_dir = os.path.join(OUT_ROOT, "aigi-manifest-v1") if OUT_ROOT else None
res = jobs.nb6_merge(inputs=inputs, plan_dir=PLAN_DIR, out_dir=out_dir, publish=PUBLISH,
                     probe_per_block=400 if FIXTURE else 6000, log=LOG)
print(json.dumps(res.get("drop_reasons_by_label", {}), indent=1))
print("blocking gates failed:", res["blocking_failed"])'''),
        ("code", '''from IPython.display import Markdown, Image as IPImage, display
display(Markdown(open(os.path.join(res["out"], "REPORT.md")).read()[:20000]))'''),
        ("md", "**D10 human spot check:** open every sheet below. Under 3% of crops may look wrong "
               "(junk, mislabelled, watermark, text-only). Then set `HUMAN_OK = True` and run the last cell."),
        ("code", '''sheets = sorted(glob.glob(os.path.join(res["out"], "contact_sheets", "*.png")))
for s in sheets[:40]:
    print(os.path.basename(s)); display(IPImage(filename=s, width=480))'''),
        ("code", '''HUMAN_OK = False      # <- set True after looking at every contact sheet
if PUBLISH:
    jobs.publish_manifest(res["out"], human_ok=HUMAN_OK)
else:
    print("fixture run: not publishing")'''),
    ],
}


FX_ROOTS = (
    'roots = {d: os.path.join(OUT_ROOT, d) for d in os.listdir(OUT_ROOT)} if FIXTURE else None\n'
    'MANIFEST = os.path.join(OUT_ROOT, "aigi-manifest-v1") if FIXTURE else None   # Kaggle: found under /kaggle/input\n')

NB7_RUN = FX_ROOTS + '''import torch
print(torch.cuda.device_count(), "GPU(s)")
OVERRIDES = {}      # e.g. {"gen": {"max_windows": 2000}} for a quick first run
res = tjobs.nb7_generate(manifest_dir=MANIFEST, roots=roots,
                         out_dir=os.path.join(OUT_ROOT, "aigi-gen-v1") if FIXTURE else None,
                         plan_dir=PLAN_DIR, overrides=OVERRIDES,
                         devices=[torch.device("cpu")] if FIXTURE else None,
                         vae_loader=ttest.vae_stub if FIXTURE else None, log=LOG,
                         publish=PUBLISH and bool(os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY")))   # else: attach this output
print("complete:", res["complete"], "| files:", res["n_files"], "| blocking gates failed:", res.get("blocking_failed"))
assert not res.get("blocking_failed"), "a blocking data gate failed: do not train on this output"'''

NB7_GATES = '''import json
print(json.dumps({k: {kk: v.get(kk) for kk in ("passed", "blocks", "acc")} for k, v in res.get("gates", {}).items()},
                 indent=1, default=str)[:4000])'''

NB8_CFG = FX_ROOTS + '''NAME = "dinov3l-lora"         # one name per experiment; resumes match on it
OVERRIDES = {}                # E5 ablations, e.g. {"optim": {"pair_rank_weight": 0.0}} or {"model": {"head_layers": [-1]}}
RUN_E2 = False                # frozen-backbone bias-injection probe (paper experiment E2), ~30 min on GPU 0
if FIXTURE:
    OVERRIDES = ttest.TINY_OVERRIDES
    os.environ["AIGI_CPU_RANKS"] = "2"
out_dir = os.path.join(OUT_ROOT, f"aigi-train-{NAME}") if FIXTURE else None'''

NB8_E2 = '''if RUN_E2 or FIXTURE:
    e2 = tjobs.e2_bias_probe(manifest_dir=MANIFEST, roots=roots, out_dir=out_dir or "/kaggle/working/e2",
                             n=200 if FIXTURE else 4000,
                             model_overrides=ttest.TINY_MODEL if FIXTURE else None, log=LOG)'''

NB8_RUN = '''res = tjobs.nb8_train(manifest_dir=MANIFEST, gen_dir=os.path.join(OUT_ROOT, "aigi-gen-v1") if FIXTURE else None,
                     roots=roots, out_dir=out_dir, overrides=OVERRIDES, name=NAME,
                     device="cpu" if FIXTURE else None, workers=0 if FIXTURE else None, log=LOG)
print({k: v for k, v in res.items() if k != "preflight"})
assert res["exit_code"] == 0, "training failed: read the log above"'''

NB9_RUN = (FX_ROOTS + '''REPORT_T3 = bool(FIXTURE) or __NB9_REPORT_T3__
MAX_PER_ROLE = None     # None evaluates every available sample
ROBUSTNESS = ("jpeg75", "resize0.5", "blur1.0", "resize0.75+jpeg75")
MODELS = None                 # None = every final_ema.pt under /kaggle/input (two = ensemble)
if FIXTURE:
    MODELS = sorted(glob.glob(os.path.join(OUT_ROOT, "aigi-train-*", "final_ema.pt")))
    ROBUSTNESS = ("jpeg75",)
rep_dir = os.path.join(OUT_ROOT, "aigi-eval-report") if FIXTURE else "/kaggle/working/aigi-eval-report"
res = tjobs.nb9_evaluate(model_paths=MODELS, manifest_dir=MANIFEST, roots=roots, out_dir=rep_dir,
                         report_t3=REPORT_T3, robustness=ROBUSTNESS, max_per_role=MAX_PER_ROLE,
                         pretrained=False if FIXTURE else None, log=LOG)''').replace(
    "__NB9_REPORT_T3__", str(NB9_REPORT_T3))

NB9_SHOW = '''from IPython.display import Markdown, display
import pandas as pd
print("Selected on T2:", res["best"], "|", res["selection"]["rule"], "|", res["selection"]["values"])
display(Markdown(open(os.path.join(rep_dir, "EVAL.md")).read()))
print("Metadata-only shortcut audit (balanced accuracy ~0.5 = no format/size shortcut):")
display(pd.DataFrame(res["nuisance_audit"]))'''

GPU_NBS = {
    "nb7_generate": {
        "title": "NB-7 · Generate aligned pairs (Part 2)", "gpu": True,
        "extras": GPU_EXTRAS + ["diffusers>=0.30"],
        "time": "~3-6 h for ~30k windows (both T4s, fp32 autoencoders)",
        "inputs": "Attach `aigi-manifest-v1`, `aigi-plan-v1` and the `aigi-src-*` datasets holding windows "
                  "(`aigi-src-openfake`, `aigi-src-reals`).",
        "body": [
            ("md", "Block A windows get a full autoencoder reconstruction (aligned fake), block C windows a "
                   "feathered local edit. The pairs then go through the **Part-1 pair pipeline** (gates, DDA JPEG "
                   "rule, crops, dedup, atomic shards), so they obey the same invariants. Re-running resumes."),
            ("code", NB7_RUN),
            ("code", NB7_GATES),
        ],
    },
    "nb8_train": {
        "title": "NB-8 · Fine-tune (Part 3, DDP on both T4s)", "gpu": True,
        "time": "one Kaggle session (~11 h) per run; re-run with the previous output attached to continue",
        "inputs": "Attach `aigi-manifest-v1`, `aigi-gen-v1`, every `aigi-src-*` dataset and, from the second "
                  "session on, this notebook's previous output.",
        "body": [
            ("md", "Pre-flight (first session only): an fp16 activation audit picks the fp32 residual level, a "
                   "micro-batch probe sizes the batch and a throughput test gives the session budget. Training then "
                   "runs under `torchrun` on both GPUs with checkpoints every 30 min, an 11 h watchdog, and OOM and "
                   "hang recovery."),
            ("code", NB8_CFG),
            ("code", NB8_E2),
            ("code", NB8_RUN),
            ("md", "If `complete` is False the session budget was reached cleanly: **Save Version**, then run this "
                   "notebook again with this version's output attached. It continues from the last checkpoint."),
        ],
    },
    "nb9_evaluate": {
        "title": "NB-9 · Evaluate (R-cal thresholds, T2, one-time T3)", "gpu": True,
        "time": "~1-2 h (T2 + robustness grid); T3 adds ~1 h",
        "inputs": "Attach `aigi-manifest-v1`, every `aigi-eval-v1-*` and `aigi-src-*` dataset, and the NB-8 "
                  "output(s) (two outputs = ensemble).",
        "body": [
            ("md", "Thresholds come from **R-cal reals only**: global split-conformal and condition-conditional "
                   "(Mondrian) thresholds at 5% and 1% target FPR. Model selection uses **T2 only**. Set "
                   "`REPORT_T3 = True` once, for the final report."),
            ("code", NB9_RUN),
            ("code", NB9_SHOW),
        ],
    },
}


# ------------------------------------------------------------------ overnight chain (one account)
# Stage notebooks for aigi_ingest.chain: same SETUP, unattended body, then chain.advance(). They are
# build artefacts tied to one commit (written into the aigi-code dataset), not committed notebooks.

CHAIN_NB0 = '''from aigi_ingest import chain
from aigi_ingest.config import Config
plan_dir = "/kaggle/working/aigi-plan-v1"
_rc = Config().run
try:
    # every NB-0 source must answer before planning (B-Free's server goes down for hours at a time);
    # still down after chain_source_wait_h: this session ends incomplete and the chain re-pushes NB-0
    from aigi_ingest.spec import spec as _spec
    _wait = [aenv.Endpoints().bfree_index] if jobs.bfree_enabled(_spec()) else []   # disabled: no wait
    if not chain.wait_reachable(_wait, hours=_rc.chain_source_wait_h,
                                poll_s=_rc.chain_poll_s, log=LOG):
        raise RuntimeError("B-Free server unreachable: planning postponed to the next session")
    res = jobs.nb0_plan(plan_dir, reviewed_table=None, publish=False, log=LOG)          # phase A
    if res["status"] == "needs_review":
        rev = os.path.join(plan_dir, "family_table_REVIEWED.csv")
        excl = jobs.auto_review_conservative(res["draft"], rev)                       # unattended review
        LOG(f"auto-review: {len(excl)} flagged training generators EXCLUDED: {excl['gen'].tolist()[:80]}")
        res = jobs.nb0_plan(plan_dir, reviewed_table=rev, publish=PUBLISH, log=LOG)   # phase B
    out = {"complete": res["status"] == "planned"}
except Exception as e:
    out = {"complete": False, "error": f"{type(e).__name__}: {str(e)[:400]}"}
    LOG(f"!! NB-0 failed: {out['error']}")
_adv = chain.advance("nb0_plan", out, log=LOG)
print(_adv)
assert out["complete"] or _adv["pushed"], out      # a stage that re-pushed itself is not a failure'''


def chain_ingest(fn: str) -> str:
    return f'''from aigi_ingest import chain
aenv.preflight(aenv.load_env(require_hf=False), log=LOG)
try:
    res = jobs.{fn}(plan_dir=PLAN_DIR, out_dir=None, publish=PUBLISH, log=LOG)
    out = {{"complete": bool(res["complete"])}}
    print("complete:", res["complete"], "| GB:", res["gb"])
except Exception as e:
    out = {{"complete": False, "error": f"{{type(e).__name__}}: {{str(e)[:400]}}"}}
    LOG(f"!! {fn} failed: {{out['error']}}")
_adv = chain.advance("{fn}", out, log=LOG)
print(_adv)
assert out["complete"] or _adv["pushed"], out      # a stage that re-pushed itself is not a failure'''


CHAIN_NB6 = '''from aigi_ingest import chain
import json
res = jobs.nb6_merge(publish=PUBLISH, log=LOG)
print(json.dumps(res.get("drop_reasons_by_label", {}), indent=1))
LOG(f"blocking gates failed: {res['blocking_failed']}")
if not res["blocking_failed"]:
    # unattended: every blocking gate passed; D10 (contact sheets) stays for the morning review
    jobs.publish_manifest(res["out"], human_ok=True, log=LOG)
out = {"complete": not res["blocking_failed"], "no_retry": True}
print(chain.advance("nb6_merge", out, log=LOG))
assert out["complete"], res["blocking_failed"]'''

CHAIN_BODIES = {"nb0_plan": CHAIN_NB0, "nb1_openfake": chain_ingest("nb1_openfake"), "nb2_cf": chain_ingest("nb2_cf"),
                "nb3_reals": chain_ingest("nb3_reals"), "nb4_pairs": chain_ingest("nb4_pairs"),
                "nb5_eval": chain_ingest("nb5_eval"), "nb6_merge": CHAIN_NB6}


def build_chain_nb(name: str) -> nbf.NotebookNode:
    d = NB6 if name == "nb6_merge" else NBS[name]
    return build_nb(f"chain-{name}", {"title": d["title"] + " (overnight chain)", "time": d["time"],
                                      "inputs": "attached by aigi_ingest.chain (credentials, code, inputs)",
                                      "body": [("code", CHAIN_BODIES[name])]})


def build_chain(out_dir: str, t0: float) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    for name in CHAIN_BODIES:
        nbf.write(build_chain_nb(name), os.path.join(out_dir, f"{name}.ipynb"))
    import json
    with open(os.path.join(out_dir, "chain.json"), "w") as f:
        json.dump({"t0": t0, "commit": COMMIT_PIN, "stages": list(CHAIN_BODIES)}, f)
    return list(CHAIN_BODIES)


def main() -> None:
    for name, d in NBS.items():
        nbf.write(build_nb(name, d), os.path.join(HERE, f"{name}.ipynb"))
    nbf.write(build_nb("nb6_merge", NB6), os.path.join(HERE, "nb6_merge.ipynb"))
    for name, d in {**GPU_NBS, **AUDIT_NBS}.items():
        nbf.write(build_nb(name, d), os.path.join(HERE, f"{name}.ipynb"))
    print("wrote", len(NBS) + 1 + len(GPU_NBS) + len(AUDIT_NBS), "notebooks")


if __name__ == "__main__":
    main()

"""Unattended Part-1 chain on ONE Kaggle account: NB-0 -> NB-1..NB-5 -> NB-6.

Every stage is its own private notebook (kernel). A stage that finishes pushes its successors
with the Kaggle API. Kaggle unlinks notebook Secrets on every API push, so credentials come from
a private dataset `aigi-creds` (creds.json) attached to every stage; the code comes from a private
dataset `aigi-code` (wheel, COMMIT, chain.json and the prebuilt stage notebooks, all top-level).

Fan-out is capped at three running stages: nb0 -> nb1, nb2, nb3; nb1 -> nb4; nb2 -> nb5. Whichever
of nb1..nb5 finishes and finds every Part-1 output dataset ready pushes nb6 (once per chain run).
A stage that ends incomplete (11 h watchdog) or raises publishes what it committed as
`<output>-partial` and re-pushes itself with it attached (resume), at most MAX_ATTEMPTS runs.

Orchestration only: nothing here reads images or labels. Only the setup cell and this module touch
credentials; every CLI output is passed through env.redact before it is logged."""
from __future__ import annotations

import glob
import json
import os
import random
import shutil
import subprocess
import sys
import time

from . import env as envmod

CODE_DS, CREDS_DS = "aigi-code", "aigi-creds"
GENIMAGE, WIKIART, COCO = "yangsangtai/tiny-genimage", "steubk/wikiart", "awsaf49/coco-2017-dataset"
CLI_VERSION = "2.2.5"            # verified locally with new-style (KGAT_) tokens
MAX_ATTEMPTS = 3
EVAL_OUTPUTS = ["aigi-eval-v1-t2", "aigi-eval-v1-t3-openfake", "aigi-eval-v1-t3-bench"]
SRC_OUTPUTS = ["aigi-src-openfake", "aigi-src-cf", "aigi-src-reals", "aigi-src-pairs"]

# "@slug" = a dataset of the chain's own account
STAGES: dict[str, dict] = {
    "nb0_plan": {"kernel": "aigi-nb0-plan", "inputs": [GENIMAGE, WIKIART, COCO],
                 "next": ["nb1_openfake", "nb2_cf", "nb3_reals"], "outputs": ["aigi-plan-v1"]},
    "nb1_openfake": {"kernel": "aigi-nb1-openfake", "inputs": ["@aigi-plan-v1"],
                     "next": ["nb4_pairs"], "outputs": ["aigi-src-openfake"]},
    "nb2_cf": {"kernel": "aigi-nb2-cf", "inputs": ["@aigi-plan-v1"],
               "next": ["nb5_eval"], "outputs": ["aigi-src-cf"]},
    "nb3_reals": {"kernel": "aigi-nb3-reals", "inputs": ["@aigi-plan-v1", GENIMAGE, WIKIART],
                  "next": [], "outputs": ["aigi-src-reals"]},
    "nb4_pairs": {"kernel": "aigi-nb4-pairs", "inputs": ["@aigi-plan-v1", COCO],
                  "next": [], "outputs": ["aigi-src-pairs"]},
    "nb5_eval": {"kernel": "aigi-nb5-eval", "inputs": ["@aigi-plan-v1"],
                 "next": [], "outputs": EVAL_OUTPUTS},
    "nb6_merge": {"kernel": "aigi-nb6-merge",
                  "inputs": ["@aigi-plan-v1"] + [f"@{s}" for s in SRC_OUTPUTS + EVAL_OUTPUTS],
                  "next": [], "outputs": ["aigi-manifest-v1"]},
}
FEEDS_NB6 = ("nb1_openfake", "nb2_cf", "nb3_reals", "nb4_pairs", "nb5_eval")

_clock, _sleep = time.time, time.sleep      # replaceable together in tests (a fake clock)


def owner() -> str:
    return envmod.secret("KAGGLE_USERNAME")


def _ref(s: str, user: str) -> str:
    return f"{user}/{s[1:]}" if s.startswith("@") else s


def metadata(stage: str, user: str, *, extra_datasets: tuple = ()) -> dict:
    st = STAGES[stage]
    ds = [_ref(s, user) for s in st["inputs"]] + [f"{user}/{CREDS_DS}", f"{user}/{CODE_DS}", *extra_datasets]
    return {"id": f"{user}/{st['kernel']}", "title": st["kernel"], "code_file": f"{stage}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": list(dict.fromkeys(ds)), "kernel_sources": [],
            "competition_sources": [], "model_sources": []}


# ------------------------------------------------------------------ Kaggle API (via env.kaggle_run)

def ensure_cli(target: str = "/kaggle/tmp/kaggle-cli", log=print) -> None:
    """Isolated install of a CLI that accepts new-style tokens (see env.kaggle_run)."""
    if os.environ.get("AIGI_KAGGLE_CLI_PATH"):
        return
    if not os.path.isdir(os.path.join(target, "kaggle")):
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input", "--target", target,
                            f"kaggle=={CLI_VERSION}", "six"], capture_output=True, text=True)   # 2.2.5 imports six undeclared
        if r.returncode:
            raise RuntimeError("Kaggle CLI install failed: " + envmod.redact((r.stdout + r.stderr)[-2000:]))
    os.environ["AIGI_KAGGLE_CLI_PATH"] = target
    log(f"[chain] Kaggle CLI {CLI_VERSION} ready (isolated)")


def dataset_ready(ref: str) -> bool:
    r = envmod.kaggle_run(["datasets", "status", ref], timeout=300)
    return r.returncode == 0 and "ready" in r.stdout.lower()


def wait_ready(refs: list[str], *, timeout_s: float = 3 * 3600, log=print) -> bool:
    t0, left = _clock(), list(refs)
    _sleep(30)                       # a just-created version is briefly reported as the old one
    while left and _clock() - t0 < timeout_s:
        left = [r for r in left if not dataset_ready(r)]
        if left:
            _sleep(60)
    if left:
        log(f"[chain] datasets not ready after {timeout_s / 3600:.1f} h: {left}")
    return not left


def last_run_epoch(kernel_ref: str) -> float | None:
    """lastRunTime of one of the account's kernels (None if it does not exist)."""
    user, slug = kernel_ref.split("/", 1)
    r = envmod.kaggle_run(["kernels", "list", "--mine", "--csv", "-s", slug, "--page-size", "50"], timeout=300)
    if r.returncode:
        return None
    import csv
    import io
    from datetime import datetime, timezone
    for row in csv.DictReader(io.StringIO(r.stdout.strip())):
        if row.get("ref") == kernel_ref and row.get("lastRunTime"):
            try:
                return datetime.fromisoformat(row["lastRunTime"].strip()).replace(tzinfo=timezone.utc).timestamp()
            except ValueError:
                return _clock()       # exists, time unparsable: treat as just run
    return None


def _code_dir() -> str:
    root = envmod.KAGGLE_INPUT
    for c in [os.path.join(root, CODE_DS)] + glob.glob(os.path.join(root, "*", CODE_DS)) + \
            glob.glob(os.path.join(root, "datasets", "*", CODE_DS)):
        if os.path.isfile(os.path.join(c, "chain.json")):
            return c
    raise FileNotFoundError("aigi-code dataset (wheel, COMMIT, chain.json, stage notebooks) is not attached")


def chain_t0() -> float:
    """Start of this chain run (written into the code dataset when the chain was launched)."""
    try:
        return float(json.load(open(os.path.join(_code_dir(), "chain.json")))["t0"])
    except Exception:  # noqa: BLE001
        return 0.0


def push(stage: str, *, extra_datasets: tuple = (), log=print, patience_s: float = 2 * 3600) -> bool:
    """`kaggle kernels push` the prebuilt stage notebook; retries with backoff (e.g. when the
    account is at its concurrent-session limit)."""
    user = owner()
    d = os.path.join("/kaggle/tmp", f"push-{stage}-{int(_clock())}")
    os.makedirs(d, exist_ok=True)
    shutil.copy(os.path.join(_code_dir(), f"{stage}.ipynb"), d)
    with open(os.path.join(d, "kernel-metadata.json"), "w") as f:
        json.dump(metadata(stage, user, extra_datasets=extra_datasets), f, indent=1)
    t0, wait = _clock(), 60
    while True:
        r = envmod.kaggle_run(["kernels", "push", "-p", d], timeout=600)
        out = envmod.redact((r.stdout + r.stderr).strip())[-1500:]
        if r.returncode == 0 and "error" not in out.lower():
            log(f"[chain] pushed {stage}: {out}")
            return True
        if _clock() - t0 > patience_s:
            log(f"[chain] GAVE UP pushing {stage} after {patience_s / 3600:.1f} h: {out}")
            return False
        log(f"[chain] push {stage} failed ({out}); retry in {wait} s")
        _sleep(wait)
        wait = min(wait * 2, 900)


# ------------------------------------------------------------------ stage bookkeeping

def attempt_no(stage: str, log=None) -> int:
    """1 + the attempt recorded in an attached `<slug>-partial` / `<kernel>-attempt` dataset of this
    stage. Only those datasets are read (not a recursive scan of every attached input, which also
    walked hundreds of thousands of files in the image datasets)."""
    root, n = envmod.KAGGLE_INPUT, 0
    for base in (root, os.path.join(root, "*"), os.path.join(root, "datasets", "*")):
        for suf in ("-partial", "-attempt"):
            for p in glob.glob(os.path.join(base, f"*{suf}", "chain_state.json")):
                try:
                    s = json.load(open(p))
                except Exception:  # noqa: BLE001
                    continue
                if s.get("stage") == stage:
                    n = max(n, int(s.get("attempt", 0)))
                    if log:
                        log(f"[chain] previous attempt {s.get('attempt')} recorded in {p}")
    return n + 1


def wait_reachable(urls: list[str], *, hours: float, poll_s: float, log=print) -> bool:
    """Probe every URL until all answer (any HTTP status < 500) or `hours` pass."""
    import requests
    t0 = _clock()
    while True:
        down = []
        for u in urls:
            try:
                if requests.get(u, timeout=30, stream=True).status_code >= 500:
                    down.append(u)
            except Exception:  # noqa: BLE001
                down.append(u)
        if not down:
            return True
        if _clock() - t0 + poll_s > hours * 3600:
            log(f"[chain] still unreachable after {(_clock() - t0) / 3600:.1f} h: {down}")
            return False
        log(f"[chain] unreachable: {down}; next probe in {poll_s / 60:.0f} min")
        _sleep(poll_s)


_TRANSIENT = ("connectionerror", "timeout", "timed out", "remotedisconnected", "chunkedencoding",
              "incompleteread", "brokenpipe", "connection reset", "connection aborted", "http 5", "http 429",
              "not finished after", "fetch failures", "temporary failure", "protocolerror", "sslerror",
              "maxretryerror", "unreachable", "429", "503", "502")


def is_transient(error: str | None) -> bool:
    """Worth another session? An incomplete run without an error (watchdog) or a network-type error
    is; a deterministic one (HTTP 401/403/404, KeyError, ValueError, ...) repeats identically: the
    first launch retried an HTTP 401 three times, ~5 h each."""
    if error and "quota" in error.lower():        # full private storage: only the owner can fix it
        return False
    return not error or any(t in error.lower() for t in _TRANSIENT)


def _partial_dirs(stage: str) -> list[tuple[str, str]]:
    """(local output dir, slug) of a stage's committed output, wherever _out_dir put it. NB-0: its
    plan dir once it holds indices (NB-0's `cached` reuses them from /kaggle/input on the retry)."""
    if stage == "nb0_plan":
        d = os.path.join(envmod.KAGGLE_WORKING, "aigi-plan-v1")
        return [(d, "aigi-plan-v1")] if glob.glob(os.path.join(d, "idx_*.parquet")) else []
    out = []
    for slug in STAGES[stage]["outputs"]:
        for base in (envmod.KAGGLE_WORKING, "/kaggle/tmp", "/kaggle/temp", "/tmp"):
            d = os.path.join(base, slug)
            if glob.glob(os.path.join(d, "**", "*.resume.jsonl"), recursive=True):
                out.append((d, slug))
                break
    return out


def advance(stage: str, res: dict, *, log=print) -> dict:
    """Call at the end of a stage notebook. Complete: push successors (and nb6 when every Part-1
    output is ready). Incomplete/failed: publish the committed output as `<slug>-partial` and push
    this stage again with it attached, up to MAX_ATTEMPTS runs."""
    ensure_cli(log=log)
    user = owner()
    attempt = attempt_no(stage, log=log)
    complete = bool(res.get("complete"))
    state = {"stage": stage, "attempt": attempt, "complete": complete, "t": _clock(),
             "error": res.get("error")}
    os.makedirs(envmod.KAGGLE_WORKING, exist_ok=True)
    with open(os.path.join(envmod.KAGGLE_WORKING, "chain_state.json"), "w") as f:
        json.dump(state, f)
    log(f"[chain] {stage} attempt {attempt}: complete={complete}")
    pushed: list[str] = []
    if complete:
        outs = [f"{user}/{s}" for s in STAGES[stage]["outputs"]]
        if not wait_ready(outs, log=log):
            log("[chain] outputs not ready: successors NOT pushed (re-run this stage's notebook later)")
            return {"pushed": pushed, **state}
        for nxt in STAGES[stage]["next"]:
            if push(nxt, log=log):
                pushed.append(nxt)
        if stage in FEEDS_NB6 and maybe_push_nb6(log=log):
            pushed.append("nb6_merge")
        return {"pushed": pushed, **state}
    if res.get("no_retry") or not is_transient(res.get("error")) or attempt >= MAX_ATTEMPTS:
        why = "deterministic error, a retry would repeat it" if res.get("error") and not is_transient(res.get("error")) \
            else f"{attempt} attempt(s)"
        log(f"[chain] {stage} incomplete ({why}): chain STOPS here (see the log)")
        return {"pushed": pushed, **state}
    extra = []
    for d, slug in _partial_dirs(stage):
        with open(os.path.join(d, "chain_state.json"), "w") as f:
            json.dump(state, f)
        try:
            envmod.publish_dataset(d, f"{slug}-partial", f"{slug} partial (resume)", log=log)
            extra.append(f"{user}/{slug}-partial")
        except Exception as e:  # noqa: BLE001
            log(f"[chain] could not publish the partial output of {slug}: {envmod.redact(str(e))[:300]}")
    if stage == "nb5_eval":   # finished eval groups are published datasets: attach them, they are skipped
        extra += [f"{user}/{s}" for s in EVAL_OUTPUTS if dataset_ready(f"{user}/{s}")]
    if not extra:             # nothing committed: record the attempt in a tiny dataset so the count holds
        d = os.path.join("/kaggle/tmp", f"{STAGES[stage]['kernel']}-attempt")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "chain_state.json"), "w") as f:
            json.dump(state, f)
        envmod.publish_dataset(d, f"{STAGES[stage]['kernel']}-attempt", f"{stage} attempt counter", log=log)
        extra.append(f"{user}/{STAGES[stage]['kernel']}-attempt")
    wait_ready(extra, log=log)
    if push(stage, extra_datasets=tuple(extra), log=log):
        pushed.append(stage)
    return {"pushed": pushed, **state}


def maybe_push_nb6(*, log=print) -> bool:
    """Push nb6 once per chain run, when every Part-1 output dataset is ready."""
    user = owner()
    refs = [f"{user}/{s}" for s in SRC_OUTPUTS + EVAL_OUTPUTS]
    missing = [r for r in refs if not dataset_ready(r)]
    if missing:
        log(f"[chain] nb6 waits for: {missing}")
        return False
    _sleep(random.uniform(0, 120))           # two stages finishing together: de-synchronise
    last = last_run_epoch(f"{user}/{STAGES['nb6_merge']['kernel']}")
    if last is not None and last >= chain_t0():
        log("[chain] nb6 already pushed in this chain run")
        return False
    return push("nb6_merge", log=log)

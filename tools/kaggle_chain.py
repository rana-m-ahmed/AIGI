"""Launch the overnight Part-1 chain (aigi_ingest.chain) on ONE Kaggle account, from this machine.
After it returns, the laptop can be switched off: every later stage is pushed by Kaggle itself.

    python tools/kaggle_chain.py --user ranamuhammadahmed6 --key-var KAGGLE_KEY [--dry-run]

Reads .env (the --key-var token and HF_TOKEN) without ever printing a value. Steps:
  1. refuse a dirty git tree (the chain must run exactly one commit);
  2. wheel from `git archive HEAD`, stage notebooks pinned to HEAD (build_notebooks.build_chain);
  3. private datasets `aigi-code` (wheel, COMMIT, chain.json, notebooks) and `aigi-creds`
     (creds.json: KAGGLE_USERNAME, KAGGLE_API_TOKEN, HF_TOKEN), created or versioned;
  4. wait until both are ready, then push NB-0 (`aigi-nb0-plan`)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "notebooks"))


def read_env(path: str) -> dict:
    out = {}
    for ln in open(path, encoding="utf-8"):
        if "=" in ln and not ln.lstrip().startswith("#"):
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


class Kaggle:
    """Local Kaggle CLI with one account's token; output redacted. Uploads run with cwd = folder and
    `-p .` (the Windows CLI breaks on absolute upload paths)."""

    def __init__(self, token: str) -> None:
        self.token = token
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("KAGGLE")}
        self.env["KAGGLE_API_TOKEN"] = token

    def __call__(self, *args, cwd=None, check=True) -> str:
        r = subprocess.run([sys.executable, "-m", "kaggle.cli", *args], env=self.env, cwd=cwd,
                           capture_output=True, text=True, timeout=3600)
        out = (r.stdout + r.stderr).replace(self.token, "***")
        if check and r.returncode:
            raise RuntimeError(f"kaggle {' '.join(args[:2])} failed: {out[-1500:]}")
        return out

    def ok(self, *args) -> bool:
        return subprocess.run([sys.executable, "-m", "kaggle.cli", *args], env=self.env,
                              capture_output=True, text=True, timeout=600).returncode == 0


def publish(k: Kaggle, folder: str, ref: str, title: str) -> None:
    with open(os.path.join(folder, "dataset-metadata.json"), "w") as f:
        json.dump({"title": title, "id": ref, "licenses": [{"name": "other"}]}, f)
    if k.ok("datasets", "status", ref):
        out = k("datasets", "version", "-p", ".", "-m", time.strftime("chain %Y-%m-%d %H:%M"), "-r", "tar", cwd=folder)
    else:
        out = k("datasets", "create", "-p", ".", "-r", "tar", cwd=folder)   # private by default
    print(f"  {ref}: {out.strip().splitlines()[-1] if out.strip() else 'ok'}")


def wait_ready(k: Kaggle, refs: list[str], timeout_s: float = 1800) -> None:
    time.sleep(30)
    t0 = time.time()
    for ref in refs:
        while "ready" not in k("datasets", "status", ref, check=False).lower():
            if time.time() - t0 > timeout_s:
                raise RuntimeError(f"{ref} not ready after {timeout_s:.0f} s")
            time.sleep(20)
        print(f"  {ref}: ready")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="Kaggle username the token belongs to")
    ap.add_argument("--key-var", default="KAGGLE_KEY", help=".env variable holding that account's API token")
    ap.add_argument("--env-file", default=os.path.join(ROOT, ".env"))
    ap.add_argument("--dry-run", action="store_true", help="build everything locally, upload nothing")
    ap.add_argument("--code-only", action="store_true",
                    help="only version aigi-code (new wheel + notebooks); no creds upload, no NB-0 push. "
                         "Stages that have not started yet pick it up; running ones keep what they mounted")
    ap.add_argument("--attach", nargs="*", default=[],
                    help="extra datasets for NB-0, e.g. <user>/aigi-plan-v1-partial (indices of a failed run)")
    a = ap.parse_args()

    if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                      capture_output=True, text=True).stdout.strip():
        sys.exit("commit first: the chain must run exactly one commit (git tree is dirty)")
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    E = read_env(a.env_file)
    missing = [v for v in (a.key_var, "HF_TOKEN") if not E.get(v)]
    if missing:
        sys.exit(f"{a.env_file} lacks {missing} (values are never printed)")
    k = Kaggle(E[a.key_var])
    mine = "" if a.dry_run else k("kernels", "list", "--mine", "--csv", "--page-size", "5")
    if not a.dry_run and f"{a.user}/" not in mine:
        sys.exit(f"the token in {a.key_var} does not list kernels of {a.user}: wrong account?")

    work = tempfile.mkdtemp(prefix="aigi-chain-")
    code, creds, push_dir = (os.path.join(work, d) for d in ("aigi-code", "aigi-creds", "push"))
    try:
        print(f"== code @ {sha[:12]}")
        src = os.path.join(work, "src")
        os.makedirs(src)
        arc = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT, capture_output=True, check=True).stdout
        import io
        import tarfile
        tarfile.open(fileobj=io.BytesIO(arc)).extractall(src)
        subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", code, src], check=True)
        with open(os.path.join(code, "COMMIT"), "w") as f:
            f.write(sha)
        os.environ["AIGI_COMMIT"] = sha
        import build_notebooks as bn
        bn.COMMIT_PIN = sha
        stages = bn.build_chain(code, time.time())
        print("  wheel:", [f for f in os.listdir(code) if f.endswith(".whl")], "| stages:", stages)

        os.makedirs(creds)
        if not a.code_only:
            with open(os.path.join(creds, "creds.json"), "w") as f:
                json.dump({"KAGGLE_USERNAME": a.user, "KAGGLE_API_TOKEN": E[a.key_var], "HF_TOKEN": E["HF_TOKEN"]}, f)

        from aigi_ingest import chain
        os.makedirs(push_dir)
        shutil.copy(os.path.join(code, "nb0_plan.ipynb"), push_dir)
        with open(os.path.join(push_dir, "kernel-metadata.json"), "w") as f:
            json.dump(chain.metadata("nb0_plan", a.user, extra_datasets=tuple(a.attach)), f, indent=1)
        if a.dry_run:
            print("dry run: built in", work, "(creds.json removed)")
            os.remove(os.path.join(creds, "creds.json"))
            return
        print("== private datasets")
        publish(k, code, f"{a.user}/{chain.CODE_DS}", "aigi-code")
        if a.code_only:
            wait_ready(k, [f"{a.user}/{chain.CODE_DS}"])
            print("code updated; nothing pushed")
            return
        publish(k, creds, f"{a.user}/{chain.CREDS_DS}", "aigi-creds")
        wait_ready(k, [f"{a.user}/{chain.CODE_DS}", f"{a.user}/{chain.CREDS_DS}"])
        print("== push NB-0")
        print(" ", k("kernels", "push", "-p", ".", cwd=push_dir).strip().splitlines()[-1])
        print(f"chain started: https://www.kaggle.com/code/{a.user}/{chain.STAGES['nb0_plan']['kernel']}")
    finally:
        if not a.dry_run:
            shutil.rmtree(work, ignore_errors=True)       # the local copy of creds.json goes with it


if __name__ == "__main__":
    main()

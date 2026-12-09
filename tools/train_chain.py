"""Run NB-8 (the long GPU training) as a chain of Kaggle sessions across accounts, from this machine.

    python tools/train_chain.py                 # loop until training is complete (Ctrl-C is safe)
    python tools/train_chain.py --once          # one step, e.g. from a scheduler
    python tools/train_chain.py --overrides '{"optim": {"total_images": 600000}}'

Accounts come from .env (KAGGLE_KEY, KAGGLE_KEY2, ...). An account is used only if it holds every input
dataset and notebook-output NB-8 needs (see aigi_train/trainchain.py). Tokens never leave the Kaggle CLI
environment and are redacted from output. State: runs/<name>/chain_state.json (resumable)."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "tools"), os.path.join(ROOT, "notebooks"), ROOT]
import build_notebooks as bn  # noqa: E402
import kaggle_chain as kc  # noqa: E402
import nbformat  # noqa: E402

from aigi_train import trainchain as tc  # noqa: E402


def whoami(k) -> str:
    out = k("kernels", "list", "--mine", "--page-size", "1", check=False)
    for ln in out.splitlines():
        first = ln.split()[0] if ln.split() else ""
        if "/" in first:
            return first.split("/")[0]
    raise RuntimeError("cannot determine the account name")


def make_push(ks: dict, overrides: dict, name: str):
    bn.COMMIT_PIN = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()

    def push(user: str, ckpt_ref: str | None):
        nb = bn.build_nb("nb8_train", bn.GPU_NBS["nb8_train"])
        for c in nb.cells:
            if 'OVERRIDES = {}' in c.source and 'NAME = ' in c.source:
                c.source = c.source.replace('NAME = "dinov3l-lora"', f'NAME = "{name}"').replace(
                    "OVERRIDES = {}", f"OVERRIDES = {json.dumps(overrides)}", 1)
        w = tempfile.mkdtemp()
        nbformat.write(nb, os.path.join(w, "nb8_train.ipynb"))
        meta = {"id": f"{user}/{tc.KERNEL}", "title": tc.KERNEL, "code_file": "nb8_train.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
                "enable_internet": True,
                "dataset_sources": [f"{user}/{d}" for d in tc.DATASETS] + ([ckpt_ref] if ckpt_ref else []),
                "kernel_sources": [f"{user}/{x}" for x in tc.KERNEL_SOURCES],
                "competition_sources": [], "model_sources": []}
        json.dump(meta, open(os.path.join(w, "kernel-metadata.json"), "w"))
        try:
            out = ks[user]("kernels", "push", "-p", ".", "--accelerator", "NvidiaTeslaT4", cwd=w, check=False)
        finally:
            import shutil
            shutil.rmtree(w, ignore_errors=True)
        ok = "successfully pushed" in out
        return ok, out.strip()[-400:]
    return push


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="dinov3l-lora")
    ap.add_argument("--overrides", default="{}")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--poll", type=float, default=300)
    ap.add_argument("--quota-h", type=float, default=28.0, help="GPU hours per account per week to plan with")
    a = ap.parse_args()
    env = kc.read_env(os.path.join(ROOT, ".env"))
    ks = {}
    for key in ("KAGGLE_KEY", "KAGGLE_KEY2", "KAGGLE_KEY3"):
        if env.get(key):
            k = kc.Kaggle(env[key])
            ks[whoami(k)] = k
    run_dir = os.path.join(ROOT, "runs", a.name)
    os.makedirs(run_dir, exist_ok=True)
    chain = tc.Chain(ks, os.path.join(run_dir, "chain_state.json"), os.path.join(run_dir, "store"),
                     make_push(ks, json.loads(a.overrides), a.name), quota_h=a.quota_h, publish=kc.publish,
                     log=lambda s: print(time.strftime("%H:%M:%S"), s, flush=True))
    while True:
        msg = chain.tick()
        print(time.strftime("%H:%M:%S"), msg, flush=True)
        if a.once or msg == "done" or msg.startswith("stopped"):
            break
        time.sleep(a.poll)


if __name__ == "__main__":
    main()

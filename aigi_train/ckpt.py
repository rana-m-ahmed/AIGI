"""Atomic checkpoints (rank 0 only) and resume discovery across Kaggle sessions."""
from __future__ import annotations

import glob
import json
import os
import re
import time

import torch

CK_RE = re.compile(r"ckpt-(\d{8})\.pt$")


def save(out_dir: str, step: int, state: dict, keep: int = 2) -> str:
    d = os.path.join(out_dir, "ckpt")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"ckpt-{step:08d}.pt")
    tmp = path + ".tmp"
    torch.save({**state, "step": step, "saved_at": time.time()}, tmp)
    with open(tmp, "ab") as f:      # writable: fsync needs it on Windows
        os.fsync(f.fileno())
    os.replace(tmp, path)
    for old in sorted(glob.glob(os.path.join(d, "ckpt-*.pt")))[:-keep]:
        os.remove(old)
    return path


def candidates(dirs: list[str]) -> list[str]:
    out = []
    for d in dirs:
        if d and os.path.isdir(d):
            out += [p for p in glob.glob(os.path.join(d, "**", "ckpt-*.pt"), recursive=True) if CK_RE.search(p)]
    return sorted(out, key=lambda p: (int(CK_RE.search(p).group(1)), os.path.getmtime(p)))


def latest(dirs: list[str], cfg_name: str | None = None) -> dict | None:
    """Newest loadable checkpoint (a torn file is skipped, not fatal)."""
    for p in reversed(candidates(dirs)):
        try:
            st = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as e:  # noqa: BLE001
            print(f"skipping unreadable checkpoint {p}: {e}")
            continue
        if cfg_name and json.loads(st.get("cfg", "{}")).get("name") not in (None, cfg_name):
            continue
        st["_path"] = p
        return st
    return None


def ceiling_path(out_dir: str, rank: int) -> str:
    return os.path.join(out_dir, f"oom_ceiling.rank{rank}.json")


def read_ceiling(out_dir: str) -> int | None:
    vals = []
    for p in glob.glob(os.path.join(out_dir, "oom_ceiling.rank*.json")):
        try:
            vals.append(int(json.load(open(p))["micro_batch"]))
        except Exception:  # noqa: BLE001
            pass
    return min(vals) if vals else None


def write_ceiling(out_dir: str, rank: int, micro_batch: int) -> None:
    p = ceiling_path(out_dir, rank)
    with open(p + ".tmp", "w") as f:
        json.dump({"micro_batch": int(micro_batch), "t": time.time()}, f)
    os.replace(p + ".tmp", p)

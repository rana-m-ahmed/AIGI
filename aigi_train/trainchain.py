"""Local driver for the multi-session NB-8 run: one Kaggle session after another, on whichever account
has GPU quota left, each resuming from the last checkpoint.

Training itself (checkpoints every `ckpt_every_min`, a shared deadline for every relaunch, resume from
any attached `ckpt/ckpt-*.pt`) lives in `train.py`/`jobs.py`; this module only moves the checkpoint
between sessions and accounts. A checkpoint is ~66 MB: after a session ends the driver downloads the
newest one, publishes it as the private dataset `aigi-ckpt` of the NEXT account, and pushes the NB-8
kernel there with it attached. State is a small JSON file, so the driver can be stopped and restarted
at any moment (laptop off between sessions only delays the next push).

No image, label or credential is read here. `k` objects are tools/kaggle_chain.Kaggle (token already
bound and redacted from output). Everything that touches Kaggle or the clock is injected for tests."""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import tempfile
import time

CKPT_DS = "aigi-ckpt"
DATASETS = ["aigi-manifest-v1", "aigi-src-openfake", "aigi-src-cf", "aigi-src-reals", "aigi-src-pairs", "aigi-code"]
KERNEL_SOURCES = ["aigi-nb7-generate", "aigi-nb7b-audit"]
KERNEL = "aigi-nb8-train"
WEEK = 7 * 86400
RUNNING = ("RUNNING", "QUEUED", "NEW")


def load(path: str) -> dict:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"sessions": [], "active": None, "step": 0, "total": None, "fail_streak": 0, "blocked": {}, "done": False}


def save(path: str, st: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, path)


def hours_used(st: dict, user: str, now: float, window: float = WEEK) -> float:
    """GPU hours this account used in the last `window` seconds (a session counts for the part inside it)."""
    h = 0.0
    for s in st["sessions"]:
        if s["user"] == user:
            a, b = max(s["start"], now - window), min(s["end"], now)
            h += max(0.0, b - a) / 3600
    return h


def pick_account(st: dict, users: list[str], now: float, *, quota_h: float, need_h: float) -> tuple[str | None, float]:
    """(user, 0) with the most quota left that can run a useful session now, else (None, seconds to
    wait for the first one that can). Accounts keep their order on ties (the first listed is preferred)."""
    best, wait = None, None
    for u in users:
        free = quota_h - hours_used(st, u, now)
        blocked = float(st["blocked"].get(u, 0)) - now
        if free >= need_h and blocked <= 0:
            if best is None or free > quota_h - hours_used(st, best, now) + 1e-9:
                best = u
            continue
        if free < need_h:                       # wait until enough old usage ages out of the week
            ages = sorted(s["end"] + WEEK for s in st["sessions"] if s["user"] == u and s["end"] + WEEK > now)
            w = max(0.0, (ages[0] if ages else now) - now)
        else:
            w = 0.0
        w = max(w, blocked, 60.0)
        wait = w if wait is None else min(wait, w)
    return (best, 0.0) if best else (None, wait or 3600.0)


def latest_ckpt(folder: str) -> tuple[str | None, int]:
    best, step = None, -1
    for p in glob.glob(os.path.join(folder, "**", "ckpt-*.pt"), recursive=True):
        m = re.search(r"ckpt-(\d+)\.pt$", p)
        if m and int(m.group(1)) > step:
            best, step = p, int(m.group(1))
    return best, step


def parse_status(folder: str) -> dict:
    for p in glob.glob(os.path.join(folder, "**", "STATUS.json"), recursive=True):
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:  # noqa: BLE001
            pass
    return {}


class Chain:
    """One call of `tick()` does at most one thing and returns a short description of it."""

    def __init__(self, ks: dict, state_path: str, store: str, push, *, quota_h: float = 28.0, need_h: float = 4.0,
                 max_stalls: int = 3, publish=None, log=print, now=time.time) -> None:
        self.ks, self.path, self.store, self.push = ks, state_path, store, push
        self.quota_h, self.need_h, self.max_stalls = quota_h, need_h, max_stalls
        self.publish, self.log, self.now = publish, log, now
        os.makedirs(store, exist_ok=True)

    # -- Kaggle helpers
    def status(self, user: str) -> str:
        out = self.ks[user]("kernels", "status", f"{user}/{KERNEL}", check=False).strip().splitlines()
        return (out[-1] if out else "").split("KernelWorkerStatus.")[-1].strip('" ').upper()

    def has_inputs(self, user: str) -> list[str]:
        """Missing inputs for this account (empty = it can run the notebook)."""
        k = self.ks[user]
        miss = [d for d in DATASETS if not k.ok("datasets", "status", f"{user}/{d}")]
        miss += [f"kernel {x}" for x in KERNEL_SOURCES if not k.ok("kernels", "status", f"{user}/{x}")]
        return miss

    def ckpt_dataset(self, user: str) -> str | None:
        """Publish the newest stored checkpoint (+ preflight/config) as `<user>/aigi-ckpt`."""
        src, step = latest_ckpt(self.store)
        if src is None:
            return None
        w = tempfile.mkdtemp()
        try:
            os.makedirs(os.path.join(w, "ckpt"))
            shutil.copy2(src, os.path.join(w, "ckpt", os.path.basename(src)))
            for n in ("preflight.json", "config.json"):
                if os.path.exists(os.path.join(self.store, n)):
                    shutil.copy2(os.path.join(self.store, n), w)
            self.publish(self.ks[user], w, f"{user}/{CKPT_DS}", "AIGI NB-8 checkpoint")
        finally:
            shutil.rmtree(w, ignore_errors=True)
        self.log(f"  checkpoint step {step} -> {user}/{CKPT_DS}")
        return f"{user}/{CKPT_DS}"

    def fetch(self, user: str) -> dict:
        """Download the finished session's small files and newest checkpoint into the store."""
        w = tempfile.mkdtemp()
        try:
            self.ks[user]("kernels", "output", f"{user}/{KERNEL}", "-p", w, "--file-pattern",
                          r"(STATUS\.json|preflight\.json|config\.json|train_log\.jsonl|nb8_train\.log|ckpt-\d+\.pt)$",
                          check=False)
            ck, step = latest_ckpt(w)
            if ck and step >= latest_ckpt(self.store)[1]:
                for old in glob.glob(os.path.join(self.store, "ckpt-*.pt")):
                    os.remove(old)
                shutil.copy2(ck, os.path.join(self.store, os.path.basename(ck)))
            for n in ("preflight.json", "config.json"):
                for p in glob.glob(os.path.join(w, "**", n), recursive=True):
                    shutil.copy2(p, os.path.join(self.store, n))
            for p in glob.glob(os.path.join(w, "**", "train_log.jsonl"), recursive=True):
                with open(p) as f, open(os.path.join(self.store, "train_log.jsonl"), "a") as g:
                    g.write(f.read())
            return parse_status(w)
        finally:
            shutil.rmtree(w, ignore_errors=True)

    # -- the loop body
    def tick(self) -> str:
        st = load(self.path)
        now = self.now()
        if st["done"]:
            return "done"
        a = st["active"]
        if a is None:
            return self._start(st, now)
        s = self.status(a["user"])
        if s in RUNNING:
            return f"running on {a['user']} ({s.lower()})"
        if not s:
            return "status unreadable; will retry"
        st_out = self.fetch(a["user"])
        step = int(st_out.get("step", st["step"]))
        elapsed = min(now - a["pushed"], 12 * 3600)
        st["sessions"].append({"user": a["user"], "start": a["pushed"], "end": now, "step0": st["step"],
                               "step1": step, "status": s})
        quota_hit = step <= st["step"] and elapsed < 15 * 60
        if st_out.get("complete"):
            st["done"] = True
        elif step > st["step"]:
            st["fail_streak"] = 0
        else:
            st["fail_streak"] += 1
            if quota_hit:        # ended at once without progress: no GPU quota left on this account
                st["blocked"][a["user"]] = now + 12 * 3600
        st["step"], st["total"] = step, st_out.get("total", st["total"])
        st["active"] = None
        save(self.path, st)
        return (f"session on {a['user']} ended ({s.lower()}): step {step}/{st['total']}"
                + (" - TRAINING COMPLETE" if st["done"] else ""))

    def _start(self, st: dict, now: float) -> str:
        if st["fail_streak"] >= self.max_stalls:
            return f"stopped: {st['fail_streak']} sessions in a row made no progress (read the logs)"
        usable = [u for u in self.ks if not self.has_inputs(u)]
        for u in self.ks:
            if u not in usable:
                self.log(f"  {u} skipped, missing: {self.has_inputs(u)[:4]}")
        user, wait = pick_account(st, usable, now, quota_h=self.quota_h, need_h=self.need_h)
        if user is None:
            return f"waiting {wait / 3600:.1f} h for GPU quota"
        ref = self.ckpt_dataset(user)
        ok, msg = self.push(user, ref)
        if not ok:
            if "quota" in msg.lower() or "limit" in msg.lower():
                st["blocked"][user] = now + 12 * 3600
            else:
                st["fail_streak"] += 1
            save(self.path, st)
            return f"push to {user} failed: {msg[-200:]}"
        st["active"] = {"user": user, "pushed": now}
        save(self.path, st)
        return f"session pushed to {user}" + (f" resuming step {st['step']}" if ref else " (fresh start)")

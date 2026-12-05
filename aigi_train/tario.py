"""Random access into .wds (tar) shards without extracting them.

Kaggle mounts datasets read-only and auto-extraction is avoided by the `.wds` suffix, so the
trainer reads members in place: one header scan per shard gives (offset, size) for every
member, then each sample is a single `os.pread`. The scan result is cached as Parquet."""
from __future__ import annotations

import os
import tarfile
from collections import OrderedDict

import pandas as pd


def scan_shard(path: str) -> pd.DataFrame:
    rows = []
    with tarfile.open(path, "r:") as t:
        for m in t:
            if m.isfile():
                rows.append((m.name, m.offset_data, m.size))
    return pd.DataFrame(rows, columns=["sample", "offset", "size"])


def build_offsets(shards: list[str], cache: str | None = None, log=print, write: bool = True) -> pd.DataFrame:
    """shards: absolute paths. Returns sample, path, offset, size. Cached by (path, mtime, size)."""
    old = pd.DataFrame(columns=["sample", "path", "offset", "size", "stamp"])
    if cache and os.path.exists(cache):
        old = pd.read_parquet(cache)
    stamp = {p: f"{os.path.getmtime(p):.0f}:{os.path.getsize(p)}" for p in shards}
    keep = old[old["path"].map(stamp).eq(old["stamp"])] if len(old) else old
    have = set(keep["path"])
    parts = [keep]
    todo = [p for p in shards if p not in have]
    for i, p in enumerate(todo):
        d = scan_shard(p)
        d["path"], d["stamp"] = p, stamp[p]
        parts.append(d)
        if (i + 1) % 50 == 0:
            log(f"  scanned {i + 1}/{len(todo)} shards")
    out = pd.concat(parts, ignore_index=True) if parts else old
    out = out[out["path"].isin(stamp)]
    if cache and write and (todo or len(out) != len(old)):    # read-only callers (rank != 0) never write
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        out.to_parquet(cache + ".tmp", index=False)
        os.replace(cache + ".tmp", cache)
    return out.reset_index(drop=True)


def _pread(fd: int, size: int, offset: int) -> bytes:
    """os.pread (Linux/Kaggle); seek+read fallback where it does not exist (Windows dev boxes).
    The fallback is not safe for one fd shared by threads, which PReader never does."""
    if hasattr(os, "pread"):
        return os.pread(fd, size, offset)
    os.lseek(fd, offset, os.SEEK_SET)
    return os.read(fd, size)


class PReader:
    """Per-process LRU of open file descriptors; safe after fork (fds are reopened per pid)."""

    def __init__(self, max_open: int = 64) -> None:
        self.max_open = max_open
        self._fds: OrderedDict[str, int] = OrderedDict()
        self._pid = os.getpid()

    def read(self, path: str, offset: int, size: int) -> bytes:
        if os.getpid() != self._pid:           # forked DataLoader worker: start clean
            self._fds, self._pid = OrderedDict(), os.getpid()
        fd = self._fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
            self._fds[path] = fd
            if len(self._fds) > self.max_open:
                _, old = self._fds.popitem(last=False)
                os.close(old)
        else:
            self._fds.move_to_end(path)
        data = _pread(fd, int(size), int(offset))
        if len(data) != size:
            raise IOError(f"short read {path}@{offset}: {len(data)}/{size}")
        return data

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()

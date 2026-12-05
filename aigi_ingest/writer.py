"""Single-writer shard store with deterministic dedup, per-stratum caps and crash-safe resume.

Commit unit = shard. A shard's tar, manifest and drop log are written under *.tmp names and
renamed only when the shard is complete; the batch keys it contains are then appended to
resume.jsonl. After a crash, *.tmp files are deleted and those batches are simply redone
(processing is deterministic, so the redo produces identical bytes)."""
from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import tarfile
import time
from collections import Counter
from dataclasses import dataclass

import pandas as pd

from .hashing import PHashIndex
from .process import Result


def _atomic_write_text(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@dataclass
class Caps:
    """stratum -> max accepted items (images or pairs, not crops)."""
    caps: dict[str, int]

    def cap(self, stratum: str) -> int:
        return self.caps.get(stratum, self.caps.get("*", 10 ** 12))


class ShardWriter:
    def __init__(self, out_dir: str, prefix: str, *, shard_bytes: int, caps: Caps,
                 code_version: str, cfg_json: str, dedup: bool = True, phash_dist: int = 6) -> None:
        self.out_dir, self.prefix = out_dir, prefix
        self.shard_bytes = shard_bytes
        self.caps = caps
        self.code_version = code_version
        self.cfg_json = cfg_json
        self.dedup = dedup
        os.makedirs(out_dir, exist_ok=True)
        for p in glob.glob(os.path.join(out_dir, f"{prefix}-*.tmp")):
            os.remove(p)
        self.done_batches: set[str] = set()
        self.counts: Counter = Counter()        # accepted items per stratum
        self.drops: Counter = Counter()          # reason -> n
        self.sha_seen: dict[str, str] = {}      # pixel sha -> group id
        self.pindex = PHashIndex(phash_dist)
        self.shard_idx = 0
        self._load_existing()
        self._open_new_shard()
        _atomic_write_text(os.path.join(out_dir, f"{prefix}.config.json"), cfg_json)

    # ------------------------------------------------------------ resume
    def _load_existing(self) -> None:
        log = os.path.join(self.out_dir, f"{self.prefix}.resume.jsonl")
        if os.path.exists(log):
            with open(log) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue                    # torn last line: its shard is redone
                    self.done_batches.update(rec["batches"])
                    self.shard_idx = max(self.shard_idx, rec["shard"] + 1)
        # any shard file at or beyond the first unlogged index was renamed but never logged
        # (crash between rename and log append): remove it, its batches are redone
        for p in glob.glob(os.path.join(self.out_dir, f"{self.prefix}-*")):
            stem = os.path.basename(p)[len(self.prefix) + 1:].split(".")[0]
            if stem.isdigit() and int(stem) >= self.shard_idx:
                os.remove(p)
        for p in self._own(".manifest.parquet"):
            m = pd.read_parquet(p)
            for grp, sub in m.groupby("group_id", sort=False):
                self.counts[sub["stratum"].iloc[0]] += 1
                for sha, ph in zip(sub["pixel_sha"], sub["phash"]):
                    if sha not in self.sha_seen:
                        self.sha_seen[sha] = grp
                        self.pindex.add(int(ph, 16), grp)
        for p in self._own(".drops.parquet"):
            d = pd.read_parquet(p)
            self.drops.update(d["reason"].map(lambda r: r.split(":")[0] if r.startswith("error") else r))

    def _own(self, suffix: str) -> list[str]:
        """This prefix's committed files only: '<prefix>-<digits><suffix>' (a prefix such as
        't2-evalgen' must not pick up 't2-evalgen-real-00000...')."""
        out = []
        for p in sorted(glob.glob(os.path.join(self.out_dir, f"{self.prefix}-*{suffix}"))):
            stem = os.path.basename(p)[len(self.prefix) + 1:-len(suffix)]
            if stem.isdigit():
                out.append(p)
        return out

    def _open_new_shard(self) -> None:
        base = os.path.join(self.out_dir, f"{self.prefix}-{self.shard_idx:05d}")
        # ".wds" (tar format) instead of ".tar": Kaggle auto-extracts uploaded .tar/.zip archives
        self._tar_path = base + ".wds"
        self._tar_tmp = self._tar_path + ".tmp"
        self._tar = tarfile.open(self._tar_tmp, "w", format=tarfile.GNU_FORMAT)
        self._rows: list[dict] = []
        self._drop_rows: list[dict] = []
        self._batches: list[str] = []
        self._bytes = 0
        self._reset_pending()

    def _reset_pending(self) -> None:
        """Outputs of the batch being drained. They reach the tar only in end_batch: a batch cut
        short by an exception is never committed (its key is not logged, so resume redoes it, and
        a half-committed batch would come back as duplicate samples)."""
        self._p_files: list[tuple[str, bytes]] = []
        self._p_rows: list[dict] = []
        self._p_drops: list[dict] = []
        self._p_counts: Counter = Counter()
        self._p_dropc: Counter = Counter()

    # ------------------------------------------------------------ API
    def full(self, stratum: str) -> bool:
        return self.counts[stratum] >= self.caps.cap(stratum)

    def add(self, res: Result) -> None:
        m = res.item_meta
        stratum = m.get("stratum", "*")
        if res.status != "ok":
            self._drop(res, res.reason)
            return
        group = m.get("pair_id") or res.key
        if self.dedup and res.image_hashes:
            for h in res.image_hashes:
                prev = self.sha_seen.get(h["sha"])
                if prev is not None and prev != group:
                    self._drop(res, "dup_exact", match=prev)
                    return
                for other, dist in self.pindex.query(int(h["phash"])):
                    if other != group:
                        self._drop(res, "dup_near", match=f"{other}:{dist}")
                        return
        if self.full(stratum):
            self._drop(res, "over_quota")
            return
        if self.dedup:
            for h in res.image_hashes:
                if h["sha"] not in self.sha_seen:
                    self.sha_seen[h["sha"]] = group
                    self.pindex.add(int(h["phash"]), group)
        self.counts[stratum] += 1
        self._p_counts[stratum] += 1
        keep_meta = {k: v for k, v in m.items() if k != "traceback"}
        for o in res.outputs:
            name = f"{res.key}.{o.name}.{o.ext}"
            self._p_files.append((name, o.data))
            row = {**keep_meta, **o.meta}
            row.update({"sample": name, "item_key": res.key, "group_id": group, "stratum": stratum,
                        "shard": os.path.basename(self._tar_path), "nbytes": len(o.data),
                        "out_sha": hashlib.sha256(o.data).hexdigest(),
                        "code_version": self.code_version})
            self._p_rows.append(row)

    def _drop(self, res: Result, reason: str, match: str = "") -> None:
        short = reason.split(":")[0] if reason.startswith("error") else reason
        self.drops[short] += 1
        self._p_dropc[short] += 1
        m = res.item_meta
        self._p_drops.append({"item_key": res.key, "reason": reason, "match": match,
                                "source": m.get("source"), "label": m.get("label"),
                                "stratum": m.get("stratum"), "gen": m.get("gen"),
                                "traceback": m.get("traceback", "")})

    def end_batch(self, batch_key: str) -> None:
        for name, data in self._p_files:
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
            self._tar.addfile(ti, io.BytesIO(data))
            self._bytes += len(data) + 1024
        self._rows.extend(self._p_rows)
        self._drop_rows.extend(self._p_drops)
        self._reset_pending()
        self._batches.append(batch_key)
        if self._bytes >= self.shard_bytes:
            self._commit()
            self._open_new_shard()

    def _commit(self) -> None:
        self._tar.close()
        with open(self._tar_tmp, "ab") as f:          # data durable before the rename + resume log (writable: Windows)
            os.fsync(f.fileno())
        base = os.path.join(self.out_dir, f"{self.prefix}-{self.shard_idx:05d}")
        if self._rows:
            df = pd.DataFrame(self._rows)
            for col in df.columns:   # parquet needs one type per column: stringify mixed objects
                if df[col].dtype == object:
                    df[col] = df[col].map(lambda v: v if v is None or isinstance(v, str)
                                          else json.dumps(v) if isinstance(v, (list, dict)) else str(v))
            df.to_parquet(base + ".manifest.parquet.tmp", index=False)
        pd.DataFrame(self._drop_rows, columns=["item_key", "reason", "match", "source", "label",
                                               "stratum", "gen", "traceback"]
                     ).to_parquet(base + ".drops.parquet.tmp", index=False)
        if self._rows:
            os.replace(self._tar_tmp, self._tar_path)
            os.replace(base + ".manifest.parquet.tmp", base + ".manifest.parquet")
        else:
            os.remove(self._tar_tmp)
        os.replace(base + ".drops.parquet.tmp", base + ".drops.parquet")
        with open(os.path.join(self.out_dir, f"{self.prefix}.resume.jsonl"), "a") as f:
            f.write(json.dumps({"shard": self.shard_idx, "batches": self._batches,
                                "t": time.time()}) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.done_batches.update(self._batches)
        self.shard_idx += 1

    def close(self, complete: bool) -> dict:
        # an unfinished batch (exception mid-drain) is discarded, not committed: resume redoes it
        self.counts.subtract(self._p_counts)
        self.drops.subtract(self._p_dropc)
        self.counts, self.drops = +self.counts, +self.drops
        self._reset_pending()
        if self._batches or self._rows or self._drop_rows:
            self._commit()
        else:
            self._tar.close()
            os.remove(self._tar_tmp)
        summary = {"prefix": self.prefix, "complete": complete, "counts": dict(self.counts),
                   "drops": dict(self.drops), "shards": self.shard_idx,
                   "code_version": self.code_version, "time": time.time()}
        _atomic_write_text(os.path.join(self.out_dir, f"{self.prefix}.summary.json"),
                           json.dumps(summary, indent=1, sort_keys=True))
        return summary

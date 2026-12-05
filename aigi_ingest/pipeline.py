"""Producer (I/O thread) -> process pool (CPU) -> single writer, with bounded memory,
deterministic output order, per-stratum early skipping, a wall-clock watchdog and an
error-rate circuit breaker."""
from __future__ import annotations

import collections
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Callable, Iterator

from .config import Config
from .process import init_worker, run_item
from .writer import ShardWriter


@dataclass
class Batch:
    key: str
    items: list[dict]


class _Stop:
    pass


def n_workers(cfg: Config) -> int:
    if cfg.run.workers > 0:
        return cfg.run.workers
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover
        n = os.cpu_count() or 2
    return max(1, n - 1)          # one core for the producer + writer


def run(batches: Iterator[Batch], writer: ShardWriter, cfg: Config, *,
        log: Callable[[str], None] = print, log_every_s: float = 30.0,
        max_error_rate: float | None = None, min_items_for_breaker: int | None = None,
        deadline: float | None = None) -> dict:
    max_error_rate = cfg.run.max_error_rate if max_error_rate is None else max_error_rate
    min_items_for_breaker = cfg.run.min_items_for_breaker if min_items_for_breaker is None else min_items_for_breaker
    t_start = time.time()
    deadline = min(t_start + cfg.run.max_hours * 3600, deadline or float("inf"))   # session-wide if given
    nw = n_workers(cfg)
    ctx = mp.get_context("forkserver" if sys.platform.startswith("linux") else "spawn")
    pool = ProcessPoolExecutor(max_workers=nw, mp_context=ctx, initializer=init_worker,
                               initargs=(cfg.to_json(),))
    q: queue.Queue = queue.Queue(maxsize=max(1, cfg.run.prefetch_batches))
    stop_flag = threading.Event()

    def producer() -> None:
        try:
            for b in batches:
                if stop_flag.is_set():
                    break
                if b.key in writer.done_batches:
                    continue
                # items in a full stratum would be dropped by the writer anyway (it processes
                # in order and the stratum is already full), so skipping them is exact.
                b.items = [it for it in b.items if not writer.full(it["meta"].get("stratum", "*"))]
                while not stop_flag.is_set():
                    try:
                        q.put(b, timeout=1.0)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:  # noqa: BLE001
            q.put(e)
            return
        q.put(_Stop())

    th = threading.Thread(target=producer, name="producer", daemon=True)
    th.start()

    inflight: collections.deque = collections.deque()   # (batch_key, [futures])
    n_inflight = 0
    limit = nw * cfg.run.inflight_per_worker
    stats = collections.Counter()
    last_log = time.time()
    producer_done = False
    timed_out = False
    try:
        while True:
            # fill the pipeline
            while not producer_done and n_inflight < limit and not timed_out:
                try:
                    obj = q.get(timeout=0.05 if inflight else 1.0)
                except queue.Empty:
                    break
                if isinstance(obj, _Stop):
                    producer_done = True
                    break
                if isinstance(obj, BaseException):
                    raise obj
                futs = [pool.submit(run_item, it) for it in obj.items]
                inflight.append((obj.key, futs, time.time()))
                n_inflight += len(futs)
            # drain completed batches in order
            while inflight and all(f.done() for f in inflight[0][1]):
                key, futs, _t = inflight.popleft()
                for f in futs:
                    res = f.result()
                    stats[res.status] += 1
                    if res.status == "drop" and res.reason.startswith("fetch"):
                        stats["fetch_fail"] += 1
                    stats["ms_total"] += int(res.ms)
                    writer.add(res)
                writer.end_batch(key)
                n_inflight -= len(futs)
            seen = stats["ok"] + stats["drop"] + stats["error"]
            if seen >= min_items_for_breaker and stats["error"] / seen > max_error_rate:
                raise RuntimeError(f"error rate {stats['error']}/{seen} above {max_error_rate:.0%}: "
                                   "systematic bug or bad source; see the drops parquet tracebacks")
            if seen >= min_items_for_breaker and stats["fetch_fail"] / seen > cfg.run.max_fetch_error_rate:
                raise RuntimeError(f"fetch failures {stats['fetch_fail']}/{seen} above "
                                   f"{cfg.run.max_fetch_error_rate:.0%}: source unreachable or token/URL "
                                   "invalid (see drops parquet 'reason')")
            if inflight and time.time() - inflight[0][2] > cfg.run.batch_timeout_s:
                raise RuntimeError(f"batch {inflight[0][0]} not finished after {cfg.run.batch_timeout_s:.0f}s: "
                                   "a worker hung; re-run to resume from the last committed shard")
            if time.time() > deadline and not timed_out:
                timed_out = True
                stop_flag.set()
                log(f"[watchdog] {cfg.run.max_hours} h reached: draining and stopping cleanly")
            if (producer_done or timed_out) and not inflight:
                break
            if inflight and not all(f.done() for f in inflight[0][1]):
                time.sleep(0.01)
            if time.time() - last_log > log_every_s:
                el = time.time() - t_start
                log(f"[{el/60:6.1f} min] items {seen} ({seen/el:.1f}/s) ok={stats['ok']} "
                    f"drop={stats['drop']} err={stats['error']} accepted={dict(writer.counts)}")
                last_log = time.time()
    except BaseException:
        stop_flag.set()
        pool.shutdown(wait=False, cancel_futures=True)
        writer.close(complete=False)
        raise
    stop_flag.set()
    pool.shutdown(wait=True)
    complete = producer_done and not timed_out
    summary = writer.close(complete=complete)
    el = time.time() - t_start
    summary.update({"elapsed_s": round(el, 1), "items": dict(stats), "workers": nw})
    log(f"done in {el/60:.1f} min, complete={complete}: accepted={summary['counts']} "
        f"drops={summary['drops']}")
    return summary

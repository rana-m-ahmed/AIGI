"""Batch producers. Each yields pipeline.Batch objects with deterministic keys, so a resumed
run skips exactly the batches already committed."""
from __future__ import annotations

import hashlib
import os
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Iterable, Iterator

import pandas as pd
import pyarrow.parquet as pq

from . import httpio
from .pipeline import Batch


def _chunks(seq: list, n: int) -> Iterator[tuple[int, list]]:
    for i in range(0, len(seq), n):
        yield i // n, seq[i:i + n]


def _img_bytes(v: Any) -> bytes:
    """HF Image feature is a struct {bytes, path}; some datasets store raw bytes."""
    if isinstance(v, (bytes, bytearray, memoryview)):
        return bytes(v)
    if isinstance(v, dict):
        b = v.get("bytes")
        if b is None:
            raise ValueError(f"image struct without bytes (path={v.get('path')})")
        return bytes(b)
    raise TypeError(f"unsupported image cell type {type(v).__name__}")


# --------------------------------------------------------------------- parquet (HF or local)

def parquet_batches(fs, plan: pd.DataFrame, *, img_col: str, make_item: Callable[[dict, bytes], dict],
                    batch_size: int = 48, done: set[str] | None = None,
                    stream_batch_rows: int = 32, buffer_size: int = 8 << 20,
                    open_kw: dict | None = None, log: Callable[[str], None] = print) -> Iterator[Batch]:
    """plan: rows with columns path, row (file-level row number) + any metadata.
    Reads only the row groups that contain planned rows, streaming `stream_batch_rows`
    rows at a time (never a whole row group in memory) and only the image column."""
    done = done or set()
    open_kw = open_kw or {}
    for path, sub in plan.sort_values(["path", "row"]).groupby("path", sort=True):
        recs = sub.to_dict("records")
        keys = [f"{os.path.basename(path)}#{ci}" for ci, _ in _chunks(recs, batch_size)]
        if all(k in done for k in keys):
            continue
        with fs.open(path, "rb", **open_kw) as f:
            pf = pq.ParquetFile(f, pre_buffer=False, buffer_size=buffer_size)
            md = pf.metadata
            starts, s = [], 0
            for i in range(md.num_row_groups):
                starts.append(s)
                s += md.row_group(i).num_rows
            wanted = {int(r["row"]): r for r in recs}
            rgs = sorted({max(i for i, st in enumerate(starts) if st <= r) for r in wanted})
            got: dict[int, bytes] = {}
            for rg in rgs:
                base = starts[rg]
                n_rg = md.row_group(rg).num_rows
                if not any(base <= r < base + n_rg for r in wanted):
                    continue
                off = base
                for b in pf.iter_batches(batch_size=stream_batch_rows, row_groups=[rg], columns=[img_col]):
                    col = b.column(0)
                    for i in range(b.num_rows):
                        r = off + i
                        if r in wanted:
                            got[r] = _img_bytes(col[i].as_py())
                    off += b.num_rows
                # emit every chunk that is now complete (memory stays bounded by one chunk)
                yield from _emit_ready(recs, got, keys, batch_size, done, make_item)
            missing = [int(r["row"]) for r in recs if int(r["row"]) not in got and
                       keys[[int(x["row"]) for x in recs].index(int(r["row"])) // batch_size] != "__emitted__"]
            if missing:
                log(f"[parquet] {os.path.basename(path)}: {len(missing)} planned rows not found "
                    f"(e.g. {missing[:5]}); file shorter than its index?")
            yield from _emit_ready(recs, got, keys, batch_size, done, make_item, final=True)


def _emit_ready(recs, got, keys, batch_size, done, make_item, final=False):
    for ci, chunk in _chunks(recs, batch_size):
        k = keys[ci]
        if k == "__emitted__":
            continue
        rows = [int(r["row"]) for r in chunk]
        if all(r in got for r in rows) or final:
            if k not in done:
                items = [make_item(r, got.pop(int(r["row"]))) for r in chunk if int(r["row"]) in got]
                yield Batch(k, items)
            else:
                for r in rows:
                    got.pop(r, None)
            keys[ci] = "__emitted__"


# --------------------------------------------------------------------- HTTP list (Open Images)

def http_batches(entries: list[dict], *, url_key: str, make_item: Callable[[dict, bytes], dict],
                 prefix: str, batch_size: int = 48, threads: int = 16, done: set[str] | None = None,
                 token: str | None = None) -> Iterator[Batch]:
    done = done or set()
    sess = httpio.session(token, pool=threads)
    with ThreadPoolExecutor(threads) as ex:
        for ci, chunk in _chunks(entries, batch_size):
            k = f"{prefix}#{ci}"
            if k in done:
                continue

            def fetch(e):
                try:
                    return e, httpio.get_bytes(e[url_key], sess)
                except Exception as err:  # noqa: BLE001
                    return e, err
            items = []
            for e, data in ex.map(fetch, chunk):
                if isinstance(data, Exception):
                    items.append({"key": e["key"], "kind": "fetch_error", "meta": e,
                                  "error": f"fetch:{type(data).__name__}"})
                else:
                    items.append(make_item(e, data))
            yield Batch(k, items)


# --------------------------------------------------------------------- local files (attached datasets)

def file_batches(entries: list[dict], *, path_key: str, make_item: Callable[[dict, bytes], dict],
                 prefix: str, batch_size: int = 48, done: set[str] | None = None) -> Iterator[Batch]:
    done = done or set()
    for ci, chunk in _chunks(entries, batch_size):
        k = f"{prefix}#{ci}"
        if k in done:
            continue
        items = []
        for e in chunk:
            with open(e[path_key], "rb") as f:
                items.append(make_item(e, f.read()))
        yield Batch(k, items)


# --------------------------------------------------------------------- remote zip, random access (B-Free)

def remote_zip_pair_batches(pairs: list[dict], *, prefix: str, make_item: Callable[[dict, bytes, bytes], dict],
                            batch_size: int = 32, done: set[str] | None = None,
                            token: str | None = None) -> Iterator[Batch]:
    """pairs: dicts with real_url, real_member, fake_url, fake_member (+ meta). Opens each
    remote zip once (central directory via range requests) and reads only listed members."""
    done = done or set()
    sess = httpio.session(token)
    opened: dict[str, zipfile.ZipFile] = {}

    def zf(url: str) -> zipfile.ZipFile:
        if url not in opened:
            opened[url] = zipfile.ZipFile(httpio.open_remote(url, sess))
        return opened[url]
    try:
        for ci, chunk in _chunks(pairs, batch_size):
            k = f"{prefix}#{ci}"
            if k in done:
                continue
            items = []
            for p in chunk:
                try:
                    rb = zf(p["real_url"]).read(p["real_member"])
                    fb = zf(p["fake_url"]).read(p["fake_member"])
                    items.append(make_item(p, rb, fb))
                except Exception as err:  # noqa: BLE001
                    items.append({"key": p["key"], "kind": "fetch_error", "meta": p,
                                  "error": f"fetch:{type(err).__name__}"})
            yield Batch(k, items)
    finally:
        for z in opened.values():
            z.close()


# --------------------------------------------------------------------- split zip, streamed (DDA)

def _strip_split_marker(chunks: Iterable[bytes]) -> Iterator[bytes]:
    first = True
    for c in chunks:
        if first:
            first = False
            if c[:4] == b"PK\x07\x08":      # spanning/split signature at the start of part 1
                c = c[4:]
        yield c


def split_zip_pair_batches(part_urls: list[str], wanted, *,
                           spool_dir: str, prefix: str,
                           make_item: Callable[[dict, bytes, bytes], dict],
                           batch_size: int = 32, done: set[str] | None = None,
                           token: str | None = None, log: Callable[[str], None] = print) -> Iterator[Batch]:
    """Stream a multi-part zip (.z01 .. .zNN, .zip) once, in order, without storing it.
    wanted: member name -> (pair_id, 'real'|'fake', meta), as a dict or a callable returning
    None for unwanted members. The first-seen member of a pair
    is spooled to disk until its partner arrives. Batches are keyed by completion order,
    which is deterministic for a given archive and wanted-set."""
    from stream_unzip import stream_unzip
    done = done or set()
    os.makedirs(spool_dir, exist_ok=True)
    sess = httpio.session(token)
    chunks = _strip_split_marker(c for u in part_urls for c in httpio.stream(u, sess))
    pending: dict[str, dict] = {}
    ready: list[dict] = []
    ci = 0
    n_seen = 0
    for name, _size, data in stream_unzip(chunks, allow_zip64=True):
        nm = name.decode("utf-8", "replace")
        hit = wanted(nm) if callable(wanted) else wanted.get(nm)
        if hit is None:
            for _ in data:            # every member must be fully consumed
                pass
            continue
        body = b"".join(data)
        n_seen += 1
        pair_id, member, meta = hit
        slot = pending.setdefault(pair_id, {"meta": meta})
        path = os.path.join(spool_dir, hashlib.sha1(f"{pair_id}|{member}".encode()).hexdigest())
        with open(path, "wb") as f:
            f.write(body)
        slot[member] = path
        if "real" in slot and "fake" in slot:
            ready.append(pending.pop(pair_id) | {"pair_id": pair_id})
        if len(ready) >= batch_size:
            yield from _emit_spooled(ready[:batch_size], f"{prefix}#{ci}", done, make_item)
            ready, ci = ready[batch_size:], ci + 1
    if ready:
        yield from _emit_spooled(ready, f"{prefix}#{ci}", done, make_item)
    if pending:
        log(f"[split-zip] {len(pending)} pairs incomplete (partner member missing); spooled files removed")
        for slot in pending.values():
            for m in ("real", "fake"):
                if m in slot and os.path.exists(slot[m]):
                    os.remove(slot[m])
    log(f"[split-zip] wanted members seen: {n_seen}" + ("" if callable(wanted) else f"/{len(wanted)}"))
    shutil.rmtree(spool_dir, ignore_errors=True)


def _emit_spooled(slots: list[dict], key: str, done: set[str], make_item) -> Iterator[Batch]:
    items = []
    for s in slots:
        if key not in done:
            with open(s["real"], "rb") as f:
                rb = f.read()
            with open(s["fake"], "rb") as f:
                fb = f.read()
            items.append(make_item({**s["meta"], "pair_id": s["pair_id"]}, rb, fb))
        os.remove(s["real"])
        os.remove(s["fake"])
    if key not in done:
        yield Batch(key, items)


# ------------------------------------------------------------------ split-zip central directory
# Random access into a (split, zip64) archive without streaming it: the central directory at the end
# of the last part lists every member with its part ("disk") and offset. NB-0 uses it to sample DDA
# reals AND fakes: the release stores all reals first, so a 600 MB streamed peek saw no fake at all.

def _fsize(f) -> int:
    raw = getattr(f, "raw", f)
    if getattr(raw, "size", None) is not None:
        return int(raw.size)
    pos = f.tell()
    n = f.seek(0, 2)
    f.seek(pos)
    return int(n)


def _read_span(open_part: Callable[[int], Any], n_parts: int, disk: int, off: int, n: int) -> bytes:
    out = bytearray()
    while n > 0 and disk < n_parts:
        f = open_part(disk)
        sz = _fsize(f)
        if off >= sz:
            off -= sz
            disk += 1
            continue
        f.seek(off)
        chunk = f.read(min(n, sz - off))
        out += chunk
        n -= len(chunk)
        disk, off = disk + 1, 0
    return bytes(out)


def zip_directory(open_part: Callable[[int], Any], n_parts: int) -> list[dict]:
    """Central directory of a split or single zip (zip64 aware): [{name, disk, offset, csize, method}].
    open_part(i) -> seekable binary file of part i (the last part holds the end records)."""
    import struct
    last = open_part(n_parts - 1)
    size = _fsize(last)
    n = min(size, 1 << 16)
    last.seek(size - n)
    tail = last.read(n)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise ValueError("no end-of-central-directory record in the last part")
    _d, cd_disk, _nt, total, cd_size, cd_off = struct.unpack("<HHHHII", tail[i + 4:i + 20])
    if 0xFFFF in (cd_disk, total) or 0xFFFFFFFF in (cd_size, cd_off):
        j = tail.rfind(b"PK\x06\x06")
        if j < 0:
            raise ValueError("zip64 end record not found")
        _s, _v1, _v2, _dk, cd_disk, _nt, total, cd_size, cd_off = struct.unpack("<QHHIIQQQQ", tail[j + 4:j + 56])
    cd = _read_span(open_part, n_parts, cd_disk, cd_off, cd_size)
    out, p = [], 0
    while p + 46 <= len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        method, = struct.unpack("<H", cd[p + 10:p + 12])
        csize, usize = struct.unpack("<II", cd[p + 20:p + 28])
        nl, el, cl, disk = struct.unpack("<HHHH", cd[p + 28:p + 36])
        off, = struct.unpack("<I", cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + nl].decode("utf-8", "replace")
        extra, q = cd[p + 46 + nl:p + 46 + nl + el], 0
        while q + 4 <= len(extra):
            hid, hl = struct.unpack("<HH", extra[q:q + 4])
            if hid == 1:                       # zip64: present only for fields that overflowed
                body, k = extra[q + 4:q + 4 + hl], 0
                if usize == 0xFFFFFFFF:
                    usize, = struct.unpack("<Q", body[k:k + 8]); k += 8
                if csize == 0xFFFFFFFF:
                    csize, = struct.unpack("<Q", body[k:k + 8]); k += 8
                if off == 0xFFFFFFFF:
                    off, = struct.unpack("<Q", body[k:k + 8]); k += 8
                if disk == 0xFFFF:
                    disk, = struct.unpack("<I", body[k:k + 4])
            q += 4 + hl
        out.append({"name": name, "disk": int(disk), "offset": int(off), "csize": int(csize), "method": int(method)})
        p += 46 + nl + el + cl
    if total and len(out) != total:
        raise ValueError(f"central directory parsed {len(out)} of {total} entries")
    return out


def read_zip_member(open_part: Callable[[int], Any], n_parts: int, e: dict) -> bytes:
    """One member's bytes by its central-directory entry (stored or deflated)."""
    import struct
    import zlib
    hdr = _read_span(open_part, n_parts, e["disk"], e["offset"], 30)
    if hdr[:4] != b"PK\x03\x04":
        raise ValueError(f"bad local header for {e['name']}")
    nl, el = struct.unpack("<HH", hdr[26:30])
    data = _read_span(open_part, n_parts, e["disk"], e["offset"] + 30 + nl + el, e["csize"])
    if e["method"] == 0:
        return data
    if e["method"] == 8:
        return zlib.decompressobj(-15).decompress(data)
    raise ValueError(f"compression method {e['method']} not supported ({e['name']})")

import http.server
import io
import os
import subprocess
import threading
import zipfile

import fsspec
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aigi_ingest import httpio, merge, sources
from conftest import encode, photo
import fixtures


def _serve(root):
    return fixtures.serve(root)


@pytest.mark.parametrize("zip64", [False, True])
def test_split_zip_stream_pairs(tmp_path, zip64):
    st = tmp_path / "stage" / "DS"
    (st / "real").mkdir(parents=True)
    (st / "fake").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(25):
        b = rng.integers(0, 255, 120_000, dtype=np.uint8).tobytes()   # incompressible -> many parts
        (st / "real" / f"{i:06d}.png").write_bytes(b"R" + b)
        (st / "fake" / f"{i:06d}.png").write_bytes(b"F" + b)
    out = tmp_path / "srv"
    out.mkdir()
    cmd = ["zip", "-q", "-r", "-s", "1m"] + (["-fz"] if zip64 else []) + [str(out / "a.zip"), "DS"]
    subprocess.check_call(cmd, cwd=tmp_path / "stage")
    parts = sorted(p.name for p in out.iterdir() if p.name.startswith("a.z") and p.suffix != ".zip") + ["a.zip"]
    assert len(parts) > 3
    srv, port = _serve(str(out))
    try:
        urls = [f"http://127.0.0.1:{port}/{p}" for p in parts]
        wanted = lambda n: (None if n.endswith("/") else (os.path.basename(n), "real" if "/real/" in n else "fake", {}))  # noqa: E731
        got = {}
        for b in sources.split_zip_pair_batches(urls, wanted, spool_dir=str(tmp_path / "spool"), prefix="p",
                                                make_item=lambda m, r, f: (m["pair_id"], r, f), batch_size=7,
                                                log=lambda s: None):
            for pid, r, f in b.items:
                got[pid] = (r, f)
        assert len(got) == 25
        for pid, (r, f) in got.items():
            assert r[:1] == b"R" and f[:1] == b"F" and r[1:] == f[1:]
        assert not os.path.exists(tmp_path / "spool")          # spool cleaned
    finally:
        srv.shutdown()


def test_remote_zip_reads_only_members(tmp_path):
    zp = tmp_path / "z.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for i in range(30):
            z.writestr(f"real/{i}.jpg", encode(photo(300, 300, seed=i), "JPEG"))
            z.writestr(f"fake/{i}.png", os.urandom(400_000))
    srv, port = _serve(str(tmp_path))
    try:
        sess = httpio.session()
        f = httpio.open_remote(f"http://127.0.0.1:{port}/z.zip", sess)
        z = zipfile.ZipFile(f)
        assert z.read("real/3.jpg") == zipfile.ZipFile(zp).read("real/3.jpg")
        total = os.path.getsize(zp)
        # central directory + one small member: far less than the whole archive
        assert f.raw.requests_made < 10
    finally:
        srv.shutdown()


def test_parquet_streams_only_planned_rows(tmp_path):
    rows = [{"image": {"bytes": f"img{i}".encode(), "path": None}, "model": f"g{i % 4}", "label": "fake"}
            for i in range(100)]
    p = tmp_path / "d.parquet"
    pq.write_table(pa.table({k: [r[k] for r in rows] for k in rows[0]}), p, row_group_size=10)
    plan = pd.DataFrame({"path": [str(p)] * 5, "row": [3, 17, 18, 55, 99]})
    fs = fsspec.filesystem("file")
    out = []
    for b in sources.parquet_batches(fs, plan, img_col="image", make_item=lambda r, raw: (int(r["row"]), raw),
                                     batch_size=2):
        out.extend(b.items)
    assert out == [(3, b"img3"), (17, b"img17"), (18, b"img18"), (55, b"img55"), (99, b"img99")]
    # resume: completed chunk keys are skipped
    done = {f"{os.path.basename(str(p))}#0"}
    again = [it for b in sources.parquet_batches(fs, plan, img_col="image", make_item=lambda r, raw: int(r["row"]),
                                                 batch_size=2, done=done) for it in b.items]
    assert again == [18, 55, 99]


class _Flaky(http.server.BaseHTTPRequestHandler):
    data = b""
    calls = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        rng = self.headers.get("Range")
        start = int(rng.split("=")[1].split("-")[0]) if rng else 0
        body = self.data[start:]
        _Flaky.calls.append(start)
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if len(_Flaky.calls) == 1:                     # first response: drop the connection half way
            self.wfile.write(body[: len(body) // 2])
            self.wfile.flush()
            self.connection.close()
            return
        self.wfile.write(body)


def test_stream_resumes_after_dropped_connection(monkeypatch):
    monkeypatch.setattr(httpio, "_backoff", lambda a: None)
    _Flaky.data = os.urandom(3_000_000)
    _Flaky.calls = []
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Flaky)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        got = b"".join(httpio.stream(f"http://127.0.0.1:{srv.server_address[1]}/x", httpio.session(), chunk=65536))
        assert got == _Flaky.data
        assert len(_Flaky.calls) >= 2 and _Flaky.calls[1] > 0   # second request used Range
    finally:
        srv.shutdown()


def test_global_dedup_eval_wins_and_pairs_exempt():
    ev = pd.DataFrame({"group_id": ["E1"], "pixel_sha": ["s1"], "phash": [f"{0xF0F0:016x}"]})
    tr = pd.DataFrame({
        "group_id": ["A", "B", "B", "C", "D"],
        "source": ["cf", "dda", "dda", "openfake", "cf"],
        "item_key": ["a", "b", "b", "c", "d"],
        "pixel_sha": ["s1", "s2", "s3", "s4", "s4"],              # A leaks eval; D duplicates C
        "phash": [f"{0xF0F0:016x}", f"{0x1:016x}", f"{0x3:016x}", f"{0xABCDEF:016x}", f"{0xABCDEF:016x}"],
    })
    kept, drops = merge.global_dedup(tr, ev, priority=["dda", "openfake", "cf"])
    assert set(kept.group_id) == {"B", "C"}                      # pair B's near-identical members kept
    assert dict(zip(drops.group_id, drops.reason)) == {"A": "leak_eval_exact", "D": "dup_exact"}


def test_trim_round_robin_keeps_rare_generators():
    rows = [{"group_id": f"g{i}", "stratum": "S", "gen": "common"} for i in range(50)]
    rows += [{"group_id": f"r{i}", "stratum": "S", "gen": "rare"} for i in range(3)]
    kept, short = merge.trim_to_quota(pd.DataFrame(rows), {"S": 10})
    assert len(kept) == 10 and (kept.gen == "rare").sum() == 3 and not short

"""Robust HTTP primitives: a seekable range-request file (for random access into remote zips)
and a resumable streaming iterator (for multi-GB sequential downloads)."""
from __future__ import annotations

import io
import time
from typing import Iterator
from urllib.parse import urlparse

import requests

_UA = {"User-Agent": "aigi-ingest/1.0"}
HF_HOSTS = ("huggingface.co", "hf.co")


class HostBearer(requests.auth.AuthBase):
    """Bearer token for the named hosts (and their subdomains) ONLY. A session-wide Authorization
    header leaked the HF token to every host and broke public endpoints: Google Cloud Storage
    answers 401 and S3 400 to an unknown bearer token (Open Images IDs and images).
    On a redirect to another host requests strips the header and does not re-apply this auth."""

    def __init__(self, token: str, hosts: tuple = HF_HOSTS) -> None:
        self.token, self.hosts = token, tuple(h.lower() for h in hosts)

    def __call__(self, r):
        h = (urlparse(r.url).hostname or "").lower()
        if any(h == d or h.endswith("." + d) for d in self.hosts):
            r.headers["Authorization"] = f"Bearer {self.token}"
        return r


def session(token: str | None = None, pool: int = 32, auth_hosts: tuple = HF_HOSTS) -> requests.Session:
    """`token` is sent only to `auth_hosts` (default: Hugging Face), never to other hosts."""
    s = requests.Session()
    s.headers.update(_UA)
    if token:
        s.auth = HostBearer(token, auth_hosts)
    ad = requests.adapters.HTTPAdapter(pool_connections=pool, pool_maxsize=pool, max_retries=0)
    s.mount("http://", ad)
    s.mount("https://", ad)
    return s


def probe(url: str, sess: requests.Session, timeout: float = 60.0) -> int:
    """One-byte GET with the real session (same headers/auth as the job): fail in seconds, not
    after hours of indexing, when an endpoint rejects us."""
    r = sess.get(url, headers={"Range": "bytes=0-0"}, timeout=timeout, stream=True)
    r.close()
    if r.status_code not in (200, 206):
        raise IOError(f"HTTP {r.status_code} for {url}")
    return r.status_code


def _backoff(attempt: int) -> None:
    time.sleep(min(60.0, 1.5 * (2 ** attempt)))


def get_bytes(url: str, sess: requests.Session, *, retries: int = 6, timeout: float = 60.0) -> bytes:
    for a in range(retries):
        try:
            r = sess.get(url, timeout=timeout)
            if r.status_code == 200:
                return r.content
            if r.status_code in (404, 403, 410):
                raise FileNotFoundError(f"{r.status_code} {url}")
            if r.status_code == 429 or r.status_code >= 500:
                ra = r.headers.get("Retry-After")
                time.sleep(float(ra)) if ra and ra.isdigit() else _backoff(a)
                continue
            r.raise_for_status()
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            _backoff(a)
    raise IOError(f"failed after {retries} attempts: {url}")


def stream(url: str, sess: requests.Session, *, chunk: int = 8 << 20, retries: int = 10,
           timeout: float = 120.0) -> Iterator[bytes]:
    """Yield the body in chunks; on a dropped connection, resume with a Range request from
    the last byte received (so a 10 GB part never restarts from zero)."""
    got, total, attempt = 0, None, 0
    while True:
        headers = {"Range": f"bytes={got}-"} if got else {}
        try:
            with sess.get(url, headers=headers, stream=True, timeout=timeout) as r:
                if r.status_code in (404, 403, 410):
                    raise FileNotFoundError(f"{r.status_code} {url}")
                if r.status_code == 429 or r.status_code >= 500:
                    raise requests.ConnectionError(f"HTTP {r.status_code}")
                if got and r.status_code == 416 and total is not None and got >= total:
                    return                                   # resumed exactly at the end
                if got and r.status_code != 206:
                    raise IOError(f"server ignored Range on resume: {url}")
                if r.status_code not in (200, 206):        # 401 (token), 400, 416 ...: an error page
                    raise IOError(f"HTTP {r.status_code} for {url}")     # is never file data
                if total is None:
                    cl = r.headers.get("Content-Length")
                    total = int(cl) if cl is not None and r.status_code == 200 else None
                for c in r.iter_content(chunk_size=chunk):
                    if c:
                        got += len(c)
                        attempt = 0
                        yield c
            if total is None or got >= total:
                return
            raise requests.ConnectionError("short read")
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            attempt += 1
            if attempt > retries:
                raise
            _backoff(attempt)


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable file over HTTP byte ranges. Wrap in io.BufferedReader."""

    def __init__(self, url: str, sess: requests.Session, *, retries: int = 6) -> None:
        super().__init__()
        self.url, self.sess, self.retries = url, sess, retries
        r = None
        for a in range(retries):
            try:
                r = sess.head(url, allow_redirects=True, timeout=60)
                if r.status_code == 200:
                    break
            except (requests.ConnectionError, requests.Timeout):
                pass
            _backoff(a)
        if r is None or r.status_code != 200 or "Content-Length" not in r.headers:
            raise IOError(f"HEAD failed or no Content-Length: {url}")
        self.orig_url = url
        self.url = r.url                       # follow redirects once (e.g. HF -> signed CDN URL)
        self.size = int(r.headers["Content-Length"])
        self.pos = 0
        self.requests_made = 0
        self.refreshes = 0

    def _refresh(self) -> None:
        """Signed CDN URLs expire (often within an hour); hours-long random access into a
        remote zip must re-resolve the original URL instead of failing."""
        r = self.sess.head(self.orig_url, allow_redirects=True, timeout=60)
        if r.status_code == 200:
            self.url = r.url
            self.refreshes += 1

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, self.pos)
        return self.pos

    def readinto(self, b) -> int:  # type: ignore[override]
        if self.pos >= self.size:
            return 0
        n = min(len(b), self.size - self.pos)
        end = self.pos + n - 1
        for a in range(self.retries):
            try:
                r = self.sess.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
                self.requests_made += 1
                if r.status_code == 206 and len(r.content) == n:
                    b[:n] = r.content
                    self.pos += n
                    return n
                if r.status_code == 200 and self.pos == 0 and len(r.content) >= n:
                    b[:n] = r.content[:n]
                    self.pos += n
                    return n
                if r.status_code in (401, 403, 410) and self.url != self.orig_url:
                    self._refresh()            # expired signed URL: re-resolve and retry now
                    continue
                if r.status_code in (404, 403, 410):
                    raise FileNotFoundError(f"{r.status_code} {self.url}")
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
                pass
            _backoff(a)
        raise IOError(f"range read failed {self.pos}-{end}: {self.url}")


def open_remote(url: str, sess: requests.Session, buffer: int = 1 << 20) -> io.BufferedReader:
    return io.BufferedReader(HttpRangeFile(url, sess), buffer_size=buffer)

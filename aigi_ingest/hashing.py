"""Image hashes and a fast near-duplicate index.

phash: 64-bit DCT perceptual hash of the whole normalized image (never of crops).
PHashIndex: multi-index hashing. Splitting the 64 bits into 8 bytes guarantees that any two
hashes within Hamming distance <= 7 share at least one identical byte (pigeonhole), so
candidates come from 8 exact-match buckets and are verified exactly."""
from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np
from PIL import Image
from scipy.fft import dctn


def phash(arr: np.ndarray) -> int:
    g = Image.fromarray(arr).convert("L").resize((32, 32), Image.LANCZOS)
    d = dctn(np.asarray(g, dtype=np.float64), norm="ortho")[:8, :8]
    bits = (d > np.median(d)).ravel()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def pixel_sha256(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def bytes_sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


try:
    _bitcount = np.bitwise_count          # numpy >= 2.0
except AttributeError:                     # pragma: no cover
    def _bitcount(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.uint64)
        b = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1)
        return b.sum(axis=1)


def hamming(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


class PHashIndex:
    """Add/query 64-bit hashes; query returns ids within `max_dist` (must be <= 7)."""

    def __init__(self, max_dist: int = 6) -> None:
        if max_dist > 7:
            raise ValueError("multi-index with 8 bytes guarantees recall only for distance <= 7")
        self.max_dist = max_dist
        self._n = 0
        self._buf = np.zeros(1024, dtype=np.uint64)   # grows by doubling: O(1) amortised add
        self._ids: list[object] = []
        self._buckets: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(8)]

    def __len__(self) -> int:
        return self._n

    def add(self, h: int, ident: object) -> None:
        i = self._n
        if i == len(self._buf):
            self._buf = np.concatenate([self._buf, np.zeros(len(self._buf), dtype=np.uint64)])
        self._buf[i] = np.uint64(h)
        self._n += 1
        self._ids.append(ident)
        for k in range(8):
            self._buckets[k][(h >> (8 * k)) & 0xFF].append(i)

    def query(self, h: int) -> list[tuple[object, int]]:
        cand: set[int] = set()
        for k in range(8):
            cand.update(self._buckets[k].get((h >> (8 * k)) & 0xFF, ()))
        if not cand:
            return []
        idx = np.fromiter(cand, dtype=np.int64)
        d = _bitcount(self._buf[idx] ^ np.uint64(h))
        keep = d <= self.max_dist
        return [(self._ids[int(i)], int(dd)) for i, dd in zip(idx[keep], d[keep])]

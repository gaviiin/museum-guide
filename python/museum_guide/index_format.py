"""Reader/writer for the MGE1 binary index format.

Layout (little-endian), kept in sync with cpp/src/index.cpp:

    magic "MGE1" | u32 version | u32 dtype | u32 dim | u64 count |
    u32 metric (0 = cosine) | 12 reserved bytes |
    ids u64[count] | (int8 only: scales f32[count]) | data[count*dim]

Stored f32 vectors are L2-normalized. int8 vectors are per-vector
symmetrically quantized from the normalized floats (round-half-to-even,
matching the C++ builder).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = b"MGE1"
VERSION = 1
METRIC_COSINE = 0
DTYPE_F32 = 0
DTYPE_INT8 = 1

_HEADER = struct.Struct("<4sIIIQI12x")
assert _HEADER.size == 40


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    v = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return v / norms


def quantize_rows(normed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric int8 quantization; returns (codes, scales)."""
    amax = np.abs(normed).max(axis=1)
    scales = (amax / 127.0).astype(np.float32)
    inv = np.zeros_like(scales)
    nz = scales > 0
    inv[nz] = 1.0 / scales[nz]
    codes = np.rint(normed * inv[:, None])
    codes = np.clip(codes, -127, 127).astype(np.int8)
    return codes, scales


@dataclass
class IndexData:
    ids: np.ndarray          # u64 (n,)
    dtype: int               # DTYPE_F32 | DTYPE_INT8
    vectors: np.ndarray      # f32 (n, d) normalized, or int8 codes (n, d)
    scales: np.ndarray | None = None  # f32 (n,) for int8

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def dequantized(self) -> np.ndarray:
        if self.dtype == DTYPE_F32:
            return self.vectors
        return self.vectors.astype(np.float32) * self.scales[:, None]


def write_index(path: str | Path, ids: np.ndarray, vectors: np.ndarray,
                dtype: str = "f32") -> None:
    ids = np.ascontiguousarray(ids, dtype=np.uint64)
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2:
        raise ValueError("vectors must be 2-D (count, dim)")
    if ids.shape[0] != vectors.shape[0]:
        raise ValueError("ids and vectors disagree on count")
    n, dim = vectors.shape
    if dim == 0:
        raise ValueError("dim must be positive")

    normed = normalize_rows(vectors)
    dtype_code = {"f32": DTYPE_F32, "int8": DTYPE_INT8}[dtype]

    with open(path, "wb") as f:
        f.write(_HEADER.pack(MAGIC, VERSION, dtype_code, dim, n, METRIC_COSINE))
        f.write(ids.tobytes())
        if dtype_code == DTYPE_INT8:
            codes, scales = quantize_rows(normed)
            f.write(scales.tobytes())
            f.write(codes.tobytes())
        else:
            f.write(np.ascontiguousarray(normed).tobytes())


def read_index(path: str | Path) -> IndexData:
    raw = Path(path).read_bytes()
    if len(raw) < _HEADER.size:
        raise ValueError("file too short for header")
    magic, version, dtype_code, dim, count, metric = _HEADER.unpack_from(raw)
    if magic != MAGIC:
        raise ValueError("bad magic, not an MGE index")
    if version != VERSION:
        raise ValueError(f"unsupported version {version}")
    if metric != METRIC_COSINE:
        raise ValueError(f"unsupported metric {metric}")
    if dtype_code not in (DTYPE_F32, DTYPE_INT8):
        raise ValueError(f"unknown dtype {dtype_code}")

    off = _HEADER.size
    ids = np.frombuffer(raw, dtype="<u8", count=count, offset=off).copy()
    off += count * 8
    scales = None
    if dtype_code == DTYPE_INT8:
        scales = np.frombuffer(raw, dtype="<f4", count=count, offset=off).copy()
        off += count * 4
        vectors = np.frombuffer(raw, dtype=np.int8, count=count * dim,
                                offset=off).reshape(count, dim).copy()
        off += count * dim
    else:
        vectors = np.frombuffer(raw, dtype="<f4", count=count * dim,
                                offset=off).reshape(count, dim).copy()
        off += count * dim * 4
    if off != len(raw):
        raise ValueError("trailing bytes after index data")
    return IndexData(ids=ids, dtype=dtype_code, vectors=vectors, scales=scales)


def search(index: IndexData, query: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Reference search mirroring the C++ engine's scoring."""
    q = np.asarray(query, dtype=np.float32).reshape(-1)
    if q.shape[0] != index.dim:
        raise ValueError("query dimension mismatch")
    norm = np.linalg.norm(q)
    if norm > 0:
        q = q / norm

    if index.dtype == DTYPE_INT8:
        amax = np.abs(q).max()
        if amax > 0:
            qs = np.float32(amax / 127.0)
            q8 = np.clip(np.rint(q * (127.0 / amax)), -127, 127).astype(np.int8)
            dots = index.vectors.astype(np.int32) @ q8.astype(np.int32)
            scores = dots.astype(np.float32) * qs * index.scales
        else:
            scores = np.zeros(len(index.ids), dtype=np.float32)
    else:
        scores = index.vectors @ q

    k = min(k, len(index.ids))
    if k == 0:
        return []
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top], kind="stable")]
    return [(int(index.ids[i]), float(scores[i])) for i in top]

"""Retrieval evaluation: top-k accuracy and search latency.

Queries come from an .npz with:
    embeddings  f32 (m, d)  query embeddings (e.g. phone photos of works)
    truth       u64 (m,)    ground-truth artwork id per query

Engines:
    numpy  in-process reference search
    cli    the compiled C++ engine via cpp/build/mge_cli, cross-checking
           the exact code path the app ships (per-process latency is not
           meaningful in this mode; use benchmarks/bench_search for that)

Usage:
    python -m museum_guide.evaluate --index build/index.bin \
        --queries build/queries.npz --k 5 [--engine cli --cli cpp/build/mge_cli]
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from .index_format import IndexData, read_index, search


def topk_accuracy(ranked: list[list[int]], truth: np.ndarray,
                  k: int) -> float:
    hits = sum(1 for r, t in zip(ranked, truth) if int(t) in r[:k])
    return hits / len(ranked) if ranked else 0.0


def run_numpy(index: IndexData, queries: np.ndarray,
              k: int) -> tuple[list[list[int]], list[float]]:
    ranked, times = [], []
    for q in queries:
        t0 = time.perf_counter()
        res = search(index, q, k)
        times.append(time.perf_counter() - t0)
        ranked.append([rid for rid, _ in res])
    return ranked, times


def run_cli(cli: Path, index_path: Path, queries: np.ndarray,
            k: int) -> list[list[int]]:
    ranked = []
    with tempfile.TemporaryDirectory() as td:
        qfile = Path(td) / "q.f32"
        for q in queries:
            qfile.write_bytes(np.asarray(q, np.float32).tobytes())
            out = subprocess.run(
                [str(cli), "search", str(index_path), str(qfile), str(k)],
                capture_output=True, text=True, check=True)
            ranked.append(
                [int(line.split()[0]) for line in out.stdout.splitlines()])
    return ranked


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", required=True, type=Path)
    ap.add_argument("--queries", required=True, type=Path)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--engine", choices=["numpy", "cli"], default="numpy")
    ap.add_argument("--cli", type=Path, default=Path("cpp/build/mge_cli"))
    args = ap.parse_args(argv)

    data = np.load(args.queries)
    queries = np.asarray(data["embeddings"], np.float32)
    truth = np.asarray(data["truth"], np.uint64)
    index = read_index(args.index)

    if args.engine == "cli":
        ranked = run_cli(args.cli, args.index, queries, args.k)
        times = None
    else:
        ranked, times = run_numpy(index, queries, args.k)

    print(f"queries: {len(queries)}   gallery: {len(index.ids)}   "
          f"dim: {index.dim}   dtype: {'int8' if index.dtype else 'f32'}")
    for k in (1, args.k):
        print(f"top-{k} accuracy: {topk_accuracy(ranked, truth, k):.4f}")
    if times:
        us = np.array(times) * 1e6
        print(f"search latency (numpy reference): "
              f"mean {us.mean():.0f} us, p50 {np.percentile(us, 50):.0f} us, "
              f"p99 {np.percentile(us, 99):.0f} us")


if __name__ == "__main__":
    main()

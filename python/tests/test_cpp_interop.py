"""Cross-language checks: indexes written by Python are read and searched
by the compiled C++ engine with identical rankings."""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from museum_guide.index_format import read_index, search, write_index

REPO = Path(__file__).resolve().parents[2]
CLI = Path(os.environ.get("MGE_CLI", REPO / "cpp" / "build" / "mge_cli"))

pytestmark = pytest.mark.skipif(
    not CLI.exists(), reason="mge_cli not built (cmake -S cpp -B cpp/build)")


@pytest.fixture(params=["f32", "int8"])
def index_on_disk(request, tmp_path):
    rng = np.random.default_rng(1234)
    vectors = rng.standard_normal((300, 128)).astype(np.float32)
    ids = np.arange(300, dtype=np.uint64) * 2 + 10
    path = tmp_path / f"idx_{request.param}.bin"
    write_index(path, ids, vectors, dtype=request.param)
    return path, ids, vectors


def test_cli_reads_python_index(index_on_disk):
    path, ids, vectors = index_on_disk
    out = subprocess.run([str(CLI), "info", str(path)], capture_output=True,
                         text=True, check=True).stdout
    assert "dim 128" in out
    assert "count 300" in out


def test_cli_ranking_matches_reference(index_on_disk, tmp_path):
    path, ids, vectors = index_on_disk
    index = read_index(path)
    rng = np.random.default_rng(99)

    for trial in range(10):
        q = rng.standard_normal(128).astype(np.float32)
        qfile = tmp_path / "q.f32"
        qfile.write_bytes(q.tobytes())

        out = subprocess.run([str(CLI), "search", str(path), str(qfile), "5"],
                             capture_output=True, text=True, check=True)
        cpp = [(int(l.split()[0]), float(l.split()[1]))
               for l in out.stdout.splitlines()]
        ref = search(index, q, k=5)

        assert [c[0] for c in cpp] == [r[0] for r in ref]
        for (_, cs), (_, rs) in zip(cpp, ref):
            assert cs == pytest.approx(rs, abs=1e-4)


def test_cli_self_retrieval(index_on_disk, tmp_path):
    path, ids, vectors = index_on_disk
    qfile = tmp_path / "q.f32"
    qfile.write_bytes(vectors[123].tobytes())
    out = subprocess.run([str(CLI), "search", str(path), str(qfile), "1"],
                         capture_output=True, text=True, check=True)
    top_id, score = out.stdout.split()
    assert int(top_id) == int(ids[123])
    assert float(score) > 0.98

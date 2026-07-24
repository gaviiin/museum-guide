import numpy as np
import pytest

from museum_guide.index_format import (
    DTYPE_F32,
    DTYPE_INT8,
    normalize_rows,
    quantize_rows,
    read_index,
    search,
    write_index,
)


@pytest.fixture
def sample():
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((100, 64)).astype(np.float32)
    ids = np.arange(100, dtype=np.uint64) * 5 + 3
    return ids, vectors


def test_f32_round_trip(tmp_path, sample):
    ids, vectors = sample
    path = tmp_path / "idx.bin"
    write_index(path, ids, vectors, dtype="f32")
    idx = read_index(path)
    assert idx.dtype == DTYPE_F32
    assert idx.dim == 64
    np.testing.assert_array_equal(idx.ids, ids)
    np.testing.assert_allclose(idx.vectors, normalize_rows(vectors),
                               rtol=0, atol=1e-6)


def test_int8_round_trip(tmp_path, sample):
    ids, vectors = sample
    path = tmp_path / "idx.bin"
    write_index(path, ids, vectors, dtype="int8")
    idx = read_index(path)
    assert idx.dtype == DTYPE_INT8
    assert idx.scales is not None and idx.scales.shape == (100,)
    # dequantized vectors stay close to the normalized originals
    np.testing.assert_allclose(idx.dequantized(), normalize_rows(vectors),
                               atol=float(idx.scales.max()) * 0.5 + 1e-6)


def test_stored_vectors_are_normalized(tmp_path, sample):
    ids, vectors = sample
    path = tmp_path / "idx.bin"
    write_index(path, ids, vectors * 100.0, dtype="f32")
    idx = read_index(path)
    np.testing.assert_allclose(np.linalg.norm(idx.vectors, axis=1), 1.0,
                               atol=1e-5)


def test_zero_vector_handled(tmp_path):
    vectors = np.zeros((3, 16), dtype=np.float32)
    vectors[1, 2] = 1.0
    write_index(tmp_path / "z.bin", np.arange(3, dtype=np.uint64), vectors,
                dtype="int8")
    idx = read_index(tmp_path / "z.bin")
    assert idx.scales[0] == 0.0
    assert not idx.vectors[0].any()


def test_quantize_rows_bounds():
    rng = np.random.default_rng(1)
    normed = normalize_rows(rng.standard_normal((10, 32)).astype(np.float32))
    codes, scales = quantize_rows(normed)
    assert codes.min() >= -127 and codes.max() <= 127
    assert (scales > 0).all()


def test_search_self_retrieval(tmp_path, sample):
    ids, vectors = sample
    for dtype in ("f32", "int8"):
        path = tmp_path / f"{dtype}.bin"
        write_index(path, ids, vectors, dtype=dtype)
        idx = read_index(path)
        for row in (0, 17, 99):
            results = search(idx, vectors[row], k=3)
            assert results[0][0] == int(ids[row])
            assert results[0][1] == pytest.approx(1.0, abs=0.01)


def test_rejects_bad_magic(tmp_path):
    path = tmp_path / "bad.bin"
    path.write_bytes(b"NOPE" + b"\x00" * 60)
    with pytest.raises(ValueError, match="magic"):
        read_index(path)


def test_rejects_truncated(tmp_path, sample):
    ids, vectors = sample
    path = tmp_path / "t.bin"
    write_index(path, ids, vectors)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(ValueError):
        read_index(path)


def test_rejects_trailing_bytes(tmp_path, sample):
    ids, vectors = sample
    path = tmp_path / "t.bin"
    write_index(path, ids, vectors)
    path.write_bytes(path.read_bytes() + b"xx")
    with pytest.raises(ValueError, match="trailing"):
        read_index(path)


def test_count_mismatch_rejected(tmp_path):
    with pytest.raises(ValueError, match="count"):
        write_index(tmp_path / "m.bin", np.arange(2, dtype=np.uint64),
                    np.zeros((3, 8), dtype=np.float32))

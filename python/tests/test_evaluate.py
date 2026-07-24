import numpy as np

from museum_guide.evaluate import run_numpy, topk_accuracy
from museum_guide.index_format import IndexData, normalize_rows


def test_topk_accuracy_math():
    ranked = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
    truth = np.array([1, 5, 99, 12], dtype=np.uint64)
    assert topk_accuracy(ranked, truth, k=1) == 0.25
    assert topk_accuracy(ranked, truth, k=2) == 0.5
    assert topk_accuracy(ranked, truth, k=3) == 0.75


def test_topk_accuracy_empty():
    assert topk_accuracy([], np.array([], dtype=np.uint64), k=1) == 0.0


def test_identity_queries_score_perfectly():
    rng = np.random.default_rng(0)
    vectors = normalize_rows(rng.standard_normal((50, 32)).astype(np.float32))
    ids = np.arange(50, dtype=np.uint64) + 100
    index = IndexData(ids=ids, dtype=0, vectors=vectors)

    ranked, times = run_numpy(index, vectors, k=5)
    assert topk_accuracy(ranked, ids, k=1) == 1.0
    assert len(times) == 50


def test_noisy_queries_degrade_gracefully():
    rng = np.random.default_rng(3)
    vectors = normalize_rows(rng.standard_normal((200, 64)).astype(np.float32))
    ids = np.arange(200, dtype=np.uint64)
    index = IndexData(ids=ids, dtype=0, vectors=vectors)

    queries = normalize_rows(vectors + 0.1 * rng.standard_normal(vectors.shape)
                             .astype(np.float32))
    ranked, _ = run_numpy(index, queries, k=5)
    acc1 = topk_accuracy(ranked, ids, k=1)
    acc5 = topk_accuracy(ranked, ids, k=5)
    assert acc1 > 0.95
    assert acc5 >= acc1

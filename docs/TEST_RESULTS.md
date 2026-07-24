# Test results

Recorded 2026-07-24 on an Apple M4 (macOS 26.3), Apple clang 17.0.0,
Swift 6.2.4, Python 3.13.11. All three suites pass; CI runs the same
steps on every push (`.github/workflows/ci.yml`).

## C++ (ctest)

```
Test project cpp/build
    Start 1: test_quantize
1/4 Test #1: test_quantize ....................   Passed    0.16 sec
    Start 2: test_index
2/4 Test #2: test_index .......................   Passed    0.35 sec
    Start 3: test_store
3/4 Test #3: test_store .......................   Passed    0.35 sec
    Start 4: test_c_api
4/4 Test #4: test_c_api .......................   Passed    0.23 sec

100% tests passed, 0 tests failed out of 4
```

## Python (pytest)

```
tests/test_cpp_interop.py::test_cli_reads_python_index[f32] PASSED
tests/test_cpp_interop.py::test_cli_reads_python_index[int8] PASSED
tests/test_cpp_interop.py::test_cli_ranking_matches_reference[f32] PASSED
tests/test_cpp_interop.py::test_cli_ranking_matches_reference[int8] PASSED
tests/test_cpp_interop.py::test_cli_self_retrieval[f32] PASSED
tests/test_cpp_interop.py::test_cli_self_retrieval[int8] PASSED
tests/test_evaluate.py::test_topk_accuracy_math PASSED
tests/test_evaluate.py::test_topk_accuracy_empty PASSED
tests/test_evaluate.py::test_identity_queries_score_perfectly PASSED
tests/test_evaluate.py::test_noisy_queries_degrade_gracefully PASSED
tests/test_index_format.py::test_f32_round_trip PASSED
tests/test_index_format.py::test_int8_round_trip PASSED
tests/test_index_format.py::test_stored_vectors_are_normalized PASSED
tests/test_index_format.py::test_zero_vector_handled PASSED
tests/test_index_format.py::test_quantize_rows_bounds PASSED
tests/test_index_format.py::test_search_self_retrieval PASSED
tests/test_index_format.py::test_rejects_bad_magic PASSED
tests/test_index_format.py::test_rejects_truncated PASSED
tests/test_index_format.py::test_rejects_trailing_bytes PASSED
tests/test_index_format.py::test_count_mismatch_rejected PASSED

20 passed in 0.59s
```

## Swift (swift test)

```
Test Suite 'ArtworkStoreTests' passed
	 Executed 4 tests, with 0 failures
Test Suite 'ChatSessionTests' passed
	 Executed 6 tests, with 0 failures
Test Suite 'RetrievalEngineTests' passed
	 Executed 6 tests, with 0 failures
Test Suite 'All tests' passed
	 Executed 16 tests, with 0 failures (0 unexpected) in 0.018 seconds
```

## Benchmark (bench_search, single thread)

```
count=10000 dim=512 k=5 queries=200
f32    mean    454.7 us   p50    417.5 us   p99    868.8 us
int8   mean    182.6 us   p50    181.4 us   p99    191.7 us

count=50000 dim=512 k=5 queries=200
f32    mean   2013.7 us   p50   1855.8 us   p99   3586.3 us
int8   mean    962.0 us   p50    924.9 us   p99   1488.8 us
```

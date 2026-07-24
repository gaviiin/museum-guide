# Museum Guide

An on-device multimodal retrieval engine: point your phone at an artwork,
find out what it is, and ask follow-up questions — fully offline.

A photo is embedded with a MobileCLIP image encoder running on the Neural
Engine via Core ML, matched against a pre-built gallery index by a small
C++ vector-search engine, and the identified work's metadata grounds a
conversation with a quantized Qwen model served through llama.cpp. No
network calls at any point.

## How it works

```
 photo ──► MobileCLIP encoder ──► 512-d embedding ──► C++ flat index ──► artwork id
           (Core ML / ANE)                            (cosine, int8)        │
                                                                            ▼
 answer ◄── Qwen2.5-1.5B (llama.cpp, Q4_K_M, Metal) ◄── ChatML prompt + metadata
```

The gallery index is built offline in Python and shipped with the app,
so identification is a single encoder pass plus an exact nearest-neighbor
search. At museum scale (10³–10⁵ works) exact search is faster and simpler
than an approximate index: int8 search over 10,000 works takes ~0.2 ms
(see benchmarks below), leaving the latency budget almost entirely to the
encoder.

## Repository layout

| Path | What it is |
|---|---|
| `cpp/` | Retrieval engine: flat f32/int8 index, NEON kernels, C API, tests, benchmark, CLI |
| `python/` | Pipeline: MobileCLIP embedding, index builder, Core ML export, evaluation harness |
| `swift/` | `MuseumGuideKit` — Swift wrapper over the engine, metadata store, chat session |
| `ios/App/` | SwiftUI app: camera capture, identification flow, chat UI, llama.cpp backend |
| `data/sample/` | Example gallery metadata CSV |
| `scripts/` | Model download helper |

## Index format

Both the Python writer and the C++ engine speak a small binary format
(`MGE1`): a 40-byte header, artwork ids, optional per-vector scales, then
row-major vectors. Stored vectors are L2-normalized; the int8 variant uses
per-vector symmetric quantization (4× smaller, ~2× faster to scan, and in
practice ranks identically at the top — the test suites assert top-1
agreement between the two).

## Building

### C++ engine

```
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j
ctest --test-dir cpp/build --output-on-failure
```

`cpp/build/bench_search [count] [dim] [k] [queries]` prints search latency;
`cpp/build/mge_cli` inspects and queries index files.

### Python pipeline

```
cd python
pip install -e ".[dev]"          # numpy + pytest
pytest tests -v                  # includes cross-language checks vs mge_cli
```

Embedding and export need the ML extras plus Apple's MobileCLIP package:

```
pip install -e ".[ml]"
pip install git+https://github.com/apple/ml-mobileclip.git
./scripts/download_models.sh
```

Build an index from a gallery (CSV schema in `data/sample/metadata.csv`;
one row per photo, multiple photos per work allowed):

```
python -m museum_guide.build_index \
    --gallery data/gallery --metadata data/gallery/metadata.csv \
    --out build/index.bin --dtype int8
```

Export the encoder for the app:

```
python -m museum_guide.export_coreml --out build/MobileCLIPImageEncoder.mlpackage
```

Evaluate retrieval accuracy against labeled query photos:

```
python -m museum_guide.evaluate --index build/index.bin \
    --queries build/queries.npz --k 5 [--engine cli]
```

`--engine cli` routes every query through the compiled C++ engine, so the
reported accuracy reflects the exact code path the app ships.

### Swift package

`swift test` from the repo root builds the C++ engine through SwiftPM and
runs the Kit tests (engine wrapper, metadata store, chat prompting).

### iOS app

The app target lives in `ios/App` and is generated with
[XcodeGen](https://github.com/yonaskolb/XcodeGen):

```
cd ios/App && xcodegen generate && open MuseumGuide.xcodeproj
```

Before building, place the pipeline outputs in `ios/App/Resources/`:
`index.bin`, `metadata.json`, `MobileCLIPImageEncoder.mlpackage`, and
`qwen2.5-1.5b-instruct-q4_k_m.gguf` (from `scripts/download_models.sh`).
llama.cpp is pulled in via SwiftPM and runs the LLM with Metal offload.

## Performance

Engine search latency, measured with `bench_search` on an Apple M4
(single thread, 512-d vectors, k=5, 200 queries):

| gallery size | f32 p50 | int8 p50 |
|---|---|---|
| 10,000 | 0.42 ms | 0.18 ms |
| 50,000 | 1.86 ms | 0.92 ms |

Search is a rounding error in the end-to-end budget; total identification
time is dominated by the Core ML encoder pass (tens of milliseconds on
recent Neural Engines), which keeps photo-to-answer comfortably interactive
on device. Retrieval accuracy is a property of your gallery and query
photos — measure it with the evaluation harness above.

## Tests

Three suites cover the engine and pipeline; see
[docs/TEST_RESULTS.md](docs/TEST_RESULTS.md) for a recorded run.

- `ctest` — index correctness against a brute-force reference, quantization
  bounds, file-format validation (corrupt/truncated inputs), C API surface
- `pytest` — format round-trips, evaluation math, and cross-language tests
  asserting the C++ engine ranks Python-built indexes identically to the
  numpy reference
- `swift test` — the same engine through the Swift wrapper, metadata
  resolution, ChatML prompt construction and history handling

## License

MIT

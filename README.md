# model2vec

[![pub package](https://img.shields.io/pub/v/model2vec.svg)](https://pub.dev/packages/model2vec)
[![CI](https://github.com/pro100andrey/model2vec/actions/workflows/ci.yml/badge.svg)](https://github.com/pro100andrey/model2vec/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

**Fast, on-device text embeddings for Dart & Flutter.** A Dart implementation of
[Model2Vec](https://github.com/MinishLab/model2vec) with a self-contained Rust
core (FFI + Native Assets). It turns text into vectors with a static vocabulary
lookup — not a transformer — so embeddings are generated in **microseconds**,
with no server, no Python, and no network after the model is cached.

## Features

- **Fast & local** — embeddings in microseconds; fully offline once a model is cached; pure-Rust `FastWordPiece` tokenizer and zero-copy `mmap` weights.
- **Hugging Face models** — load any Blink (dense) or Shimmer (sparse) model by id (auto-download + cache), a local directory, or raw bytes.
- **Scales** — batch embedding (Rust SIMD), background isolates, a streaming API for millions of rows, and a worker pool across CPU cores.
- **Built-in retrieval** — an on-device `EmbeddingIndex` (cosine search, int8 quantization, disk persistence), `SparseModel2Vec` / `SparseIndex` (Shimmer sparse lexical retrieval for hybrid search), plus vector math (cosine, MMR, pooling, quantization).
- **Native Assets** — the Rust library builds automatically on the first run, build or test; nothing to link, bundle, or ship.

## Installation

```bash
dart pub add model2vec
```

Requirements:

- **Dart SDK** 3.10+.
- **Rust toolchain** ([rustup](https://rustup.rs)). The native library is compiled
  automatically via Native Assets; the exact version is pinned in
  [`native/rust-toolchain.toml`](native/rust-toolchain.toml) and installed for you.

## Quick start

```dart
import 'package:model2vec/model2vec.dart';

void main() {
  // One active dense model per process; the native library loads automatically.
  Model2Vec.loadModel('minishlab/blink-8M-int8'); // downloads on first run (~7.4 MB)

  final a = Model2Vec.generateEmbedding('I love programming in Dart');
  final b = Model2Vec.generateEmbedding('Dart is a great language');

  print(Model2VecUtils.cosineSimilarity(a, b)); // ~0.52 — related
}
```

> In a Flutter app, use `loadModelAsync` instead so the first download never
> blocks the UI (see [Loading off the main thread](#loading-off-the-main-thread)).

**Migrating from 1.x / 2.x?**
- From 1.x: replace `Model2Vec.instance.foo(...)` with `Model2Vec.foo(...)`, drop
  `Model2Vec.boot(...)` / `Model2Vec(lib)` (resolution is automatic), and read
  `Model2Vec.recommendedModels` instead of `getRecommendedModels()`.
- From 2.x: first-generation models were removed in favor of **Blink** (dense)
  and **Shimmer** (sparse), so stored embeddings must be recomputed;
  `maxLength` is now `int?` (defaulting to `config.json`). Full list in the
  [CHANGELOG](CHANGELOG.md).

## Models

Load any dense model by id via `Model2Vec.loadModel`, or browse the typed
catalogs at `Model2Vec.recommendedModels` and
`SparseModel2Vec.recommendedModels`.

### Blink (dense models)

| Model | Params | Dim | Language | Best for |
| ----- | ------ | --- | -------- | -------- |
| [`blink-8M`](https://huggingface.co/minishlab/blink-8M) | 7.7M | 256 | English | Flagship fast English model (~31 MB) |
| [`blink-multilingual-64M`](https://huggingface.co/minishlab/blink-multilingual-64M) | 64M | 256 | 100+ languages | Flagship multilingual model |
| [`blink-code-16M`](https://huggingface.co/minishlab/blink-code-16M) | 16M | 256 | Code | Flagship code retrieval |
| [`blink-8M-int8`](https://huggingface.co/minishlab/blink-8M-int8) | 7.7M | 256 | English | Pre-quantized int8 (~7.4 MB) |
| [`blink-multilingual-64M-int8`](https://huggingface.co/minishlab/blink-multilingual-64M-int8) | 64M | 256 | 100+ languages | Pre-quantized int8 (~61 MB) |
| [`blink-code-16M-int8`](https://huggingface.co/minishlab/blink-code-16M-int8) | 16M | 256 | Code | Pre-quantized int8 (~16 MB) |

### Shimmer (sparse BM25 replacement)

| Model | Params | Vocab | Language | Best for |
| ----- | ------ | ----- | -------- | -------- |
| [`shimmer`](https://huggingface.co/minishlab/shimmer) | 76K | 30,000 | English | Tiny (~851 KB) lexical retrieval |
| [`shimmer-multilingual`](https://huggingface.co/minishlab/shimmer-multilingual) | 3.0M | 250,000 | 100+ languages | Multilingual lexical retrieval |

## Guide

Runnable versions of everything below live in [`example/`](example/).

### Generating embeddings

```dart
// Single vector
final v = Model2Vec.generateEmbedding('Hello world');

// Batch — one native call, parallel across CPU cores. maxLength truncates long
// input, exactly like the Python library.
final batch = Model2Vec.generateBatchEmbeddings(
  ['Dart', 'Rust', 'Flutter'],
  maxLength: 256,
);
```

For datasets too large to hold in memory, stream them — the input is processed in
batches and the output is a `Stream<Float32List>`:

```dart
final vectors = Model2Vec.generateEmbeddingStream(
  lines,               // a Stream<String> from a file, DB, socket…
  batchSize: 500,
  useIsolate: true,    // run the work off the main isolate
);

await for (final v in vectors) {
  save(v);             // bounded memory, whatever the input size
}
```

### Loading off the main thread

The first load of a model downloads tens to hundreds of MB. `loadModelAsync` runs
it on a background isolate; because the native model is a single process-global, it
becomes visible to every isolate once loaded.

Weights are memory-mapped, so leave the files of a loaded model alone:
overwriting or truncating them can crash the process. To update a local model,
write it to a new directory or call `unloadModel` first.

```dart
await Model2Vec.loadModelAsync('minishlab/blink-8M-int8');
```

To show a progress bar for that download, use `loadModelWithProgress` — it streams
`LoadProgress` snapshots and always ends on `LoadPhase.done` (a cached model or
local path jumps straight there; a failed load surfaces as a stream error):

```dart
await for (final p in Model2Vec.loadModelWithProgress('minishlab/blink-8M')) {
  switch (p.phase) {
    case LoadPhase.downloading:
      print('${((p.fraction ?? 0) * 100).round()}%'); // fraction is null until size is known
    case LoadPhase.resolving || LoadPhase.parsing:
      print('Preparing…');
    case LoadPhase.done:
      print('Ready');
  }
}
```

### Similarity & vector math

`Model2VecUtils` is a set of static helpers tuned for embeddings.

```dart
final query = Model2Vec.generateEmbedding('cat');
final docs = [
  Model2Vec.generateEmbedding('kitten'),
  Model2Vec.generateEmbedding('rocket'),
];

// Cosine similarity of two vectors (-1.0 … 1.0)
Model2VecUtils.cosineSimilarity(query, docs[0]);

// Rank an in-memory list: (index, score) pairs, top-K with an optional threshold
Model2VecUtils.similaritySearchWithScores(query, docs, topK: 5, threshold: 0.5);

// Compress Float32 → Int8 (¼ the memory) and serialize for storage
final int8 = Model2VecUtils.quantizeToInt8(query);
final str = Model2VecUtils.toBase64(query);
```

### Local retrieval (RAG)

Build a searchable, persistable index entirely on-device — chunk, embed, store,
query. No server.

```dart
// Split documents into overlapping passages, then embed and index them. Storing
// each passage as the entry's payload means a hit carries its text directly.
final index = EmbeddingIndex(quantized: true); // int8 storage, ~¼ the memory
for (final passage in chunkText(document, maxChars: 800, overlap: 100)) {
  index.add(passage, Model2Vec.generateEmbedding(passage), payload: passage);
}

// Query — SearchResult(id, score, payload), most similar first.
final query = Model2Vec.generateEmbedding('How do I reset my password?');
for (final hit in index.search(query, topK: 5)) {
  print('${hit.score.toStringAsFixed(3)}  ${hit.payload}');
}

// Persist and reload — no model needed to load, only to embed new queries.
final reloaded = EmbeddingIndex.fromBytes(index.toBytes());
```

Use `Model2VecUtils.maximalMarginalRelevance` to rerank for diverse results.

### INT8 models & load-time quantization

Pre-quantized `-int8` Blink models stay `i8` in memory (4× smaller) and pool
with integer accumulation. You can also quantize any float model on load:

```dart
// Pre-quantized native INT8 model (~8 MB in memory)
Model2Vec.loadModel('minishlab/blink-8M-int8');

// Or quantize a float model on the fly (~4× smaller, cosine > 0.999)
Model2Vec.loadModel('minishlab/blink-8M', quantizeInt8: true);
print(Model2Vec.isQuantized); // true
print(Model2Vec.defaultMaxLength); // 8192 (read from config.json)
```

### Sparse lexical retrieval (Shimmer)

`SparseModel2Vec` loads sparse BM25-replacement models in a separate native
slot so a dense model and a sparse model can stay loaded side-by-side for hybrid
retrieval:

```dart
await SparseModel2Vec.loadModelAsync('minishlab/shimmer');

final index = SparseIndex();
index.add(
  'doc-1',
  SparseModel2Vec.encodeDocument('Reset your password in account settings.'),
  payload: 'Reset your password in account settings.',
);

final query = SparseModel2Vec.encodeQuery('How do I reset my password?');
for (final hit in index.search(query, topK: 5)) {
  print('${hit.score.toStringAsFixed(3)}  ${hit.payload}');
}
```

### Parallel embedding & lifecycle

```dart
// Fan batches across CPU cores with a pool of worker isolates.
final pool = await EmbeddingPool.start(); // defaults to the core count
final results = await pool.embedBatches(listOfBatches);
await pool.close();

// State & teardown.
if (Model2Vec.isInitialized) {
  final info = Model2Vec.modelInfo; // dimension, vocabulary, normalized, median
  print('dimension ${info.dimension}');
}
Model2Vec.unloadModel(); // frees the native model
```

## API reference

Full docs are generated on [pub.dev](https://pub.dev/documentation/model2vec/latest/).
The essentials:

**`Model2Vec`** — `loadModel` · `loadModelAdvanced` · `loadModelFromBytes` ·
`loadModelAsync` · `loadModelAdvancedAsync` · `loadModelWithProgress` ·
`generateEmbedding` · `generateBatchEmbeddings` · `generateEmbeddingAsync` ·
`generateBatchEmbeddingsAsync` · `generateEmbeddingStream` · `tokenize` ·
`isInitialized` · `isQuantized` · `defaultMaxLength` · `modelInfo` ·
`unloadModel` · `recommendedModels` · `dimension` · `embeddingDimension` ·
`vocabularySize` · `isNormalized` · `medianTokenLength`.

**`SparseModel2Vec`** — `loadModel` · `loadModelAdvanced` ·
`loadModelFromBytes` · `loadModelAsync` · `loadModelAdvancedAsync` ·
`loadModelWithProgress` · `encodeQuery` · `encodeQueries` ·
`encodeQueryAsync` · `encodeQueriesAsync` · `encodeDocument` ·
`encodeDocuments` · `encodeDocumentAsync` · `encodeDocumentsAsync` ·
`tokenize` · `isInitialized` · `dimension` · `defaultMaxLength` ·
`medianTokenLength` · `modelInfo` · `unloadModel` · `recommendedModels`.

**`Model2VecUtils`** — `cosineSimilarity` · `cosineDistance` · `euclideanDistance` ·
`dotProduct` · `similaritySearchWithScores` · `maximalMarginalRelevance` ·
`normalize` · `meanPooling` · `quantizeToInt8` · `dequantizeInt8` ·
`pairwiseSimilarity` · `toBase64` · `fromBase64`.

**Types** — `EmbeddingIndex` (dense vector store), `SparseIndex` (inverted
sparse index), `SparseVector`, `SparseModelInfo`, `EmbeddingPool` (parallel
embedding), `chunkText` (overlapping chunker), `ModelInfo`, `LoadProgress` /
`LoadPhase`, `RecommendedModel` / `ModelFamily`, `Model2VecException` /
`Model2VecErrorKind`.

## Performance

Measured on Linux (Ryzen 9 3900X) with a warm OS cache. Load time and private
memory are the best of five fresh processes; the timings are the best of three
runs of [`benchmark/`](benchmark/embedding_benchmark.dart). Absolute numbers
vary by machine:

| Model | Load (cached) | Δ `RssAnon` (RAM) | Single | Batch of 32 |
| ----- | ------------- | ----------------- | ------ | ----------- |
| `blink-8M-int8` *(native int8 mmap)* | 7.7 ms | 2.0 MB | 2.8 μs | 0.14 ms |
| `blink-8M` *(f32 mmap)* | 7.6 ms | 2.0 MB | 2.9 μs | 0.10 ms |
| `blink-8M` *(`quantizeInt8: true`)* | 76 ms | 9.3 MB | 3.2 μs | 0.11 ms |
| `shimmer` *(sparse mmap)* | 8.4 ms | 2.2 MB | 5.3 μs (query) | 0.24 ms (docs) |

The multilingual models have a much larger vocabulary and take 0.1–0.2 s to
load. Model weights are memory-mapped zero-copy (`mmap`) and demand-paged by the
OS, so private memory holds little more than the tokenizer.

In pure Dart, searching 50,000 vectors of 256 dimensions takes about 10 ms with
`EmbeddingIndex` (about 25 ms when `quantized`) and 20 ms with
`similaritySearchWithScores`.

## Deployment

The native library ships with your app automatically — nothing to link by hand:

- **Flutter** (`flutter build …`) and **`dart run`** bundle and resolve it for you.
- **Standalone CLI**: build with `dart build cli` (not `dart compile exe`, which
  does not bundle native assets yet). The library is copied into `bundle/lib/`
  next to the executable, so the bundle is self-contained.

## Development

The Rust library builds automatically through Native Assets (`cargo build` runs when
you run Dart code). Regenerate the FFI bindings after changing the C API in
[`native/model2vec.h`](native/model2vec.h):

```bash
dart run ffigen
```

Testing — model-dependent tests are tagged `integration` (they download a small
model on first run and cache it):

```bash
dart test                 # everything
dart test -x integration  # fast lane: unit tests only, no model download
dart test -t integration  # only the model-dependent tests
```

Before pushing, mirror the CI checks
([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

```bash
dart format .
dart analyze --fatal-infos
(cd native && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test)
dart test
```

## Credits

Model2Vec, Blink, and Shimmer are by [MinishLab](https://github.com/MinishLab).
This package's Rust core draws on their
[model2vec-rs](https://github.com/MinishLab/model2vec-rs).

## License

MIT — see [LICENSE](LICENSE).

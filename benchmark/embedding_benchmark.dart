import 'dart:io';

import 'package:benchmark_harness/benchmark_harness.dart';
import 'package:model2vec/model2vec.dart';

const testText =
    'The quick brown fox jumps over the lazy dog. Model2Vec is a fast and '
    'small model for text embeddings.';

late List<String> batchTexts;

/// Reports the time of one [run]; the harness times ten by default.
abstract class SingleRunBenchmark extends BenchmarkBase {
  SingleRunBenchmark(super.name);

  @override
  void exercise() => run();
}

class EmbeddingBenchmark extends SingleRunBenchmark {
  EmbeddingBenchmark() : super('Single');

  @override
  void run() {
    Model2Vec.generateEmbedding(testText);
  }
}

class BatchEmbeddingBenchmark extends SingleRunBenchmark {
  BatchEmbeddingBenchmark() : super('Batch (32)');

  @override
  void run() {
    Model2Vec.generateBatchEmbeddings(batchTexts);
  }
}

class SparseQueryBenchmark extends SingleRunBenchmark {
  SparseQueryBenchmark() : super('Query');

  @override
  void run() {
    SparseModel2Vec.encodeQuery(testText);
  }
}

class SparseDocBatchBenchmark extends SingleRunBenchmark {
  SparseDocBatchBenchmark() : super('Docs (32)');

  @override
  void run() {
    SparseModel2Vec.encodeDocuments(batchTexts);
  }
}

/// Reads Linux private anonymous RSS (`RssAnon`) in MB, or `null` on other OS.
double? _readRssAnonMb() {
  final file = File('/proc/self/status');
  if (!file.existsSync()) {
    return null;
  }
  for (final line in file.readAsLinesSync()) {
    if (line.startsWith('RssAnon:')) {
      final kb = int.tryParse(line.split(RegExp(r'\s+'))[1]);
      return kb == null ? null : kb / 1024.0;
    }
  }
  return null;
}

void main() {
  batchTexts = List.generate(32, (i) => '$testText #$i');

  const denseModels = [
    (id: 'minishlab/blink-8M-int8', quantize: false),
    (id: 'minishlab/blink-8M', quantize: false),
    (id: 'minishlab/blink-8M', quantize: true),
  ];

  const sparseModels = [
    'minishlab/shimmer',
  ];

  stdout
    ..writeln('=== Model2Vec Performance Benchmark ===')
    ..writeln('Warming up models (downloading to cache if needed)...');

  for (final m in denseModels) {
    final label = m.quantize ? '${m.id} (quantizeInt8)' : m.id;
    stdout.write('Warming up $label... ');
    final watch = Stopwatch()..start();
    Model2Vec.loadModel(m.id, quantizeInt8: m.quantize);
    watch.stop();
    stdout.writeln('Done in ${watch.elapsedMilliseconds} ms.');
  }
  Model2Vec.unloadModel();

  for (final id in sparseModels) {
    stdout.write('Warming up $id... ');
    final watch = Stopwatch()..start();
    SparseModel2Vec.loadModel(id);
    watch.stop();
    stdout.writeln('Done in ${watch.elapsedMilliseconds} ms.');
  }
  SparseModel2Vec.unloadModel();

  stdout
    ..writeln('\n--- Dense Benchmark Results ---')
    ..writeln(
      '| Model | Load (Cache) | Δ RssAnon | Single | Batch (32) |',
    )
    ..writeln('|---|---:|---:|---:|---:|');

  for (final m in denseModels) {
    Model2Vec.unloadModel();
    final before = _readRssAnonMb();
    final watch = Stopwatch()..start();
    Model2Vec.loadModel(m.id, quantizeInt8: m.quantize);
    watch.stop();
    final after = _readRssAnonMb();
    final memStr = (before != null && after != null)
        ? '${(after - before).toStringAsFixed(1)} MB'
        : 'n/a';

    final singleUs = EmbeddingBenchmark().measure();
    final batchMs = BatchEmbeddingBenchmark().measure() / 1000.0;
    final label = m.quantize ? '${m.id} (quantizeInt8)' : m.id;

    stdout.writeln(
      '| `$label` | ${watch.elapsedMilliseconds} ms | $memStr | '
      '${singleUs.toStringAsFixed(1)} μs | ${batchMs.toStringAsFixed(2)} ms |',
    );
  }
  Model2Vec.unloadModel();

  stdout
    ..writeln('\n--- Sparse Benchmark Results ---')
    ..writeln(
      '| Model | Load (Cache) | Δ RssAnon | Query | Docs (32) |',
    )
    ..writeln('|---|---:|---:|---:|---:|');

  for (final id in sparseModels) {
    SparseModel2Vec.unloadModel();
    final before = _readRssAnonMb();
    final watch = Stopwatch()..start();
    SparseModel2Vec.loadModel(id);
    watch.stop();
    final after = _readRssAnonMb();
    final memStr = (before != null && after != null)
        ? '${(after - before).toStringAsFixed(1)} MB'
        : 'n/a';

    final queryUs = SparseQueryBenchmark().measure();
    final docsMs = SparseDocBatchBenchmark().measure() / 1000.0;

    stdout.writeln(
      '| `$id` | ${watch.elapsedMilliseconds} ms | $memStr | '
      '${queryUs.toStringAsFixed(1)} μs | ${docsMs.toStringAsFixed(2)} ms |',
    );
  }
}

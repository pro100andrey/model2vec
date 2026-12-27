@Tags(['integration'])
library;

import 'dart:io';
import 'dart:typed_data';

import 'package:model2vec/model2vec.dart';
import 'package:test/test.dart';

import 'support.dart';

void main() {
  setUpAll(() => SparseModel2Vec.loadModel(shimmerModelId));
  tearDownAll(() {
    SparseModel2Vec.unloadModel();
    Model2Vec.unloadModel();
  });

  group('SparseModel2Vec (Shimmer)', () {
    test('loads metadata and default config values', () {
      expect(SparseModel2Vec.isInitialized, isTrue);
      expect(SparseModel2Vec.dimension, shimmerDim);
      expect(SparseModel2Vec.defaultMaxLength, shimmerMaxLength);

      final info = SparseModel2Vec.modelInfo;
      expect(info.dimension, shimmerDim);
      expect(info.maxLength, shimmerMaxLength);
      expect(info.medianTokenLength, isPositive);
      expect(info.k1, closeTo(0.2, 1e-6));
      expect(info.normCoefficient, closeTo(2.0, 1e-6));
      expect(info.lengthExponent, closeTo(0.4, 1e-6));
      expect(info.poolExponent, closeTo(0.7, 1e-6));
    });

    test(
      'encodes queries and documents consistently and ranks via SparseIndex',
      () {
        final query = SparseModel2Vec.encodeQuery(
          'How do I reset my password?',
        );
        final queryBatch = SparseModel2Vec.encodeQueries([
          'How do I reset my password?',
        ]);
        expect(query.isNotEmpty, isTrue);
        expect(query, equals(queryBatch.single));

        const docs = [
          'To reset your password, open account settings and choose security.',
          'Bananas are rich in potassium and dietary fiber.',
          'Mars has two small moons named Phobos and Deimos.',
        ];
        final vectors = SparseModel2Vec.encodeDocuments(docs);
        expect(vectors, hasLength(docs.length));
        expect(
          vectors.first,
          equals(SparseModel2Vec.encodeDocument(docs.first)),
        );

        final index = SparseIndex();
        for (var i = 0; i < docs.length; i++) {
          index.add('doc-$i', vectors[i], payload: docs[i]);
        }

        final hits = index.search(query, topK: 3);
        expect(hits, isNotEmpty);
        expect(hits.first.id, 'doc-0');
        expect(hits.first.payload, docs.first);
      },
    );

    test(
      'streams loadModelWithProgress and throws after unloadModel',
      () async {
        final events = await SparseModel2Vec.loadModelWithProgress(
          shimmerModelId,
        ).toList();
        expect(events, isNotEmpty);
        expect(events.last.phase, LoadPhase.done);

        SparseModel2Vec.unloadModel();
        expect(SparseModel2Vec.isInitialized, isFalse);
        expect(
          () => SparseModel2Vec.encodeQuery('hello'),
          throwsA(
            isA<Model2VecException>().having(
              (e) => e.kind,
              'kind',
              Model2VecErrorKind.notInitialized,
            ),
          ),
        );

        // Restore for subsequent tests.
        SparseModel2Vec.loadModel(shimmerModelId);
      },
    );

    test('coexists with a loaded dense model for hybrid retrieval', () {
      Model2Vec.loadModel(testModelId);
      SparseModel2Vec.loadModel(shimmerModelId);

      expect(Model2Vec.isInitialized, isTrue);
      expect(SparseModel2Vec.isInitialized, isTrue);

      final dense = Model2Vec.generateEmbedding('hybrid search test');
      final sparse = SparseModel2Vec.encodeQuery('hybrid search test');

      expect(dense.length, testModelDim);
      expect(sparse.dimension, shimmerDim);
      expect(sparse.isNotEmpty, isTrue);
    });

    test(
      'handles empty/all-UNK queries, tokenize, overrides, and async',
      () async {
        final empty = SparseModel2Vec.encodeQuery('');
        expect(empty.isEmpty, isTrue);
        expect(empty.dimension, shimmerDim);

        final unkBatch = SparseModel2Vec.encodeQueries([
          '',
          'zzzznonexistenttokenxyz',
        ]);
        expect(unkBatch, hasLength(2));
        expect(unkBatch[0].isEmpty, isTrue);

        final tokens = SparseModel2Vec.tokenize('Password reset');
        expect(tokens, isNotEmpty);

        final defaultDoc = SparseModel2Vec.encodeDocument(
          'alpha beta gamma delta',
        );
        final customDoc = SparseModel2Vec.encodeDocument(
          'alpha beta gamma delta',
          k1: 1.5,
          lengthExponent: 0.75,
          poolExponent: 1,
          maxLength: 2,
        );
        expect(customDoc, isNot(equals(defaultDoc)));
        expect(
          () => SparseModel2Vec.encodeDocument('alpha', k1: double.nan),
          throwsArgumentError,
        );
        expect(
          () => SparseModel2Vec.encodeQuery(
            'alpha',
            normCoefficient: double.nan,
          ),
          throwsArgumentError,
        );

        final qAsync = await SparseModel2Vec.encodeQueryAsync('password reset');
        expect(qAsync, equals(SparseModel2Vec.encodeQuery('password reset')));

        final docs150 = List.generate(
          150,
          (i) => 'document number $i about search',
        );
        final dBatch = await SparseModel2Vec.encodeDocumentsAsync(docs150);
        expect(dBatch, hasLength(150));
        expect(
          dBatch.last,
          equals(SparseModel2Vec.encodeDocument(docs150.last)),
        );
      },
    );

    test('loads from bytes and isolates concurrent progress streams', () async {
      final bytes = _cachedModelBytes(shimmerModelId);
      if (bytes != null) {
        SparseModel2Vec.loadModelFromBytes(
          tokenizerBytes: bytes.tokenizer,
          modelBytes: bytes.model,
          configBytes: bytes.config,
        );
        expect(SparseModel2Vec.dimension, shimmerDim);
      }

      final denseCache = Directory.systemTemp.createTempSync('m2v_conc_dense_');
      final sparseCache = Directory.systemTemp.createTempSync(
        'm2v_conc_sparse_',
      );
      addTearDown(() {
        Model2Vec.unloadModel();
        SparseModel2Vec.unloadModel();
        denseCache.deleteSync(recursive: true);
        sparseCache.deleteSync(recursive: true);
      });

      final results = await Future.wait([
        Model2Vec.loadModelWithProgress(
          testModelId,
          cacheDirectory: denseCache.path,
          pollInterval: const Duration(milliseconds: 1),
        ).toList(),
        SparseModel2Vec.loadModelWithProgress(
          shimmerModelId,
          cacheDirectory: sparseCache.path,
          pollInterval: const Duration(milliseconds: 1),
        ).toList(),
      ]);

      for (final stream in results) {
        expect(stream, isNotEmpty);
        expect(stream.last.phase, LoadPhase.done);
        for (final event in stream) {
          final frac = event.fraction;
          if (frac != null) {
            expect(frac, inInclusiveRange(0.0, 1.0));
          }
        }
      }
    });
  });
}

({Uint8List tokenizer, Uint8List model, Uint8List config})? _cachedModelBytes(
  String modelId,
) {
  final env = Platform.environment;
  final hfHome = env['HF_HOME'] ?? '${env['HOME']}/.cache/huggingface';
  final repoDir = 'models--${modelId.replaceAll('/', '--')}';
  final snapshots = Directory('$hfHome/hub/$repoDir/snapshots');
  if (!snapshots.existsSync()) {
    return null;
  }

  for (final entry in snapshots.listSync().whereType<Directory>()) {
    final tokenizer = File('${entry.path}/tokenizer.json');
    final model = File('${entry.path}/model.safetensors');
    final config = File('${entry.path}/config.json');
    if (tokenizer.existsSync() && model.existsSync() && config.existsSync()) {
      return (
        tokenizer: tokenizer.readAsBytesSync(),
        model: model.readAsBytesSync(),
        config: config.readAsBytesSync(),
      );
    }
  }
  return null;
}

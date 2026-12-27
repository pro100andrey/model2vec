@Tags(['integration'])
library;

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
  });
}

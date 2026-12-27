@Tags(['integration'])
library;

import 'dart:convert';
import 'dart:typed_data';

import 'package:model2vec/model2vec.dart';
import 'package:test/test.dart';

import 'support.dart';

void main() {
  tearDown(() => Model2Vec.loadModel(testModelId));

  group('Blink INT8 native model', () {
    test('loads int8 weights natively with configured metadata', () {
      Model2Vec.loadModel(testModelId);

      expect(Model2Vec.isInitialized, isTrue);
      expect(Model2Vec.isQuantized, isTrue);
      expect(Model2Vec.isNormalized, isTrue);
      expect(Model2Vec.embeddingDimension, testModelDim);
      expect(Model2Vec.vocabularySize, testModelVocabSize);
      expect(Model2Vec.defaultMaxLength, testModelMaxLength);

      final info = Model2Vec.modelInfo;
      expect(info.isQuantized, isTrue);
      expect(info.maxLength, testModelMaxLength);
      expect(info.dimension, testModelDim);
      expect(info.vocabularySize, testModelVocabSize);
    });

    test('produces consistent embeddings with strong semantic similarity', () {
      Model2Vec.loadModel(testModelId);

      final cat = Model2Vec.generateEmbedding('A small cute cat');
      final kitten = Model2Vec.generateEmbedding('A young little kitten');
      final space = Model2Vec.generateEmbedding(
        'The exploration of outer space and planets',
      );
      final batch = Model2Vec.generateBatchEmbeddings(['A small cute cat']);

      expect(batch.single, orderedEquals(cat));

      final catKitten = Model2VecUtils.cosineSimilarity(cat, kitten);
      final catSpace = Model2VecUtils.cosineSimilarity(cat, space);
      // blink-8M embeddings are well-centered (unrelated pairs sit near 0,
      // measured ~0.442 vs ~-0.077 on this pair).
      expect(catKitten, greaterThan(catSpace));
      expect(catKitten, greaterThan(0.3));
      expect(catSpace, lessThan(0.2));
    });
  });

  group('load-time quantizeInt8', () {
    test('quantizes f32 blink-8M to int8 with cosine > 0.999', () {
      const samples = [
        'Fast static text embeddings in Dart and Flutter',
        'A small cute cat playing with yarn',
        'Quantum mechanics and orbital physics',
      ];

      Model2Vec.loadModel(floatModelId);
      expect(Model2Vec.isQuantized, isFalse);
      final f32Vectors = Model2Vec.generateBatchEmbeddings(samples);

      Model2Vec.loadModel(floatModelId, quantizeInt8: true);
      expect(Model2Vec.isQuantized, isTrue);
      final int8Vectors = Model2Vec.generateBatchEmbeddings(samples);

      for (var i = 0; i < samples.length; i++) {
        final sim = Model2VecUtils.cosineSimilarity(
          f32Vectors[i],
          int8Vectors[i],
        );
        expect(sim, greaterThan(0.999), reason: 'sample ${samples[i]}');
      }
    });
  });

  group('legacy format rejection', () {
    test('rejects non-WordPiece tokenizer and float16 weights', () {
      final unigram = utf8.encode(
        '{"version":"1.0","model":{"type":"Unigram"}}',
      );
      final emptyCfg = utf8.encode('{}');
      final f16Safetensors = _makeF16Safetensors();
      expect(
        () => Model2Vec.loadModelFromBytes(
          tokenizerBytes: Uint8List.fromList(unigram),
          modelBytes: f16Safetensors,
          configBytes: Uint8List.fromList(emptyCfg),
        ),
        throwsA(
          isA<Model2VecException>().having(
            (e) => e.kind,
            'kind',
            Model2VecErrorKind.initFromBytesFailed,
          ),
        ),
      );

      final wordpiece = utf8.encode(
        jsonEncode({
          'version': '1.0',
          'added_tokens': <Object>[],
          'normalizer': {
            'type': 'BertNormalizer',
            'clean_text': true,
            'handle_chinese_chars': true,
            'strip_accents': true,
            'lowercase': true,
          },
          'pre_tokenizer': {'type': 'BertPreTokenizer'},
          'model': {
            'type': 'WordPiece',
            'unk_token': '[UNK]',
            'continuing_subword_prefix': '##',
            'max_input_chars_per_word': 100,
            'vocab': {'[UNK]': 0},
          },
        }),
      );
      expect(
        () => Model2Vec.loadModelFromBytes(
          tokenizerBytes: Uint8List.fromList(wordpiece),
          modelBytes: f16Safetensors,
          configBytes: Uint8List.fromList(emptyCfg),
        ),
        throwsA(
          isA<Model2VecException>()
              .having(
                (e) => e.kind,
                'kind',
                Model2VecErrorKind.initFromBytesFailed,
              )
              .having(
                (e) => e.message,
                'message',
                contains('float16'),
              ),
        ),
      );
    });
  });
}

Uint8List _makeF16Safetensors() {
  const rawHeader =
      '{"embeddings":{"dtype":"F16","shape":[1,2],"data_offsets":[0,4]}}';
  const pad = (8 - rawHeader.length % 8) % 8;
  final headerBytes = utf8.encode(rawHeader + ' ' * pad);
  final out = Uint8List(8 + headerBytes.length + 4);
  ByteData.sublistView(out).setUint64(0, headerBytes.length, .little);
  out.setRange(8, 8 + headerBytes.length, headerBytes);
  return out;
}

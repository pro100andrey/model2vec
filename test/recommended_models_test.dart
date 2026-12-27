import 'package:model2vec/model2vec.dart';
import 'package:test/test.dart';

/// A well-formed catalog entry to reuse across the value-type tests.
const _entry = RecommendedModel(
  id: 'minishlab/blink-8M',
  name: 'Blink 8M',
  lang: 'English',
  params: '7.7M',
  description: 'Flagship fast English model (~31 MB).',
  dimension: 256,
);

void main() {
  group('RecommendedModel value type', () {
    test('two instances with the same fields are equal', () {
      const other = RecommendedModel(
        id: 'minishlab/blink-8M',
        name: 'Blink 8M',
        lang: 'English',
        params: '7.7M',
        description: 'Flagship fast English model (~31 MB).',
        dimension: 256,
      );

      expect(_entry, equals(other));
      expect(_entry.hashCode, equals(other.hashCode));
    });

    test('a differing field breaks equality', () {
      const differ = RecommendedModel(
        id: 'minishlab/blink-8M',
        name: 'Blink 8M',
        lang: 'English',
        params: '7.7M',
        description: 'A different description.',
        dimension: 256,
      );
      const differFamily = RecommendedModel(
        id: 'minishlab/blink-8M',
        name: 'Blink 8M',
        lang: 'English',
        params: '7.7M',
        description: 'Flagship fast English model (~31 MB).',
        family: .shimmer,
        dimension: 256,
      );

      expect(_entry, isNot(equals(differ)));
      expect(_entry, isNot(equals(differFamily)));
    });

    test('toString contains the id', () {
      expect(_entry.toString(), contains(_entry.id));
    });
  });

  group('recommendedModels catalogs', () {
    const denseCatalog = Model2Vec.recommendedModels;
    const sparseCatalog = SparseModel2Vec.recommendedModels;
    final repoId = RegExp(r'^[\w.-]+/[\w.-]+$');

    test('dense catalog contains only Blink models with unique valid ids', () {
      expect(denseCatalog, hasLength(6));
      final ids = denseCatalog.map((m) => m.id).toList();
      expect(ids.toSet(), hasLength(ids.length));
      for (final m in denseCatalog) {
        expect(m.id, matches(repoId));
        expect(m.name, isNotEmpty);
        expect(m.lang, isNotEmpty);
        expect(m.params, isNotEmpty);
        expect(m.description, isNotEmpty);
        expect(m.family, ModelFamily.blink);
        expect(m.isSparse, isFalse);
      }

      expect(
        ids.toSet(),
        containsAll([
          'minishlab/blink-8M',
          'minishlab/blink-multilingual-64M',
          'minishlab/blink-code-16M',
          'minishlab/blink-8M-int8',
          'minishlab/blink-multilingual-64M-int8',
          'minishlab/blink-code-16M-int8',
        ]),
      );

      final quantized = denseCatalog.where((m) => m.isQuantized).toList();
      expect(quantized, hasLength(3));
    });

    test('sparse catalog includes Shimmer and Shimmer Multilingual', () {
      expect(sparseCatalog, hasLength(2));
      final ids = sparseCatalog.map((m) => m.id).toSet();
      expect(
        ids,
        containsAll(['minishlab/shimmer', 'minishlab/shimmer-multilingual']),
      );
      for (final m in sparseCatalog) {
        expect(m.id, matches(repoId));
        expect(m.family, ModelFamily.shimmer);
        expect(m.isSparse, isTrue);
      }
    });
  });
}

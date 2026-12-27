import 'dart:math';
import 'dart:typed_data';

import 'package:model2vec/model2vec.dart';
import 'package:test/test.dart';

SparseVector _sv(Map<int, double> entries, {int dim = 100}) =>
    SparseVector.fromMap(dim, entries);

void main() {
  group('SparseIndex', () {
    test('add / length / contains / remove / clear and dimension reset', () {
      final index = SparseIndex()
        ..add('a', _sv({1: 1.0}))
        ..add('b', _sv({2: 2.0}));

      expect(index.length, 2);
      expect(index.isEmpty, isFalse);
      expect(index.contains('a'), isTrue);
      expect(index.contains('z'), isFalse);
      expect(index.dimension, 100);
      expect(index.ids.toList(), ['a', 'b']);

      expect(index.remove('a'), isTrue);
      expect(index.remove('a'), isFalse);
      expect(index.length, 1);

      expect(index.remove('b'), isTrue);
      expect(index.isEmpty, isTrue);
      expect(index.dimension, isNull);

      // After emptying, a new dimension is accepted.
      index.add('c', _sv({0: 1.0}, dim: 50));
      expect(index.dimension, 50);

      index.clear();
      expect(index.isEmpty, isTrue);
      expect(index.dimension, isNull);
    });

    test('search ranks positive matches and skips disjoint documents', () {
      final index = SparseIndex()
        ..add('doc-1', _sv({1: 2.0, 2: 1.0}), payload: 'first')
        ..add('doc-2', _sv({2: 5.0}), payload: 'second')
        ..add('doc-3', _sv({9: 10.0}), payload: 'unrelated');

      final hits = index.search(_sv({1: 1.0, 2: 1.0}));
      expect(hits.map((h) => h.id).toList(), ['doc-2', 'doc-1']);
      expect(hits[0].score, closeTo(5.0, 1e-6));
      expect(hits[0].payload, 'second');
      expect(hits[1].score, closeTo(3.0, 1e-6));
      expect(hits[1].payload, 'first');

      expect(index.search(_sv({1: 1.0, 2: 1.0}), topK: 1).single.id, 'doc-2');
      expect(index.search(_sv({50: 1.0})), isEmpty);
      expect(index.search(_sv({1: 1.0}), topK: 0), isEmpty);
    });

    test('overwrite replaces postings with no ghost scoring and compacts', () {
      final index = SparseIndex()
        ..add('a', _sv({1: 10.0}))
        ..add('b', _sv({2: 1.0}))
        // Overwrite 'a' so token 1 is gone and token 2 is strong.
        ..add('a', _sv({2: 5.0}));
      expect(index.length, 2);
      expect(index.search(_sv({1: 1.0})), isEmpty);
      expect(index.search(_sv({2: 1.0})).first.id, 'a');

      // Force > 16 slots and > 50% tombstones to exercise compaction.
      for (var i = 0; i < 30; i++) {
        index.add('a', _sv({3: i + 1.0}));
      }
      expect(index.length, 2);
      expect(index.search(_sv({1: 1.0})), isEmpty);
      expect(index.search(_sv({2: 1.0})).map((h) => h.id).toList(), ['b']);
      final hitA = index.search(_sv({3: 1.0})).single;
      expect(hitA.id, 'a');
      expect(hitA.score, closeTo(30.0, 1e-6));
    });

    test('matches brute-force scoring through overwrites and removals', () {
      final random = Random(3);
      SparseVector vector() => _sv({
        for (var i = 0; i < 12; i++)
          random.nextInt(100): random.nextDouble() * 2 - 0.5,
      });
      final index = SparseIndex();
      final expected = <String, SparseVector>{};
      for (var step = 0; step < 3000; step++) {
        final id = '${random.nextInt(200)}';
        if (random.nextInt(3) == 0) {
          expect(index.remove(id), expected.remove(id) != null);
        } else {
          final v = vector();
          index.add(id, v);
          expected[id] = v;
        }
      }
      for (final ix in [index, SparseIndex.fromBytes(index.toBytes())]) {
        expect(ix.ids, expected.keys);
        final query = vector();
        final hits = ix.search(query, topK: 1000);
        expect(hits.map((h) => h.id).toSet(), {
          for (final MapEntry(:key, :value) in expected.entries)
            if (query.dot(value) > 0) key,
        });
        for (final hit in hits) {
          expect(hit.score, closeTo(query.dot(expected[hit.id]!), 1e-9));
        }
        final top = ix.search(query).map((h) => h.id);
        expect(top, hits.take(5).map((h) => h.id));
      }
    });

    test('equal scores keep insertion order through overwrites', () {
      final index = SparseIndex();
      for (var i = 0; i < 40; i++) {
        index.add('$i', _sv({1: 1}));
      }
      index
        ..remove('5')
        ..add('0', _sv({1: 1, 2: 1}));
      for (final ix in [index, SparseIndex.fromBytes(index.toBytes())]) {
        final all = ix.search(_sv({1: 1}), topK: 100).map((h) => h.id);
        expect(all, index.ids);
        final top = ix.search(_sv({1: 1}), topK: 3).map((h) => h.id);
        expect(top, ['0', '1', '2']);
      }
    });

    test('searchWithThreshold handles positive and non-positive floors', () {
      final index = SparseIndex()
        ..add('strong', _sv({1: 4.0}))
        ..add('weak', _sv({1: 1.0}))
        ..add('none', _sv({8: 5.0}));

      final pos = index.searchWithThreshold(_sv({1: 1.0}), threshold: 2);
      expect(pos.map((h) => h.id).toList(), ['strong']);

      final all = index.searchWithThreshold(_sv({1: 1.0}), threshold: 0);
      expect(all.map((h) => h.id).toList(), ['strong', 'weak', 'none']);
      expect(all.last.score, 0.0);
    });

    test('addAll and dimension mismatch checks', () {
      final index = SparseIndex()
        ..addAll({
          'a': _sv({1: 1.0}),
          'b': _sv({2: 2.0}),
        });
      expect(index.length, 2);
      expect(() => index.add('c', _sv({1: 1.0}, dim: 50)), throwsArgumentError);
      expect(() => index.search(_sv({1: 1.0}, dim: 50)), throwsArgumentError);
      expect(
        () => index.search(_sv({1: 1.0}, dim: 50), topK: 0),
        throwsArgumentError,
      );
      expect(
        () => index.searchWithThreshold(
          _sv({1: 1.0}, dim: 50),
          threshold: 0,
        ),
        throwsArgumentError,
      );
    });

    test('compacts posting tombstones and round-trips uncompacted slots', () {
      final index = SparseIndex()
        ..add('anchor-1', _sv({1: 1.0}))
        ..add('anchor-2', _sv({2: 2.0}));

      // Overwrite a single large document repeatedly without triggering slot
      // compaction so posting-tombstone compaction is exercised.
      for (var i = 0; i < 6; i++) {
        final entries = <int, double>{
          for (var t = 10; t < 70; t++) t: (i + 1).toDouble(),
        };
        index.add('big', _sv(entries));
      }
      expect(index.length, 3);
      final hit = index.search(_sv({10: 1.0})).single;
      expect(hit.id, 'big');
      expect(hit.score, closeTo(6.0, 1e-6));

      // Remove one anchor (leaves uncompacted tombstone) and round-trip.
      expect(index.remove('anchor-1'), isTrue);
      final restored = SparseIndex.fromBytes(index.toBytes());
      expect(restored.length, 2);
      expect(restored.contains('anchor-1'), isFalse);
      expect(restored.search(_sv({1: 1.0})), isEmpty);
      expect(restored.search(_sv({2: 1.0})).single.id, 'anchor-2');
    });

    test(
      'toBytes / fromBytes round-trips payloads including null and empty',
      () {
        final index = SparseIndex()
          ..add('doc-null', _sv({1: 1.5, 9: 2.0}))
          ..add('doc-empty', _sv({2: 0.5}), payload: '')
          ..add('doc-utf8', _sv({1: 3.0}), payload: 'Привіт світ 🚀');

        final restored = SparseIndex.fromBytes(index.toBytes());
        expect(restored.length, 3);
        expect(restored.dimension, 100);
        final hits = restored.search(_sv({1: 1.0, 2: 1.0}));
        expect(hits.map((h) => h.id).toList(), [
          'doc-utf8',
          'doc-null',
          'doc-empty',
        ]);
        expect(hits[0].payload, 'Привіт світ 🚀');
        expect(hits[1].payload, isNull);
        expect(hits[2].payload, '');

        // Empty index round-trip.
        final empty = SparseIndex.fromBytes(SparseIndex().toBytes());
        expect(empty.isEmpty, isTrue);
        expect(empty.dimension, isNull);
      },
    );

    test('fromBytes rejects corrupt headers and invalid blobs', () {
      expect(
        () => SparseIndex.fromBytes(Uint8List.fromList([1, 2, 3])),
        throwsArgumentError,
      );

      // Corrupt header claiming 1,000,000 entries in a 13-byte buffer.
      final huge = Uint8List(13);
      final data = ByteData.sublistView(huge);
      huge.setRange(0, 4, 'M2VS'.codeUnits);
      data
        ..setUint8(4, 1)
        ..setUint32(5, 100, .little)
        ..setUint32(9, 1000000, .little);
      expect(() => SparseIndex.fromBytes(huge), throwsArgumentError);

      // Trailing garbage after a valid blob is rejected.
      final valid = (SparseIndex()..add('a', _sv({1: 1.0}))).toBytes();
      final trailing = Uint8List(valid.length + 1)
        ..setRange(0, valid.length, valid);
      expect(() => SparseIndex.fromBytes(trailing), throwsArgumentError);

      // Empty index with non-zero dimension is rejected.
      final badEmpty = SparseIndex().toBytes();
      ByteData.sublistView(badEmpty).setUint32(5, 100, .little);
      expect(() => SparseIndex.fromBytes(badEmpty), throwsArgumentError);

      // Corrupt NaN value inside an entry is rejected.
      final badVal = Uint8List.fromList(valid);
      // 13 header + 4 idLen + 1 id + 4 nnz + 4 idx = 26 -> value starts at 26.
      ByteData.sublistView(badVal).setFloat32(26, double.nan, .little);
      expect(() => SparseIndex.fromBytes(badVal), throwsArgumentError);

      // Duplicate document id inside blob is rejected.
      final entryBytes = valid.sublist(13);
      final dup = Uint8List(13 + entryBytes.length * 2)
        ..setRange(0, 13, valid)
        ..setRange(13, 13 + entryBytes.length, entryBytes)
        ..setRange(
          13 + entryBytes.length,
          13 + entryBytes.length * 2,
          entryBytes,
        );
      ByteData.sublistView(dup).setUint32(9, 2, .little);
      expect(() => SparseIndex.fromBytes(dup), throwsArgumentError);
    });
  });
}

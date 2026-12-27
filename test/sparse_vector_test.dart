import 'dart:typed_data';

import 'package:model2vec/model2vec.dart';
import 'package:test/test.dart';

void main() {
  group('SparseVector', () {
    test('constructs validly and copies input typed lists', () {
      final indices = Uint32List.fromList([1, 4, 9]);
      final values = Float32List.fromList([0.5, 1.5, 2.0]);
      final v = SparseVector(dimension: 10, indices: indices, values: values);

      indices[0] = 0;
      values[0] = 99.0;

      expect(v.dimension, 10);
      expect(v.nnz, 3);
      expect(v.isEmpty, isFalse);
      expect(v.isNotEmpty, isTrue);
      expect(v.indices, [1, 4, 9]);
      expect(v.values, [0.5, 1.5, 2.0]);
    });

    test('validates dimension, lengths, range, and strict ordering', () {
      expect(
        () => SparseVector(
          dimension: 0,
          indices: Uint32List(0),
          values: Float32List(0),
        ),
        throwsArgumentError,
      );
      expect(
        () => SparseVector(
          dimension: 10,
          indices: Uint32List.fromList([1, 2]),
          values: Float32List.fromList([1.0]),
        ),
        throwsArgumentError,
      );
      expect(
        () => SparseVector(
          dimension: 5,
          indices: Uint32List.fromList([5]),
          values: Float32List.fromList([1.0]),
        ),
        throwsArgumentError,
      );
      expect(
        () => SparseVector(
          dimension: 10,
          indices: Uint32List.fromList([2, 2]),
          values: Float32List.fromList([1.0, 2.0]),
        ),
        throwsArgumentError,
      );
      expect(
        () => SparseVector(
          dimension: 10,
          indices: Uint32List.fromList([4, 2]),
          values: Float32List.fromList([1.0, 2.0]),
        ),
        throwsArgumentError,
      );
    });

    test(
      'fromMap sorts ascending, drops zeros, and rejects invalid entries',
      () {
        final v = SparseVector.fromMap(20, {10: 2.0, 3: 0.0, 1: 0.5, 19: 1.0});
        expect(v.indices, [1, 10, 19]);
        expect(v.values, [0.5, 2.0, 1.0]);

        expect(
          () => SparseVector.fromMap(5, {5: 1.0}),
          throwsRangeError,
        );
        expect(
          () => SparseVector.fromMap(5, {1: double.nan}),
          throwsArgumentError,
        );
        expect(
          () => SparseVector.fromMap(5, {1: double.infinity}),
          throwsArgumentError,
        );
      },
    );

    test('dot computes sparse inner product and checks dimensions', () {
      final a = SparseVector.fromMap(10, {1: 2.0, 4: 3.0, 9: 5.0});
      final b = SparseVector.fromMap(10, {0: 7.0, 4: 10.0, 9: 2.0});
      final empty = SparseVector.fromMap(10, {});

      expect(a.dot(b), closeTo(40.0, 1e-6));
      expect(a.dot(empty), 0.0);
      expect(empty.dot(empty), 0.0);
      expect(
        () => a.dot(SparseVector.fromMap(11, {1: 1.0})),
        throwsArgumentError,
      );
    });

    test('toBytes / fromBytes round-trips and rejects corrupt blobs', () {
      final original = SparseVector.fromMap(30000, {
        0: 0.25,
        42: 1.5,
        29999: 3.0,
      });
      final bytes = original.toBytes();
      final decoded = SparseVector.fromBytes(bytes);

      expect(decoded, equals(original));
      expect(decoded.hashCode, equals(original.hashCode));
      expect(decoded.toString(), contains('nnz: 3'));

      final empty = SparseVector.fromMap(100, {});
      expect(SparseVector.fromBytes(empty.toBytes()), equals(empty));

      expect(
        () => SparseVector.fromBytes(Uint8List.fromList([0, 1, 2])),
        throwsArgumentError,
      );
      expect(
        () => SparseVector.fromBytes(bytes.sublist(0, bytes.length - 1)),
        throwsArgumentError,
      );
      final badVersion = Uint8List.fromList(bytes)..[4] = 99;
      expect(() => SparseVector.fromBytes(badVersion), throwsArgumentError);
    });

    test('rejects NaN, Infinity, zero weights, and huge dimension', () {
      for (final bad in [
        double.nan,
        double.infinity,
        double.negativeInfinity,
        0.0,
      ]) {
        expect(
          () => SparseVector(
            dimension: 10,
            indices: Uint32List.fromList([1]),
            values: Float32List.fromList([bad]),
          ),
          throwsArgumentError,
        );

        final blob = SparseVector.fromMap(10, {1: 1.0}).toBytes();
        ByteData.sublistView(blob).setFloat32(17, bad, .little);
        expect(() => SparseVector.fromBytes(blob), throwsArgumentError);
      }

      expect(
        () => SparseVector(
          dimension: 0x80000000,
          indices: Uint32List(0),
          values: Float32List(0),
        ),
        throwsArgumentError,
      );
      expect(
        () => SparseVector.fromMap(0x80000000, {}),
        throwsArgumentError,
      );
    });

    test('exposes unmodifiable views for indices and values', () {
      final v = SparseVector.fromMap(10, {1: 2.0, 5: 3.0});
      expect(() => v.indices[0] = 0, throwsUnsupportedError);
      expect(() => v.values[0] = 99.0, throwsUnsupportedError);
    });
  });
}

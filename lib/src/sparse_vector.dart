import 'dart:convert';
import 'dart:typed_data';

/// A sparse vector over a fixed vocabulary of size [dimension].
///
/// Stored as parallel arrays of strictly ascending token [indices] and their
/// corresponding float32 [values].
final class SparseVector {
  /// Creates a validated [SparseVector], copying [indices] and [values].
  ///
  /// Throws [ArgumentError] if [dimension] is not in `1..2147483647`, the array
  /// lengths differ, any index is out of `[0, dimension)`, [indices] are not
  /// strictly ascending, or any value is non-finite or zero.
  factory SparseVector({
    required int dimension,
    required Uint32List indices,
    required Float32List values,
  }) {
    final idxCopy = Uint32List.fromList(indices);
    final valCopy = Float32List.fromList(values);
    _validate(dimension, idxCopy, valCopy);
    return SparseVector._raw(dimension, idxCopy, valCopy);
  }

  SparseVector._raw(this.dimension, this._indices, this._values)
    : indices = _indices.asUnmodifiableView(),
      values = _values.asUnmodifiableView();

  /// Builds a [SparseVector] from a map of `tokenId -> weight`.
  ///
  /// Zero-valued entries are dropped and indices are sorted ascending.
  /// Throws [ArgumentError] if [dimension] is not in `1..2147483647`, any key
  /// is outside `[0, dimension)`, or any value is not finite as a float32.
  factory SparseVector.fromMap(int dimension, Map<int, double> entries) {
    if (dimension <= 0 || dimension > _maxDimension) {
      throw ArgumentError.value(
        dimension,
        'dimension',
        'must be in 1..$_maxDimension',
      );
    }

    final kept = <MapEntry<int, double>>[];
    final float32 = Float32List(1);
    for (final entry in entries.entries) {
      if (entry.key < 0 || entry.key >= dimension) {
        throw RangeError.range(entry.key, 0, dimension - 1, 'index');
      }
      // Judge the value as stored: a tiny double rounds to zero and a huge one
      // to infinity.
      float32[0] = entry.value;
      if (!float32[0].isFinite) {
        throw ArgumentError.value(
          entry.value,
          'entries[${entry.key}]',
          'must be finite',
        );
      }
      if (float32[0] != 0.0) {
        kept.add(entry);
      }
    }

    kept.sort((a, b) => a.key.compareTo(b.key));
    final indices = Uint32List(kept.length);
    final values = Float32List(kept.length);
    for (var i = 0; i < kept.length; i++) {
      indices[i] = kept[i].key;
      values[i] = kept[i].value;
    }

    return SparseVector._raw(dimension, indices, values);
  }

  /// Reconstructs a [SparseVector] from bytes produced by [toBytes].
  ///
  /// Throws [ArgumentError] if [bytes] is not a valid serialized vector.
  factory SparseVector.fromBytes(Uint8List bytes) {
    if (bytes.length < 13 || !_hasMagic(bytes)) {
      throw ArgumentError('not a valid SparseVector blob');
    }

    try {
      final data = ByteData.sublistView(bytes);
      var o = 4;

      final version = data.getUint8(o);
      o += 1;
      if (version != _version) {
        throw ArgumentError('unsupported SparseVector version $version');
      }

      final dim = data.getUint32(o, .little);
      o += 4;
      final nnz = data.getUint32(o, .little);
      o += 4;

      final remaining = bytes.length - o;
      if (nnz > remaining ~/ 8 || nnz * 8 != remaining) {
        throw ArgumentError(
          'corrupt SparseVector blob: nnz=$nnz does not match '
          '$remaining remaining bytes',
        );
      }

      final indices = Uint32List(nnz);
      for (var i = 0; i < nnz; i++) {
        indices[i] = data.getUint32(o, .little);
        o += 4;
      }

      final values = Float32List(nnz);
      for (var i = 0; i < nnz; i++) {
        values[i] = data.getFloat32(o, .little);
        o += 4;
      }

      _validate(dim, indices, values);
      return SparseVector._raw(dim, indices, values);
      // Convert buffer bounds errors into ArgumentError for callers.
      // ignore: avoid_catching_errors
    } on RangeError catch (e) {
      throw ArgumentError('corrupt SparseVector blob: $e');
    }
  }

  static const _magic = 'M2VV';
  static const _version = 1;
  static const _maxDimension = 0x7FFFFFFF;

  /// Size of the vocabulary space this vector lives in.
  final int dimension;

  /// Strictly ascending column indices in `[0, dimension)`.
  final Uint32List indices;

  /// Weight values aligned one-to-one with [indices].
  final Float32List values;

  // The lists behind the views, for loops that cannot afford a view's checks.
  final Uint32List _indices;
  final Float32List _values;

  /// Number of stored non-zero entries.
  int get nnz => indices.length;

  /// Whether this vector has no stored entries.
  bool get isEmpty => indices.isEmpty;

  /// Whether this vector has at least one stored entry.
  bool get isNotEmpty => indices.isNotEmpty;

  /// Computes the sparse dot product with [other] in `O(nnz + other.nnz)`.
  ///
  /// Throws [ArgumentError] if the dimensions differ.
  double dot(SparseVector other) {
    if (dimension != other.dimension) {
      throw ArgumentError(
        'Sparse vectors must have the same dimension '
        '($dimension != ${other.dimension})',
      );
    }

    var sum = 0.0;
    var i = 0;
    var j = 0;
    final aIdx = _indices;
    final bIdx = other._indices;
    final aVal = _values;
    final bVal = other._values;

    while (i < aIdx.length && j < bIdx.length) {
      final ai = aIdx[i];
      final bi = bIdx[j];
      if (ai == bi) {
        sum += aVal[i] * bVal[j];
        i++;
        j++;
      } else if (ai < bi) {
        i++;
      } else {
        j++;
      }
    }

    return sum;
  }

  /// Serializes this vector to a compact little-endian binary blob.
  Uint8List toBytes() {
    final size = 4 + 1 + 4 + 4 + indices.length * 8;
    final bytes = Uint8List(size);
    final data = ByteData.sublistView(bytes);
    var o = 0;

    bytes.setRange(0, 4, ascii.encode(_magic));
    o = 4;
    data.setUint8(o, _version);
    o += 1;
    data.setUint32(o, dimension, .little);
    o += 4;
    data.setUint32(o, indices.length, .little);
    o += 4;

    for (var i = 0; i < indices.length; i++) {
      data.setUint32(o, indices[i], .little);
      o += 4;
    }
    for (var i = 0; i < values.length; i++) {
      data.setFloat32(o, values[i], .little);
      o += 4;
    }

    return bytes;
  }

  static bool _hasMagic(Uint8List bytes) {
    final magic = ascii.encode(_magic);
    for (var i = 0; i < magic.length; i++) {
      if (bytes[i] != magic[i]) {
        return false;
      }
    }
    return true;
  }

  static void _validate(int dimension, Uint32List indices, Float32List values) {
    if (dimension <= 0 || dimension > _maxDimension) {
      throw ArgumentError.value(
        dimension,
        'dimension',
        'must be in 1..$_maxDimension',
      );
    }
    if (indices.length != values.length) {
      throw ArgumentError(
        'indices length (${indices.length}) != '
        'values length (${values.length})',
      );
    }
    for (var i = 0; i < indices.length; i++) {
      final idx = indices[i];
      if (idx >= dimension) {
        throw ArgumentError(
          'index $idx at position $i is out of range for dimension $dimension',
        );
      }
      if (i > 0 && idx <= indices[i - 1]) {
        throw ArgumentError(
          'indices must be strictly ascending '
          '(got ${indices[i - 1]} then $idx)',
        );
      }
      final val = values[i];
      if (!val.isFinite || val == 0.0) {
        throw ArgumentError.value(
          val,
          'values[$i]',
          'must be finite and non-zero',
        );
      }
    }
  }

  @override
  bool operator ==(Object other) {
    if (other is! SparseVector ||
        other.dimension != dimension ||
        other.indices.length != indices.length) {
      return false;
    }
    for (var i = 0; i < indices.length; i++) {
      if (other.indices[i] != indices[i] || other.values[i] != values[i]) {
        return false;
      }
    }
    return true;
  }

  @override
  int get hashCode => Object.hash(
    dimension,
    Object.hashAll(indices),
    Object.hashAll(values),
  );

  @override
  String toString() => 'SparseVector(dimension: $dimension, nnz: $nnz)';
}

/// Package-internal access to the lists behind [SparseVector.indices] and
/// [SparseVector.values]. Callers must not modify them.
({Uint32List indices, Float32List values}) sparseVectorLists(
  SparseVector vector,
) => (indices: vector._indices, values: vector._values);

/// Package-internal zero-copy constructor for already-validated native slices.
SparseVector sparseVectorFromOwned(
  int dimension,
  Uint32List indices,
  Float32List values,
) => SparseVector._raw(dimension, indices, values);

/// Package-internal validating constructor that takes ownership of freshly
/// decoded [indices] and [values] without copying them a second time.
SparseVector sparseVectorValidatedOwned(
  int dimension,
  Uint32List indices,
  Float32List values,
) {
  SparseVector._validate(dimension, indices, values);
  return SparseVector._raw(dimension, indices, values);
}

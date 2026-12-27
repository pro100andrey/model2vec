import 'dart:math' as math;
import 'dart:typed_data';

import 'utils.dart';

/// Equal-length vectors packed into large blocks and scored together.
///
/// Slots are dense: [removeAt] moves the last vector into the gap, so callers
/// that map ids to slots must follow that move. Blocks bound the cost of
/// growing: at most one block is ever copied, whatever the number of vectors.
class VectorStore {
  /// Creates an empty store of [dimension]-long vectors, kept as int8 when
  /// [quantized].
  VectorStore(this.dimension, {required this.quantized})
    : _stride = quantized ? dimension : (dimension + 3) & ~3;

  static const _blockLength = 256;

  /// Length of every vector.
  final int dimension;

  /// Whether vectors are stored as int8.
  final bool quantized;

  /// Elements per vector; float vectors are zero-padded to whole SIMD lanes.
  final int _stride;

  // Only the list matching [quantized] is used. All blocks but the last hold
  // [_blockLength] vectors.
  final _floats = <Float32List>[];
  final _bytes = <Int8List>[];

  var _inverseNorms = Float64List(8);
  var _length = 0;

  /// Number of stored vectors.
  int get length => _length;

  /// Appends a copy of [vector], quantizing it if needed, and returns its slot.
  int add(Float32List vector) {
    final slot = _grow();
    write(slot, vector);
    return slot;
  }

  /// Replaces the vector in [slot] with a copy of [vector].
  void write(int slot, Float32List vector) {
    if (quantized) {
      writeBytes(slot, Model2VecUtils.quantizeToInt8(vector));
      return;
    }
    final start = _start(slot);
    _floats[slot ~/ _blockLength].setRange(start, start + dimension, vector);
    var sum = 0.0;
    for (var i = 0; i < dimension; i++) {
      sum += vector[i] * vector[i];
    }
    _inverseNorms[slot] = _inverseNorm(sum);
  }

  /// Appends a copy of the already quantized [vector] and returns its slot.
  int addBytes(Int8List vector) {
    final slot = _grow();
    writeBytes(slot, vector);
    return slot;
  }

  /// Replaces the int8 vector in [slot] with a copy of [vector].
  void writeBytes(int slot, Int8List vector) {
    final start = _start(slot);
    _bytes[slot ~/ _blockLength].setRange(start, start + dimension, vector);
    var sum = 0;
    for (var i = 0; i < dimension; i++) {
      sum += vector[i] * vector[i];
    }
    _inverseNorms[slot] = _inverseNorm(sum.toDouble());
  }

  /// The float vector in [slot], as a view.
  Float32List floatsAt(int slot) {
    final start = _start(slot);
    return .sublistView(
      _floats[slot ~/ _blockLength],
      start,
      start + dimension,
    );
  }

  /// The int8 vector in [slot], as a view.
  Int8List bytesAt(int slot) {
    final start = _start(slot);
    return .sublistView(
      _bytes[slot ~/ _blockLength],
      start,
      start + dimension,
    );
  }

  /// Removes [slot] by moving the last vector into it.
  void removeAt(int slot) {
    final last = _length - 1;
    if (slot != last) {
      if (quantized) {
        writeBytes(slot, bytesAt(last));
      } else {
        write(slot, floatsAt(last));
      }
    }
    _length = last;
    if (last % _blockLength == 0) {
      (quantized ? _bytes : _floats).removeLast();
    }
  }

  /// Cosine similarity of [query] to every vector, indexed by slot. Pairs with
  /// a zero vector score 0.
  Float64List cosineScores(Float32List query) {
    final scores = Float64List(_length);
    var sum = 0.0;
    for (var i = 0; i < dimension; i++) {
      sum += query[i] * query[i];
    }
    final inverse = _inverseNorm(sum);
    final unit = Float32List(dimension);
    for (var i = 0; i < dimension; i++) {
      unit[i] = query[i] * inverse;
    }
    if (quantized) {
      _dotBytes(unit, scores);
    } else {
      _dotFloats(unit, scores);
    }
    for (var i = 0; i < scores.length; i++) {
      final inverseNorm = _inverseNorms[i];
      final inRange = inverseNorm > 1e-37 && inverseNorm < 1e25;
      if (!quantized && !inRange && inverseNorm != 0.0) {
        scores[i] = _dotWide(unit, floatsAt(i));
      }
      scores[i] *= inverseNorm;
    }
    return scores;
  }

  /// Dot product in float64, for vectors so long or short that products with
  /// a unit vector overflow or vanish in float32.
  static double _dotWide(Float32List a, Float32List b) {
    var sum = 0.0;
    for (var i = 0; i < a.length; i++) {
      sum += a[i] * b[i];
    }
    return sum;
  }

  void _dotFloats(Float32List query, Float64List out) {
    final lanes = _stride ~/ 4;
    final q = Float32x4List(lanes);
    Float32List.sublistView(q).setRange(0, dimension, query);
    var slot = 0;
    for (final block in _floats) {
      final rows = Float32x4List.sublistView(block);
      final count = math.min(_blockLength, _length - slot);
      for (var row = 0, at = 0; row < count; row++) {
        // Two sums, so consecutive additions do not wait for each other.
        var even = Float32x4.zero();
        var odd = Float32x4.zero();
        var i = 0;
        for (; i + 1 < lanes; i += 2) {
          even += rows[at + i] * q[i];
          odd += rows[at + i + 1] * q[i + 1];
        }
        if (i < lanes) {
          even += rows[at + i] * q[i];
        }
        final total = even + odd;
        out[slot++] = total.x + total.y + total.z + total.w;
        at += lanes;
      }
    }
  }

  void _dotBytes(Float32List query, Float64List out) {
    for (var i = 0; i < _bytes.length; i++) {
      final first = i * _blockLength;
      final count = math.min(_blockLength, _length - first);
      _dotBlock(query, _bytes[i], count, out, first);
    }
  }

  static void _dotBlock(
    Float32List q,
    Int8List block,
    int count,
    Float64List out,
    int first,
  ) {
    final dim = q.length;
    var at = 0;
    for (var row = 0; row < count; row++) {
      // Two sums, so consecutive additions do not wait for each other.
      var even = 0.0;
      var odd = 0.0;
      var i = 0;
      for (; i < dim - 1; i += 2) {
        even += q[i] * block[at];
        odd += q[i + 1] * block[at + 1];
        at += 2;
      }
      if (i < dim) {
        even += q[i] * block[at++];
      }
      out[first + row] = even + odd;
    }
  }

  int _start(int slot) => slot % _blockLength * _stride;

  /// Makes room for one more vector and returns its slot.
  int _grow() {
    final slot = _length++;
    if (slot == _inverseNorms.length) {
      _inverseNorms = Float64List(slot * 2)..setRange(0, slot, _inverseNorms);
    }
    final used = slot % _blockLength;
    if (quantized) {
      if (used == 0) {
        _bytes.add(Int8List(_capacity(1) * _stride));
      } else if (used * _stride == _bytes.last.length) {
        final old = _bytes.last;
        _bytes.last = Int8List(_capacity(used + 1) * _stride)
          ..setRange(0, old.length, old);
      }
    } else {
      if (used == 0) {
        _floats.add(Float32List(_capacity(1) * _stride));
      } else if (used * _stride == _floats.last.length) {
        final old = _floats.last;
        _floats.last = Float32List(_capacity(used + 1) * _stride)
          ..setRange(0, old.length, old);
      }
    }
    return slot;
  }

  /// Vectors to allocate the last block for: a full block once the store is
  /// past its first one, and doubling up to that before.
  int _capacity(int needed) {
    if (_length > _blockLength) {
      return _blockLength;
    }
    var capacity = 8;
    while (capacity < needed) {
      capacity *= 2;
    }
    return capacity;
  }

  static double _inverseNorm(double sumOfSquares) =>
      sumOfSquares == 0.0 ? 0.0 : 1.0 / math.sqrt(sumOfSquares);
}

import 'dart:math' as math;
import 'dart:typed_data';

/// Keeps the [capacity] best-scoring slots seen, without sorting the rest.
///
/// A binary heap with the worst kept entry at its root: a slot that cannot make
/// the cut costs one comparison. Equal scores are ordered by slot, or by rank
/// when given, so results do not depend on the order slots are offered in.
class TopK {
  /// Creates a selector for at most [capacity] of [candidates] slots.
  ///
  /// [ranks] holds a distinct number for every slot; among equal scores the
  /// lowest comes first. Without it the slots themselves are compared.
  TopK(int capacity, int candidates, {List<int>? ranks})
    : this._(math.max(0, math.min(capacity, candidates)), ranks);

  TopK._(this.capacity, this._ranks)
    : _scores = Float64List(capacity),
      _slots = Int32List(capacity);

  /// Most entries kept.
  final int capacity;

  final List<int>? _ranks;
  final Float64List _scores;
  final Int32List _slots;
  var _length = 0;

  /// Offers [slot] with [score]. A NaN score is never kept.
  @pragma('vm:prefer-inline')
  void offer(int slot, double score) {
    if (_length == capacity && (capacity == 0 || score < _scores[0])) {
      return;
    }
    _insert(slot, score);
  }

  /// The kept entries, best first. Leaves the selector empty.
  List<({int slot, double score})> drain() {
    final count = _length;
    final sorted = List<({int slot, double score})>.filled(
      count,
      (slot: 0, score: 0),
    );
    for (var i = count - 1; i >= 0; i--) {
      sorted[i] = (slot: _slots[0], score: _scores[0]);
      _length--;
      _siftDown(_slots[_length], _scores[_length]);
    }
    return sorted;
  }

  void _insert(int slot, double score) {
    if (score.isNaN) {
      return;
    }
    if (_length == capacity) {
      if (_isWorse(slot, score, 0)) {
        return;
      }
      _siftDown(slot, score);
      return;
    }
    var i = _length++;
    while (i > 0) {
      final parent = (i - 1) >> 1;
      if (!_isWorse(slot, score, parent)) {
        break;
      }
      _move(parent, i);
      i = parent;
    }
    _slots[i] = slot;
    _scores[i] = score;
  }

  /// Puts an entry at the root and restores the heap over [_length] entries.
  void _siftDown(int slot, double score) {
    var i = 0;
    while (true) {
      var child = 2 * i + 1;
      if (child >= _length) {
        break;
      }
      if (child + 1 < _length &&
          _isWorse(_slots[child + 1], _scores[child + 1], child)) {
        child++;
      }
      if (_isWorse(slot, score, child)) {
        break;
      }
      _move(child, i);
      i = child;
    }
    if (_length > 0) {
      _slots[i] = slot;
      _scores[i] = score;
    }
  }

  /// Whether an entry ranks below the kept entry at heap position [other].
  bool _isWorse(int slot, double score, int other) =>
      score < _scores[other] ||
      (score == _scores[other] && _comesAfter(slot, _slots[other]));

  bool _comesAfter(int a, int b) {
    final ranks = _ranks;
    return ranks == null ? a > b : ranks[a] > ranks[b];
  }

  void _move(int from, int to) {
    _slots[to] = _slots[from];
    _scores[to] = _scores[from];
  }
}

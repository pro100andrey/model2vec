import 'dart:convert';
import 'dart:typed_data';

import 'embedding_index.dart';
import 'sparse_vector.dart';

typedef _Slot = ({String id, SparseVector vector, String? payload});
typedef _Posting = ({int slot, double weight});

/// An in-memory inverted index over [SparseVector] documents for fast lexical
/// and hybrid retrieval (e.g. with `minishlab/shimmer`).
///
/// Mirrors [EmbeddingIndex] and returns [SearchResult] hits scored by sparse
/// dot product. Persist the whole index (payloads included) with [toBytes] and
/// restore it with [SparseIndex.fromBytes].
class SparseIndex {
  /// Creates an empty sparse inverted index.
  SparseIndex();

  final _idToSlot = <String, int>{};
  final _slots = <_Slot?>[];
  final _postings = <int, List<_Posting>>{};
  var _liveCount = 0;
  var _totalPostings = 0;
  var _livePostings = 0;
  int? _dimension;

  /// Number of stored documents.
  int get length => _liveCount;

  /// Whether the index is empty.
  bool get isEmpty => _liveCount == 0;

  /// Vocabulary dimension of the stored vectors, or `null` while empty.
  int? get dimension => _dimension;

  /// The ids currently stored, in insertion order.
  Iterable<String> get ids => _idToSlot.keys;

  /// Whether [id] is present.
  bool contains(String id) => _idToSlot.containsKey(id);

  /// Stores [vector] under [id], replacing any existing entry for that id.
  ///
  /// Throws [ArgumentError] if `vector.dimension` differs from the index's
  /// [dimension].
  void add(String id, SparseVector vector, {String? payload}) {
    _checkDimension(vector.dimension);
    _dimension = vector.dimension;

    final previousSlot = _idToSlot[id];
    if (previousSlot != null) {
      _livePostings -= _slots[previousSlot]!.vector.nnz;
      _slots[previousSlot] = null;
      _liveCount--;
    }

    final slot = _slots.length;
    _slots.add((id: id, vector: vector, payload: payload));
    _idToSlot[id] = slot;
    _liveCount++;

    _addPostings(slot, vector);
    _totalPostings += vector.nnz;
    _livePostings += vector.nnz;
    _maybeCompact();
  }

  /// Stores every entry in [entries]. See [add].
  void addAll(Map<String, SparseVector> entries) {
    entries.forEach(add);
  }

  /// Removes the entry for [id]. Returns `true` if it was present.
  bool remove(String id) {
    final slot = _idToSlot.remove(id);
    if (slot == null) {
      return false;
    }

    _livePostings -= _slots[slot]!.vector.nnz;
    _slots[slot] = null;
    _liveCount--;

    if (_liveCount == 0) {
      _slots.clear();
      _postings.clear();
      _totalPostings = 0;
      _livePostings = 0;
      _dimension = null;
    } else {
      _maybeCompact();
    }

    return true;
  }

  /// Removes all entries.
  void clear() {
    _idToSlot.clear();
    _slots.clear();
    _postings.clear();
    _liveCount = 0;
    _totalPostings = 0;
    _livePostings = 0;
    _dimension = null;
  }

  /// Returns up to [topK] documents with positive dot-product similarity to
  /// [query], highest score first.
  ///
  /// Throws [ArgumentError] if `query.dimension` differs from [dimension].
  List<SearchResult> search(SparseVector query, {int topK = 5}) {
    if (_liveCount == 0) {
      return [];
    }
    _checkQueryDimension(query.dimension);
    if (topK <= 0) {
      return [];
    }

    final acc = _accumulateScores(query);
    final hits = <SearchResult>[];
    for (final slotIdx in acc.touched) {
      final score = acc.scores[slotIdx];
      if (score > 0.0) {
        final slot = _slots[slotIdx]!;
        hits.add(SearchResult(slot.id, score, payload: slot.payload));
      }
    }

    hits.sort((a, b) => b.score.compareTo(a.score));
    if (topK >= hits.length) {
      return hits;
    }
    return hits.sublist(0, topK);
  }

  /// Returns every document whose dot-product similarity to [query] is
  /// `>= threshold`, highest score first.
  ///
  /// Throws [ArgumentError] if `query.dimension` differs from [dimension].
  List<SearchResult> searchWithThreshold(
    SparseVector query, {
    required double threshold,
  }) {
    if (_liveCount == 0) {
      return [];
    }
    _checkQueryDimension(query.dimension);

    final acc = _accumulateScores(query);
    final hits = <SearchResult>[];
    if (threshold > 0.0) {
      for (final slotIdx in acc.touched) {
        final score = acc.scores[slotIdx];
        if (score >= threshold) {
          final slot = _slots[slotIdx]!;
          hits.add(SearchResult(slot.id, score, payload: slot.payload));
        }
      }
    } else {
      for (var i = 0; i < _slots.length; i++) {
        final slot = _slots[i];
        if (slot == null) {
          continue;
        }
        final score = acc.scores[i];
        if (score >= threshold) {
          hits.add(SearchResult(slot.id, score, payload: slot.payload));
        }
      }
    }

    hits.sort((a, b) => b.score.compareTo(a.score));
    return hits;
  }

  ({Float64List scores, List<int> touched}) _accumulateScores(
    SparseVector query,
  ) {
    final scores = Float64List(_slots.length);
    final seen = Uint8List(_slots.length);
    final touched = <int>[];
    final qIdx = query.indices;
    final qVal = query.values;
    for (var i = 0; i < qIdx.length; i++) {
      final list = _postings[qIdx[i]];
      if (list == null) {
        continue;
      }
      final qw = qVal[i];
      for (final posting in list) {
        final slot = posting.slot;
        if (_slots[slot] == null) {
          continue;
        }
        if (seen[slot] == 0) {
          seen[slot] = 1;
          touched.add(slot);
        }
        scores[slot] += qw * posting.weight;
      }
    }
    return (scores: scores, touched: touched);
  }

  void _addPostings(int slot, SparseVector vector) {
    final indices = vector.indices;
    final values = vector.values;
    for (var i = 0; i < indices.length; i++) {
      (_postings[indices[i]] ??= []).add((slot: slot, weight: values[i]));
    }
  }

  void _maybeCompact() {
    final slotsSparse = _slots.length > 16 && _liveCount * 2 < _slots.length;
    final postingsSparse =
        _totalPostings > 256 && _livePostings * 2 < _totalPostings;
    if (!slotsSparse && !postingsSparse) {
      return;
    }

    final live = <_Slot>[];
    for (final slot in _slots) {
      if (slot != null) {
        live.add(slot);
      }
    }

    _slots.clear();
    _idToSlot.clear();
    _postings.clear();
    for (final entry in live) {
      final slot = _slots.length;
      _slots.add(entry);
      _idToSlot[entry.id] = slot;
      _addPostings(slot, entry.vector);
    }
    _totalPostings = _livePostings;
  }

  void _checkDimension(int dim) {
    if (_dimension != null && dim != _dimension) {
      throw ArgumentError(
        'vector dimension $dim != index dimension $_dimension',
      );
    }
  }

  void _checkQueryDimension(int dim) {
    if (dim != _dimension) {
      throw ArgumentError(
        'query dimension $dim != index dimension $_dimension',
      );
    }
  }

  // --- persistence ---------------------------------------------------------

  static const _magic = 'M2VS';
  static const _version = 1;
  static const _noPayload = 0xFFFFFFFF;

  /// Serializes the whole index — sparse vectors and payloads — to a compact
  /// little-endian binary blob. Restore it with [SparseIndex.fromBytes].
  Uint8List toBytes() {
    final dim = _dimension ?? 0;
    final liveSlots = <_Slot>[
      for (final slot in _slots) ?slot,
    ];
    final idByteList = liveSlots
        .map((s) => utf8.encode(s.id))
        .toList(growable: false);
    final payloadByteList = liveSlots
        .map((s) => s.payload == null ? null : utf8.encode(s.payload!))
        .toList(growable: false);

    var size = 4 + 1 + 4 + 4; // magic + version + dim + count
    for (var i = 0; i < liveSlots.length; i++) {
      // u32 idLen + id + u32 nnz + nnz*(u32+f32) + u32 payloadLen + payload
      size += 4 + idByteList[i].length;
      size += 4 + liveSlots[i].vector.nnz * 8;
      size += 4 + (payloadByteList[i]?.length ?? 0);
    }

    final bytes = Uint8List(size);
    final data = ByteData.sublistView(bytes);
    var o = 0;

    bytes.setRange(0, 4, ascii.encode(_magic));
    o = 4;
    data.setUint8(o, _version);
    o += 1;
    data.setUint32(o, dim, .little);
    o += 4;
    data.setUint32(o, liveSlots.length, .little);
    o += 4;

    for (var i = 0; i < liveSlots.length; i++) {
      final idBytes = idByteList[i];
      data.setUint32(o, idBytes.length, .little);
      o += 4;
      bytes.setRange(o, o + idBytes.length, idBytes);
      o += idBytes.length;

      final vec = liveSlots[i].vector;
      final nnz = vec.nnz;
      data.setUint32(o, nnz, .little);
      o += 4;
      for (var k = 0; k < nnz; k++) {
        data.setUint32(o, vec.indices[k], .little);
        o += 4;
      }
      for (var k = 0; k < nnz; k++) {
        data.setFloat32(o, vec.values[k], .little);
        o += 4;
      }

      final payloadBytes = payloadByteList[i];
      if (payloadBytes == null) {
        data.setUint32(o, _noPayload, .little);
        o += 4;
      } else {
        data.setUint32(o, payloadBytes.length, .little);
        o += 4;
        bytes.setRange(o, o + payloadBytes.length, payloadBytes);
        o += payloadBytes.length;
      }
    }

    return bytes;
  }

  /// Reconstructs a [SparseIndex] from a blob produced by [toBytes].
  ///
  /// Throws [ArgumentError] if the blob is not a recognized sparse index.
  static SparseIndex fromBytes(Uint8List bytes) {
    if (bytes.length < 13 || !_hasMagic(bytes)) {
      throw ArgumentError('not a valid SparseIndex blob');
    }

    try {
      return _decode(bytes);
    } on FormatException catch (e) {
      throw ArgumentError('corrupt SparseIndex blob: $e');
      // Convert truncated buffer RangeErrors into ArgumentError for callers.
      // ignore: avoid_catching_errors
    } on RangeError catch (e) {
      throw ArgumentError('corrupt SparseIndex blob: $e');
    }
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

  static SparseIndex _decode(Uint8List bytes) {
    final data = ByteData.sublistView(bytes);
    var o = 4;

    final version = data.getUint8(o);
    o += 1;
    if (version != _version) {
      throw ArgumentError('unsupported SparseIndex version $version');
    }

    final dim = data.getUint32(o, .little);
    o += 4;
    final count = data.getUint32(o, .little);
    o += 4;

    // Each entry carries at least idLen (4) + nnz (4) + payloadLen (4) = 12 B.
    const minEntryBytes = 12;
    final remaining = bytes.length - o;
    if (count > 0 && count > remaining ~/ minEntryBytes) {
      throw ArgumentError(
        'corrupt SparseIndex blob: count=$count exceeds $remaining bytes',
      );
    }
    if (count > 0 && dim == 0) {
      throw ArgumentError(
        'corrupt SparseIndex blob: non-empty index has dim=0',
      );
    }
    if (count == 0 && dim != 0) {
      throw ArgumentError(
        'corrupt SparseIndex blob: empty index has non-zero dim=$dim',
      );
    }

    final index = SparseIndex();
    for (var e = 0; e < count; e++) {
      final idLen = data.getUint32(o, .little);
      o += 4;
      if (idLen > bytes.length - o) {
        throw ArgumentError('corrupt SparseIndex blob: idLen=$idLen truncated');
      }
      final id = utf8.decode(Uint8List.sublistView(bytes, o, o + idLen));
      o += idLen;
      if (index.contains(id)) {
        throw ArgumentError('corrupt SparseIndex blob: duplicate id "$id"');
      }

      final nnz = data.getUint32(o, .little);
      o += 4;
      if (nnz > (bytes.length - o) ~/ 8) {
        throw ArgumentError('corrupt SparseIndex blob: nnz=$nnz truncated');
      }
      final indices = Uint32List(nnz);
      for (var k = 0; k < nnz; k++) {
        indices[k] = data.getUint32(o, .little);
        o += 4;
      }
      final values = Float32List(nnz);
      for (var k = 0; k < nnz; k++) {
        values[k] = data.getFloat32(o, .little);
        o += 4;
      }

      String? payload;
      final payloadLen = data.getUint32(o, .little);
      o += 4;
      if (payloadLen != _noPayload) {
        if (payloadLen > bytes.length - o) {
          throw ArgumentError(
            'corrupt SparseIndex blob: payloadLen=$payloadLen truncated',
          );
        }
        payload = utf8.decode(Uint8List.sublistView(bytes, o, o + payloadLen));
        o += payloadLen;
      }

      index.add(
        id,
        sparseVectorValidatedOwned(dim, indices, values),
        payload: payload,
      );
    }

    if (o != bytes.length) {
      throw ArgumentError(
        'corrupt SparseIndex blob: ${bytes.length - o} trailing bytes',
      );
    }

    return index;
  }
}

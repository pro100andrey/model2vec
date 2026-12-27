import 'dart:convert';
import 'dart:typed_data';

import 'top_k.dart';
import 'vector_store.dart';

/// A single hit from [EmbeddingIndex.search] or `SparseIndex.search`: the
/// stored entry's id, its similarity to the query, and the payload stored
/// alongside it (if any).
final class SearchResult {
  /// Creates a search hit.
  const SearchResult(this.id, this.score, {this.payload});

  /// The id the vector was stored under.
  final String id;

  /// Similarity to the query: cosine, in `[-1.0, 1.0]`, from an
  /// [EmbeddingIndex]; an unbounded dot product from a `SparseIndex`.
  final double score;

  /// The document stored with the vector via `add(..., payload: ...)`, or
  /// `null` when the entry was added without one.
  final String? payload;

  @override
  String toString() => 'SearchResult($id, ${score.toStringAsFixed(4)})';
}

/// An in-memory index of embeddings for local semantic search / retrieval.
///
/// Store vectors by id with [add], then query the nearest ones with [search].
/// Attach an optional [String] payload to each entry — e.g. the source passage
/// behind the vector — so [search] hands back the document directly instead of
/// just its id, with no parallel id→text map to keep in sync.
///
/// Set `quantized: true` to keep vectors int8-quantized (~4x less memory, at a
/// small accuracy cost). Persist the whole index (payloads included) with
/// [toBytes] and restore it with [EmbeddingIndex.fromBytes].
///
/// This is a pure data structure — it never touches the native model, so it is
/// fully testable with hand-made vectors.
class EmbeddingIndex {
  /// Creates an empty index. When [quantized], stored vectors are int8.
  EmbeddingIndex({bool quantized = false}) : _quantized = quantized;

  final bool _quantized;

  // Slot of every id. Insertion order is preserved, which keeps [ids] and
  // [toBytes] output stable while slots move.
  final _slots = <String, int>{};

  // Per slot: the id and payload of the vector stored there.
  final _ids = <String>[];
  final _payloads = <String?>[];

  // Per slot: when its id was inserted. Orders equal scores, since slots move.
  final _ranks = <int>[];
  var _nextRank = 0;

  // Null while the index is empty, when any dimension is accepted.
  VectorStore? _vectors;

  /// Number of stored vectors.
  int get length => _slots.length;

  /// Whether the index is empty.
  bool get isEmpty => _slots.isEmpty;

  /// Whether vectors are stored int8-quantized.
  bool get isQuantized => _quantized;

  /// Dimension of the stored vectors, or `null` while the index is empty.
  int? get dimension => _vectors?.dimension;

  /// The ids currently stored, in insertion order.
  Iterable<String> get ids => _slots.keys;

  /// Whether [id] is present.
  bool contains(String id) => _slots.containsKey(id);

  /// Stores [vector] under [id], replacing any existing entry for that id.
  ///
  /// Optionally attach a [payload] (e.g. the source text) that [search] will
  /// return with the hit. Throws [ArgumentError] if [vector]'s length differs
  /// from the vectors already in the index.
  void add(String id, Float32List vector, {String? payload}) {
    if (_vectors != null && vector.length != dimension) {
      throw ArgumentError(
        'vector length ${vector.length} != index dimension $dimension',
      );
    }
    final vectors = _vectors ??= VectorStore(
      vector.length,
      quantized: _quantized,
    );
    final slot = _slots[id];
    if (slot == null) {
      vectors.add(vector);
      _register(id, payload);
    } else {
      vectors.write(slot, vector);
      _payloads[slot] = payload;
    }
  }

  /// Records the entry of the vector just appended to [_vectors].
  void _register(String id, String? payload) {
    _slots[id] = _ids.length;
    _ids.add(id);
    _payloads.add(payload);
    _ranks.add(_nextRank++);
  }

  /// Stores every entry in [entries]. See [add].
  void addAll(Map<String, Float32List> entries) {
    entries.forEach(add);
  }

  /// Removes the entry for [id]. Returns `true` if it was present.
  bool remove(String id) {
    final slot = _slots.remove(id);
    if (slot == null) {
      return false;
    }
    if (_slots.isEmpty) {
      clear();
      return true;
    }

    // The store fills the gap with its last vector; follow the move.
    _vectors!.removeAt(slot);
    final lastId = _ids.removeLast();
    final lastPayload = _payloads.removeLast();
    final lastRank = _ranks.removeLast();
    if (slot != _ids.length) {
      _ids[slot] = lastId;
      _payloads[slot] = lastPayload;
      _ranks[slot] = lastRank;
      _slots[lastId] = slot;
    }
    return true;
  }

  /// Removes all entries.
  void clear() {
    _slots.clear();
    _ids.clear();
    _payloads.clear();
    _ranks.clear();
    _nextRank = 0;
    _vectors = null;
  }

  /// Returns the [topK] entries most similar to [query], most similar first.
  ///
  /// Throws [ArgumentError] if [query]'s length differs from the index's
  /// [dimension]. Returns an empty list for an empty index.
  List<SearchResult> search(Float32List query, {int topK = 5}) {
    final scores = _scoreAll(query);
    final best = TopK(topK, scores.length, ranks: _ranks);
    for (var slot = 0; slot < scores.length; slot++) {
      best.offer(slot, scores[slot]);
    }
    return _results(best);
  }

  /// Returns every entry whose similarity to [query] is `>= threshold`, most
  /// similar first.
  List<SearchResult> searchWithThreshold(
    Float32List query, {
    required double threshold,
  }) {
    final scores = _scoreAll(query);
    final best = TopK(scores.length, scores.length, ranks: _ranks);
    for (var slot = 0; slot < scores.length; slot++) {
      if (scores[slot] >= threshold) {
        best.offer(slot, scores[slot]);
      }
    }
    return _results(best);
  }

  Float64List _scoreAll(Float32List query) {
    final vectors = _vectors;
    if (vectors == null) {
      return Float64List(0);
    }

    if (query.length != vectors.dimension) {
      throw ArgumentError(
        'query length ${query.length} != index dimension $dimension',
      );
    }
    return vectors.cosineScores(query);
  }

  List<SearchResult> _results(TopK best) => [
    for (final (:slot, :score) in best.drain())
      SearchResult(_ids[slot], score, payload: _payloads[slot]),
  ];

  // --- persistence ---------------------------------------------------------

  static const _magic = 'M2VI';
  static const _version = 2;

  // Per-entry payload length sentinel meaning "no payload" (distinct from a
  // zero-length, i.e. empty-string, payload).
  static const _noPayload = 0xFFFFFFFF;

  /// Serializes the whole index — vectors and payloads — to a compact binary
  /// blob. Restore it with [EmbeddingIndex.fromBytes].
  Uint8List toBytes() {
    final dim = dimension ?? 0;
    final elemBytes = _quantized ? 1 : 4;

    final idByteList = _slots.keys.map(utf8.encode).toList(growable: false);
    // Null payload is encoded via the _noPayload sentinel (no trailing bytes).
    final payloadByteList = _slots.values
        .map((slot) => _payloads[slot])
        .map((payload) => payload == null ? null : utf8.encode(payload))
        .toList(growable: false);

    var size = 4 + 1 + 1 + 4 + 4; // magic + version + flags + dim + count
    for (var i = 0; i < idByteList.length; i++) {
      // u32 idLen + id + vector + u32 payloadLen + payload
      size += 4 + idByteList[i].length + dim * elemBytes;
      size += 4 + (payloadByteList[i]?.length ?? 0);
    }

    final bytes = Uint8List(size);
    final data = ByteData.sublistView(bytes);
    var o = 0;

    bytes.setRange(0, 4, ascii.encode(_magic));
    o = 4;
    data.setUint8(o, _version);
    o += 1;
    data.setUint8(o, _quantized ? 1 : 0);
    o += 1;
    data.setUint32(o, dim, .little);
    o += 4;
    data.setUint32(o, _slots.length, .little);
    o += 4;

    var e = 0;
    for (final slot in _slots.values) {
      final idBytes = idByteList[e];
      data.setUint32(o, idBytes.length, .little);
      o += 4;
      bytes.setRange(o, o + idBytes.length, idBytes);
      o += idBytes.length;
      if (_quantized) {
        final q = Uint8List.sublistView(_vectors!.bytesAt(slot));
        bytes.setRange(o, o + dim, q);
        o += dim;
      } else {
        final f = _vectors!.floatsAt(slot);
        for (var i = 0; i < dim; i++) {
          data.setFloat32(o, f[i], .little);
          o += 4;
        }
      }
      final payloadBytes = payloadByteList[e++];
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

  /// Reconstructs an index from a blob produced by [toBytes].
  ///
  /// Throws [ArgumentError] if the blob is not a recognized index.
  static EmbeddingIndex fromBytes(Uint8List bytes) {
    if (bytes.length < 14 || !_hasMagic(bytes)) {
      throw ArgumentError('not a valid EmbeddingIndex blob');
    }

    try {
      return _decode(bytes);
    } on FormatException catch (e) {
      throw ArgumentError('corrupt EmbeddingIndex blob: $e');
      // A short/corrupt buffer surfaces as a RangeError from the typed reads;
      // convert it to the documented ArgumentError for callers.
      // ignore: avoid_catching_errors
    } on RangeError catch (e) {
      throw ArgumentError('corrupt EmbeddingIndex blob: $e');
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

  static EmbeddingIndex _decode(Uint8List bytes) {
    final data = ByteData.sublistView(bytes);
    var o = 4; // past the magic

    final version = data.getUint8(o);
    o += 1;
    // v1 has no payload section; v2 adds a payload per entry. Both still read.
    if (version != 1 && version != 2) {
      throw ArgumentError('unsupported EmbeddingIndex version $version');
    }

    final hasPayloads = version >= 2;
    final flags = data.getUint8(o);
    o += 1;
    if (flags != 0 && flags != 1) {
      throw ArgumentError('corrupt EmbeddingIndex blob: invalid flags $flags');
    }
    final quantized = flags == 1;
    final dim = data.getUint32(o, .little);
    o += 4;
    final count = data.getUint32(o, .little);
    o += 4;

    // Reject a corrupt header that declares sizes far larger than the blob
    // before we allocate a giant list (which would OOM past the RangeError
    // guard below). Each entry carries at least a 4-byte id length plus `dim`
    // vector elements, so these bounds hold for any valid blob.
    final elemSize = quantized ? 1 : 4;
    final remaining = bytes.length - o;
    if (count > 0 && dim == 0) {
      throw ArgumentError(
        'corrupt EmbeddingIndex blob: non-empty index has dim=0',
      );
    }
    if (count == 0 && dim != 0) {
      throw ArgumentError(
        'corrupt EmbeddingIndex blob: empty index has non-zero dim=$dim',
      );
    }
    if (dim * elemSize > remaining ||
        (count > 0 && count > remaining ~/ (4 + dim * elemSize))) {
      throw ArgumentError(
        'corrupt EmbeddingIndex blob: dim=$dim count=$count exceed '
        '$remaining remaining bytes',
      );
    }

    final index = EmbeddingIndex(quantized: quantized);
    for (var e = 0; e < count; e++) {
      final idLen = data.getUint32(o, .little);
      o += 4;
      if (idLen > bytes.length - o) {
        throw ArgumentError(
          'corrupt EmbeddingIndex blob: idLen=$idLen truncated',
        );
      }
      final id = utf8.decode(Uint8List.sublistView(bytes, o, o + idLen));
      o += idLen;
      if (index.contains(id)) {
        throw ArgumentError('corrupt EmbeddingIndex blob: duplicate id "$id"');
      }
      final vectors = index._vectors ??= VectorStore(dim, quantized: quantized);
      if (quantized) {
        vectors.addBytes(Int8List.sublistView(bytes, o, o + dim));
        o += dim;
      } else {
        final f = Float32List(dim);
        for (var i = 0; i < dim; i++) {
          f[i] = data.getFloat32(o, .little);
          o += 4;
        }
        vectors.add(f);
      }

      String? payload;
      if (hasPayloads) {
        final payloadLen = data.getUint32(o, .little);
        o += 4;
        if (payloadLen != _noPayload) {
          if (payloadLen > bytes.length - o) {
            throw ArgumentError(
              'corrupt EmbeddingIndex blob: payloadLen=$payloadLen truncated',
            );
          }
          payload = utf8.decode(
            Uint8List.sublistView(bytes, o, o + payloadLen),
          );
          o += payloadLen;
        }
      }

      index._register(id, payload);
    }

    if (o != bytes.length) {
      throw ArgumentError(
        'corrupt EmbeddingIndex blob: ${bytes.length - o} trailing bytes',
      );
    }

    return index;
  }
}

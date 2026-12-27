import 'dart:convert';
import 'dart:ffi';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

import 'exception.dart';
import 'load_progress.dart';
import 'model2vec_bindings.g.dart' as native;
import 'recommended_model.dart';
import 'sparse_model_info.dart';
import 'sparse_vector.dart';

/// Entry point for sparse static retrieval models such as `minishlab/shimmer`
/// and `minishlab/shimmer-multilingual` (lightweight BM25 replacements).
///
/// The active sparse model lives in its own process-global slot, separate from
/// `Model2Vec`, so an application can keep a dense model (e.g. `blink-8M`) and
/// a sparse model (`shimmer`) loaded side-by-side for hybrid retrieval.
// ignore: avoid_classes_with_only_static_members
abstract final class SparseModel2Vec {
  /// Whether a sparse model is currently loaded. Never throws.
  static bool get isInitialized => native.is_sparse_loaded() == 1;

  /// Vocabulary dimension of the currently loaded sparse model.
  ///
  /// Throws a [Model2VecException] if no sparse model is loaded.
  static int get dimension => modelInfo.dimension;

  /// Configured default `max_length` from `config.json`, or `null` if
  /// unlimited.
  ///
  /// Throws a [Model2VecException] if no sparse model is loaded.
  static int? get defaultMaxLength => modelInfo.maxLength;

  /// Median length (in characters) of tokens in the sparse model's vocabulary.
  ///
  /// Throws a [Model2VecException] if no sparse model is loaded.
  static int get medianTokenLength => modelInfo.medianTokenLength;

  /// Reads the active sparse model's metadata and default hyperparameters in
  /// one native call.
  ///
  /// Throws a [Model2VecException] if no sparse model is loaded.
  static SparseModelInfo get modelInfo => using((arena) {
    final outDim = arena<Int>();
    final outMaxLength = arena<Int>();
    final outMedian = arena<Int>();
    final outK1 = arena<Double>();
    final outNormCoeff = arena<Double>();
    final outLengthExp = arena<Double>();
    final outPoolExp = arena<Double>();
    final outError = arena<Pointer<Char>>();

    _check(
      native.get_sparse_info(
        outDim,
        outMaxLength,
        outMedian,
        outK1,
        outNormCoeff,
        outLengthExp,
        outPoolExp,
        outError,
      ),
      outError,
    );

    final maxLen = outMaxLength.value;
    return SparseModelInfo(
      dimension: outDim.value,
      maxLength: maxLen < 0 ? null : maxLen,
      medianTokenLength: outMedian.value,
      k1: outK1.value,
      normCoefficient: outNormCoeff.value,
      lengthExponent: outLengthExp.value,
      poolExponent: outPoolExp.value,
    );
  });

  /// Officially recommended sparse static retrieval models (Shimmer).
  // ignore: omit_obvious_property_types  explicit type documents the public API
  static const List<RecommendedModel> recommendedModels = [
    RecommendedModel(
      id: 'minishlab/shimmer',
      name: 'Shimmer',
      lang: 'English',
      params: '76K',
      description: 'Ultra-tiny (~851 KB) sparse drop-in replacement for BM25.',
      family: .shimmer,
      dimension: 30000,
      isSparse: true,
    ),
    RecommendedModel(
      id: 'minishlab/shimmer-multilingual',
      name: 'Shimmer Multilingual',
      lang: 'Multilingual (100+)',
      params: '3.0M',
      description: 'Multilingual (~26 MB) sparse drop-in replacement for BM25.',
      family: .shimmer,
      dimension: 250000,
      isSparse: true,
    ),
  ];

  /// Loads a sparse model from a Hugging Face repo id or a local directory
  /// path, replacing any currently active sparse model.
  static void loadModel(String modelPath) =>
      loadModelAdvanced(modelPath: modelPath);

  /// Advanced sparse model loading with optional token, cache directory, and
  /// subfolder.
  static void loadModelAdvanced({
    required String modelPath,
    String? hfToken,
    String? cacheDirectory,
    String? subfolder,
  }) => using((arena) {
    final pathPtr = modelPath.toNativeUtf8(allocator: arena).cast<Char>();
    final tokenPtr = hfToken == null
        ? nullptr
        : hfToken.toNativeUtf8(allocator: arena).cast<Char>();
    final cachePtr = cacheDirectory == null
        ? nullptr
        : cacheDirectory.toNativeUtf8(allocator: arena).cast<Char>();
    final subPtr = subfolder == null
        ? nullptr
        : subfolder.toNativeUtf8(allocator: arena).cast<Char>();
    final outError = arena<Pointer<Char>>();

    _check(
      native.init_sparse_advanced(
        pathPtr,
        tokenPtr,
        cachePtr,
        subPtr,
        outError,
      ),
      outError,
    );
  });

  /// Loads a sparse model from raw bytes of `tokenizer.json`,
  /// `model.safetensors`, and `config.json`.
  static void loadModelFromBytes({
    required Uint8List tokenizerBytes,
    required Uint8List modelBytes,
    required Uint8List configBytes,
  }) => using((arena) {
    final tPtr = arena<Uint8>(tokenizerBytes.length);
    final mPtr = arena<Uint8>(modelBytes.length);
    final cPtr = arena<Uint8>(configBytes.length);

    tPtr.asTypedList(tokenizerBytes.length).setAll(0, tokenizerBytes);
    mPtr.asTypedList(modelBytes.length).setAll(0, modelBytes);
    cPtr.asTypedList(configBytes.length).setAll(0, configBytes);

    final outError = arena<Pointer<Char>>();
    _check(
      native.init_sparse_from_bytes(
        tPtr.cast<UnsignedChar>(),
        tokenizerBytes.length,
        mPtr.cast<UnsignedChar>(),
        modelBytes.length,
        cPtr.cast<UnsignedChar>(),
        configBytes.length,
        outError,
      ),
      outError,
    );
  });

  /// Loads a sparse model asynchronously on a background isolate.
  static Future<void> loadModelAsync(String modelPath) =>
      Isolate.run(() => loadModel(modelPath));

  /// Advanced counterpart to [loadModelAsync].
  static Future<void> loadModelAdvancedAsync({
    required String modelPath,
    String? hfToken,
    String? cacheDirectory,
    String? subfolder,
  }) => Isolate.run(
    () => loadModelAdvanced(
      modelPath: modelPath,
      hfToken: hfToken,
      cacheDirectory: cacheDirectory,
      subfolder: subfolder,
    ),
  );

  /// Loads a sparse model on a background isolate while streaming
  /// [LoadProgress] snapshots, ending on [LoadPhase.done].
  static Stream<LoadProgress> loadModelWithProgress(
    String modelPath, {
    String? hfToken,
    String? cacheDirectory,
    String? subfolder,
    Duration pollInterval = const Duration(milliseconds: 100),
  }) async* {
    native.reset_load_progress();

    final load = loadModelAdvancedAsync(
      modelPath: modelPath,
      hfToken: hfToken,
      cacheDirectory: cacheDirectory,
      subfolder: subfolder,
    );

    var finished = false;
    final done = load.then<void>(
      (_) => finished = true,
      onError: (_, _) => finished = true,
    );

    while (!finished) {
      yield _readLoadProgress(terminal: false);
      await Future.any<void>([Future<void>.delayed(pollInterval), done]);
    }

    await load;
    yield _readLoadProgress(terminal: true);
  }

  /// Unloads the active sparse model and frees its native memory. Idempotent.
  static void unloadModel() => using((arena) {
    final outError = arena<Pointer<Char>>();
    _check(native.free_sparse(outError), outError);
  });

  /// Tokenizes [text] using the active sparse model's tokenizer.
  static List<String> tokenize(String text) => using((arena) {
    final textPtr = text.toNativeUtf8(allocator: arena).cast<Char>();
    final outJson = arena<Pointer<Char>>();
    final outError = arena<Pointer<Char>>();

    _check(native.sparse_tokenize(textPtr, outJson, outError), outError);

    final jsonPtr = outJson.value;
    try {
      final jsonString = jsonPtr.cast<Utf8>().toDartString();
      return List<String>.from(json.decode(jsonString) as List);
    } finally {
      native.free_string(jsonPtr);
    }
  });

  /// Encodes a single query [text] into a [SparseVector].
  ///
  /// Omitted [maxLength] and [normCoefficient] use the model's `config.json`
  /// defaults.
  static SparseVector encodeQuery(
    String text, {
    int? maxLength,
    double? normCoefficient,
  }) => encodeQueries(
    [text],
    maxLength: maxLength,
    normCoefficient: normCoefficient,
  ).single;

  /// Encodes a batch of query [texts] into [SparseVector]s.
  ///
  /// Omitted [maxLength] and [normCoefficient] use the model's `config.json`
  /// defaults.
  static List<SparseVector> encodeQueries(
    List<String> texts, {
    int? maxLength,
    double? normCoefficient,
  }) {
    _validateMaxLength(maxLength);
    if (texts.isEmpty) {
      return [];
    }

    final dim = dimension;
    return using((arena) {
      final count = texts.length;
      final textPointers = arena<Pointer<Char>>(count);
      for (var i = 0; i < count; i++) {
        textPointers[i] = texts[i].toNativeUtf8(allocator: arena).cast<Char>();
      }

      final outIndptr = arena<Pointer<Uint32>>();
      final outIndptrLen = arena<Size>();
      final outIndices = arena<Pointer<Uint32>>();
      final outValues = arena<Pointer<Float>>();
      final outNnz = arena<Size>();
      final outError = arena<Pointer<Char>>();

      _check(
        native.encode_sparse_queries(
          textPointers,
          count,
          maxLength ?? 0,
          normCoefficient ?? double.nan,
          outIndptr,
          outIndptrLen,
          outIndices,
          outValues,
          outNnz,
          outError,
        ),
        outError,
      );

      return _unpackSparseRows(
        dim: dim,
        indptrPtr: outIndptr.value,
        indptrLen: outIndptrLen.value,
        indicesPtr: outIndices.value,
        valuesPtr: outValues.value,
        nnz: outNnz.value,
      );
    });
  }

  /// Encodes a single query asynchronously on a background isolate.
  static Future<SparseVector> encodeQueryAsync(
    String text, {
    int? maxLength,
    double? normCoefficient,
  }) => Isolate.run(
    () => encodeQuery(
      text,
      maxLength: maxLength,
      normCoefficient: normCoefficient,
    ),
  );

  /// Encodes a batch of queries asynchronously on a background isolate.
  static Future<List<SparseVector>> encodeQueriesAsync(
    List<String> texts, {
    int? maxLength,
    double? normCoefficient,
  }) => Isolate.run(
    () => encodeQueries(
      texts,
      maxLength: maxLength,
      normCoefficient: normCoefficient,
    ),
  );

  /// Encodes a single document [text] into a [SparseVector].
  ///
  /// Omitted parameters use the model's `config.json` defaults.
  static SparseVector encodeDocument(
    String text, {
    int? maxLength,
    double? k1,
    double? lengthExponent,
    double? poolExponent,
  }) => encodeDocuments(
    [text],
    maxLength: maxLength,
    k1: k1,
    lengthExponent: lengthExponent,
    poolExponent: poolExponent,
  ).single;

  /// Encodes a batch of document [texts] into [SparseVector]s.
  ///
  /// Omitted parameters use the model's `config.json` defaults.
  static List<SparseVector> encodeDocuments(
    List<String> texts, {
    int? maxLength,
    double? k1,
    double? lengthExponent,
    double? poolExponent,
  }) {
    _validateMaxLength(maxLength);
    if (texts.isEmpty) {
      return [];
    }

    final dim = dimension;
    return using((arena) {
      final count = texts.length;
      final textPointers = arena<Pointer<Char>>(count);
      for (var i = 0; i < count; i++) {
        textPointers[i] = texts[i].toNativeUtf8(allocator: arena).cast<Char>();
      }

      final outIndptr = arena<Pointer<Uint32>>();
      final outIndptrLen = arena<Size>();
      final outIndices = arena<Pointer<Uint32>>();
      final outValues = arena<Pointer<Float>>();
      final outNnz = arena<Size>();
      final outError = arena<Pointer<Char>>();

      _check(
        native.encode_sparse_documents(
          textPointers,
          count,
          maxLength ?? 0,
          k1 ?? double.nan,
          lengthExponent ?? double.nan,
          poolExponent ?? double.nan,
          outIndptr,
          outIndptrLen,
          outIndices,
          outValues,
          outNnz,
          outError,
        ),
        outError,
      );

      return _unpackSparseRows(
        dim: dim,
        indptrPtr: outIndptr.value,
        indptrLen: outIndptrLen.value,
        indicesPtr: outIndices.value,
        valuesPtr: outValues.value,
        nnz: outNnz.value,
      );
    });
  }

  /// Encodes a single document asynchronously on a background isolate.
  static Future<SparseVector> encodeDocumentAsync(
    String text, {
    int? maxLength,
    double? k1,
    double? lengthExponent,
    double? poolExponent,
  }) => Isolate.run(
    () => encodeDocument(
      text,
      maxLength: maxLength,
      k1: k1,
      lengthExponent: lengthExponent,
      poolExponent: poolExponent,
    ),
  );

  /// Encodes a batch of documents asynchronously on a background isolate.
  static Future<List<SparseVector>> encodeDocumentsAsync(
    List<String> texts, {
    int? maxLength,
    double? k1,
    double? lengthExponent,
    double? poolExponent,
  }) => Isolate.run(
    () => encodeDocuments(
      texts,
      maxLength: maxLength,
      k1: k1,
      lengthExponent: lengthExponent,
      poolExponent: poolExponent,
    ),
  );

  static List<SparseVector> _unpackSparseRows({
    required int dim,
    required Pointer<Uint32> indptrPtr,
    required int indptrLen,
    required Pointer<Uint32> indicesPtr,
    required Pointer<Float> valuesPtr,
    required int nnz,
  }) {
    try {
      if (indptrLen <= 1 || indptrPtr == nullptr) {
        return [];
      }
      final indptr = indptrPtr.asTypedList(indptrLen);
      final rowCount = indptrLen - 1;
      if (nnz == 0 || indicesPtr == nullptr || valuesPtr == nullptr) {
        return List.generate(
          rowCount,
          (_) => sparseVectorFromOwned(dim, Uint32List(0), Float32List(0)),
        );
      }

      final flatIndices = indicesPtr.asTypedList(nnz);
      final flatValues = valuesPtr.asTypedList(nnz);
      final rows = <SparseVector>[];
      for (var i = 0; i < rowCount; i++) {
        final start = indptr[i];
        final end = indptr[i + 1];
        if (start == end) {
          rows.add(sparseVectorFromOwned(dim, Uint32List(0), Float32List(0)));
        } else {
          // sublist copies out of native memory into Dart-owned typed lists.
          rows.add(
            sparseVectorFromOwned(
              dim,
              flatIndices.sublist(start, end),
              flatValues.sublist(start, end),
            ),
          );
        }
      }
      return rows;
    } finally {
      if (indptrPtr != nullptr) {
        native.free_u32s(indptrPtr, indptrLen);
      }
      if (indicesPtr != nullptr) {
        native.free_u32s(indicesPtr, nnz);
      }
      if (valuesPtr != nullptr) {
        native.free_floats(valuesPtr, nnz);
      }
    }
  }

  static LoadProgress _readLoadProgress({required bool terminal}) =>
      using((arena) {
        final outPhase = arena<Int>();
        final outDownloaded = arena<Size>();
        final outTotal = arena<Size>();
        native.get_load_progress(outPhase, outDownloaded, outTotal);

        var phase = switch (outPhase.value) {
          2 => LoadPhase.downloading,
          3 => LoadPhase.parsing,
          4 => LoadPhase.done,
          _ => LoadPhase.resolving,
        };
        if (!terminal && phase == LoadPhase.done) {
          phase = LoadPhase.parsing;
        }
        return LoadProgress(
          phase: phase,
          bytesDownloaded: outDownloaded.value,
          totalBytes: outTotal.value,
        );
      });

  static void _validateMaxLength(int? maxLength) {
    if (maxLength != null && maxLength <= 0) {
      throw ArgumentError.value(maxLength, 'maxLength', 'must be positive');
    }
  }

  static void _check(int code, Pointer<Pointer<Char>> outError) {
    if (code != 0) {
      final errPtr = outError.value;
      if (errPtr == nullptr) {
        throw Model2VecException.fromNative(code, 'native error (code $code)');
      }
      try {
        throw Model2VecException.fromNative(
          code,
          errPtr.cast<Utf8>().toDartString(),
        );
      } finally {
        native.free_string(errPtr);
      }
    }
  }
}

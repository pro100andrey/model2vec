import 'dart:ffi';

import 'package:ffi/ffi.dart';

import 'exception.dart';
import 'load_progress.dart';
import 'model2vec_bindings.g.dart' as native;

/// Throws a typed [Model2VecException] when [code] is non-zero, reading and
/// freeing the native error message written into [outError].
void checkNative(int code, Pointer<Pointer<Char>> outError) {
  if (code == 0) {
    return;
  }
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

/// Validates that an optional [maxLength] override is strictly positive.
void validateMaxLength(int? maxLength) {
  if (maxLength != null && maxLength <= 0) {
    throw ArgumentError.value(maxLength, 'maxLength', 'must be positive');
  }
}

/// Reads a [LoadProgress] snapshot from [getProgress].
///
/// While polling ([terminal] is `false`), a native `done` phase is clamped to
/// [LoadPhase.parsing] so callers observe [LoadPhase.done] only on the final
/// event emitted after the load future finishes.
LoadProgress readLoadProgress(
  void Function(Pointer<Int>, Pointer<Size>, Pointer<Size>) getProgress, {
  required bool terminal,
}) => using((arena) {
  final outPhase = arena<Int>();
  final outDownloaded = arena<Size>();
  final outTotal = arena<Size>();
  getProgress(outPhase, outDownloaded, outTotal);

  var phase = switch (outPhase.value) {
    2 => LoadPhase.downloading,
    3 => LoadPhase.parsing,
    4 => LoadPhase.done,
    _ => LoadPhase.resolving, // 0 idle, 1 resolving
  };
  if (!terminal && phase == .done) {
    phase = .parsing;
  }
  return LoadProgress(
    phase: phase,
    bytesDownloaded: outDownloaded.value,
    totalBytes: outTotal.value,
  );
});

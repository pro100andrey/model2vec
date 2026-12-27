import 'dart:convert';
import 'dart:ffi';
import 'dart:typed_data';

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

/// Copies [texts] into native memory as UTF-8, back to back in one buffer:
/// text `i` spans bytes `offsets[i]..offsets[i + 1]`.
///
/// Lengths are explicit, so a NUL character does not end a text early.
({Pointer<Uint8> bytes, Pointer<Size> offsets}) textsToNative(
  List<String> texts,
  Allocator allocator,
) {
  final offsets = allocator<Size>(texts.length + 1);
  final encoded = <Uint8List>[];
  var total = 0;
  for (var i = 0; i < texts.length; i++) {
    offsets[i] = total;
    encoded.add(utf8.encode(texts[i]));
    total += encoded[i].length;
  }
  offsets[texts.length] = total;

  // Never a zero-byte allocation: the native side rejects a null buffer.
  final bytes = allocator<Uint8>(total + 1);
  final view = bytes.asTypedList(total);
  var at = 0;
  for (final text in encoded) {
    view.setAll(at, text);
    at += text.length;
  }
  return (bytes: bytes, offsets: offsets);
}

/// Copies one [text] into native memory; see [textsToNative].
({Pointer<Uint8> bytes, int length}) textToNative(
  String text,
  Allocator allocator,
) {
  final encoded = utf8.encode(text);
  final bytes = allocator<Uint8>(encoded.length + 1);
  bytes.asTypedList(encoded.length).setAll(0, encoded);
  return (bytes: bytes, length: encoded.length);
}

/// Validates that an optional [maxLength] override is strictly positive.
void validateMaxLength(int? maxLength) {
  if (maxLength != null && maxLength <= 0) {
    throw ArgumentError.value(maxLength, 'maxLength', 'must be positive');
  }
}

/// Validates that an optional tuning [value] is not NaN, which the native side
/// reads as "not given".
void validateNotNan(double? value, String name) {
  if (value != null && value.isNaN) {
    throw ArgumentError.value(value, name, 'must be a number');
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

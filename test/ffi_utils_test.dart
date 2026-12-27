import 'dart:convert';
import 'dart:ffi';

import 'package:ffi/ffi.dart';
import 'package:model2vec/src/ffi_utils.dart';
import 'package:test/test.dart';

void main() {
  test('textsToNative packs texts with explicit bounds, NUL included', () {
    using((arena) {
      const texts = ['a\u0000b', '', 'привет 👋'];
      final (:bytes, :offsets) = textsToNative(texts, arena);
      final decoded = [
        for (var i = 0; i < texts.length; i++)
          utf8.decode(
            (bytes + offsets[i]).asTypedList(offsets[i + 1] - offsets[i]),
          ),
      ];
      expect(decoded, texts);
    });
  });

  test('empty input still yields valid pointers', () {
    using((arena) {
      expect(textsToNative([''], arena).bytes, isNot(nullptr));
      final (:bytes, :length) = textToNative('', arena);
      expect(bytes, isNot(nullptr));
      expect(length, 0);
    });
  });
}

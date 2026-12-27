import 'dart:math';

import 'package:model2vec/src/top_k.dart';
import 'package:test/test.dart';

void main() {
  group('TopK', () {
    test('matches a full sort, breaking ties by slot', () {
      final random = Random(1);
      for (final n in [0, 1, 2, 7, 100]) {
        // Few distinct values, so ties are common.
        final scores = List.generate(n, (_) => random.nextInt(9) / 4 - 1);
        final order = List.generate(n, (i) => i)
          ..sort((a, b) {
            final byScore = scores[b].compareTo(scores[a]);
            return byScore != 0 ? byScore : a.compareTo(b);
          });
        for (final k in [0, 1, 3, 8, n, n + 5]) {
          final best = TopK(k, n);
          for (final slot in List.generate(n, (i) => i)..shuffle(random)) {
            best.offer(slot, scores[slot]);
          }
          final kept = best.drain();
          expect(kept.map((e) => e.slot), order.take(k), reason: 'n=$n k=$k');
          expect(kept.map((e) => e.score), kept.map((e) => scores[e.slot]));
        }
      }
    });

    test('ignores NaN and tolerates a negative capacity', () {
      final best = TopK(2, 3)
        ..offer(0, double.nan)
        ..offer(1, 0.5)
        ..offer(2, double.nan);
      expect(best.drain().map((e) => e.slot), [1]);
      expect((TopK(-1, 3)..offer(0, 1)).drain(), isEmpty);
    });
  });
}

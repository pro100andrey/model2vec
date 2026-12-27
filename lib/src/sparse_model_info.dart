/// A snapshot of the active sparse model's metadata and default encoding
/// parameters, read in one call.
final class SparseModelInfo {
  /// Creates a sparse model metadata snapshot.
  const SparseModelInfo({
    required this.dimension,
    required this.maxLength,
    required this.medianTokenLength,
    required this.k1,
    required this.normCoefficient,
    required this.lengthExponent,
    required this.poolExponent,
  });

  /// Vocabulary dimension of the sparse CSR vectors.
  final int dimension;

  /// Default maximum token length configured in `config.json`, or `null` if
  /// unlimited.
  final int? maxLength;

  /// Median token length, in characters, across the vocabulary.
  final int medianTokenLength;

  /// BM25-style document weight saturation parameter.
  final double k1;

  /// Query token weighting exponent applied to each token's own code value.
  final double normCoefficient;

  /// Document length normalization exponent.
  final double lengthExponent;

  /// Pooling exponent applied to summed document token codes.
  final double poolExponent;

  @override
  bool operator ==(Object other) =>
      other is SparseModelInfo &&
      other.dimension == dimension &&
      other.maxLength == maxLength &&
      other.medianTokenLength == medianTokenLength &&
      other.k1 == k1 &&
      other.normCoefficient == normCoefficient &&
      other.lengthExponent == lengthExponent &&
      other.poolExponent == poolExponent;

  @override
  int get hashCode => Object.hash(
    dimension,
    maxLength,
    medianTokenLength,
    k1,
    normCoefficient,
    lengthExponent,
    poolExponent,
  );

  @override
  String toString() =>
      'SparseModelInfo(dimension: $dimension, maxLength: $maxLength, '
      'medianTokenLength: $medianTokenLength, k1: $k1, '
      'normCoefficient: $normCoefficient, lengthExponent: $lengthExponent, '
      'poolExponent: $poolExponent)';
}

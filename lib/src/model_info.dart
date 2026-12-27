/// A snapshot of the active model's metadata, read in one call.
final class ModelInfo {
  /// Creates a metadata snapshot.
  const ModelInfo({
    required this.dimension,
    required this.vocabularySize,
    required this.isNormalized,
    required this.medianTokenLength,
    this.isQuantized = false,
    this.maxLength,
  });

  /// Length of the embedding vectors the model produces.
  final int dimension;

  /// Number of unique tokens in the model's vocabulary.
  final int vocabularySize;

  /// Whether the model L2-normalizes its output embeddings.
  final bool isNormalized;

  /// Median token length, in characters, across the vocabulary.
  final int medianTokenLength;

  /// Whether the active model stores int8-quantized embeddings in memory.
  final bool isQuantized;

  /// Default maximum token length configured in `config.json`, or `null` if
  /// unlimited.
  final int? maxLength;

  @override
  bool operator ==(Object other) =>
      other is ModelInfo &&
      other.dimension == dimension &&
      other.vocabularySize == vocabularySize &&
      other.isNormalized == isNormalized &&
      other.medianTokenLength == medianTokenLength &&
      other.isQuantized == isQuantized &&
      other.maxLength == maxLength;

  @override
  int get hashCode => Object.hash(
    dimension,
    vocabularySize,
    isNormalized,
    medianTokenLength,
    isQuantized,
    maxLength,
  );

  @override
  String toString() =>
      'ModelInfo(dimension: $dimension, vocabularySize: $vocabularySize, '
      'isNormalized: $isNormalized, medianTokenLength: $medianTokenLength, '
      'isQuantized: $isQuantized, maxLength: $maxLength)';
}

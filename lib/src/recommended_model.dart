/// The MinishLab model family a [RecommendedModel] belongs to.
enum ModelFamily {
  /// Dense static embedding models (8M–64M, `max_length: 8192`).
  blink,

  /// Sparse static retrieval models designed as a drop-in replacement for BM25.
  shimmer,
}

/// A curated model recommendation from the Model2Vec catalog.
///
/// This is editorial data (a friendly name, language and "best for" blurb) that
/// only makes sense hand-curated — see `docs/adr/0003` for why the catalog is a
/// hardcoded constant rather than fetched from Hugging Face.
final class RecommendedModel {
  /// Creates a catalog entry.
  const RecommendedModel({
    required this.id,
    required this.name,
    required this.lang,
    required this.params,
    required this.description,
    this.family = ModelFamily.blink,
    this.dimension,
    this.isQuantized = false,
    this.isSparse = false,
  });

  /// Hugging Face repo id, e.g. `minishlab/blink-8M`.
  final String id;

  /// Human-friendly display name.
  final String name;

  /// Language coverage, e.g. `English` or `Multilingual (100+)`.
  final String lang;

  /// Approximate parameter count, e.g. `7.7M`.
  final String params;

  /// One-line description of what the model is best for.
  final String description;

  /// Model family (`blink` or `shimmer`).
  final ModelFamily family;

  /// Output vector dimension (or vocabulary size for sparse models), if known.
  final int? dimension;

  /// Whether the published weights are pre-quantized to int8.
  final bool isQuantized;

  /// Whether the model is a sparse retrieval model loaded via
  /// `SparseModel2Vec` rather than `Model2Vec`.
  final bool isSparse;

  @override
  bool operator ==(Object other) =>
      other is RecommendedModel &&
      other.id == id &&
      other.name == name &&
      other.lang == lang &&
      other.params == params &&
      other.description == description &&
      other.family == family &&
      other.dimension == dimension &&
      other.isQuantized == isQuantized &&
      other.isSparse == isSparse;

  @override
  int get hashCode => Object.hash(
    id,
    name,
    lang,
    params,
    description,
    family,
    dimension,
    isQuantized,
    isSparse,
  );

  @override
  String toString() => 'RecommendedModel($id)';
}

/// A Dart package that provides a simple interface to the Model2Vec Rust
/// library for generating dense and sparse text embeddings.
library;

export 'src/chunker.dart' show chunkText;
export 'src/embedding_index.dart' show EmbeddingIndex, SearchResult;
export 'src/embedding_pool.dart' show EmbeddingPool;
export 'src/exception.dart' show Model2VecErrorKind, Model2VecException;
export 'src/load_progress.dart' show LoadPhase, LoadProgress;
export 'src/model2vec_base.dart' show Model2Vec;
export 'src/model_info.dart' show ModelInfo;
export 'src/recommended_model.dart' show ModelFamily, RecommendedModel;
export 'src/sparse_index.dart' show SparseIndex;
export 'src/sparse_model2vec.dart' show SparseModel2Vec;
export 'src/sparse_model_info.dart' show SparseModelInfo;
export 'src/sparse_vector.dart' show SparseVector;
export 'src/utils.dart' show Model2VecUtils;

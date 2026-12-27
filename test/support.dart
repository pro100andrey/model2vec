// Shared fixtures for the Model2Vec integration tests.

/// Default pre-quantized INT8 Blink English model.
const testModelId = 'minishlab/blink-8M-int8';

/// Embedding dimension of [testModelId].
const testModelDim = 256;

/// Vocabulary size of [testModelId].
const testModelVocabSize = 30000;

/// Default `max_length` configured in [testModelId]'s `config.json`.
const testModelMaxLength = 8192;

/// Float32 counterpart used to exercise model switching and load-time
/// `quantizeInt8`.
const floatModelId = 'minishlab/blink-8M';

/// Embedding dimension of [floatModelId].
const floatModelDim = 256;

/// Sparse BM25-replacement model (Shimmer).
const shimmerModelId = 'minishlab/shimmer';

/// Vocabulary dimension of [shimmerModelId].
const shimmerDim = 30000;

/// Default `max_length` configured in [shimmerModelId]'s `config.json`.
const shimmerMaxLength = 2048;

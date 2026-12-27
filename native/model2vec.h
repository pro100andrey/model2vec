#include <stddef.h>
#include <stdint.h>

/*
 * Error model
 * -----------
 * Every fallible function returns an int status code:
 *   0            success
 *   > 0          failure; the value is a stable Model2VecErrorKind (see below)
 * On failure the function writes an owned, human-readable message into
 * `*out_error` (when `out_error` is non-null). The caller must release that
 * message with `free_string`. On success `*out_error` is set to NULL.
 *
 * Output buffers
 * --------------
 * The native layer owns every output allocation. `generate_*` write a pointer
 * to a freshly allocated float buffer into `*out_data`; the caller copies it
 * and then releases it with `free_floats(ptr, len)`. Sparse outputs write
 * `uint32_t*` buffers released with `free_u32s(ptr, len)`. String outputs are
 * released with `free_string`. When an output length is 0, the pointer is NULL.
 *
 * Input texts
 * -----------
 * Texts are UTF-8 with an explicit byte length and need no terminator, so they
 * may contain NUL characters. Batch functions take `count` texts stored back to
 * back in `texts`; text `i` spans bytes `offsets[i]..offsets[i + 1]`, so
 * `offsets` has `count + 1` entries.
 *
 * Stable error codes (Model2VecErrorKind):
 *   1 not initialized       2 model load failed     3 init from bytes failed
 *   4 lock poisoned         5 null argument         6 tokenization failed
 *   7 empty result          8 panic
 */

int init_embedder_advanced(
    const char* model_path,
    const char* hf_token,
    const char* cache_dir,
    int normalize,
    const char* subfolder,
    int quantize_int8,
    char** out_error
);

int init_embedder_from_bytes(
    const unsigned char* tokenizer_ptr,
    size_t tokenizer_len,
    const unsigned char* model_ptr,
    size_t model_len,
    const unsigned char* config_ptr,
    size_t config_len,
    int normalize,
    int quantize_int8,
    char** out_error
);

/* Reads all active dense model metadata fields atomically under one lock. */
int get_model_info(
    int* out_dim,
    int* out_vocab,
    int* out_normalized,
    int* out_quantized,
    int* out_max_length,
    int* out_median_token_length,
    char** out_error
);

int get_embedding_dimension(int* out_value, char** out_error);

int get_vocabulary_size(int* out_value, char** out_error);

int is_normalized(int* out_value, char** out_error);

int is_quantized(int* out_value, char** out_error);

/* Writes the configured default max_length, or -1 if unlimited (null). */
int get_default_max_length(int* out_value, char** out_error);

int get_median_token_length(int* out_value, char** out_error);

int tokenize(const uint8_t* text, size_t text_len, char** out_json, char** out_error);

/* `max_length == 0` uses the active model's configured default max_length. */
int generate_embedding(
    const uint8_t* text,
    size_t text_len,
    size_t max_length,
    float** out_data,
    size_t* out_dim,
    char** out_error
);

/* `max_length == 0` uses the active model's configured default max_length. */
int generate_batch_embeddings_advanced(
    const uint8_t* texts,
    const size_t* offsets,
    size_t count,
    size_t max_length,
    float** out_data,
    size_t* out_dim,
    size_t* out_count,
    char** out_error
);

/*
 * Sparse static models (e.g. minishlab/shimmer)
 * ---------------------------------------------
 * Kept in a separate process-global slot so a dense and a sparse model can stay
 * loaded side-by-side for hybrid retrieval.
 * For `encode_sparse_*`: `max_length == 0` uses the model's config default;
 * `NaN` for `norm_coefficient`, `k1`, `length_exponent`, or `pool_exponent`
 * uses the model's config default.
 */

int init_sparse_advanced(
    const char* model_path,
    const char* hf_token,
    const char* cache_dir,
    const char* subfolder,
    char** out_error
);

int init_sparse_from_bytes(
    const unsigned char* tokenizer_ptr,
    size_t tokenizer_len,
    const unsigned char* model_ptr,
    size_t model_len,
    const unsigned char* config_ptr,
    size_t config_len,
    char** out_error
);

int is_sparse_loaded(void);

int free_sparse(char** out_error);

/* `*out_max_length` is -1 when unlimited (null in config.json). */
int get_sparse_info(
    int* out_dim,
    int* out_max_length,
    int* out_median_token_length,
    double* out_k1,
    double* out_norm_coeff,
    double* out_length_exp,
    double* out_pool_exp,
    char** out_error
);

int sparse_tokenize(
    const uint8_t* text,
    size_t text_len,
    char** out_json,
    char** out_error
);

int encode_sparse_queries(
    const uint8_t* texts,
    const size_t* offsets,
    size_t count,
    size_t max_length,
    double norm_coefficient,
    size_t* out_dim,
    uint32_t** out_indptr,
    size_t* out_indptr_len,
    uint32_t** out_indices,
    float** out_values,
    size_t* out_nnz,
    char** out_error
);

int encode_sparse_documents(
    const uint8_t* texts,
    const size_t* offsets,
    size_t count,
    size_t max_length,
    double k1,
    double length_exponent,
    double pool_exponent,
    size_t* out_dim,
    uint32_t** out_indptr,
    size_t* out_indptr_len,
    uint32_t** out_indices,
    float** out_values,
    size_t* out_nnz,
    char** out_error
);

void free_string(char* s);

void free_floats(float* ptr, size_t len);

void free_u32s(uint32_t* ptr, size_t len);

int is_model_loaded(void);

int free_embedder(char** out_error);

/*
 * Load progress
 * -------------
 * `get_load_progress` / `reset_load_progress` track dense model loads;
 * `get_sparse_load_progress` / `reset_sparse_load_progress` track sparse model
 * loads independently so concurrent hybrid loads never clobber each other.
 * Phases (out_phase):
 *   0 idle    1 resolving    2 downloading    3 parsing    4 done
 * `out_downloaded` / `out_total` are 0 when unknown (before a download starts,
 * on a cache hit, or for a local path). Any null out-param is skipped.
 * Call `reset_*_load_progress` before starting a load so a previous load's
 * terminal state is not observed. None of these fail.
 */
void get_load_progress(int* out_phase, size_t* out_downloaded, size_t* out_total);

void reset_load_progress(void);

void get_sparse_load_progress(int* out_phase, size_t* out_downloaded, size_t* out_total);

void reset_sparse_load_progress(void);

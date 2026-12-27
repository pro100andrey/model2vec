// FFI entry points take raw pointers from the Dart side and dereference them
// after null-checking — that is the C-ABI contract, not something clippy can
// see the safety of. Marking every export `unsafe` would only move the same
// obligation to the (non-Rust) call sites, so silence the lint crate-wide.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use anyhow::Result;
use std::any::Any;
use std::borrow::Cow;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::RwLock;

mod model;
mod pieces;
mod sparse;
mod tokenizer;

use model::StaticModel;
use sparse::{SparseRows, SparseStaticModel};

static MODEL: RwLock<Option<StaticModel>> = RwLock::new(None);
static SPARSE_MODEL: RwLock<Option<SparseStaticModel>> = RwLock::new(None);

// Stable error codes. Keep in sync with Model2VecErrorKind on the Dart side.
const CODE_NOT_INITIALIZED: i32 = 1;
const CODE_MODEL_LOAD_FAILED: i32 = 2;
const CODE_INIT_FROM_BYTES_FAILED: i32 = 3;
const CODE_LOCK_POISONED: i32 = 4;
const CODE_NULL_ARGUMENT: i32 = 5;
const CODE_TOKENIZATION_FAILED: i32 = 6;
const CODE_EMPTY_RESULT: i32 = 7;
const CODE_PANIC: i32 = 8;

/// A failure that crosses the FFI boundary: a stable code plus an owned message.
struct FfiError {
    code: i32,
    message: String,
}

impl FfiError {
    fn new(code: i32, message: impl Into<String>) -> Self {
        FfiError {
            code,
            message: message.into(),
        }
    }
}

/// Runs `f`, converting any error or panic into a status code and writing the
/// message into `*out_error`. `*out_error` is set to null on success.
fn run_ffi<F>(out_error: *mut *mut c_char, f: F) -> i32
where
    F: FnOnce() -> Result<(), FfiError>,
{
    write_error(out_error, None);
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            write_error(out_error, Some(&e.message));
            e.code
        }
        Err(panic) => {
            write_error(out_error, Some(&panic_message(&*panic)));
            CODE_PANIC
        }
    }
}

fn panic_message(panic: &(dyn Any + Send)) -> String {
    if let Some(s) = panic.downcast_ref::<&str>() {
        format!("panic in native code: {s}")
    } else if let Some(s) = panic.downcast_ref::<String>() {
        format!("panic in native code: {s}")
    } else {
        "panic in native code".to_string()
    }
}

/// Writes an owned copy of `msg` into `*out_error`, or null when `msg` is None.
fn write_error(out_error: *mut *mut c_char, msg: Option<&str>) {
    if out_error.is_null() {
        return;
    }
    let value = match msg {
        None => std::ptr::null_mut(),
        Some(m) => match CString::new(m.replace('\0', " ")) {
            Ok(c) => c.into_raw(),
            Err(_) => std::ptr::null_mut(),
        },
    };
    unsafe { *out_error = value };
}

/// Acquires a read lock and hands the active dense model to `f`.
fn with_model<F>(f: F) -> Result<(), FfiError>
where
    F: FnOnce(&StaticModel) -> Result<(), FfiError>,
{
    let lock = MODEL
        .read()
        .map_err(|_| FfiError::new(CODE_LOCK_POISONED, "model lock poisoned"))?;
    let model = lock.as_ref().ok_or_else(|| {
        FfiError::new(
            CODE_NOT_INITIALIZED,
            "no model initialized; call loadModel first",
        )
    })?;
    f(model)
}

/// Acquires a read lock and hands the active sparse model to `f`.
fn with_sparse<F>(f: F) -> Result<(), FfiError>
where
    F: FnOnce(&SparseStaticModel) -> Result<(), FfiError>,
{
    let lock = SPARSE_MODEL
        .read()
        .map_err(|_| FfiError::new(CODE_LOCK_POISONED, "sparse model lock poisoned"))?;
    let model = lock.as_ref().ok_or_else(|| {
        FfiError::new(
            CODE_NOT_INITIALIZED,
            "no sparse model initialized; call SparseModel2Vec.loadModel first",
        )
    })?;
    f(model)
}

fn opt_cstr(p: *const c_char) -> Option<String> {
    if p.is_null() {
        None
    } else {
        Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
    }
}

fn opt_f64(value: f64) -> Option<f64> {
    if value.is_nan() {
        None
    } else {
        Some(value)
    }
}

/// Borrows `len` bytes of UTF-8 text at `ptr`. The length is explicit, so NUL
/// characters are ordinary text.
fn read_text<'a>(ptr: *const u8, len: usize) -> Result<Cow<'a, str>, FfiError> {
    if ptr.is_null() {
        return Err(FfiError::new(CODE_NULL_ARGUMENT, "text is null"));
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    Ok(String::from_utf8_lossy(bytes))
}

/// Borrows `count` texts stored back to back at `ptr`, where text `i` spans
/// bytes `offsets[i]..offsets[i + 1]`.
fn read_texts<'a>(
    ptr: *const u8,
    offsets: *const usize,
    count: usize,
) -> Result<Vec<Cow<'a, str>>, FfiError> {
    if ptr.is_null() || offsets.is_null() {
        return Err(FfiError::new(CODE_NULL_ARGUMENT, "texts pointer is null"));
    }
    let offsets = unsafe { std::slice::from_raw_parts(offsets, count + 1) };
    offsets
        .windows(2)
        .map(|pair| {
            let len = pair[1].checked_sub(pair[0]).ok_or_else(|| {
                FfiError::new(CODE_TOKENIZATION_FAILED, "text offsets must not decrease")
            })?;
            read_text(unsafe { ptr.add(pair[0]) }, len)
        })
        .collect()
}

fn write_i32(out: *mut i32, value: i32) {
    if !out.is_null() {
        unsafe { *out = value };
    }
}

fn write_f64(out: *mut f64, value: f64) {
    if !out.is_null() {
        unsafe { *out = value };
    }
}

fn write_usize(out: *mut usize, value: usize) {
    if !out.is_null() {
        unsafe { *out = value };
    }
}

/// Moves `v` into a caller-owned allocation via `Box::into_raw` (avoiding
/// Stacked Borrows invalidation from moving a `Box` after `as_mut_ptr`) and
/// writes its pointer into `*out_data`, or null when empty.
fn alloc_slice<T>(out_data: *mut *mut T, v: Vec<T>) {
    if out_data.is_null() {
        return; // v is dropped
    }
    if v.is_empty() {
        unsafe { *out_data = std::ptr::null_mut() };
        return;
    }
    let ptr = Box::into_raw(v.into_boxed_slice()) as *mut T;
    unsafe { *out_data = ptr };
}

#[allow(clippy::too_many_arguments)]
fn write_sparse_rows(
    dim: usize,
    rows: SparseRows,
    out_dim: *mut usize,
    out_indptr: *mut *mut u32,
    out_indptr_len: *mut usize,
    out_indices: *mut *mut u32,
    out_values: *mut *mut f32,
    out_nnz: *mut usize,
) {
    write_usize(out_dim, dim);
    write_usize(out_indptr_len, rows.indptr.len());
    write_usize(out_nnz, rows.indices.len());
    alloc_slice(out_indptr, rows.indptr);
    alloc_slice(out_indices, rows.indices);
    alloc_slice(out_values, rows.data);
}

fn write_string(out: *mut *mut c_char, s: String) -> Result<(), FfiError> {
    if out.is_null() {
        return Ok(());
    }
    let c = CString::new(s).map_err(|_| {
        FfiError::new(
            CODE_TOKENIZATION_FAILED,
            "result contained an interior NUL byte",
        )
    })?;
    unsafe { *out = c.into_raw() };
    Ok(())
}

// --- Dense StaticModel exports -------------------------------------------

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn init_embedder_advanced(
    model_path: *const c_char,
    hf_token: *const c_char,
    cache_dir: *const c_char,
    normalize: i32, // -1: default, 0: false, 1: true
    subfolder: *const c_char,
    quantize_int8: i32,
    out_error: *mut *mut c_char,
) -> i32 {
    run_ffi(out_error, || {
        if model_path.is_null() {
            return Err(FfiError::new(CODE_NULL_ARGUMENT, "model_path is null"));
        }
        let path = unsafe { CStr::from_ptr(model_path) }
            .to_string_lossy()
            .into_owned();
        let token = opt_cstr(hf_token);
        let cache = opt_cstr(cache_dir);
        let sub = opt_cstr(subfolder);
        let norm = match normalize {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        };

        let mut model = StaticModel::from_pretrained(
            &path,
            token.as_deref(),
            cache.as_deref().map(Path::new),
            norm,
            sub.as_deref(),
        )
        .map_err(|e| {
            FfiError::new(
                CODE_MODEL_LOAD_FAILED,
                format!("failed to load model '{path}': {e:#}"),
            )
        })?;

        if quantize_int8 != 0 {
            model = model.quantize_int8();
        }

        let mut lock = MODEL
            .write()
            .map_err(|_| FfiError::new(CODE_LOCK_POISONED, "model lock poisoned"))?;
        *lock = Some(model);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn init_embedder_from_bytes(
    tokenizer_ptr: *const u8,
    tokenizer_len: usize,
    model_ptr: *const u8,
    model_len: usize,
    config_ptr: *const u8,
    config_len: usize,
    normalize: i32, // -1: default, 0: false, 1: true
    quantize_int8: i32,
    out_error: *mut *mut c_char,
) -> i32 {
    run_ffi(out_error, || {
        if tokenizer_ptr.is_null() || model_ptr.is_null() || config_ptr.is_null() {
            return Err(FfiError::new(
                CODE_NULL_ARGUMENT,
                "one or more byte pointers are null",
            ));
        }
        let tokenizer_bytes = unsafe { std::slice::from_raw_parts(tokenizer_ptr, tokenizer_len) };
        let model_bytes = unsafe { std::slice::from_raw_parts(model_ptr, model_len) };
        let config_bytes = unsafe { std::slice::from_raw_parts(config_ptr, config_len) };
        let norm = match normalize {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        };

        let mut model = StaticModel::from_bytes(tokenizer_bytes, model_bytes, config_bytes, norm)
            .map_err(|e| {
            FfiError::new(
                CODE_INIT_FROM_BYTES_FAILED,
                format!("init from bytes failed: {e:#}"),
            )
        })?;

        if quantize_int8 != 0 {
            model = model.quantize_int8();
        }

        let mut lock = MODEL
            .write()
            .map_err(|_| FfiError::new(CODE_LOCK_POISONED, "model lock poisoned"))?;
        *lock = Some(model);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn get_model_info(
    out_dim: *mut i32,
    out_vocab: *mut i32,
    out_normalized: *mut i32,
    out_quantized: *mut i32,
    out_max_length: *mut i32,
    out_median_token_length: *mut i32,
    out_error: *mut *mut c_char,
) -> i32 {
    run_ffi(out_error, || {
        with_model(|m| {
            write_i32(out_dim, m.dim() as i32);
            write_i32(out_vocab, m.vocabulary_size() as i32);
            write_i32(out_normalized, i32::from(m.is_normalized()));
            write_i32(out_quantized, i32::from(m.is_quantized()));
            write_i32(
                out_max_length,
                m.default_max_length().map(|n| n as i32).unwrap_or(-1),
            );
            write_i32(out_median_token_length, m.median_token_length() as i32);
            Ok(())
        })
    })
}

#[no_mangle]
pub extern "C" fn get_embedding_dimension(out_value: *mut i32, out_error: *mut *mut c_char) -> i32 {
    run_ffi(out_error, || {
        with_model(|m| {
            write_i32(out_value, m.dim() as i32);
            Ok(())
        })
    })
}

#[no_mangle]
pub extern "C" fn get_vocabulary_size(out_value: *mut i32, out_error: *mut *mut c_char) -> i32 {
    run_ffi(out_error, || {
        with_model(|m| {
            write_i32(out_value, m.vocabulary_size() as i32);
            Ok(())
        })
    })
}

#[no_mangle]
pub extern "C" fn is_normalized(out_value: *mut i32, out_error: *mut *mut c_char) -> i32 {
    run_ffi(out_error, || {
        with_model(|m| {
            write_i32(out_value, i32::from(m.is_normalized()));
            Ok(())
        })
    })
}

#[no_mangle]
pub extern "C" fn is_quantized(out_value: *mut i32, out_error: *mut *mut c_char) -> i32 {
    run_ffi(out_error, || {
        with_model(|m| {
            write_i32(out_value, i32::from(m.is_quantized()));
            Ok(())
        })
    })
}

#[no_mangle]
pub extern "C" fn get_default_max_length(out_value: *mut i32, out_error: *mut *mut c_char) -> i32 {
    run_ffi(out_error, || {
        with_model(|m| {
            let v = m.default_max_length().map(|n| n as i32).unwrap_or(-1);
            write_i32(out_value, v);
            Ok(())
        })
    })
}

#[no_mangle]
pub extern "C" fn get_median_token_length(out_value: *mut i32, out_error: *mut *mut c_char) -> i32 {
    run_ffi(out_error, || {
        with_model(|m| {
            write_i32(out_value, m.median_token_length() as i32);
            Ok(())
        })
    })
}

#[no_mangle]
pub extern "C" fn tokenize(
    text: *const u8,
    text_len: usize,
    out_json: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    run_ffi(out_error, || {
        let input = read_text(text, text_len)?;
        with_model(|model| {
            let tokens = model.tokenizer.tokenize_strings(&input);
            let json = serde_json::to_string(&tokens).map_err(|e| {
                FfiError::new(
                    CODE_TOKENIZATION_FAILED,
                    format!("failed to serialize tokens: {e}"),
                )
            })?;
            write_string(out_json, json)
        })
    })
}

#[no_mangle]
pub extern "C" fn generate_embedding(
    text: *const u8,
    text_len: usize,
    max_length: usize,
    out_data: *mut *mut f32,
    out_dim: *mut usize,
    out_error: *mut *mut c_char,
) -> i32 {
    run_ffi(out_error, || {
        let input = read_text(text, text_len)?;
        with_model(|model| {
            let eff_max_len = if max_length == 0 {
                model.default_max_length()
            } else {
                Some(max_length)
            };
            let embedding = model
                .encode_flat(&[input], eff_max_len)
                .map_err(|e| FfiError::new(CODE_TOKENIZATION_FAILED, format!("{e:#}")))?;
            write_usize(out_dim, embedding.len());
            alloc_slice(out_data, embedding);
            Ok(())
        })
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn generate_batch_embeddings_advanced(
    texts: *const u8,
    offsets: *const usize,
    count: usize,
    max_length: usize,
    out_data: *mut *mut f32,
    out_dim: *mut usize,
    out_count: *mut usize,
    out_error: *mut *mut c_char,
) -> i32 {
    run_ffi(out_error, || {
        let texts = read_texts(texts, offsets, count)?;
        with_model(|model| {
            let dim = model.dim();
            let eff_max_len = if max_length == 0 {
                model.default_max_length()
            } else {
                Some(max_length)
            };
            let flat = model
                .encode_flat(&texts, eff_max_len)
                .map_err(|e| FfiError::new(CODE_TOKENIZATION_FAILED, format!("{e:#}")))?;
            let expected = count
                .checked_mul(dim)
                .ok_or_else(|| FfiError::new(CODE_EMPTY_RESULT, "batch output length overflow"))?;
            if flat.len() != expected {
                return Err(FfiError::new(
                    CODE_EMPTY_RESULT,
                    format!("expected {expected} floats, got {}", flat.len()),
                ));
            }
            write_usize(out_dim, dim);
            write_usize(out_count, count);
            alloc_slice(out_data, flat);
            Ok(())
        })
    })
}

// --- SparseStaticModel exports -------------------------------------------

#[no_mangle]
pub extern "C" fn init_sparse_advanced(
    model_path: *const c_char,
    hf_token: *const c_char,
    cache_dir: *const c_char,
    subfolder: *const c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    run_ffi(out_error, || {
        if model_path.is_null() {
            return Err(FfiError::new(CODE_NULL_ARGUMENT, "model_path is null"));
        }
        let path = unsafe { CStr::from_ptr(model_path) }
            .to_string_lossy()
            .into_owned();
        let token = opt_cstr(hf_token);
        let cache = opt_cstr(cache_dir);
        let sub = opt_cstr(subfolder);

        let model = SparseStaticModel::from_pretrained(
            &path,
            token.as_deref(),
            cache.as_deref().map(Path::new),
            sub.as_deref(),
        )
        .map_err(|e| {
            FfiError::new(
                CODE_MODEL_LOAD_FAILED,
                format!("failed to load sparse model '{path}': {e:#}"),
            )
        })?;

        let mut lock = SPARSE_MODEL
            .write()
            .map_err(|_| FfiError::new(CODE_LOCK_POISONED, "sparse model lock poisoned"))?;
        *lock = Some(model);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn init_sparse_from_bytes(
    tokenizer_ptr: *const u8,
    tokenizer_len: usize,
    model_ptr: *const u8,
    model_len: usize,
    config_ptr: *const u8,
    config_len: usize,
    out_error: *mut *mut c_char,
) -> i32 {
    run_ffi(out_error, || {
        if tokenizer_ptr.is_null() || model_ptr.is_null() || config_ptr.is_null() {
            return Err(FfiError::new(
                CODE_NULL_ARGUMENT,
                "one or more byte pointers are null",
            ));
        }
        let tokenizer_bytes = unsafe { std::slice::from_raw_parts(tokenizer_ptr, tokenizer_len) };
        let model_bytes = unsafe { std::slice::from_raw_parts(model_ptr, model_len) };
        let config_bytes = unsafe { std::slice::from_raw_parts(config_ptr, config_len) };

        let model = SparseStaticModel::from_bytes(tokenizer_bytes, model_bytes, config_bytes)
            .map_err(|e| {
                FfiError::new(
                    CODE_INIT_FROM_BYTES_FAILED,
                    format!("sparse init from bytes failed: {e:#}"),
                )
            })?;

        let mut lock = SPARSE_MODEL
            .write()
            .map_err(|_| FfiError::new(CODE_LOCK_POISONED, "sparse model lock poisoned"))?;
        *lock = Some(model);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn is_sparse_loaded() -> i32 {
    match SPARSE_MODEL.read() {
        Ok(lock) => i32::from(lock.is_some()),
        Err(_) => 0,
    }
}

#[no_mangle]
pub extern "C" fn free_sparse(out_error: *mut *mut c_char) -> i32 {
    run_ffi(out_error, || {
        let mut lock = SPARSE_MODEL
            .write()
            .map_err(|_| FfiError::new(CODE_LOCK_POISONED, "sparse model lock poisoned"))?;
        *lock = None;
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn get_sparse_info(
    out_dim: *mut i32,
    out_max_length: *mut i32,
    out_median_token_length: *mut i32,
    out_k1: *mut f64,
    out_norm_coeff: *mut f64,
    out_length_exp: *mut f64,
    out_pool_exp: *mut f64,
    out_error: *mut *mut c_char,
) -> i32 {
    run_ffi(out_error, || {
        with_sparse(|m| {
            let cfg = m.config();
            write_i32(out_dim, m.dim() as i32);
            write_i32(
                out_max_length,
                cfg.max_length.map(|n| n as i32).unwrap_or(-1),
            );
            write_i32(out_median_token_length, m.median_token_length() as i32);
            write_f64(out_k1, cfg.k1);
            write_f64(out_norm_coeff, cfg.norm_coefficient);
            write_f64(out_length_exp, cfg.length_exponent);
            write_f64(out_pool_exp, cfg.pool_exponent);
            Ok(())
        })
    })
}

#[no_mangle]
pub extern "C" fn sparse_tokenize(
    text: *const u8,
    text_len: usize,
    out_json: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    run_ffi(out_error, || {
        let input = read_text(text, text_len)?;
        with_sparse(|model| {
            let tokens = model.tokenizer.tokenize_strings(&input);
            let json = serde_json::to_string(&tokens).map_err(|e| {
                FfiError::new(
                    CODE_TOKENIZATION_FAILED,
                    format!("failed to serialize tokens: {e}"),
                )
            })?;
            write_string(out_json, json)
        })
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn encode_sparse_queries(
    texts: *const u8,
    offsets: *const usize,
    count: usize,
    max_length: usize,
    norm_coefficient: f64,
    out_dim: *mut usize,
    out_indptr: *mut *mut u32,
    out_indptr_len: *mut usize,
    out_indices: *mut *mut u32,
    out_values: *mut *mut f32,
    out_nnz: *mut usize,
    out_error: *mut *mut c_char,
) -> i32 {
    run_ffi(out_error, || {
        let texts = read_texts(texts, offsets, count)?;
        with_sparse(|model| {
            let eff_max_len = if max_length == 0 {
                model.config().max_length
            } else {
                Some(max_length)
            };
            let rows = model
                .encode_query(&texts, eff_max_len, opt_f64(norm_coefficient))
                .map_err(|e| FfiError::new(CODE_TOKENIZATION_FAILED, format!("{e:#}")))?;
            write_sparse_rows(
                model.dim(),
                rows,
                out_dim,
                out_indptr,
                out_indptr_len,
                out_indices,
                out_values,
                out_nnz,
            );
            Ok(())
        })
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn encode_sparse_documents(
    texts: *const u8,
    offsets: *const usize,
    count: usize,
    max_length: usize,
    k1: f64,
    length_exponent: f64,
    pool_exponent: f64,
    out_dim: *mut usize,
    out_indptr: *mut *mut u32,
    out_indptr_len: *mut usize,
    out_indices: *mut *mut u32,
    out_values: *mut *mut f32,
    out_nnz: *mut usize,
    out_error: *mut *mut c_char,
) -> i32 {
    run_ffi(out_error, || {
        let texts = read_texts(texts, offsets, count)?;
        with_sparse(|model| {
            let eff_max_len = if max_length == 0 {
                model.config().max_length
            } else {
                Some(max_length)
            };
            let rows = model
                .encode_document(
                    &texts,
                    eff_max_len,
                    opt_f64(k1),
                    opt_f64(length_exponent),
                    opt_f64(pool_exponent),
                )
                .map_err(|e| FfiError::new(CODE_TOKENIZATION_FAILED, format!("{e:#}")))?;
            write_sparse_rows(
                model.dim(),
                rows,
                out_dim,
                out_indptr,
                out_indptr_len,
                out_indices,
                out_values,
                out_nnz,
            );
            Ok(())
        })
    })
}

// --- Memory, progress & lifecycle ----------------------------------------

#[no_mangle]
pub extern "C" fn free_string(s: *mut c_char) {
    if s.is_null() {
        return;
    }
    unsafe {
        let _ = CString::from_raw(s);
    }
}

#[no_mangle]
pub extern "C" fn free_floats(ptr: *mut f32, len: usize) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)));
    }
}

#[no_mangle]
pub extern "C" fn free_u32s(ptr: *mut u32, len: usize) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)));
    }
}

/// Writes the current dense load progress into the out-params. Never fails.
#[no_mangle]
pub extern "C" fn get_load_progress(
    out_phase: *mut i32,
    out_downloaded: *mut usize,
    out_total: *mut usize,
) {
    let (phase, downloaded, total) = model::DENSE_LOAD.snapshot();
    write_i32(out_phase, phase as i32);
    write_usize(out_downloaded, downloaded);
    write_usize(out_total, total);
}

/// Arms dense load progress tracking for a new load. Never fails.
#[no_mangle]
pub extern "C" fn reset_load_progress() {
    model::DENSE_LOAD.begin();
}

/// Writes the current sparse load progress into the out-params. Never fails.
#[no_mangle]
pub extern "C" fn get_sparse_load_progress(
    out_phase: *mut i32,
    out_downloaded: *mut usize,
    out_total: *mut usize,
) {
    let (phase, downloaded, total) = model::SPARSE_LOAD.snapshot();
    write_i32(out_phase, phase as i32);
    write_usize(out_downloaded, downloaded);
    write_usize(out_total, total);
}

/// Arms sparse load progress tracking for a new load. Never fails.
#[no_mangle]
pub extern "C" fn reset_sparse_load_progress() {
    model::SPARSE_LOAD.begin();
}

/// Returns 1 if a dense model is currently loaded, 0 otherwise. Never fails:
/// a poisoned lock is reported as "not loaded".
#[no_mangle]
pub extern "C" fn is_model_loaded() -> i32 {
    match MODEL.read() {
        Ok(lock) => i32::from(lock.is_some()),
        Err(_) => 0,
    }
}

/// Unloads the active dense model, freeing its memory. Idempotent (no-op when
/// nothing is loaded).
#[no_mangle]
pub extern "C" fn free_embedder(out_error: *mut *mut c_char) -> i32 {
    run_ffi(out_error, || {
        let mut lock = MODEL
            .write()
            .map_err(|_| FfiError::new(CODE_LOCK_POISONED, "model lock poisoned"))?;
        *lock = None;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texts_are_split_by_offsets_and_keep_nul() {
        let bytes = "a\0bпривет".as_bytes();
        let offsets = [0, 3, 3, bytes.len()];
        let texts = read_texts(bytes.as_ptr(), offsets.as_ptr(), 3)
            .ok()
            .unwrap();
        assert_eq!(texts, ["a\0b", "", "привет"]);
        assert!(texts.iter().all(|t| matches!(t, Cow::Borrowed(_))));
        assert!(read_texts(bytes.as_ptr(), [2, 1].as_ptr(), 1).is_err());
        assert!(read_texts(std::ptr::null(), offsets.as_ptr(), 3).is_err());
    }
}

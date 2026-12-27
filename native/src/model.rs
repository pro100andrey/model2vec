use anyhow::{anyhow, bail, Context, Result};
use hf_hub::api::sync::{ApiBuilder, ApiRepo};
use hf_hub::api::Progress;
use hf_hub::Cache;
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{tensor::Dtype, SafeTensors};
use serde_json::Value;
use std::cell::RefCell;
use std::ops::Deref;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use std::{
    fs,
    path::{Path, PathBuf},
};

use crate::tokenizer::FastWordPiece;

/// Default `max_length` when a model's `config.json` does not set one.
pub const DEFAULT_MAX_LENGTH: usize = 512;

/// Largest left shift `quantize_int8` stores for a row.
const MAX_SHIFT: u32 = 4;

struct DenseScratch {
    ids: Vec<u32>,
    acc: Vec<i32>,
}

thread_local! {
    static SCRATCH: RefCell<DenseScratch> = const {
        RefCell::new(DenseScratch {
            ids: Vec::new(),
            acc: Vec::new(),
        })
    };
}

// --- Load progress -------------------------------------------------------

/// No load in progress.
pub const PHASE_IDLE: u8 = 0;
/// Locating the model files (resolving repo layout / checking the cache).
pub const PHASE_RESOLVING: u8 = 1;
/// Downloading the model weights from Hugging Face.
pub const PHASE_DOWNLOADING: u8 = 2;
/// Parsing the files and building the in-memory model.
pub const PHASE_PARSING: u8 = 3;
/// The model is loaded and ready.
pub const PHASE_DONE: u8 = 4;

/// Independent atomic progress state for a single model slot (dense or sparse).
pub(crate) struct LoadTracker {
    phase: AtomicU8,
    downloaded: AtomicUsize,
    total: AtomicUsize,
}

impl LoadTracker {
    pub(crate) const fn new() -> Self {
        Self {
            phase: AtomicU8::new(PHASE_IDLE),
            downloaded: AtomicUsize::new(0),
            total: AtomicUsize::new(0),
        }
    }

    pub(crate) fn begin(&self) {
        self.downloaded.store(0, Ordering::Relaxed);
        self.total.store(0, Ordering::Relaxed);
        self.phase.store(PHASE_RESOLVING, Ordering::Release);
    }

    pub(crate) fn set_phase(&self, phase: u8) {
        self.phase.store(phase, Ordering::Release);
    }

    pub(crate) fn reset_idle(&self) {
        self.downloaded.store(0, Ordering::Relaxed);
        self.total.store(0, Ordering::Relaxed);
        self.phase.store(PHASE_IDLE, Ordering::Release);
    }

    /// Snapshot of the tracker as `(phase, downloaded_bytes, total_bytes)`.
    pub(crate) fn snapshot(&self) -> (u8, usize, usize) {
        // Acquire pairs with Release stores to `phase` so preceding byte-count
        // updates are visible on weakly ordered architectures (ARM64).
        let phase = self.phase.load(Ordering::Acquire);
        (
            phase,
            self.downloaded.load(Ordering::Relaxed),
            self.total.load(Ordering::Relaxed),
        )
    }

    pub(crate) fn start_guard(&'static self) -> LoadGuard {
        self.begin();
        LoadGuard(self, false)
    }
}

/// Resets a tracker back to `PHASE_IDLE` if a load exits early on error/panic.
pub(crate) struct LoadGuard(&'static LoadTracker, bool);

impl LoadGuard {
    pub(crate) fn complete(mut self) {
        self.1 = true;
        self.0.set_phase(PHASE_DONE);
    }
}

impl Drop for LoadGuard {
    fn drop(&mut self) {
        if !self.1 {
            self.0.reset_idle();
        }
    }
}

pub(crate) static DENSE_LOAD: LoadTracker = LoadTracker::new();
pub(crate) static SPARSE_LOAD: LoadTracker = LoadTracker::new();

struct TrackerProgress(&'static LoadTracker);

impl Progress for TrackerProgress {
    fn init(&mut self, size: usize, _filename: &str) {
        self.0.total.store(size, Ordering::Relaxed);
        self.0.downloaded.store(0, Ordering::Relaxed);
        self.0.phase.store(PHASE_DOWNLOADING, Ordering::Release);
    }

    fn update(&mut self, size: usize) {
        self.0.downloaded.fetch_add(size, Ordering::Relaxed);
    }

    fn finish(&mut self) {
        let total = self.0.total.load(Ordering::Relaxed);
        self.0.downloaded.store(total, Ordering::Relaxed);
    }
}

// --- Zero-copy backing store ---------------------------------------------

/// Types for which any aligned bit pattern is valid and immutable sharing across
/// threads is sound.
///
/// # Safety
/// Every possible bit pattern of `size_of::<Self>()` bytes must represent a
/// valid value of `Self`, with no interior mutability.
pub(crate) unsafe trait Pod: Copy + Send + Sync + 'static {}
unsafe impl Pod for f32 {}
unsafe impl Pod for i8 {}
unsafe impl Pod for u32 {}

/// Contiguous read-only slice backed either by an owned `Vec<T>` or directly
/// by a page-aligned region of an `Arc<Mmap>` (zero heap allocation, demand
/// paged by the OS).
pub(crate) enum Backing<T: 'static> {
    Owned(Vec<T>),
    Mmap {
        _mmap: Arc<Mmap>,
        ptr: *const T,
        len: usize,
    },
}

// SAFETY: `Mmap` is read-only and immutable after creation; `ptr` remains valid
// for as long as `_mmap` stays alive inside the same enum variant. Requiring
// `T: Send + Sync` ensures cloning and sharing `&[T]` across threads is sound.
unsafe impl<T: Send + Sync> Send for Backing<T> {}
unsafe impl<T: Send + Sync> Sync for Backing<T> {}

impl<T: Clone> Clone for Backing<T> {
    fn clone(&self) -> Self {
        match self {
            Backing::Owned(v) => Backing::Owned(v.clone()),
            Backing::Mmap { _mmap, ptr, len } => Backing::Mmap {
                _mmap: Arc::clone(_mmap),
                ptr: *ptr,
                len: *len,
            },
        }
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for Backing<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&**self, f)
    }
}

impl<T> Deref for Backing<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        match self {
            Backing::Owned(v) => v,
            Backing::Mmap { ptr, len, .. } => unsafe { std::slice::from_raw_parts(*ptr, *len) },
        }
    }
}

/// Maps `raw` directly from `mmap` when running little-endian, aligned for
/// `T`, and contained within `mmap`; otherwise decodes into an owned `Vec<T>`.
pub(crate) fn backing_from_slice<T: Pod>(
    mmap: Option<&Arc<Mmap>>,
    raw: &[u8],
    count: usize,
    decode: impl FnOnce(&[u8]) -> Vec<T>,
) -> Result<Backing<T>> {
    let expected = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| anyhow!("tensor byte length overflow"))?;
    if raw.len() != expected {
        bail!("tensor byte length {} != expected {expected}", raw.len());
    }
    if count == 0 {
        return Ok(Backing::Owned(Vec::new()));
    }
    if cfg!(target_endian = "little") {
        if let Some(m) = mmap {
            let base = m.as_ptr() as usize;
            let start = raw.as_ptr() as usize;
            let in_bounds =
                start >= base && start.saturating_add(raw.len()) <= base.saturating_add(m.len());
            if in_bounds && start.is_multiple_of(std::mem::align_of::<T>()) {
                return Ok(Backing::Mmap {
                    _mmap: Arc::clone(m),
                    ptr: raw.as_ptr().cast::<T>(),
                    len: count,
                });
            }
        }
    }
    Ok(Backing::Owned(decode(raw)))
}

/// Dense embedding table stored in its native element type, row-major
/// (`rows * cols`).
#[derive(Debug, Clone)]
pub enum Embeddings {
    F32(Backing<f32>),
    I8(Backing<i8>),
}

/// Dense static embedding model for Blink models (`F32` or native `I8`).
#[derive(Debug, Clone)]
pub struct StaticModel {
    pub tokenizer: FastWordPiece,
    embeddings: Embeddings,
    rows: usize,
    cols: usize,
    /// Per-column scale applied to the pooled integer sum (set by `quantize_int8`).
    col_scales: Option<Vec<f32>>,
    /// Per-row left shift applied in the integer sum (set by `quantize_int8`).
    row_shifts: Option<Vec<u8>>,
    normalize: bool,
    default_max_length: Option<usize>,
}

#[derive(Debug, Clone)]
pub(crate) struct ModelFiles {
    pub(crate) tokenizer: PathBuf,
    pub(crate) model: PathBuf,
    pub(crate) config: PathBuf,
}

pub(crate) fn decode_f32(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

pub(crate) fn config_max_length(cfg: &Value) -> Result<Option<usize>> {
    match cfg.get("max_length") {
        None => Ok(Some(DEFAULT_MAX_LENGTH)),
        Some(Value::Null) => Ok(None),
        Some(value) => {
            let n = value
                .as_u64()
                .filter(|&n| (1..=i32::MAX as u64).contains(&n))
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| anyhow!("invalid max_length in config.json: {value}"))?;
            Ok(Some(n))
        }
    }
}

fn match_local_layout(folder: &Path) -> Option<ModelFiles> {
    let config = folder.join("config.json");
    let tokenizer = folder.join("tokenizer.json");
    let model = folder.join("model.safetensors");
    (config.exists() && tokenizer.exists() && model.exists()).then_some(ModelFiles {
        tokenizer,
        model,
        config,
    })
}

fn match_cached_layout(cache: &Cache, repo_id: &str, prefix: &str) -> Option<ModelFiles> {
    let model_cache = cache.model(repo_id.to_owned());
    let config = model_cache.get(&format!("{prefix}config.json"))?;
    let tokenizer = model_cache.get(&format!("{prefix}tokenizer.json"))?;
    let model = model_cache.get(&format!("{prefix}model.safetensors"))?;
    Some(ModelFiles {
        tokenizer,
        model,
        config,
    })
}

fn is_not_found(e: &hf_hub::api::sync::ApiError) -> bool {
    use hf_hub::api::sync::ApiError;
    if let ApiError::RequestError(e) = e {
        if let ureq::Error::StatusCode(404) = **e {
            return true;
        }
    }
    false
}

fn is_unauthorized(err: &anyhow::Error) -> bool {
    use hf_hub::api::sync::ApiError;
    err.chain().any(|cause| {
        matches!(
            cause.downcast_ref::<ApiError>(),
            Some(ApiError::RequestError(e)) if matches!(**e, ureq::Error::StatusCode(401))
        )
    })
}

fn normalize_token(raw: Option<&str>) -> Result<Option<String>> {
    let Some(s) = raw else {
        return Ok(None);
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.bytes().any(|b| b < 0x20 || b == 0x7f) {
        bail!("invalid Hugging Face token: contains control characters");
    }
    Ok(Some(trimmed.to_owned()))
}

fn sanitize_subfolder(subfolder: Option<&str>) -> Result<Option<String>> {
    let Some(raw) = subfolder else {
        return Ok(None);
    };
    let s = raw.trim_matches('/');
    if s.is_empty() {
        return Ok(None);
    }
    if s.bytes().any(|b| matches!(b, b'\\' | b'?' | b'#' | 0)) {
        bail!("invalid subfolder '{raw}': contains forbidden character");
    }
    if Path::new(s)
        .components()
        .any(|c| !matches!(c, std::path::Component::Normal(_)))
    {
        bail!("invalid subfolder '{raw}': must be a relative path without parent segments");
    }
    Ok(Some(s.to_owned()))
}

fn normalize_env_token(raw: Option<String>) -> Option<String> {
    raw.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty())
}

fn env_hf_token() -> Option<String> {
    normalize_env_token(std::env::var("HF_TOKEN").ok())
}

fn fetch_weights_with_progress(
    repo: &ApiRepo,
    cache: &Cache,
    repo_id: &str,
    filename: String,
    tracker: &'static LoadTracker,
) -> Result<Option<PathBuf>> {
    if let Some(path) = cache.model(repo_id.to_owned()).get(&filename) {
        return Ok(Some(path));
    }
    match repo.download_with_progress(&filename, TrackerProgress(tracker)) {
        Ok(path) => Ok(Some(path)),
        Err(e) if is_not_found(&e) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

fn resolve_hub_model_files(
    repo: &ApiRepo,
    cache: &Cache,
    repo_id: &str,
    prefix: &str,
    tracker: &'static LoadTracker,
) -> Result<ModelFiles> {
    let fetch = |path: String| -> Result<Option<PathBuf>> {
        match repo.get(&path) {
            Ok(p) => Ok(Some(p)),
            Err(e) if is_not_found(&e) => Ok(None),
            Err(e) => Err(e.into()),
        }
    };
    let config = fetch(format!("{prefix}config.json"))?
        .ok_or_else(|| anyhow!("missing config.json in '{prefix}'"))?;
    let tokenizer = fetch(format!("{prefix}tokenizer.json"))?
        .ok_or_else(|| anyhow!("missing tokenizer.json in '{prefix}'"))?;
    let model = fetch_weights_with_progress(
        repo,
        cache,
        repo_id,
        format!("{prefix}model.safetensors"),
        tracker,
    )?
    .ok_or_else(|| anyhow!("missing model.safetensors in '{prefix}'"))?;
    Ok(ModelFiles {
        tokenizer,
        model,
        config,
    })
}

impl StaticModel {
    pub fn from_bytes<T, M, C>(
        tokenizer_bytes: T,
        model_bytes: M,
        config_bytes: C,
        normalize: Option<bool>,
    ) -> Result<Self>
    where
        T: AsRef<[u8]>,
        M: AsRef<[u8]>,
        C: AsRef<[u8]>,
    {
        Self::from_bytes_inner(
            tokenizer_bytes.as_ref(),
            model_bytes.as_ref(),
            config_bytes.as_ref(),
            normalize,
            None,
        )
    }

    fn from_bytes_inner(
        tokenizer_bytes: &[u8],
        model_bytes: &[u8],
        config_bytes: &[u8],
        normalize: Option<bool>,
        mmap: Option<&Arc<Mmap>>,
    ) -> Result<Self> {
        let tokenizer = FastWordPiece::from_json_bytes(tokenizer_bytes)?;
        let cfg: Value =
            serde_json::from_slice(config_bytes).context("failed to parse config.json")?;
        let cfg_norm = cfg
            .get("normalize")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let normalize = normalize.unwrap_or(cfg_norm);
        let default_max_length = config_max_length(&cfg)?;

        let safet = SafeTensors::deserialize(model_bytes).context("failed to parse safetensors")?;
        if safet.tensor("weights").is_ok() || safet.tensor("mapping").is_ok() {
            bail!(
                "legacy model format (weights/mapping tensors) is not supported; use a Blink or Shimmer model"
            );
        }
        let tensor = safet.tensor("embeddings").map_err(|_| {
            if safet.tensor("embeddings.indptr").is_ok() {
                anyhow!(
                    "sparse CSR tensors found in model.safetensors; load sparse models (such as shimmer) with SparseModel2Vec instead"
                )
            } else {
                anyhow!("embeddings tensor not found")
            }
        })?;

        let [rows, cols]: [usize; 2] = tensor
            .shape()
            .try_into()
            .context("embedding tensor is not 2-D")?;
        if cols == 0 {
            bail!("embedding dimension must be greater than 0");
        }
        if rows == 0 {
            bail!("embedding row count must be greater than 0");
        }
        if tokenizer.id_bound() > rows {
            bail!(
                "tokenizer can produce {} token IDs, but embeddings table has {rows} rows",
                tokenizer.id_bound()
            );
        }
        let count = rows
            .checked_mul(cols)
            .ok_or_else(|| anyhow!("embedding shape overflow"))?;
        let raw = tensor.data();
        let embeddings = match tensor.dtype() {
            Dtype::F32 => Embeddings::F32(backing_from_slice(mmap, raw, count, decode_f32)?),
            Dtype::I8 => Embeddings::I8(backing_from_slice(mmap, raw, count, |b| {
                b.iter().map(|&v| v as i8).collect()
            })?),
            Dtype::F16 => {
                bail!("unsupported legacy float16 tensor dtype; use a Blink float32 or int8 model")
            }
            other => bail!("unsupported tensor dtype: {other:?}"),
        };

        Ok(Self {
            tokenizer,
            embeddings,
            rows,
            cols,
            col_scales: None,
            row_shifts: None,
            normalize,
            default_max_length,
        })
    }

    pub fn from_pretrained<P: AsRef<Path>>(
        repo_or_path: P,
        token: Option<&str>,
        cache_dir: Option<&Path>,
        normalize: Option<bool>,
        subfolder: Option<&str>,
    ) -> Result<Self> {
        let guard = DENSE_LOAD.start_guard();
        let files = resolve_model_files(repo_or_path, token, cache_dir, subfolder, &DENSE_LOAD)?;
        DENSE_LOAD.set_phase(PHASE_PARSING);
        let tokenizer_bytes =
            fs::read(&files.tokenizer).context("failed to read tokenizer.json")?;
        let config_bytes = fs::read(&files.config).context("failed to read config.json")?;
        let model_file =
            fs::File::open(&files.model).context("failed to open model.safetensors")?;
        // SAFETY: `model.safetensors` is treated as immutable on disk for the
        // lifetime of the read-only mapping stored in `Arc<Mmap>` (and is
        // dropped immediately when `quantize_int8` replaces the backing store).
        let mmap = Arc::new(
            unsafe { Mmap::map(&model_file) }.context("failed to mmap model.safetensors")?,
        );
        let model = Self::from_bytes_inner(
            &tokenizer_bytes,
            &mmap[..],
            &config_bytes,
            normalize,
            Some(&mmap),
        )?;
        guard.complete();
        Ok(model)
    }

    #[cfg(test)]
    pub fn from_owned(
        tokenizer: FastWordPiece,
        embeddings: Vec<f32>,
        rows: usize,
        cols: usize,
        normalize: bool,
    ) -> Result<Self> {
        if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(embeddings.len()) {
            bail!(
                "embeddings length {} != rows {} * cols {}",
                embeddings.len(),
                rows,
                cols
            );
        }
        if tokenizer.id_bound() > rows {
            bail!(
                "tokenizer can produce {} token IDs, but embeddings table has {rows} rows",
                tokenizer.id_bound()
            );
        }
        Ok(Self {
            tokenizer,
            embeddings: Embeddings::F32(Backing::Owned(embeddings)),
            rows,
            cols,
            col_scales: None,
            row_shifts: None,
            normalize,
            default_max_length: Some(DEFAULT_MAX_LENGTH),
        })
    }

    #[cfg(test)]
    pub fn from_owned_i8(
        tokenizer: FastWordPiece,
        embeddings: Vec<i8>,
        rows: usize,
        cols: usize,
        normalize: bool,
    ) -> Result<Self> {
        if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(embeddings.len()) {
            bail!(
                "embeddings length {} != rows {} * cols {}",
                embeddings.len(),
                rows,
                cols
            );
        }
        if tokenizer.id_bound() > rows {
            bail!(
                "tokenizer can produce {} token IDs, but embeddings table has {rows} rows",
                tokenizer.id_bound()
            );
        }
        Ok(Self {
            tokenizer,
            embeddings: Embeddings::I8(Backing::Owned(embeddings)),
            rows,
            cols,
            col_scales: None,
            row_shifts: None,
            normalize,
            default_max_length: Some(DEFAULT_MAX_LENGTH),
        })
    }

    /// Streams `f32` embeddings (directly from `mmap` when loaded from disk)
    /// into `int8` storage using one scale per column and a power-of-two shift
    /// per row. Already-`int8` models are returned unchanged.
    pub fn quantize_int8(mut self) -> Self {
        let Embeddings::F32(table) = &self.embeddings else {
            return self;
        };
        let (data, col_scales, row_shifts) = quantize_columns(table, self.cols);
        self.embeddings = Embeddings::I8(Backing::Owned(data));
        self.col_scales = Some(col_scales);
        self.row_shifts = Some(row_shifts);
        self
    }

    /// Encodes `sentences` into one flat, row-major `sentences.len() * cols`
    /// buffer using thread-local scratch buffers.
    pub fn encode_flat<S: AsRef<str> + Sync>(
        &self,
        sentences: &[S],
        max_length: Option<usize>,
    ) -> Result<Vec<f32>> {
        let dim = self.cols;
        let total = sentences
            .len()
            .checked_mul(dim)
            .ok_or_else(|| anyhow!("batch output length overflow"))?;
        let mut out = vec![0.0_f32; total];
        if sentences.len() == 1 {
            self.encode_one_into(sentences[0].as_ref(), max_length, &mut out);
        } else if !sentences.is_empty() {
            let threads = rayon::current_num_threads().max(1);
            let min_len = sentences.len().div_ceil(threads).clamp(4, 64);
            sentences
                .par_iter()
                .zip(out.par_chunks_mut(dim))
                .with_min_len(min_len)
                .for_each(|(text, dst)| self.encode_one_into(text.as_ref(), max_length, dst));
        }
        Ok(out)
    }

    fn encode_one_into(&self, text: &str, max_length: Option<usize>, dst: &mut [f32]) {
        SCRATCH.with(|cell| {
            let DenseScratch { ids, acc } = &mut *cell.borrow_mut();
            self.tokenizer.encode_input(text, max_length, ids);
            self.pool_into(ids, acc, dst);
            ids.clear();
            ids.shrink_to(16_384);
        });
    }

    /// Mean-pools the rows `ids` into `dst`, an already-zeroed `cols`-length
    /// slice.
    fn pool_into(&self, ids: &[u32], acc: &mut Vec<i32>, dst: &mut [f32]) {
        if ids.is_empty() {
            return;
        }
        let dim = self.cols;
        // In bounds: loading checks that the tokenizer's IDs fit the table.
        let start = |id: u32| id as usize * dim;
        match &self.embeddings {
            Embeddings::F32(table) => {
                let table: &[f32] = table;
                let row = |id: u32| &table[start(id)..][..dim];
                let mut blocks = ids.chunks_exact(BLOCK);
                for block in &mut blocks {
                    add_block(dst, &std::array::from_fn(|k| row(block[k])));
                }
                for &id in blocks.remainder() {
                    for (d, &v) in dst.iter_mut().zip(row(id)) {
                        *d += v;
                    }
                }
            }
            Embeddings::I8(table) => {
                let table: &[i8] = table;
                let row = |id: u32| &table[start(id)..][..dim];
                let shifts = self.row_shifts.as_deref();
                let shift = |id: u32| shifts.map_or(0, |s| u32::from(s[id as usize]));
                acc.clear();
                acc.resize(dim, 0);
                for ids in ids.chunks(MAX_INT_ROWS) {
                    let mut blocks = ids.chunks_exact(BLOCK);
                    for block in &mut blocks {
                        let rows = std::array::from_fn(|k| row(block[k]));
                        if shifts.is_some() {
                            let by = std::array::from_fn(|k| shift(block[k]));
                            add_int_block::<true>(acc, &rows, &by);
                        } else {
                            add_int_block::<false>(acc, &rows, &[0; BLOCK]);
                        }
                    }
                    for &id in blocks.remainder() {
                        let by = shift(id);
                        for (a, &v) in acc.iter_mut().zip(row(id)) {
                            *a += i32::from(v) << by;
                        }
                    }
                    for (d, a) in dst.iter_mut().zip(acc.iter_mut()) {
                        *d += std::mem::take(a) as f32;
                    }
                }
                if let Some(col_scales) = &self.col_scales {
                    for (d, &c) in dst.iter_mut().zip(col_scales) {
                        *d *= c;
                    }
                }
            }
        }

        let inv = 1.0 / ids.len() as f32;
        let mut scale = inv;
        if self.normalize {
            let sum_sq = sum_of_squares(dst);
            if sum_sq * inv * inv > 1e-12 {
                scale = sum_sq.sqrt().recip();
            }
        }
        for x in dst.iter_mut() {
            *x *= scale;
        }
    }

    pub fn dim(&self) -> usize {
        self.cols
    }
    pub fn vocabulary_size(&self) -> usize {
        self.rows
    }
    pub fn is_normalized(&self) -> bool {
        self.normalize
    }
    pub fn median_token_length(&self) -> usize {
        self.tokenizer.median_token_length()
    }
    pub fn is_quantized(&self) -> bool {
        matches!(self.embeddings, Embeddings::I8(_))
    }
    pub fn default_max_length(&self) -> Option<usize> {
        self.default_max_length
    }
}

/// Rows added per pass over the accumulator.
const BLOCK: usize = 8;

/// Most int8 rows whose shifted sum cannot overflow an `i32` accumulator.
const MAX_INT_ROWS: usize = i32::MAX as usize / (128 << MAX_SHIFT) / BLOCK * BLOCK;

/// `sum += rows[0] + rows[1] + ...`, added left to right, so the result is the
/// same as adding one row at a time.
#[inline(always)]
fn add_block(sum: &mut [f32], rows: &[&[f32]; BLOCK]) {
    let n = sum.len();
    let rows = rows.map(|row| &row[..n]);
    for (j, s) in sum.iter_mut().enumerate() {
        *s = rows.iter().fold(*s, |s, row| s + row[j]);
    }
}

/// `acc += (rows[0] << shifts[0]) + ...`. A block is summed in 16 bits, twice
/// the SIMD width of the accumulator: 8 * (128 << 4) fits.
#[inline(always)]
fn add_int_block<const SHIFTED: bool>(
    acc: &mut [i32],
    rows: &[&[i8]; BLOCK],
    shifts: &[u32; BLOCK],
) {
    const { assert!(BLOCK << (7 + MAX_SHIFT) <= i16::MAX as usize) };
    let n = acc.len();
    let rows = rows.map(|row| &row[..n]);
    for (j, a) in acc.iter_mut().enumerate() {
        let mut sum = 0_i16;
        for k in 0..BLOCK {
            let v = i16::from(rows[k][j]);
            sum += if SHIFTED { v << shifts[k] } else { v };
        }
        *a += i32::from(sum);
    }
}

/// Sums in independent lanes, which the compiler can vectorize.
fn sum_of_squares(xs: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; 16];
    let (chunks, tail) = xs.as_chunks::<16>();
    for chunk in chunks {
        for (lane, x) in lanes.iter_mut().zip(chunk) {
            *lane += x * x;
        }
    }
    lanes.iter().sum::<f32>() + tail.iter().map(|x| x * x).sum::<f32>()
}

/// Int8 quantization with one scale per column and a power-of-two scale per
/// row: `x[i][j]` is stored as `q[i][j] * 2^(shift[i] - MAX_SHIFT) * col_scale[j]`.
fn quantize_columns(table: &[f32], dim: usize) -> (Vec<i8>, Vec<f32>, Vec<u8>) {
    let dim = dim.max(1);
    let mut col_max = vec![0.0_f32; dim];
    for row in table.chunks_exact(dim) {
        for (m, &v) in col_max.iter_mut().zip(row) {
            *m = m.max(v.abs());
        }
    }
    let unit: Vec<f32> = col_max.iter().map(|&m| m / 127.0).collect();
    let mut data = Vec::with_capacity(table.len());
    let mut shifts = Vec::with_capacity(table.len() / dim);
    for row in table.chunks_exact(dim) {
        let units = |v: f32, u: f32| {
            if u > 0.0 {
                f64::from(v) / f64::from(u)
            } else {
                0.0
            }
        };
        let peak = row
            .iter()
            .zip(&unit)
            .map(|(&v, &u)| units(v, u).abs())
            .fold(0.0, f64::max);
        let mut up = 0;
        while up < MAX_SHIFT && peak * f64::from(1_u32 << (up + 1)) <= 127.0 {
            up += 1;
        }
        let factor = f64::from(1_u32 << up);
        data.extend(
            row.iter()
                .zip(&unit)
                .map(|(&v, &u)| (units(v, u) * factor).round().clamp(-127.0, 127.0) as i8),
        );
        shifts.push((MAX_SHIFT - up) as u8);
    }
    let scale = f32::powi(2.0, -(MAX_SHIFT as i32));
    let col_scales = unit.iter().map(|&u| u * scale).collect();
    (data, col_scales, shifts)
}

pub(crate) fn resolve_model_files<P: AsRef<Path>>(
    repo_or_path: P,
    token: Option<&str>,
    cache_dir: Option<&Path>,
    subfolder: Option<&str>,
    tracker: &'static LoadTracker,
) -> Result<ModelFiles> {
    let clean_sub = sanitize_subfolder(subfolder)?;
    let base = repo_or_path.as_ref();
    if base.exists() {
        let folder = clean_sub
            .as_deref()
            .map(|s| base.join(s))
            .unwrap_or_else(|| base.to_path_buf());
        return match_local_layout(&folder).ok_or_else(|| {
            anyhow!("no valid model layout (config.json, tokenizer.json, model.safetensors) in {folder:?}")
        });
    }
    download_model_files(
        repo_or_path.as_ref().to_string_lossy().as_ref(),
        token,
        cache_dir,
        clean_sub.as_deref(),
        tracker,
    )
}

fn download_model_files(
    repo_id: &str,
    token: Option<&str>,
    cache_dir: Option<&Path>,
    subfolder: Option<&str>,
    tracker: &'static LoadTracker,
) -> Result<ModelFiles> {
    let explicit_token = normalize_token(token)?;
    let cache = match cache_dir {
        Some(path) => Cache::new(path.to_path_buf()),
        None => Cache::default(),
    };
    let prefix = subfolder.map(|s| format!("{s}/")).unwrap_or_default();

    // Fast path: return cached files directly without constructing ApiBuilder/TLS.
    if let Some(files) = match_cached_layout(&cache, repo_id, &prefix) {
        return Ok(files);
    }

    let try_fetch = |override_token: Option<Option<String>>| -> Result<ModelFiles> {
        let mut builder = ApiBuilder::from_cache(cache.clone());
        if let Some(tok_opt) = override_token {
            builder = builder.with_token(tok_opt);
        }
        let api = builder.build().context("hf-hub API init failed")?;
        let repo = api.model(repo_id.to_owned());
        resolve_hub_model_files(&repo, &cache, repo_id, &prefix, tracker)
    };

    let result = if let Some(tok) = explicit_token {
        try_fetch(Some(Some(tok)))
    } else {
        let initial = env_hf_token().map(Some);
        match try_fetch(initial) {
            Err(err) if is_unauthorized(&err) => {
                tracker.begin();
                try_fetch(Some(None))
            }
            other => other,
        }
    };

    result.with_context(|| format!("could not load '{repo_id}' from HF"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKENIZER_JSON: &str = r###"{
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": {
            "type": "BertNormalizer",
            "clean_text": true,
            "handle_chinese_chars": true,
            "strip_accents": true,
            "lowercase": true
        },
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": {"[UNK]": 0, "hello": 1, "world": 2, "foo": 3}
        }
    }"###;

    const EMBEDDINGS: [f32; 8] = [100.0, 100.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

    fn model(normalize: bool) -> StaticModel {
        let tokenizer = FastWordPiece::from_json_bytes(TOKENIZER_JSON.as_bytes()).unwrap();
        StaticModel::from_owned(tokenizer, EMBEDDINGS.to_vec(), 4, 2, normalize).unwrap()
    }

    fn encode(m: &StaticModel, texts: &[&str], max_length: Option<usize>) -> Vec<f32> {
        let sentences: Vec<String> = texts.iter().map(|s| s.to_string()).collect();
        m.encode_flat(&sentences, max_length).unwrap()
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!(
                (a - e).abs() < 1e-5,
                "expected {expected:?}, got {actual:?}"
            );
        }
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        dot / (na * nb)
    }

    fn make_safetensors(entries: &[(&str, &str, Vec<usize>, &[u8])]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for &(name, dtype, ref shape, raw) in entries {
            let start = data.len();
            data.extend_from_slice(raw);
            let end = data.len();
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let mut header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        while !header_bytes.len().is_multiple_of(8) {
            header_bytes.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&data);
        out
    }

    #[test]
    fn metadata_and_mean_pooling() {
        let m = model(false);
        assert_eq!(m.median_token_length(), 5);
        assert_close(&encode(&m, &["hello world"], None), &[2.0, 3.0]);
        assert_close(&encode(&m, &["hello zzz world"], None), &[2.0, 3.0]);
        assert_close(&encode(&m, &[""], None), &[0.0, 0.0]);
    }

    #[test]
    fn normalized_output_and_empty_input() {
        let m = model(true);
        let inv_norm = 1.0 / 5.0_f32.sqrt();
        assert_close(&encode(&m, &["hello"], None), &[inv_norm, 2.0 * inv_norm]);
        assert_close(&encode(&m, &[""], None), &[0.0, 0.0]);
    }

    #[test]
    fn unk_tokens_count_towards_max_length() {
        let m = model(false);
        assert_close(&encode(&m, &["zz foo world"], Some(2)), &[5.0, 6.0]);
        assert_close(&encode(&m, &["zz foo"], Some(1)), &[0.0, 0.0]);
    }

    /// Blocks and the rows left over must add up to what one row at a time does.
    #[test]
    fn block_pooling_matches_one_row_at_a_time() {
        let (rows, cols) = (4, 21);
        let raw: Vec<i8> = (0..rows * cols).map(|i| (i * 37 % 255) as i8).collect();
        let tokenizer = || FastWordPiece::from_json_bytes(TOKENIZER_JSON.as_bytes()).unwrap();
        let floats: Vec<f32> = raw.iter().map(|&v| f32::from(v) / 8.0).collect();
        let float = StaticModel::from_owned(tokenizer(), floats, rows, cols, false).unwrap();
        let int = StaticModel::from_owned_i8(tokenizer(), raw, rows, cols, false).unwrap();
        for m in [&float, &int, &float.clone().quantize_int8()] {
            let one = |id: u32| {
                let mut out = vec![0.0; cols];
                m.pool_into(&[id], &mut Vec::new(), &mut out);
                out
            };
            for len in [1, 7, 8, 9, 16, 29] {
                let ids: Vec<u32> = (0..len).map(|i| i * 7 % 4).collect();
                let mut got = vec![0.0; cols];
                m.pool_into(&ids, &mut Vec::new(), &mut got);
                let mut want = vec![0.0; cols];
                for row in ids.iter().map(|&id| one(id)) {
                    for (w, v) in want.iter_mut().zip(row) {
                        *w += v / len as f32;
                    }
                }
                for (g, w) in got.iter().zip(&want) {
                    assert!((g - w).abs() < 1e-3, "len {len}: {g} != {w}");
                }
            }
        }
    }

    #[test]
    fn batch_output_is_row_major_and_ordered() {
        let m = model(false);
        let flat = encode(&m, &["hello", "world", "foo", "hello world", ""], None);
        assert_close(&flat, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 2.0, 3.0, 0.0, 0.0]);
    }

    #[test]
    fn int8_safetensors_stays_quantized_and_pools_integers() {
        let raw_i8: Vec<u8> = [0_i8, 0, 10, 20, 30, 40, -10, -20]
            .iter()
            .map(|&v| v as u8)
            .collect();
        let model_bytes = make_safetensors(&[("embeddings", "I8", vec![4, 2], &raw_i8)]);
        let config_bytes = br#"{"normalize": false, "max_length": 8192}"#;
        let m =
            StaticModel::from_bytes(TOKENIZER_JSON.as_bytes(), &model_bytes, config_bytes, None)
                .unwrap();
        assert!(m.is_quantized());
        assert_eq!(m.default_max_length(), Some(8192));
        assert_close(&encode(&m, &["hello world"], None), &[20.0, 30.0]);
    }

    #[test]
    fn mmap_from_pretrained_is_zero_copy() {
        let dir = std::env::temp_dir().join(format!("m2v_mmap_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let raw_i8: Vec<u8> = [0_i8, 0, 10, 20, 30, 40, -10, -20]
            .iter()
            .map(|&v| v as u8)
            .collect();
        let model_bytes = make_safetensors(&[("embeddings", "I8", vec![4, 2], &raw_i8)]);
        fs::write(dir.join("tokenizer.json"), TOKENIZER_JSON).unwrap();
        fs::write(dir.join("config.json"), br#"{"normalize": false}"#).unwrap();
        fs::write(dir.join("model.safetensors"), &model_bytes).unwrap();

        let m = StaticModel::from_pretrained(&dir, None, None, None, None).unwrap();
        assert!(matches!(m.embeddings, Embeddings::I8(Backing::Mmap { .. })));
        assert_close(&encode(&m, &["hello world"], None), &[20.0, 30.0]);

        drop(m);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn quantize_int8_preserves_cosine_similarity() {
        let f32_model = model(true);
        let q_model = f32_model.clone().quantize_int8();
        assert!(q_model.is_quantized());
        let a = encode(&f32_model, &["hello world foo"], None);
        let b = encode(&q_model, &["hello world foo"], None);
        assert!(cosine(&a, &b) > 0.999, "cosine dropped: {}", cosine(&a, &b));
    }

    #[test]
    fn integer_pooling_handles_minus_128() {
        let tokenizer = FastWordPiece::from_json_bytes(TOKENIZER_JSON.as_bytes()).unwrap();
        let m = StaticModel::from_owned_i8(tokenizer, vec![-128; 8], 4, 2, false).unwrap();
        let mut dst = vec![0.0_f32; 2];
        let mut acc = Vec::new();
        m.pool_into(&vec![1_u32; 20_000_000], &mut acc, &mut dst);
        assert!((dst[0] + 128.0).abs() < 1e-3 && (dst[1] + 128.0).abs() < 1e-3);
    }

    #[test]
    fn rejects_legacy_f16_and_weights_tensors() {
        let raw = [0_u8; 16];
        let f16_bytes = make_safetensors(&[("embeddings", "F16", vec![4, 2], &raw)]);
        let err = StaticModel::from_bytes(TOKENIZER_JSON.as_bytes(), &f16_bytes, br#"{}"#, None)
            .unwrap_err();
        assert!(err.to_string().contains("legacy float16"), "{err}");

        let raw_f32 = [0_u8; 32];
        let raw_w = [0_u8; 16];
        let weighted = make_safetensors(&[
            ("embeddings", "F32", vec![4, 2], &raw_f32),
            ("weights", "F32", vec![4], &raw_w),
        ]);
        let err2 = StaticModel::from_bytes(TOKENIZER_JSON.as_bytes(), &weighted, br#"{}"#, None)
            .unwrap_err();
        assert!(err2.to_string().contains("legacy model format"), "{err2}");
    }

    #[test]
    fn config_max_length_and_env_token_helpers() {
        let none_cfg: Value = serde_json::from_str(r#"{}"#).unwrap();
        let null_cfg: Value = serde_json::from_str(r#"{"max_length": null}"#).unwrap();
        let num_cfg: Value = serde_json::from_str(r#"{"max_length": 8192}"#).unwrap();
        assert_eq!(
            config_max_length(&none_cfg).unwrap(),
            Some(DEFAULT_MAX_LENGTH)
        );
        assert_eq!(config_max_length(&null_cfg).unwrap(), None);
        assert_eq!(config_max_length(&num_cfg).unwrap(), Some(8192));

        assert_eq!(normalize_env_token(None), None);
        assert_eq!(normalize_env_token(Some("  \n ".to_string())), None);
        assert_eq!(
            normalize_env_token(Some("  hf_abc123 \n".to_string())),
            Some("hf_abc123".to_string())
        );

        let zero_cfg: Value = serde_json::from_str(r#"{"max_length": 0}"#).unwrap();
        let huge_cfg: Value = serde_json::from_str(r#"{"max_length": 3000000000}"#).unwrap();
        assert!(config_max_length(&zero_cfg).is_err());
        assert!(config_max_length(&huge_cfg).is_err());
        assert!(normalize_token(Some("bad\ntoken")).is_err());
        assert_eq!(normalize_token(Some("   ")).unwrap(), None);
        assert_eq!(
            normalize_token(Some(" hf_ok \t")).unwrap(),
            Some("hf_ok".to_string())
        );
    }

    #[test]
    fn validates_rows_and_id_bound_on_load() {
        let raw_zero = [];
        let empty = make_safetensors(&[("embeddings", "F32", vec![0, 2], &raw_zero)]);
        assert!(
            StaticModel::from_bytes(TOKENIZER_JSON.as_bytes(), &empty, br#"{}"#, None).is_err()
        );

        let raw_small = [0_u8; 16];
        let small = make_safetensors(&[("embeddings", "F32", vec![2, 2], &raw_small)]);
        let err =
            StaticModel::from_bytes(TOKENIZER_JSON.as_bytes(), &small, br#"{}"#, None).unwrap_err();
        assert!(err.to_string().contains("token IDs"), "{err}");
    }

    #[test]
    fn sanitize_subfolder_edges() {
        assert_eq!(sanitize_subfolder(None).unwrap(), None);
        assert_eq!(sanitize_subfolder(Some("")).unwrap(), None);
        assert_eq!(sanitize_subfolder(Some("///")).unwrap(), None);
        assert_eq!(
            sanitize_subfolder(Some("/sub/dir/")).unwrap(),
            Some("sub/dir".to_string())
        );
        assert!(sanitize_subfolder(Some("../etc")).is_err());
        assert!(sanitize_subfolder(Some("a\\b")).is_err());
        assert!(sanitize_subfolder(Some("a?b")).is_err());
    }
}

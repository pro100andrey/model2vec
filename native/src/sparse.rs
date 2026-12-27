use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{tensor::Dtype, SafeTensors};
use serde_json::Value;
use std::cell::RefCell;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use crate::model::{self, Backing};
use crate::tokenizer::FastWordPiece;

thread_local! {
    static SPARSE_SCRATCH: RefCell<Scratch> = const { RefCell::new(Scratch::empty()) };
}

/// The pool exponent of a sparse model whose `config.json` does not set one.
pub const DEFAULT_POOL_EXPONENT: f64 = 0.7;

/// Sentences processed per parallel worker task.
const SPARSE_CHUNK: usize = 64;

type SparseChunkPart = (Vec<u32>, Vec<f32>, Vec<usize>);

/// The encoding parameters in the `config.json` of a sparse model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SparseConfig {
    pub max_length: Option<usize>,
    pub k1: f64,
    pub norm_coefficient: f64,
    pub length_exponent: f64,
    pub pool_exponent: f64,
}

impl SparseConfig {
    pub fn from_json(cfg: &Value) -> Result<Self> {
        let number = |key: &str| -> Result<Option<f64>> {
            match cfg.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(value) => value
                    .as_f64()
                    .map(Some)
                    .ok_or_else(|| anyhow!("invalid {key} in config.json: {value}")),
            }
        };
        let required = |key: &str| number(key)?.ok_or_else(|| anyhow!("config.json has no {key}"));
        let config = Self {
            max_length: model::config_max_length(cfg)?,
            k1: required("k1")?,
            norm_coefficient: required("norm_coefficient")?,
            length_exponent: required("length_exponent")?,
            pool_exponent: number("pool_exponent")?.unwrap_or(DEFAULT_POOL_EXPONENT),
        };
        finite("norm_coefficient", config.norm_coefficient)?;
        DocumentParams::new(config.k1, config.length_exponent, config.pool_exponent)?;
        Ok(config)
    }
}

/// Sparse vectors packed as CSR matrix rows.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseRows {
    pub indptr: Vec<u32>,
    pub indices: Vec<u32>,
    pub data: Vec<f32>,
}

/// Sparse static embedding model (such as `minishlab/shimmer` and
/// `minishlab/shimmer-multilingual`) backed by zero-copy `mmap` CSR arrays.
#[derive(Debug, Clone)]
pub struct SparseStaticModel {
    pub tokenizer: FastWordPiece,
    median_token_length: usize,
    unk_token_id: Option<usize>,
    config: SparseConfig,
    indptr: Vec<usize>,
    indices: Backing<u32>,
    data: Backing<f32>,
    diagonal: Vec<f32>,
}

struct DocumentParams {
    k1: f32,
    saturation: f32,
    neg_length_exponent: f32,
    pool_exponent: f32,
}

impl DocumentParams {
    fn new(k1: f64, length_exponent: f64, pool_exponent: f64) -> Result<Self> {
        let k1 = finite("k1", k1)?;
        if k1 < 0.0 {
            bail!("k1 must be non-negative, got {k1}");
        }
        Ok(Self {
            k1,
            saturation: finite("k1", f64::from(k1) + 1.0)?,
            neg_length_exponent: -finite("length_exponent", length_exponent)?,
            pool_exponent: finite("pool_exponent", pool_exponent)?,
        })
    }
}

/// Two-level bitset accumulator draining active columns in strictly ascending order.
struct ColumnSums {
    sums: Vec<f32>,
    words: Vec<u64>,
    blocks: Vec<u64>,
    dirty: bool,
}

impl ColumnSums {
    const fn empty() -> Self {
        Self {
            sums: Vec::new(),
            words: Vec::new(),
            blocks: Vec::new(),
            dirty: false,
        }
    }

    #[cfg(test)]
    fn new(dim: usize) -> Self {
        let words = dim.div_ceil(64);
        Self {
            sums: vec![0.0; dim],
            words: vec![0; words],
            blocks: vec![0; words.div_ceil(64)],
            dirty: false,
        }
    }

    fn prepare(&mut self, dim: usize) {
        if self.sums.len() != dim {
            let words = dim.div_ceil(64);
            self.sums.clear();
            self.sums.resize(dim, 0.0);
            self.words.clear();
            self.words.resize(words, 0);
            self.blocks.clear();
            self.blocks.resize(words.div_ceil(64), 0);
            self.dirty = false;
        } else if self.dirty {
            self.sums.fill(0.0);
            self.words.fill(0);
            self.blocks.fill(0);
            self.dirty = false;
        }
    }

    #[inline]
    fn add(&mut self, column: usize, value: f32) {
        self.dirty = true;
        self.sums[column] += value;
        self.words[column >> 6] |= 1 << (column & 63);
        self.blocks[column >> 12] |= 1 << ((column >> 6) & 63);
    }

    fn drain(&mut self, mut f: impl FnMut(u32, f32)) {
        for (b, block) in self.blocks.iter_mut().enumerate() {
            let mut block_bits = std::mem::take(block);
            while block_bits != 0 {
                let w = (b << 6) | block_bits.trailing_zeros() as usize;
                block_bits &= block_bits - 1;
                let mut bits = std::mem::take(&mut self.words[w]);
                while bits != 0 {
                    let column = (w << 6) | bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    f(column as u32, std::mem::take(&mut self.sums[column]));
                }
            }
        }
        self.dirty = false;
    }
}

struct Scratch {
    tokens: Vec<u32>,
    counts: Vec<(u32, u32)>,
    sums: ColumnSums,
}

impl Scratch {
    const fn empty() -> Self {
        Self {
            tokens: Vec::new(),
            counts: Vec::new(),
            sums: ColumnSums::empty(),
        }
    }

    fn shrink_if_large(&mut self) {
        if self.tokens.capacity() > 16_384 {
            self.tokens.shrink_to(16_384);
        }
        if self.counts.capacity() > 16_384 {
            self.counts.shrink_to(16_384);
        }
    }
}

impl SparseStaticModel {
    pub fn from_pretrained<P: AsRef<Path>>(
        repo_or_path: P,
        token: Option<&str>,
        cache_dir: Option<&Path>,
        subfolder: Option<&str>,
    ) -> Result<Self> {
        let guard = model::SPARSE_LOAD.start_guard();
        let files = model::resolve_model_files(
            repo_or_path,
            token,
            cache_dir,
            subfolder,
            &model::SPARSE_LOAD,
        )?;
        model::SPARSE_LOAD.set_phase(model::PHASE_PARSING);
        let tokenizer_bytes = fs::read(&files.tokenizer).context("failed to read tokenizer.json")?;
        let config_bytes = fs::read(&files.config).context("failed to read config.json")?;
        let model_file = fs::File::open(&files.model).context("failed to open model.safetensors")?;
        // SAFETY: `model.safetensors` is treated as immutable on disk for the
        // lifetime of the read-only mapping stored in `Arc<Mmap>`.
        let mmap =
            Arc::new(unsafe { Mmap::map(&model_file) }.context("failed to mmap model.safetensors")?);
        let loaded =
            Self::from_bytes_inner(&tokenizer_bytes, &mmap[..], &config_bytes, Some(&mmap))?;
        guard.complete();
        Ok(loaded)
    }

    pub fn from_bytes<T, M, C>(tokenizer_bytes: T, model_bytes: M, config_bytes: C) -> Result<Self>
    where
        T: AsRef<[u8]>,
        M: AsRef<[u8]>,
        C: AsRef<[u8]>,
    {
        Self::from_bytes_inner(
            tokenizer_bytes.as_ref(),
            model_bytes.as_ref(),
            config_bytes.as_ref(),
            None,
        )
    }

    fn from_bytes_inner(
        tokenizer_bytes: &[u8],
        model_bytes: &[u8],
        config_bytes: &[u8],
        mmap: Option<&Arc<Mmap>>,
    ) -> Result<Self> {
        let tokenizer = FastWordPiece::from_json_bytes(tokenizer_bytes)?;
        let tensors = SafeTensors::deserialize(model_bytes).context("failed to parse safetensors")?;
        let tensor = |name: &str| {
            tensors.tensor(name).with_context(|| {
                format!("{name} not found in model.safetensors; is this a dense Model2Vec model?")
            })
        };

        let indptr_t = tensor("embeddings.indptr")?;
        let indptr = decode_indices_usize("embeddings.indptr", indptr_t.dtype(), indptr_t.data())?;
        let rows = indptr
            .len()
            .checked_sub(1)
            .ok_or_else(|| anyhow!("indptr must have at least one entry"))?;

        let indices_t = tensor("embeddings.indices")?;
        let indices = match indices_t.dtype() {
            Dtype::I32 => {
                if rows > i32::MAX as usize {
                    bail!("sparse model row count {rows} exceeds i32::MAX");
                }
                let count = indices_t.data().len() / 4;
                model::backing_from_slice::<u32>(mmap, indices_t.data(), count, |raw| {
                    raw.chunks_exact(4)
                        .map(|b| i32::from_le_bytes(b.try_into().unwrap()) as u32)
                        .collect()
                })?
            }
            Dtype::I64 => {
                let values: Option<Vec<u32>> = indices_t
                    .data()
                    .chunks_exact(8)
                    .map(|b| u32::try_from(i64::from_le_bytes(b.try_into().unwrap())).ok())
                    .collect();
                Backing::Owned(
                    values.ok_or_else(|| anyhow!("embeddings.indices has a value out of range"))?,
                )
            }
            other => bail!("unsupported embeddings.indices dtype: {other:?}"),
        };

        let data_t = tensor("embeddings.data")?;
        let data = match data_t.dtype() {
            Dtype::F32 => {
                let count = data_t.data().len() / 4;
                model::backing_from_slice::<f32>(mmap, data_t.data(), count, model::decode_f32)?
            }
            Dtype::F64 => Backing::Owned(
                data_t
                    .data()
                    .chunks_exact(8)
                    .map(|b| f64::from_le_bytes(b.try_into().unwrap()) as f32)
                    .collect(),
            ),
            other => bail!("unsupported embeddings.data dtype: {other:?}"),
        };

        let (_, metadata) =
            SafeTensors::read_metadata(model_bytes).context("failed to parse safetensors")?;
        if let Some(shape) = metadata
            .metadata()
            .as_ref()
            .and_then(|m| m.get("embeddings.shape"))
        {
            let shape: Vec<usize> = serde_json::from_str(shape)
                .with_context(|| format!("invalid embeddings.shape: {shape}"))?;
            if shape != [rows, rows] {
                bail!("embeddings.shape is {shape:?}, but indptr has {rows} rows and the codes must be square");
            }
        }
        let cfg: Value =
            serde_json::from_slice(config_bytes).context("failed to parse config.json")?;
        let config = SparseConfig::from_json(&cfg)?;
        Self::build(tokenizer, config, indptr, indices, data)
    }

    fn build(
        tokenizer: FastWordPiece,
        config: SparseConfig,
        indptr: Vec<usize>,
        indices: Backing<u32>,
        data: Backing<f32>,
    ) -> Result<Self> {
        let rows = indptr.len() - 1;
        if indptr[0] != 0 || indptr.windows(2).any(|w| w[0] > w[1]) {
            bail!("indptr must start at 0 and be non-decreasing");
        }
        if indptr[rows] != indices.len() || indices.len() != data.len() {
            bail!(
                "indptr ends at {}, but there are {} indices and {} values",
                indptr[rows],
                indices.len(),
                data.len()
            );
        }
        // Rejects both out-of-range columns and negative i32 entries (wrapped > i32::MAX).
        if let Some(&index) = indices.iter().find(|&&index| index as usize >= rows) {
            bail!("the codes must be square, but column {index} is out of range for {rows} rows");
        }
        if tokenizer.id_bound() > rows {
            bail!(
                "the tokenizer can produce {} token IDs, but the codes have {rows} rows",
                tokenizer.id_bound()
            );
        }
        if data.iter().any(|value| !value.is_finite() || *value < 0.0) {
            bail!("the codes must be finite and non-negative");
        }
        let diagonal = (0..rows)
            .map(|row| {
                (indptr[row]..indptr[row + 1])
                    .filter(|&k| indices[k] as usize == row)
                    .map(|k| data[k])
                    .sum()
            })
            .collect();
        let median_token_length = tokenizer.median_token_length();
        let unk_token_id = tokenizer.unk_id();
        Ok(Self {
            tokenizer,
            median_token_length,
            unk_token_id,
            config,
            indptr,
            indices,
            data,
            diagonal,
        })
    }

    pub fn dim(&self) -> usize {
        self.diagonal.len()
    }

    pub fn median_token_length(&self) -> usize {
        self.median_token_length
    }

    pub fn config(&self) -> &SparseConfig {
        &self.config
    }

    fn count_tokens(
        &self,
        text: &str,
        max_length: Option<usize>,
        tokens: &mut Vec<u32>,
        counts: &mut Vec<(u32, u32)>,
    ) {
        tokens.clear();
        counts.clear();
        let truncated = max_length
            .map(|max_tok| model::truncate_str(text, max_tok, self.median_token_length))
            .unwrap_or(text);
        self.tokenizer.encode_ids_into(truncated, tokens);
        if let Some(unk) = self.unk_token_id {
            tokens.retain(|&id| id as usize != unk);
        }
        if let Some(max_tok) = max_length {
            tokens.truncate(max_tok);
        }
        tokens.sort_unstable();
        for run in tokens.chunk_by(|a, b| a == b) {
            counts.push((run[0], run.len() as u32));
        }
    }

    fn encode_query_into(
        &self,
        text: &str,
        max_length: Option<usize>,
        norm_coefficient: f32,
        scratch: &mut Scratch,
        out_indices: &mut Vec<u32>,
        out_data: &mut Vec<f32>,
    ) -> Result<()> {
        self.count_tokens(text, max_length, &mut scratch.tokens, &mut scratch.counts);
        for &(id, count) in &scratch.counts {
            let own = self.diagonal[id as usize];
            let weight = if own > 0.0 {
                own.powf(norm_coefficient)
            } else {
                0.0
            };
            let value = (count as f32).sqrt() * weight;
            if !value.is_finite() {
                bail!("sparse query weight overflowed 32-bit float");
            }
            if value > 0.0 {
                out_indices.push(id);
                out_data.push(value);
            }
        }
        Ok(())
    }

    fn encode_document_into(
        &self,
        text: &str,
        max_length: Option<usize>,
        params: &DocumentParams,
        scratch: &mut Scratch,
        out_indices: &mut Vec<u32>,
        out_data: &mut Vec<f32>,
    ) -> Result<()> {
        self.count_tokens(text, max_length, &mut scratch.tokens, &mut scratch.counts);
        let mut length = 0.0_f32;
        for &(id, count) in &scratch.counts {
            let count = count as f32;
            let id = id as usize;
            length += count * self.diagonal[id];
            for k in self.indptr[id]..self.indptr[id + 1] {
                scratch
                    .sums
                    .add(self.indices[k] as usize, count * self.data[k]);
            }
        }
        let length_norm = length.max(1.0).powf(params.neg_length_exponent);
        let mut overflow = false;
        scratch.sums.drain(|column, sum| {
            if sum <= 0.0 {
                return;
            }
            let weight = sum.powf(params.pool_exponent) * length_norm;
            if weight.is_nan() {
                overflow = true;
            } else if weight > 0.0 {
                let value = params.saturation / (1.0 + params.k1 / weight);
                if !value.is_finite() {
                    overflow = true;
                } else if value > 0.0 {
                    out_indices.push(column);
                    out_data.push(value);
                }
            }
        });
        if overflow {
            bail!("sparse document weight overflowed 32-bit float");
        }
        Ok(())
    }

    pub fn encode_query(
        &self,
        sentences: &[String],
        max_length: Option<usize>,
        norm_coefficient: Option<f64>,
    ) -> Result<SparseRows> {
        let nc = finite(
            "norm_coefficient",
            norm_coefficient.unwrap_or(self.config.norm_coefficient),
        )?;
        if sentences.is_empty() {
            return Ok(empty_rows());
        }
        if sentences.len() == 1 {
            return SPARSE_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                let mut indices = Vec::new();
                let mut data = Vec::new();
                let res = self.encode_query_into(
                    &sentences[0],
                    max_length,
                    nc,
                    &mut scratch,
                    &mut indices,
                    &mut data,
                );
                scratch.shrink_if_large();
                res?;
                let nnz =
                    u32::try_from(indices.len()).context("sparse query nnz exceeds u32::MAX")?;
                Ok(SparseRows {
                    indptr: vec![0, nnz],
                    indices,
                    data,
                })
            });
        }

        let threads = rayon::current_num_threads().max(1);
        let chunk_size = sentences.len().div_ceil(threads).clamp(4, SPARSE_CHUNK);
        let parts = sentences
            .par_chunks(chunk_size)
            .map(|chunk| -> Result<SparseChunkPart> {
                SPARSE_SCRATCH.with(|cell| {
                    let mut scratch = cell.borrow_mut();
                    let mut indices = Vec::new();
                    let mut data = Vec::new();
                    let mut lengths = Vec::with_capacity(chunk.len());
                    for text in chunk {
                        let before = indices.len();
                        let res = self.encode_query_into(
                            text,
                            max_length,
                            nc,
                            &mut scratch,
                            &mut indices,
                            &mut data,
                        );
                        if let Err(err) = res {
                            scratch.shrink_if_large();
                            return Err(err);
                        }
                        lengths.push(indices.len() - before);
                    }
                    scratch.shrink_if_large();
                    Ok((indices, data, lengths))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        stitch_rows(parts, sentences.len())
    }

    pub fn encode_document(
        &self,
        sentences: &[String],
        max_length: Option<usize>,
        k1: Option<f64>,
        length_exponent: Option<f64>,
        pool_exponent: Option<f64>,
    ) -> Result<SparseRows> {
        let params = DocumentParams::new(
            k1.unwrap_or(self.config.k1),
            length_exponent.unwrap_or(self.config.length_exponent),
            pool_exponent.unwrap_or(self.config.pool_exponent),
        )?;
        if sentences.is_empty() {
            return Ok(empty_rows());
        }
        let dim = self.dim();
        if sentences.len() == 1 {
            return SPARSE_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                scratch.sums.prepare(dim);
                let mut indices = Vec::new();
                let mut data = Vec::new();
                let res = self.encode_document_into(
                    &sentences[0],
                    max_length,
                    &params,
                    &mut scratch,
                    &mut indices,
                    &mut data,
                );
                scratch.shrink_if_large();
                res?;
                let nnz =
                    u32::try_from(indices.len()).context("sparse document nnz exceeds u32::MAX")?;
                Ok(SparseRows {
                    indptr: vec![0, nnz],
                    indices,
                    data,
                })
            });
        }

        let threads = rayon::current_num_threads().max(1);
        let chunk_size = sentences.len().div_ceil(threads).clamp(4, SPARSE_CHUNK);
        let parts = sentences
            .par_chunks(chunk_size)
            .map(|chunk| -> Result<SparseChunkPart> {
                SPARSE_SCRATCH.with(|cell| {
                    let mut scratch = cell.borrow_mut();
                    scratch.sums.prepare(dim);
                    let mut indices = Vec::new();
                    let mut data = Vec::new();
                    let mut lengths = Vec::with_capacity(chunk.len());
                    for text in chunk {
                        let before = indices.len();
                        let res = self.encode_document_into(
                            text,
                            max_length,
                            &params,
                            &mut scratch,
                            &mut indices,
                            &mut data,
                        );
                        if let Err(err) = res {
                            scratch.shrink_if_large();
                            return Err(err);
                        }
                        lengths.push(indices.len() - before);
                    }
                    scratch.shrink_if_large();
                    Ok((indices, data, lengths))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        stitch_rows(parts, sentences.len())
    }
}

fn empty_rows() -> SparseRows {
    SparseRows {
        indptr: vec![0],
        indices: Vec::new(),
        data: Vec::new(),
    }
}

fn stitch_rows(parts: Vec<SparseChunkPart>, row_count: usize) -> Result<SparseRows> {
    let total_nnz: usize = parts.iter().map(|(idx, _, _)| idx.len()).sum();
    u32::try_from(total_nnz).context("sparse output nnz exceeds u32::MAX")?;

    let mut indptr = Vec::with_capacity(row_count + 1);
    let mut indices = Vec::with_capacity(total_nnz);
    let mut data = Vec::with_capacity(total_nnz);
    let mut offset = 0_u32;
    indptr.push(0);
    for (part_idx, part_data, lengths) in parts {
        indices.extend_from_slice(&part_idx);
        data.extend_from_slice(&part_data);
        for len in lengths {
            offset += len as u32;
            indptr.push(offset);
        }
    }
    Ok(SparseRows {
        indptr,
        indices,
        data,
    })
}

fn decode_indices_usize(name: &str, dtype: Dtype, raw: &[u8]) -> Result<Vec<usize>> {
    let values: Option<Vec<usize>> = match dtype {
        Dtype::I64 => raw
            .chunks_exact(8)
            .map(|b| usize::try_from(i64::from_le_bytes(b.try_into().unwrap())).ok())
            .collect(),
        Dtype::I32 => raw
            .chunks_exact(4)
            .map(|b| usize::try_from(i32::from_le_bytes(b.try_into().unwrap())).ok())
            .collect(),
        other => bail!("unsupported {name} dtype: {other:?}"),
    };
    values.ok_or_else(|| anyhow!("{name} has a value out of range"))
}

fn finite(name: &str, value: f64) -> Result<f32> {
    let value32 = value as f32;
    if !value32.is_finite() {
        bail!("{name} must be finite as a 32-bit float, got {value}");
    }
    Ok(value32)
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

    fn make_sparse_safetensors(
        indptr: &[i64],
        indices: &[i32],
        data: &[f32],
        shape: Option<&str>,
    ) -> Vec<u8> {
        let indptr_raw: Vec<u8> = indptr.iter().flat_map(|v| v.to_le_bytes()).collect();
        let indices_raw: Vec<u8> = indices.iter().flat_map(|v| v.to_le_bytes()).collect();
        let data_raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut header = serde_json::Map::new();
        if let Some(s) = shape {
            header.insert(
                "__metadata__".to_string(),
                serde_json::json!({ "embeddings.shape": s }),
            );
        }
        let mut raw = Vec::new();
        let mut push = |name: &str, dtype: &str, len: usize, bytes: &[u8]| {
            let start = raw.len();
            raw.extend_from_slice(bytes);
            let end = raw.len();
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": [len],
                    "data_offsets": [start, end],
                }),
            );
        };
        push("embeddings.indptr", "I64", indptr.len(), &indptr_raw);
        push("embeddings.indices", "I32", indices.len(), &indices_raw);
        push("embeddings.data", "F32", data.len(), &data_raw);

        let mut header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        while !header_bytes.len().is_multiple_of(8) {
            header_bytes.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + header_bytes.len() + raw.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&raw);
        out
    }

    fn sparse_fixture() -> SparseStaticModel {
        let model_bytes = make_sparse_safetensors(
            &[0, 1, 3, 4, 4],
            &[0, 1, 2, 2],
            &[100.0, 2.0, 0.5, 3.0],
            Some("[4, 4]"),
        );
        let config = br#"{
            "max_length": 2048,
            "k1": 0.2,
            "norm_coefficient": 2.0,
            "length_exponent": 0.4
        }"#;
        SparseStaticModel::from_bytes(TOKENIZER_JSON.as_bytes(), &model_bytes, config).unwrap()
    }

    fn drained(sums: &mut ColumnSums) -> Vec<(u32, f32)> {
        let mut out = Vec::new();
        sums.drain(|column, sum| out.push((column, sum)));
        out
    }

    #[test]
    fn column_sums_drain_in_order_and_reset() {
        let dim = 3 * 4096 + 70;
        let mut sums = ColumnSums::new(dim);
        let columns = [dim - 1, 8192, 4095, 4096, 64, 63, 0, 4096, 63];
        for (i, &column) in columns.iter().enumerate() {
            sums.add(column, i as f32 + 1.0);
        }
        assert_eq!(
            drained(&mut sums),
            vec![
                (0, 7.0),
                (63, 6.0 + 9.0),
                (64, 5.0),
                (4095, 3.0),
                (4096, 4.0 + 8.0),
                (8192, 2.0),
                ((dim - 1) as u32, 1.0),
            ]
        );
        assert!(drained(&mut sums).is_empty());
        assert!(sums.sums.iter().all(|&sum| sum == 0.0));
    }

    #[test]
    fn encode_query_exact_weights_and_unk_removal() {
        let m = sparse_fixture();
        let rows = m
            .encode_query(&["hello zzz hello foo".to_string()], Some(2048), None)
            .unwrap();
        assert_eq!(rows.indptr, vec![0, 1]);
        assert_eq!(rows.indices, vec![1]);
        let expected = (2.0_f32).sqrt() * 2.0_f32.powf(2.0);
        assert!((rows.data[0] - expected).abs() < 1e-5);
    }

    #[test]
    fn encode_document_exact_weights_and_batch_stitching() {
        let m = sparse_fixture();
        let rows = m
            .encode_document(
                &[
                    "hello zzz world".to_string(),
                    "".to_string(),
                    "hello".to_string(),
                ],
                Some(2048),
                None,
                None,
                None,
            )
            .unwrap();
        assert_eq!(rows.indptr, vec![0, 2, 2, 4]);
        assert_eq!(rows.indices, vec![1, 2, 1, 2]);

        let norm0 = 5.0_f32.powf(-0.4);
        let w1 = 2.0_f32.powf(0.7) * norm0;
        let w2 = 3.5_f32.powf(0.7) * norm0;
        let exp1 = 1.2 / (1.0 + 0.2 / w1);
        let exp2 = 1.2 / (1.0 + 0.2 / w2);
        assert!((rows.data[0] - exp1).abs() < 1e-5);
        assert!((rows.data[1] - exp2).abs() < 1e-5);
    }

    #[test]
    fn mmap_sparse_from_pretrained_is_zero_copy() {
        let dir = std::env::temp_dir().join(format!("m2v_sparse_mmap_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let model_bytes = make_sparse_safetensors(
            &[0, 1, 3, 4, 4],
            &[0, 1, 2, 2],
            &[100.0, 2.0, 0.5, 3.0],
            Some("[4, 4]"),
        );
        let config = br#"{"max_length": 2048, "k1": 0.2, "norm_coefficient": 2.0, "length_exponent": 0.4}"#;
        fs::write(dir.join("tokenizer.json"), TOKENIZER_JSON).unwrap();
        fs::write(dir.join("config.json"), config).unwrap();
        fs::write(dir.join("model.safetensors"), &model_bytes).unwrap();

        let m = SparseStaticModel::from_pretrained(&dir, None, None, None).unwrap();
        assert!(matches!(m.indices, Backing::Mmap { .. }));
        assert!(matches!(m.data, Backing::Mmap { .. }));
        drop(m);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_invalid_inputs_and_dense_models() {
        let m = sparse_fixture();
        assert!(m
            .encode_document(&["hello".to_string()], None, Some(-0.1), None, None)
            .is_err());

        let bad_bytes = make_sparse_safetensors(&[0, 1, 1, 1, 1], &[4], &[1.0], None);
        let cfg = br#"{"k1": 0.2, "norm_coefficient": 2.0, "length_exponent": 0.4}"#;
        assert!(SparseStaticModel::from_bytes(TOKENIZER_JSON.as_bytes(), &bad_bytes, cfg).is_err());

        let empty_header = br#"{"embeddings":{"dtype":"F32","shape":[4,2],"data_offsets":[0,32]}}"#;
        let mut padded = empty_header.to_vec();
        while !padded.len().is_multiple_of(8) {
            padded.push(b' ');
        }
        let mut dense = Vec::new();
        dense.extend_from_slice(&(padded.len() as u64).to_le_bytes());
        dense.extend_from_slice(&padded);
        dense.resize(dense.len() + 32, 0);
        let err = SparseStaticModel::from_bytes(TOKENIZER_JSON.as_bytes(), &dense, cfg)
            .unwrap_err();
        assert!(err.to_string().contains("dense Model2Vec"), "{err}");
    }

    #[test]
    fn count_tokens_truncates_after_unk_removal() {
        let m = sparse_fixture();
        let rows = m
            .encode_query(&["zzz hello world".to_string()], Some(1), None)
            .unwrap();
        assert_eq!(rows.indices, vec![1]);
    }

    #[test]
    fn rejects_query_weight_float_overflow() {
        let m = sparse_fixture();
        // `hello` diagonal is 2.0; 2.0^200 overflows f32 to +Infinity.
        let err = m
            .encode_query(&["hello".to_string()], None, Some(200.0))
            .unwrap_err();
        assert!(err.to_string().contains("overflowed"), "{err}");
    }

    #[test]
    fn multi_chunk_batch_matches_single_encoding() {
        let m = sparse_fixture();
        let texts: Vec<String> = (0..150)
            .map(|i| match i % 3 {
                0 => "hello world".to_string(),
                1 => "".to_string(),
                _ => "hello hello world".to_string(),
            })
            .collect();

        let q_batch = m.encode_query(&texts, Some(64), None).unwrap();
        let d_batch = m
            .encode_document(&texts, Some(64), None, None, None)
            .unwrap();
        assert_eq!(q_batch.indptr.len(), texts.len() + 1);
        assert_eq!(d_batch.indptr.len(), texts.len() + 1);

        for (i, text) in texts.iter().enumerate() {
            let qs = m
                .encode_query(std::slice::from_ref(text), Some(64), None)
                .unwrap();
            let ds = m
                .encode_document(std::slice::from_ref(text), Some(64), None, None, None)
                .unwrap();
            let (q0, q1) = (q_batch.indptr[i] as usize, q_batch.indptr[i + 1] as usize);
            let (d0, d1) = (d_batch.indptr[i] as usize, d_batch.indptr[i + 1] as usize);
            assert_eq!(&q_batch.indices[q0..q1], &qs.indices[..]);
            assert_eq!(&q_batch.data[q0..q1], &qs.data[..]);
            assert_eq!(&d_batch.indices[d0..d1], &ds.indices[..]);
            assert_eq!(&d_batch.data[d0..d1], &ds.data[..]);
        }
    }
}

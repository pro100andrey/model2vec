//! Pure-Rust WordPiece tokenizer for Blink and Shimmer models.
//!
//! Replaces the heavy `tokenizers` + C `onig_sys` dependency tree with a
//! streaming zero-`HashMap` JSON loader, double-array byte trie, L1-resident
//! short-piece hash table, compact flat reverse table for `tokenize()`, and
//! lazily initialized BMP Unicode tables (0 ms overhead on ASCII-only workloads
//! and during `loadModel`).

use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Context, Result};
use serde::de::{DeserializeSeed, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::value::RawValue;
use unicode_categories::UnicodeCategories;
use unicode_normalization_alignments::char::canonical_combining_class;
use unicode_normalization_alignments::UnicodeNormalization;

use crate::piece_table::{self, PieceTable, KEY_BYTES};
use crate::trie::{DoubleArrayTrie, NONE};

/// Maximum supported WordPiece token ID.
///
/// Guards the flat reverse-lookup table allocation against OOM aborts on
/// untrusted `tokenizer.json`, keeps IDs positive in `i32` (for the
/// single-byte fast path) and 32-bit `usize`, and never collides with
/// `DoubleArrayTrie::NONE` (`u32::MAX`).
pub(crate) const MAX_TOKEN_ID: u32 = 4_194_303;

thread_local! {
    static NORMALIZED: RefCell<String> = const { RefCell::new(String::new()) };
}

/// The parts of `tokenizer.json` needed for the Blink/Shimmer WordPiece pipeline.
#[derive(Deserialize)]
struct TokenizerJson<'a> {
    #[serde(default)]
    added_tokens: Vec<AddedTokenJson>,
    normalizer: Option<NormalizerJson>,
    pre_tokenizer: Option<PreTokenizerJson>,
    #[serde(borrow)]
    model: ModelJson<'a>,
}

#[derive(Deserialize)]
struct AddedTokenJson {
    content: String,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    normalized: bool,
}

#[derive(Deserialize)]
struct NormalizerJson {
    #[serde(rename = "type")]
    kind: String,
    clean_text: Option<bool>,
    handle_chinese_chars: Option<bool>,
    strip_accents: Option<bool>,
    lowercase: Option<bool>,
}

#[derive(Deserialize)]
struct PreTokenizerJson {
    #[serde(rename = "type")]
    kind: String,
    pretokenizers: Option<Vec<PreTokenizerJson>>,
    length: Option<usize>,
}

#[derive(Deserialize)]
struct ModelJson<'a> {
    #[serde(rename = "type")]
    kind: Option<String>,
    unk_token: Option<String>,
    continuing_subword_prefix: Option<String>,
    max_input_chars_per_word: Option<usize>,
    #[serde(borrow)]
    vocab: Option<&'a RawValue>,
}

/// Streaming vocabulary table: one contiguous UTF-8 byte arena plus entries
/// `(offset, len, id, order)` sorted lexicographically with last-duplicate win.
struct VocabArena {
    arena: Vec<u8>,
    entries: Vec<(u32, u32, u32, u32)>,
}

impl VocabArena {
    fn from_raw(raw: &RawValue) -> Result<Self> {
        let s = raw.get();
        let mut data = VocabArena {
            arena: Vec::with_capacity(s.len() / 2),
            entries: Vec::new(),
        };
        let mut de = serde_json::Deserializer::from_str(s);
        de.deserialize_map(VocabVisitor(&mut data))
            .context("failed to parse tokenizer vocabulary")?;

        let arena = &data.arena;
        data.entries.sort_unstable_by(|a, b| {
            let sa = &arena[a.0 as usize..(a.0 + a.1) as usize];
            let sb = &arena[b.0 as usize..(b.0 + b.1) as usize];
            sa.cmp(sb).then_with(|| b.3.cmp(&a.3))
        });
        data.entries.dedup_by(|a, b| {
            let sa = &arena[a.0 as usize..(a.0 + a.1) as usize];
            let sb = &arena[b.0 as usize..(b.0 + b.1) as usize];
            sa == sb
        });
        Ok(data)
    }

    fn slice(&self, off: u32, len: u32) -> &[u8] {
        &self.arena[off as usize..(off + len) as usize]
    }

    fn get(&self, key: &[u8]) -> Option<u32> {
        let arena = &self.arena;
        self.entries
            .binary_search_by(|e| arena[e.0 as usize..(e.0 + e.1) as usize].cmp(key))
            .ok()
            .map(|idx| self.entries[idx].2)
    }
}

struct PushStr<'a>(&'a mut Vec<u8>);

impl<'de> DeserializeSeed<'de> for PushStr<'_> {
    type Value = (u32, u32);

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        struct StrVisitor<'a>(&'a mut Vec<u8>);

        impl serde::de::Visitor<'_> for StrVisitor<'_> {
            type Value = (u32, u32);

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a vocabulary token string")
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                let off = u32::try_from(self.0.len()).map_err(E::custom)?;
                let len = u32::try_from(v.len()).map_err(E::custom)?;
                self.0.extend_from_slice(v.as_bytes());
                Ok((off, len))
            }
        }

        deserializer.deserialize_str(StrVisitor(self.0))
    }
}

struct VocabVisitor<'a>(&'a mut VocabArena);

impl<'de> Visitor<'de> for VocabVisitor<'_> {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a JSON object mapping token strings to integer IDs")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<(), A::Error> {
        let mut order = 0_u32;
        while let Some((off, len)) = map.next_key_seed(PushStr(&mut self.0.arena))? {
            let id: u32 = map.next_value()?;
            if id > MAX_TOKEN_ID {
                return Err(serde::de::Error::custom(format!(
                    "vocabulary token ID {id} exceeds maximum supported {MAX_TOKEN_ID}"
                )));
            }
            self.0.entries.push((off, len, id, order));
            order = order.wrapping_add(1);
        }
        Ok(())
    }
}

/// Pure-Rust, IDs-only-first WordPiece tokenizer with a flat reverse table for
/// `tokenize()`.
#[derive(Debug, Clone)]
pub struct FastWordPiece {
    vocab: DoubleArrayTrie,
    continuation: u32,
    first: PieceTable,
    cont: PieceTable,
    byte_class: [u8; 256],
    fast_limit: usize,
    single_byte: [i32; 128],
    unk_id: Option<u32>,
    max_input_chars_per_word: usize,
    norm: BertFlags,
    fixed_length: Option<usize>,
    added_tokens: DoubleArrayTrie,
    added_token_first_bytes: [bool; 256],
    norm_added_tokens: DoubleArrayTrie,
    norm_added_first_bytes: [bool; 256],
    has_norm_added: bool,
    rev_offsets: Box<[u32]>,
    rev_bytes: Box<[u8]>,
    id_bound: usize,
    median_token_length: usize,
}

impl FastWordPiece {
    /// Parses `tokenizer.json` directly into [`FastWordPiece`] with zero
    /// `HashMap` allocations and no `tokenizers` crate.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let json: TokenizerJson =
            serde_json::from_slice(bytes).context("failed to parse tokenizer.json")?;
        let model = json.model;
        let kind = model.kind.as_deref().unwrap_or("<missing>");
        if kind != "WordPiece" {
            bail!(
                "unsupported legacy tokenizer model '{kind}' (only WordPiece Blink/Shimmer models are supported)"
            );
        }

        let pre_tok = json
            .pre_tokenizer
            .ok_or_else(|| anyhow!("tokenizer.json is missing pre_tokenizer"))?;
        let fixed_length = fixed_length_from_json(&pre_tok).ok_or_else(|| {
            anyhow!(
                "unsupported pre_tokenizer '{}' (expected BertPreTokenizer or BertPreTokenizer + FixedLength)",
                pre_tok.kind
            )
        })?;

        let norm = json
            .normalizer
            .ok_or_else(|| anyhow!("tokenizer.json is missing normalizer"))?;
        if norm.kind != "BertNormalizer" {
            bail!(
                "unsupported normalizer '{}' (expected BertNormalizer)",
                norm.kind
            );
        }
        let lowercase = norm
            .lowercase
            .ok_or_else(|| anyhow!("BertNormalizer is missing lowercase"))?;
        let clean_text = norm
            .clean_text
            .ok_or_else(|| anyhow!("BertNormalizer is missing clean_text"))?;
        let handle_chinese_chars = norm
            .handle_chinese_chars
            .ok_or_else(|| anyhow!("BertNormalizer is missing handle_chinese_chars"))?;
        let strip_accents = norm.strip_accents.unwrap_or(lowercase);
        let bert_flags = BertFlags {
            clean_text,
            handle_chinese_chars,
            strip_accents,
            lowercase,
        };

        let raw_vocab = model
            .vocab
            .ok_or_else(|| anyhow!("WordPiece model is missing vocab"))?;
        let mut vocab = VocabArena::from_raw(raw_vocab)?;
        let unk_token = model
            .unk_token
            .ok_or_else(|| anyhow!("WordPiece model is missing unk_token"))?;
        let unk_id = vocab
            .get(unk_token.as_bytes())
            .ok_or_else(|| anyhow!("unk_token '{unk_token}' not found in vocab"))?;
        let continuing_subword_prefix = model
            .continuing_subword_prefix
            .ok_or_else(|| anyhow!("WordPiece model is missing continuing_subword_prefix"))?;
        let max_input_chars_per_word = model
            .max_input_chars_per_word
            .ok_or_else(|| anyhow!("WordPiece model is missing max_input_chars_per_word"))?;

        // Added tokens follow Hugging Face `AddedVocabulary::add_tokens` ID rules:
        // empty tokens are skipped, duplicates are ignored in order, and new IDs
        // count up from `vocab_size` without jumping over sparse base vocab IDs.
        let vocab_size =
            u32::try_from(vocab.entries.len()).context("vocabulary size exceeds u32::MAX")?;
        let mut next_id = vocab_size;
        let mut used_ids: Option<HashSet<u32>> = None;
        let mut added_entries: Vec<(u32, u32, u32)> = Vec::with_capacity(json.added_tokens.len());
        let mut raw_added_entries: Vec<(u32, u32, u32)> = Vec::new();
        let mut norm_added_entries: Vec<(Vec<u8>, u32)> = Vec::new();
        let mut seen_added: HashSet<Vec<u8>> = HashSet::with_capacity(json.added_tokens.len());
        let mut norm_buf = String::new();

        for t in json.added_tokens {
            if t.content.is_empty() {
                continue;
            }
            if t.single_word || t.lstrip || t.rstrip {
                bail!(
                    "unsupported added_token flags on {:?} (single_word/lstrip/rstrip are not supported)",
                    t.content
                );
            }
            let content_bytes = t.content.as_bytes();
            if !seen_added.insert(content_bytes.to_vec()) {
                continue;
            }
            let (off, len) = match vocab.entries.binary_search_by(|e| {
                vocab.arena[e.0 as usize..(e.0 + e.1) as usize].cmp(content_bytes)
            }) {
                Ok(idx) => {
                    let e = vocab.entries[idx];
                    (e.0, e.1)
                }
                Err(_) => {
                    let off = u32::try_from(vocab.arena.len())
                        .context("tokenizer arena exceeds u32::MAX")?;
                    let len = u32::try_from(content_bytes.len())
                        .context("added token exceeds u32::MAX")?;
                    vocab.arena.extend_from_slice(content_bytes);
                    (off, len)
                }
            };
            let id = match vocab.get(content_bytes) {
                Some(id) => id,
                None => {
                    let used = used_ids
                        .get_or_insert_with(|| vocab.entries.iter().map(|e| e.2).collect());
                    while used.contains(&next_id) {
                        next_id = next_id
                            .checked_add(1)
                            .ok_or_else(|| anyhow!("added token id overflow"))?;
                    }
                    let assigned = next_id;
                    used.insert(assigned);
                    next_id = next_id
                        .checked_add(1)
                        .ok_or_else(|| anyhow!("added token id overflow"))?;
                    assigned
                }
            };
            if id > MAX_TOKEN_ID {
                bail!(
                    "added_token {:?} ID {id} exceeds maximum supported {MAX_TOKEN_ID}",
                    t.content
                );
            }
            added_entries.push((off, len, id));
            if t.normalized {
                norm_buf.clear();
                bert_flags.normalize_full(&t.content, &mut norm_buf);
                if !norm_buf.is_empty() {
                    norm_added_entries.push((norm_buf.as_bytes().to_vec(), id));
                }
            } else {
                raw_added_entries.push((off, len, id));
            }
        }
        drop(seen_added);

        let id_bound = vocab
            .entries
            .iter()
            .map(|e| e.2)
            .chain(added_entries.iter().map(|e| e.2))
            .max()
            .map_or(0, |id| id as usize + 1);

        // Compute median token char length over unique vocab + new added tokens.
        let mut lens = Vec::with_capacity(vocab.entries.len() + added_entries.len());
        for &(off, len, _, _) in &vocab.entries {
            let s = std::str::from_utf8(vocab.slice(off, len)).unwrap_or_default();
            lens.push(s.chars().count());
        }
        for &(off, len, _) in &added_entries {
            let bytes = vocab.slice(off, len);
            if vocab.get(bytes).is_none() {
                let s = std::str::from_utf8(bytes).unwrap_or_default();
                lens.push(s.chars().count());
            }
        }
        let median_token_length = median_from_lengths(&mut lens);
        drop(lens);

        // Build compact flat reverse lookup table (`id -> &str`).
        let mut rev_src = vec![(0_u32, 0_u32, false); id_bound];
        for &(off, len, id, _) in &vocab.entries {
            if let Some(slot) = rev_src.get_mut(id as usize) {
                if !slot.2 {
                    *slot = (off, len, true);
                }
            }
        }
        for &(off, len, id) in &added_entries {
            if let Some(slot) = rev_src.get_mut(id as usize) {
                *slot = (off, len, true);
            }
        }
        let total_rev_bytes: usize = rev_src
            .iter()
            .filter(|(_, _, present)| *present)
            .map(|(_, len, _)| *len as usize)
            .sum();
        let mut rev_offsets = Vec::with_capacity(id_bound + 1);
        let mut rev_bytes = Vec::with_capacity(total_rev_bytes);
        rev_offsets.push(0);
        for (off, len, present) in rev_src {
            if present {
                rev_bytes.extend_from_slice(vocab.slice(off, len));
            }
            rev_offsets.push(rev_bytes.len() as u32);
        }

        let mut added_token_first_bytes = [false; 256];
        for &(off, len, _) in &raw_added_entries {
            if len > 0 {
                added_token_first_bytes[vocab.arena[off as usize] as usize] = true;
            }
        }
        let added_trie = DoubleArrayTrie::build(
            raw_added_entries
                .iter()
                .map(|&(off, len, id)| (vocab.slice(off, len), id))
                .collect(),
        );

        let has_norm_added = !norm_added_entries.is_empty();
        let mut norm_added_first_bytes = [false; 256];
        for (bytes, _) in &norm_added_entries {
            if let Some(&first) = bytes.first() {
                norm_added_first_bytes[first as usize] = true;
            }
        }
        let norm_added_trie = DoubleArrayTrie::build(
            norm_added_entries
                .iter()
                .map(|(bytes, id)| (bytes.as_slice(), *id))
                .collect(),
        );

        let mut single_byte = [-1_i32; 128];
        for (b, slot) in single_byte.iter_mut().enumerate() {
            let byte = [b as u8];
            if let Some(id) = vocab.get(&byte) {
                *slot = id as i32;
            }
        }

        let prefix_bytes = continuing_subword_prefix.as_bytes();
        let first = PieceTable::build(
            vocab
                .entries
                .iter()
                .map(|&(off, len, id, _)| (vocab.slice(off, len), id)),
        );
        let cont_pieces = PieceTable::build(vocab.entries.iter().filter_map(|&(off, len, id, _)| {
            vocab
                .slice(off, len)
                .strip_prefix(prefix_bytes)
                .map(|rest| (rest, id))
        }));
        let vocab_trie = DoubleArrayTrie::build(
            vocab
                .entries
                .iter()
                .map(|&(off, len, id, _)| (vocab.slice(off, len), id))
                .collect(),
        );
        let continuation = vocab_trie.walk(prefix_bytes);
        let cont = if continuation == NONE {
            PieceTable::build([])
        } else {
            cont_pieces
        };

        let mut byte_class = [GENERAL; 256];
        for (b, class) in byte_class.iter_mut().enumerate().take(0x80) {
            let b = b as u8;
            if !(clean_text && (b < 0x20 || b == 0x7f) && !matches!(b, b'\t' | b'\n' | b'\r')) {
                *class = ascii_class(b);
            }
        }
        let fast_limit = KEY_BYTES
            .min(max_input_chars_per_word)
            .min(fixed_length.unwrap_or(usize::MAX));

        Ok(FastWordPiece {
            vocab: vocab_trie,
            continuation,
            first,
            cont,
            byte_class,
            fast_limit,
            single_byte,
            unk_id: Some(unk_id),
            max_input_chars_per_word,
            norm: bert_flags,
            fixed_length,
            added_tokens: added_trie,
            added_token_first_bytes,
            norm_added_tokens: norm_added_trie,
            norm_added_first_bytes,
            has_norm_added,
            rev_offsets: rev_offsets.into_boxed_slice(),
            rev_bytes: rev_bytes.into_boxed_slice(),
            id_bound,
            median_token_length,
        })
    }

    pub fn id_bound(&self) -> usize {
        self.id_bound
    }

    pub fn unk_id(&self) -> Option<usize> {
        self.unk_id.map(|id| id as usize)
    }

    pub fn median_token_length(&self) -> usize {
        self.median_token_length
    }

    pub fn id_to_token(&self, id: u32) -> &str {
        let idx = id as usize;
        if idx + 1 >= self.rev_offsets.len() {
            return "";
        }
        let start = self.rev_offsets[idx] as usize;
        let end = self.rev_offsets[idx + 1] as usize;
        std::str::from_utf8(&self.rev_bytes[start..end]).unwrap_or("")
    }

    /// Tokenizes `text` into borrowed vocabulary strings (including unk tokens).
    pub fn tokenize_strings(&self, text: &str) -> Vec<&str> {
        let mut ids = Vec::new();
        self.encode_ids_into(text, &mut ids);
        ids.into_iter().map(|id| self.id_to_token(id)).collect()
    }

    /// Appends token IDs for `text` into `out`.
    pub fn encode_ids_into(&self, text: &str, out: &mut Vec<u32>) {
        NORMALIZED.with(|cell| {
            let mut scratch = cell.borrow_mut();
            self.encode_ids_with(text, out, &mut scratch);
            if scratch.capacity() > 64 * 1024 {
                scratch.shrink_to(64 * 1024);
            }
        });
    }

    fn encode_ids_with(&self, text: &str, out: &mut Vec<u32>, scratch: &mut String) {
        let bytes = text.as_bytes();
        let mut start = 0;
        let mut i = 0;
        while i < text.len() {
            let hit = self.added_token_first_bytes[bytes[i] as usize]
                .then(|| self.added_tokens.longest_prefix(0, &bytes[i..]))
                .flatten();
            match hit {
                Some((id, len)) => {
                    self.encode_span(&text[start..i], out, scratch);
                    out.push(id);
                    i += len;
                    start = i;
                }
                None => i += text[i..].chars().next().map_or(1, char::len_utf8),
            }
        }
        self.encode_span(&text[start..], out, scratch);
    }

    fn encode_span(&self, span: &str, out: &mut Vec<u32>, normalized: &mut String) {
        if span.is_empty() {
            return;
        }
        if self.has_norm_added {
            normalized.clear();
            self.norm.normalize_full(span, normalized);
            let bytes = normalized.as_bytes();
            let mut start = 0;
            let mut i = 0;
            while i < normalized.len() {
                let hit = self.norm_added_first_bytes[bytes[i] as usize]
                    .then(|| self.norm_added_tokens.longest_prefix(0, &bytes[i..]))
                    .flatten();
                match hit {
                    Some((id, len)) => {
                        self.encode_normalized(&normalized[start..i], out);
                        out.push(id);
                        i += len;
                        start = i;
                    }
                    None => i += normalized[i..].chars().next().map_or(1, char::len_utf8),
                }
            }
            self.encode_normalized(&normalized[start..], out);
            return;
        }
        let mut rest = span;
        while let Some(general) = self.encode_ascii(rest, out, normalized) {
            normalized.clear();
            let cut = self.normalize_mixed(general, normalized, true);
            self.encode_normalized(normalized, out);
            rest = &general[cut..];
        }
    }

    fn encode_normalized(&self, normalized: &str, out: &mut Vec<u32>) {
        match self.fixed_length {
            None => pre_tokenize(normalized, |word| self.word_to_ids(word, out)),
            Some(n) => pre_tokenize(normalized, |word| self.chunks_to_ids(word, n, out)),
        }
    }

    fn encode_ascii<'s>(
        &self,
        span: &'s str,
        out: &mut Vec<u32>,
        scratch: &mut String,
    ) -> Option<&'s str> {
        let bytes = span.as_bytes();
        let lowercase = self.norm.lowercase;
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            match self.byte_class[b as usize] {
                SPACE => {
                    i += 1;
                    continue;
                }
                PUNCT => {
                    self.word_to_ids(&span[i..i + 1], out);
                    i += 1;
                    continue;
                }
                WORD => {}
                _ => match self.encode_word(span, i, out, scratch) {
                    Some(next) => {
                        i = next;
                        continue;
                    }
                    None => return Some(&span[i..]),
                },
            }

            let raw = piece_table::load(bytes, i);
            let (mut n, lowered) = piece_table::scan_alnum(raw);
            let mut lo = if lowercase { lowered } else { raw };
            let mut hi = 0;
            if n == 8 {
                let raw = piece_table::load(bytes, i + 8);
                let (m, lowered) = piece_table::scan_alnum(raw);
                hi = if lowercase { lowered } else { raw } & piece_table::low_bytes(m);
                n += m;
            } else {
                lo &= piece_table::low_bytes(n);
            }

            let end = i + n;
            let whole =
                end == bytes.len() || matches!(self.byte_class[bytes[end] as usize], SPACE | PUNCT);
            if whole && n <= self.fast_limit {
                match self.first.get(lo, hi, n) {
                    Some(id) => out.push(id),
                    None => self.split_key(lo, hi, n, out),
                }
                i = end;
                continue;
            }

            match self.encode_word(span, i, out, scratch) {
                Some(next) => i = next,
                None => return Some(&span[i..]),
            }
        }
        None
    }

    fn encode_word(
        &self,
        span: &str,
        start: usize,
        out: &mut Vec<u32>,
        word: &mut String,
    ) -> Option<usize> {
        let bytes = span.as_bytes();
        word.clear();
        let mut j = start;
        while j < bytes.len() {
            let b = bytes[j];
            let (kind, size, normalized): (u8, usize, &str) = if b < 0x80 {
                match self.byte_class[b as usize] {
                    WORD => {
                        word.push(if self.norm.lowercase {
                            b.to_ascii_lowercase()
                        } else {
                            b
                        } as char);
                        j += 1;
                        continue;
                    }
                    GENERAL => return None,
                    kind => (kind, 1, &span[j..j + 1]),
                }
            } else if b < 0xE0 {
                let cp = (((b & 0x1F) as usize) << 6) | (bytes[j + 1] & 0x3F) as usize;
                let m = &self.norm.char_map()[cp];
                (m.kind, 2, m.as_str())
            } else if b < 0xF0 {
                let cp = (((b & 0x0F) as usize) << 12)
                    | (((bytes[j + 1] & 0x3F) as usize) << 6)
                    | (bytes[j + 2] & 0x3F) as usize;
                let m = &self.norm.char_map()[cp];
                (m.kind, 3, m.as_str())
            } else {
                return None;
            };
            match kind {
                WORD => {
                    word.push_str(normalized);
                    j += size;
                }
                GENERAL => return None,
                _ if j > start => break,
                SPACE => return Some(j + size),
                _ => {
                    self.word_to_ids(normalized, out);
                    return Some(j + size);
                }
            }
        }
        if !word.is_empty() {
            match self.fixed_length {
                None => self.word_to_ids(word, out),
                Some(k) => self.chunks_to_ids(word, k, out),
            }
        }
        Some(j)
    }

    fn split_key(&self, mut lo: u64, mut hi: u64, mut n: usize, out: &mut Vec<u32>) {
        let mark = out.len();
        let mut table = &self.first;
        let mut len = n - 1;
        while n > 0 {
            let found = (1..=len)
                .rev()
                .find_map(|l| table.get_prefix(lo, hi, l).map(|id| (id, l)));
            let Some((id, l)) = found else {
                out.truncate(mark);
                self.push_unk(out);
                return;
            };
            out.push(id);
            (lo, hi) = piece_table::shift_out(lo, hi, l);
            n -= l;
            len = n;
            table = &self.cont;
        }
    }

    fn chunks_to_ids(&self, mut word: &str, n: usize, out: &mut Vec<u32>) {
        while word.len() > n {
            let Some((end, _)) = word.char_indices().nth(n) else {
                break;
            };
            self.word_to_ids(&word[..end], out);
            word = &word[end..];
        }
        self.word_to_ids(word, out);
    }

    fn push_unk(&self, out: &mut Vec<u32>) {
        if let Some(u) = self.unk_id {
            out.push(u);
        }
    }

    fn word_to_ids(&self, word: &str, out: &mut Vec<u32>) {
        if word.len() > self.max_input_chars_per_word
            && word.chars().count() > self.max_input_chars_per_word
        {
            self.push_unk(out);
            return;
        }

        let bytes = word.as_bytes();
        if bytes.len() == 1 {
            let id = self.single_byte[bytes[0] as usize];
            if id >= 0 {
                out.push(id as u32);
            } else {
                self.push_unk(out);
            }
            return;
        }

        let mark = out.len();
        let mut start = 0;
        while start < bytes.len() {
            let node = if start == 0 { 0 } else { self.continuation };
            let found = if node == NONE {
                None
            } else {
                self.vocab.longest_prefix(node, &bytes[start..])
            };
            match found {
                Some((id, len)) => {
                    out.push(id);
                    start += len;
                }
                None => {
                    out.truncate(mark);
                    self.push_unk(out);
                    return;
                }
            }
        }
    }

    fn normalize_mixed(&self, input: &str, out: &mut String, resume: bool) -> usize {
        out.reserve(input.len());
        let bytes = input.as_bytes();
        let mut start = 0;
        while start < bytes.len() {
            let plain = is_plain_ascii(bytes[start]);
            let end = bytes[start..]
                .iter()
                .position(|&b| is_plain_ascii(b) != plain)
                .map_or(bytes.len(), |n| start + n);
            let run = &input[start..end];
            if plain {
                if resume && (end - start > MIN_ASCII_RUN || end == bytes.len()) {
                    let cut = run
                        .bytes()
                        .position(|b| self.byte_class[b as usize] == SPACE)
                        .map(|p| start + p + 1)
                        .filter(|&r| r < end && (end - r >= MIN_ASCII_RUN || end == bytes.len()));
                    if let Some(r) = cut {
                        self.norm.normalize_ascii(&input[start..r], out);
                        return r;
                    }
                }
                self.norm.normalize_ascii(run, out);
            } else {
                self.norm.normalize_unicode(run, out);
            }
            start = end;
        }
        bytes.len()
    }
}

fn median_from_lengths(lens: &mut [usize]) -> usize {
    lens.sort_unstable();
    let mid = lens.len() / 2;
    match lens.len() {
        0 => 1,
        n if n % 2 == 1 => lens[mid].max(1),
        _ => ((lens[mid - 1] + lens[mid]) / 2).max(1),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BertFlags {
    clean_text: bool,
    handle_chinese_chars: bool,
    strip_accents: bool,
    lowercase: bool,
}

impl BertFlags {
    fn normalize_full(&self, input: &str, out: &mut String) {
        out.reserve(input.len());
        let bytes = input.as_bytes();
        let mut start = 0;
        while start < bytes.len() {
            let plain = is_plain_ascii(bytes[start]);
            let end = bytes[start..]
                .iter()
                .position(|&b| is_plain_ascii(b) != plain)
                .map_or(bytes.len(), |n| start + n);
            let run = &input[start..end];
            if plain {
                self.normalize_ascii(run, out);
            } else {
                self.normalize_unicode(run, out);
            }
            start = end;
        }
    }

    fn normalize_unicode(&self, input: &str, out: &mut String) {
        let classes = self.char_classes();
        let mut rest = input;
        while let Some(first) = rest.chars().next() {
            let class = classes.get(first as usize).copied().unwrap_or(OTHER);
            let end = rest
                .char_indices()
                .find(|&(_, c)| classes.get(c as usize).copied().unwrap_or(OTHER) != class)
                .map_or(rest.len(), |(i, _)| i);
            let (run, tail) = rest.split_at(end);
            match class {
                UNCHANGED => out.push_str(run),
                PADDED => {
                    out.reserve(run.len() * 3);
                    for c in run.chars() {
                        out.push(' ');
                        out.push(c);
                        out.push(' ');
                    }
                }
                _ => self.normalize_other(run, out),
            }
            rest = tail;
        }
    }

    fn normalize_ascii(&self, input: &str, out: &mut String) {
        out.reserve(input.len());
        for &orig in input.as_bytes() {
            let mut b = orig;
            if self.clean_text {
                match b {
                    b'\t' | b'\n' | b'\r' => b = b' ',
                    0..=0x1f | 0x7f => continue,
                    _ => {}
                }
            }
            if self.lowercase && b.is_ascii_uppercase() {
                b += b'a' - b'A';
            }
            out.push(b as char);
        }
    }

    fn stage(&self, c: char) -> [Option<char>; 3] {
        if self.clean_text {
            if c == '\0' || c == '\u{fffd}' || is_control(c) {
                return [None; 3];
            }
            if is_whitespace(c) {
                return [Some(' '), None, None];
            }
        }
        if self.handle_chinese_chars && is_chinese_char(c) {
            return [Some(' '), Some(c), Some(' ')];
        }
        [Some(c), None, None]
    }

    fn normalize_other(&self, input: &str, out: &mut String) {
        let staged = input.chars().flat_map(|c| self.stage(c).into_iter().flatten());
        if self.strip_accents {
            for (c, _) in staged.nfd() {
                if c.is_mark_nonspacing() {
                    continue;
                }
                if self.lowercase {
                    out.extend(c.to_lowercase());
                } else {
                    out.push(c);
                }
            }
        } else if self.lowercase {
            out.extend(staged.flat_map(char::to_lowercase));
        } else {
            out.extend(staged);
        }
    }

    fn char_map(self) -> &'static [Mapped] {
        static TABLES: [OnceLock<Box<[Mapped]>>; 16] = [const { OnceLock::new() }; 16];
        TABLES[self.index()].get_or_init(|| (0..0x10000).map(|cp| self.map_char(cp)).collect())
    }

    fn map_char(self, cp: u32) -> Mapped {
        let Some(c) = char::from_u32(cp) else {
            return Mapped::GENERAL;
        };
        if cp < 0x80 {
            return Mapped::GENERAL;
        }
        if self.strip_accents
            && (canonical_combining_class(c) != 0
                || std::iter::once(c)
                    .nfd()
                    .next()
                    .is_some_and(|(d, _)| canonical_combining_class(d) != 0))
        {
            return Mapped::GENERAL;
        }
        let mut buf = [0; 4];
        let mut normalized = String::new();
        self.normalize_other(c.encode_utf8(&mut buf), &mut normalized);
        let kinds: Vec<u8> = normalized.chars().map(char_class).collect();
        let (kind, normalized) = match kinds.as_slice() {
            k if k.iter().all(|&k| k == WORD) => (WORD, normalized.as_str()),
            k if k.iter().all(|&k| k == SPACE) => (SPACE, normalized.as_str()),
            [PUNCT] => (PUNCT, normalized.as_str()),
            [SPACE, WORD, SPACE] => (PUNCT, normalized.trim_matches(' ')),
            _ => return Mapped::GENERAL,
        };
        if kind == PUNCT && normalized.chars().count() != 1 {
            return Mapped::GENERAL;
        }
        Mapped::new(kind, normalized).unwrap_or(Mapped::GENERAL)
    }

    fn index(self) -> usize {
        self.clean_text as usize
            | (self.handle_chinese_chars as usize) << 1
            | (self.strip_accents as usize) << 2
            | (self.lowercase as usize) << 3
    }

    fn char_classes(self) -> &'static [u8] {
        static TABLES: [OnceLock<Box<[u8]>>; 16] = [const { OnceLock::new() }; 16];
        TABLES[self.index()].get_or_init(|| (0..0x10000).map(|cp| self.classify(cp)).collect())
    }

    fn classify(self, cp: u32) -> u8 {
        let Some(c) = char::from_u32(cp) else {
            return OTHER;
        };
        if self.strip_accents
            && (canonical_combining_class(c) != 0
                || std::iter::once(c)
                    .nfd()
                    .map(|(c, _)| c)
                    .ne(std::iter::once(c)))
        {
            return OTHER;
        }
        let mut buf = [0; 4];
        let mut out = String::new();
        self.normalize_other(c.encode_utf8(&mut buf), &mut out);
        let mut chars = out.chars();
        match (chars.next(), chars.next(), chars.next(), chars.next()) {
            (Some(a), None, _, _) if a == c => UNCHANGED,
            (Some(' '), Some(b), Some(' '), None) if b == c => PADDED,
            _ => OTHER,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Mapped {
    kind: u8,
    len: u8,
    bytes: [u8; MAPPED_BYTES],
}

const MAPPED_BYTES: usize = 12;

impl Mapped {
    const GENERAL: Mapped = Mapped {
        kind: GENERAL,
        len: 0,
        bytes: [0; MAPPED_BYTES],
    };

    fn new(kind: u8, normalized: &str) -> Option<Mapped> {
        let mut bytes = [0; MAPPED_BYTES];
        bytes
            .get_mut(..normalized.len())?
            .copy_from_slice(normalized.as_bytes());
        Some(Mapped {
            kind,
            len: normalized.len() as u8,
            bytes,
        })
    }

    fn as_str(&self) -> &str {
        std::str::from_utf8(&self.bytes[..self.len as usize]).unwrap_or_default()
    }
}

const UNCHANGED: u8 = 1;
const PADDED: u8 = 2;
const OTHER: u8 = 0;

fn fixed_length_from_json(p: &PreTokenizerJson) -> Option<Option<usize>> {
    match (p.kind.as_str(), p.pretokenizers.as_deref()) {
        ("BertPreTokenizer", _) => Some(None),
        ("Sequence", Some([bert])) if bert.kind == "BertPreTokenizer" => Some(None),
        ("Sequence", Some([bert, fixed]))
            if bert.kind == "BertPreTokenizer" && fixed.kind == "FixedLength" =>
        {
            match fixed.length.unwrap_or(5) {
                0 => None,
                n => Some(Some(n)),
            }
        }
        _ => None,
    }
}

const WORD: u8 = 0;
const SPACE: u8 = 1;
const PUNCT: u8 = 2;
const GENERAL: u8 = 3;
const MIN_ASCII_RUN: usize = 32;

fn ascii_class(b: u8) -> u8 {
    match b {
        b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r' => SPACE,
        b'!'..=b'/' | b':'..=b'@' | b'['..=b'`' | b'{'..=b'~' => PUNCT,
        _ => WORD,
    }
}

fn char_class(c: char) -> u8 {
    if c.is_whitespace() {
        1
    } else if c.is_ascii_punctuation() || c.is_punctuation() {
        2
    } else {
        0
    }
}

fn pre_tokenizer_classes() -> &'static [u8] {
    static TABLE: OnceLock<Box<[u8]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..0x10000)
            .map(|cp| char::from_u32(cp).map_or(0, char_class))
            .collect()
    })
}

fn pre_tokenize<'a>(s: &'a str, mut emit: impl FnMut(&'a str)) {
    let bytes = s.as_bytes();
    let mut start: isize = -1;
    let mut i = 0;
    while i < s.len() {
        let (class, size) = if bytes[i] < 0x80 {
            (ascii_class(bytes[i]), 1)
        } else {
            let c = s[i..].chars().next().unwrap();
            let class = pre_tokenizer_classes()
                .get(c as usize)
                .copied()
                .unwrap_or_else(|| char_class(c));
            (class, c.len_utf8())
        };
        match class {
            1 => {
                if start >= 0 {
                    emit(&s[start as usize..i]);
                    start = -1;
                }
            }
            2 => {
                if start >= 0 {
                    emit(&s[start as usize..i]);
                    start = -1;
                }
                emit(&s[i..i + size]);
            }
            _ => {
                if start < 0 {
                    start = i as isize;
                }
            }
        }
        i += size;
    }
    if start >= 0 {
        emit(&s[start as usize..]);
    }
}

fn is_plain_ascii(b: u8) -> bool {
    matches!(b, b' '..=b'~' | b'\t' | b'\n' | b'\r')
}

fn is_whitespace(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r') || c.is_whitespace()
}

fn is_control(c: char) -> bool {
    match c {
        '\t' | '\n' | '\r' => false,
        _ => c.is_other(),
    }
}

fn is_chinese_char(c: char) -> bool {
    let r = c as u32;
    (0x4E00..=0x9FFF).contains(&r)
        || (0x3400..=0x4DBF).contains(&r)
        || (0x20000..=0x2A6DF).contains(&r)
        || (0x2A700..=0x2B73F).contains(&r)
        || (0x2B740..=0x2B81F).contains(&r)
        || (0x2B920..=0x2CEAF).contains(&r)
        || (0xF900..=0xFAFF).contains(&r)
        || (0x2F800..=0x2FA1F).contains(&r)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_tokenizer_json(strip_accents: bool, fixed_len: Option<usize>) -> String {
        let pre = match fixed_len {
            None => serde_json::json!({"type": "BertPreTokenizer"}),
            Some(n) => serde_json::json!({
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "BertPreTokenizer"},
                    {"type": "FixedLength", "length": n}
                ]
            }),
        };
        serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 9, "content": "你好", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
            ],
            "normalizer": {
                "type": "BertNormalizer",
                "clean_text": true,
                "handle_chinese_chars": true,
                "strip_accents": strip_accents,
                "lowercase": true
            },
            "pre_tokenizer": pre,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 10,
                "vocab": {
                    "[UNK]": 0,
                    "hello": 1,
                    "world": 2,
                    "play": 3,
                    "##ing": 4,
                    "cafe": 5,
                    "café": 6,
                    "!": 7,
                    "a": 8
                }
            }
        })
        .to_string()
    }

    #[test]
    fn encodes_wordpiece_continuations_added_tokens_and_unk() {
        let tok = FastWordPiece::from_json_bytes(test_tokenizer_json(true, None).as_bytes()).unwrap();
        assert_eq!(tok.unk_id(), Some(0));
        assert_eq!(tok.id_bound(), 10);

        let mut ids = Vec::new();
        tok.encode_ids_into("Hello, playing café! 你好 zzz", &mut ids);
        assert_eq!(ids, vec![1, 0, 3, 4, 5, 7, 9, 0]);
        assert_eq!(
            tok.tokenize_strings("Hello playing 你好"),
            vec!["hello", "play", "##ing", "你好"]
        );
    }

    #[test]
    fn preserves_accents_when_strip_accents_is_false() {
        let tok = FastWordPiece::from_json_bytes(test_tokenizer_json(false, None).as_bytes()).unwrap();
        let mut ids = Vec::new();
        tok.encode_ids_into("Café", &mut ids);
        assert_eq!(ids, vec![6]);
    }

    #[test]
    fn enforces_max_input_chars_per_word_and_fixed_length() {
        let tok = FastWordPiece::from_json_bytes(test_tokenizer_json(true, Some(5)).as_bytes()).unwrap();
        let mut ids = Vec::new();
        tok.encode_ids_into("hellohello", &mut ids);
        assert_eq!(ids, vec![1, 1]);

        let tok_no_fix = FastWordPiece::from_json_bytes(test_tokenizer_json(true, None).as_bytes()).unwrap();
        ids.clear();
        tok_no_fix.encode_ids_into("aaaaaaaaaaa", &mut ids);
        assert_eq!(ids, vec![0]);
    }

    #[test]
    fn duplicate_json_vocab_keys_keep_last_value() {
        let json = r###"{
            "version": "1.0",
            "added_tokens": [],
            "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": true, "lowercase": true},
            "pre_tokenizer": {"type": "BertPreTokenizer"},
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {"[UNK]": 0, "hello": 1, "hello": 2}
            }
        }"###;
        let tok = FastWordPiece::from_json_bytes(json.as_bytes()).unwrap();
        let mut ids = Vec::new();
        tok.encode_ids_into("hello", &mut ids);
        assert_eq!(ids, vec![2]);
    }

    #[test]
    fn rejects_legacy_non_wordpiece_tokenizer() {
        let unigram = r#"{
            "version": "1.0",
            "model": {"type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0]]}
        }"#;
        let err = FastWordPiece::from_json_bytes(unigram.as_bytes()).unwrap_err();
        assert!(err.to_string().contains("unsupported legacy tokenizer"), "{err}");
    }

    #[test]
    fn rejects_excessive_token_id_without_oom() {
        let json = r###"{
            "version": "1.0",
            "added_tokens": [],
            "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": true, "lowercase": true},
            "pre_tokenizer": {"type": "BertPreTokenizer"},
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {"[UNK]": 0, "huge": 4294967295}
            }
        }"###;
        let err = FastWordPiece::from_json_bytes(json.as_bytes()).unwrap_err();
        let chain = format!("{err:#}");
        assert!(chain.contains("maximum supported"), "{chain}");
    }

    #[test]
    fn added_tokens_parity_next_id_empty_duplicates_and_normalized() {
        let json = serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 0, "content": "", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
                {"id": 10, "content": "hello", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
                {"id": 10, "content": "hello", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
                {"id": 2, "content": "Café", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": false}
            ],
            "normalizer": {
                "type": "BertNormalizer",
                "clean_text": true,
                "handle_chinese_chars": true,
                "strip_accents": null,
                "lowercase": true
            },
            "pre_tokenizer": {"type": "BertPreTokenizer"},
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {"[UNK]": 0, "hello": 10}
            }
        })
        .to_string();

        let tok = FastWordPiece::from_json_bytes(json.as_bytes()).unwrap();
        let mut ids = Vec::new();
        // `vocab_size` is 2 even though `hello` has ID 10, so new added token
        // `Café` receives ID 2 (matching HF `AddedVocabulary::add_tokens`).
        // With `strip_accents: null` defaulting to `lowercase: true`, both
        // `CAFÉ` and `cafe` normalize to `cafe` and match ID 2.
        tok.encode_ids_into("hello CAFÉ cafe", &mut ids);
        assert_eq!(ids, vec![10, 2, 2]);
        assert_eq!(tok.id_to_token(2), "Café");
    }

    #[test]
    fn normalizes_mixed_unicode_and_long_ascii_resume() {
        let tok = FastWordPiece::from_json_bytes(test_tokenizer_json(true, None).as_bytes()).unwrap();
        let input = "Cafe\u{0301}\u{200b}\u{fffd} 👋 \u{20000} hello world hello world hello world hello world";
        let tokens = tok.tokenize_strings(input);
        assert_eq!(tokens[0], "cafe");
        assert!(tokens.contains(&"hello"));
        assert!(tokens.contains(&"world"));
        assert_eq!(tokens.iter().filter(|&&t| t == "hello").count(), 4);
    }

    #[test]
    fn added_tokens_skip_colliding_non_contiguous_vocab_ids() {
        let json = serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 0, "content": "world", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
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
                "vocab": {"[UNK]": 0, "hello": 2}
            }
        })
        .to_string();

        let tok = FastWordPiece::from_json_bytes(json.as_bytes()).unwrap();
        let mut ids = Vec::new();
        tok.encode_ids_into("hello world", &mut ids);
        assert_eq!(ids, vec![2, 3]);
        assert_eq!(tok.id_to_token(2), "hello");
        assert_eq!(tok.id_to_token(3), "world");
    }
}

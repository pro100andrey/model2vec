//! Pure-Rust WordPiece tokenizer for Blink and Shimmer models.
//!
//! `tokenizer.json` is parsed in one pass into [`Pieces`], ASCII words are
//! looked up as packed 16-byte keys, and the Unicode tables behind everything
//! else are filled 256 characters at a time, when a text first needs them.
//!
//! The BERT normalization and the ASCII fast path derive from `model2vec-rs`
//! (Copyright (c) 2025 The Minish Lab, MIT); see `LICENSE`.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Context, Result};
use serde::de::{DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use unicode_categories::UnicodeCategories;
use unicode_normalization_alignments::char::canonical_combining_class;
use unicode_normalization_alignments::UnicodeNormalization;

use crate::pieces::{self, AddedTokens, PieceMap, Pieces, Span, KEY_BYTES, MAX_TOKEN_ID};

/// Leading bytes that select which piece lengths to try; see [`PieceMap`].
const HEAD: usize = 4;

thread_local! {
    static NORMALIZED: RefCell<String> = const { RefCell::new(String::new()) };
}

/// The parts of `tokenizer.json` needed for the Blink/Shimmer WordPiece pipeline.
#[derive(Deserialize)]
struct TokenizerJson<'a> {
    #[serde(borrow, default)]
    added_tokens: Vec<AddedTokenJson<'a>>,
    normalizer: Option<NormalizerJson>,
    pre_tokenizer: Option<PreTokenizerJson>,
    model: ModelJson,
}

#[derive(Deserialize)]
struct AddedTokenJson<'a> {
    #[serde(borrow)]
    content: Cow<'a, str>,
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
struct ModelJson {
    #[serde(rename = "type")]
    kind: Option<String>,
    unk_token: Option<String>,
    continuing_subword_prefix: Option<String>,
    max_input_chars_per_word: Option<usize>,
    vocab: Option<Vocab>,
}

/// The `vocab` object of a WordPiece model, streamed straight into [`Pieces`].
#[derive(Default)]
struct Vocab {
    pieces: Pieces,
    /// Token IDs in file order; a repeated key appears once per occurrence.
    order: Vec<u32>,
}

impl<'de> Deserialize<'de> for Vocab {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_any(VocabVisitor)
    }
}

struct VocabVisitor;

impl<'de> Visitor<'de> for VocabVisitor {
    type Value = Vocab;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a JSON object mapping token strings to integer IDs")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Vocab, A::Error> {
        use serde::de::Error;
        let mut vocab = Vocab::default();
        while let Some(span) = map.next_key_seed(PushText(&mut vocab.pieces))? {
            let id: u32 = map.next_value()?;
            if id > MAX_TOKEN_ID {
                return Err(A::Error::custom(format!(
                    "vocabulary token ID {id} exceeds maximum supported {MAX_TOKEN_ID}"
                )));
            }
            if !vocab.pieces.bind(id, span) {
                return Err(A::Error::custom(format!(
                    "vocabulary token ID {id} belongs to more than one token"
                )));
            }
            vocab.order.push(id);
        }
        Ok(vocab)
    }

    /// Unigram models store an array here. Skip it, so that loading one fails
    /// on the model type rather than on the shape of its vocabulary.
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<Vocab, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(Vocab::default())
    }
}

/// Stores a JSON string in the arena without an owned copy in between.
struct PushText<'a>(&'a mut Pieces);

impl<'de> DeserializeSeed<'de> for PushText<'_> {
    type Value = Span;

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Span, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl Visitor<'_> for PushText<'_> {
    type Value = Span;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a vocabulary token string")
    }

    fn visit_str<E: serde::de::Error>(self, v: &str) -> std::result::Result<Span, E> {
        self.0
            .push_text(v)
            .ok_or_else(|| E::custom("vocabulary exceeds 4 GiB"))
    }
}

/// WordPiece tokenizer that produces token IDs.
#[derive(Debug, Clone)]
pub struct FastWordPiece {
    pieces: Pieces,
    /// Pieces that can start a word.
    first: PieceMap,
    /// Pieces that can continue one, keyed without their `##` prefix.
    cont: PieceMap,
    byte_class: [u8; 256],
    fast_limit: usize,
    unk_id: u32,
    max_input_chars_per_word: usize,
    norm: BertFlags,
    fixed_length: Option<usize>,
    added: AddedTokens,
    /// Added tokens matched after normalization rather than before it.
    norm_added: AddedTokens,
    median_token_length: usize,
}

impl FastWordPiece {
    /// Builds the tokenizer described by the contents of `tokenizer.json`.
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

        let Vocab { mut pieces, order } = model
            .vocab
            .ok_or_else(|| anyhow!("WordPiece model is missing vocab"))?;
        let unk_token = model
            .unk_token
            .ok_or_else(|| anyhow!("WordPiece model is missing unk_token"))?;
        let continuing_subword_prefix = model
            .continuing_subword_prefix
            .ok_or_else(|| anyhow!("WordPiece model is missing continuing_subword_prefix"))?;
        let max_input_chars_per_word = model
            .max_input_chars_per_word
            .ok_or_else(|| anyhow!("WordPiece model is missing max_input_chars_per_word"))?;

        // Both indexes are complete before added tokens join `pieces`: words
        // are only ever split into vocabulary tokens. For a repeated JSON key
        // the last value wins.
        let mut first = PieceMap::with_capacity(order.len(), pieces.id_bound(), 0, HEAD);
        let mut replaced = Vec::new();
        for &id in &order {
            replaced.extend(first.insert(&pieces, id).filter(|&old| old != id));
        }
        let prefix = continuing_subword_prefix.as_str();
        let continues = |id: &&u32| pieces.get(**id).starts_with(prefix);
        let count = order.iter().filter(continues).count();
        let mut cont = PieceMap::with_capacity(count, pieces.id_bound(), prefix.len(), HEAD);
        for &id in order.iter().filter(continues) {
            cont.insert(&pieces, id);
        }
        for id in replaced {
            pieces.unbind(id);
        }
        let unk_id = first
            .get(&pieces, unk_token.as_bytes())
            .ok_or_else(|| anyhow!("unk_token '{unk_token}' not found in vocab"))?;
        // Added tokens follow Hugging Face `AddedVocabulary::add_tokens` ID rules:
        // empty tokens are skipped, duplicates are ignored in order, and new IDs
        // count up from `vocab_size` without jumping over sparse base vocab IDs.
        let mut next_id = (0..pieces.id_bound() as u32)
            .filter(|&id| pieces.contains(id))
            .count() as u32;
        let mut raw_added: Vec<(&str, u32)> = Vec::with_capacity(json.added_tokens.len());
        let mut norm_added: Vec<(String, u32)> = Vec::new();
        let mut seen: HashSet<&str> = HashSet::with_capacity(json.added_tokens.len());
        for token in &json.added_tokens {
            let content = token.content.as_ref();
            if content.is_empty() {
                continue;
            }
            if token.single_word || token.lstrip || token.rstrip {
                bail!(
                    "unsupported added_token flags on {content:?} (single_word/lstrip/rstrip are not supported)"
                );
            }
            if !seen.insert(content) {
                continue;
            }
            let id = match first.get(&pieces, content.as_bytes()) {
                Some(id) => id,
                None => {
                    while pieces.contains(next_id) {
                        next_id += 1;
                    }
                    if next_id > MAX_TOKEN_ID {
                        bail!(
                            "added_token {content:?} ID {next_id} exceeds maximum supported {MAX_TOKEN_ID}"
                        );
                    }
                    let span = pieces
                        .push_text(content)
                        .ok_or_else(|| anyhow!("vocabulary exceeds 4 GiB"))?;
                    pieces.bind(next_id, span);
                    next_id
                }
            };
            if token.normalized {
                let mut normalized = String::new();
                bert_flags.normalize_full(content, &mut normalized);
                norm_added.push((normalized, id));
            } else {
                raw_added.push((content, id));
            }
        }
        let too_long = || anyhow!("added tokens exceed 4 GiB");
        let added = AddedTokens::build(raw_added).ok_or_else(too_long)?;
        let norm_added = norm_added.iter().map(|(s, id)| (s.as_str(), *id)).collect();
        let norm_added = AddedTokens::build(norm_added).ok_or_else(too_long)?;
        pieces.shrink();
        let median_token_length = pieces.median_chars();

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
            pieces,
            first,
            cont,
            byte_class,
            fast_limit,
            unk_id,
            max_input_chars_per_word,
            norm: bert_flags,
            fixed_length,
            added,
            norm_added,
            median_token_length,
        })
    }

    /// One past the largest token ID the tokenizer can produce.
    pub fn id_bound(&self) -> usize {
        self.pieces.id_bound()
    }

    #[cfg(test)]
    pub fn unk_id(&self) -> u32 {
        self.unk_id
    }

    pub fn median_token_length(&self) -> usize {
        self.median_token_length
    }

    pub fn id_to_token(&self, id: u32) -> &str {
        self.pieces.get(id)
    }

    /// Tokenizes `text` into borrowed vocabulary strings (including unk tokens).
    pub fn tokenize_strings(&self, text: &str) -> Vec<&str> {
        let mut ids = Vec::new();
        self.encode_ids_into(text, &mut ids);
        ids.into_iter().map(|id| self.id_to_token(id)).collect()
    }

    /// Replaces `out` with the token IDs the model reads for `text`.
    ///
    /// With a `max_length`, the text is first cut to `max_length` times the
    /// median token length in characters, and the IDs to `max_length`; unk
    /// tokens count towards both and are dropped last. This is the order
    /// `model2vec` uses, and embeddings only match its own if it is kept.
    pub fn encode_input(&self, text: &str, max_length: Option<usize>, out: &mut Vec<u32>) {
        out.clear();
        let text = max_length.map_or(text, |max| {
            truncate_chars(text, max.saturating_mul(self.median_token_length))
        });
        self.encode_ids_into(text, out);
        out.truncate(max_length.unwrap_or(usize::MAX));
        out.retain(|&id| id != self.unk_id);
    }

    /// Appends token IDs for `text` into `out`.
    pub fn encode_ids_into(&self, text: &str, out: &mut Vec<u32>) {
        NORMALIZED.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let mut start = 0;
            while let Some((hit, end, id)) = self.added.next_match(text.as_bytes(), start) {
                self.encode_span(&text[start..hit], out, &mut scratch);
                out.push(id);
                start = end;
            }
            self.encode_span(&text[start..], out, &mut scratch);
            scratch.clear();
            scratch.shrink_to(64 * 1024);
        });
    }

    fn encode_span(&self, span: &str, out: &mut Vec<u32>, normalized: &mut String) {
        if span.is_empty() {
            return;
        }
        if !self.norm_added.is_empty() {
            normalized.clear();
            self.norm.normalize_full(span, normalized);
            let mut start = 0;
            while let Some((hit, end, id)) =
                self.norm_added.next_match(normalized.as_bytes(), start)
            {
                self.encode_normalized(&normalized[start..hit], out);
                out.push(id);
                start = end;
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

            let raw = pieces::load(bytes, i);
            let (mut n, lowered) = pieces::scan_alnum(raw);
            let mut lo = if lowercase { lowered } else { raw };
            let mut hi = 0;
            if n == 8 {
                let raw = pieces::load(bytes, i + 8);
                let (m, lowered) = pieces::scan_alnum(raw);
                hi = if lowercase { lowered } else { raw } & pieces::low_bytes(m);
                n += m;
            } else {
                lo &= pieces::low_bytes(n);
            }

            let end = i + n;
            let whole =
                end == bytes.len() || matches!(self.byte_class[bytes[end] as usize], SPACE | PUNCT);
            if whole && n <= self.fast_limit {
                self.key_to_ids(lo, hi, n, out);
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
                let m = self.norm.mapped(cp as u32);
                (m.kind, 2, m.as_str())
            } else if b < 0xF0 {
                let cp = (((b & 0x0F) as usize) << 12)
                    | (((bytes[j + 1] & 0x3F) as usize) << 6)
                    | (bytes[j + 2] & 0x3F) as usize;
                let m = self.norm.mapped(cp as u32);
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

    /// Encodes a word of `n <= KEY_BYTES` bytes packed in `(lo, hi)`.
    #[inline(always)]
    fn key_to_ids(&self, lo: u64, hi: u64, n: usize, out: &mut Vec<u32>) {
        match self.first.get_key(lo, hi, n) {
            Some(id) => out.push(id),
            None => {
                let mark = out.len();
                self.split_key(&self.first, (lo, hi), n, n - 1, mark, out);
            }
        }
    }

    /// Splits the `n` bytes packed in a key into pieces, the first one from
    /// `map` and at most `max` long. When that fails, everything from `mark`
    /// on is replaced by the unknown token.
    fn split_key<'a>(
        &'a self,
        mut map: &'a PieceMap,
        (mut lo, mut hi): (u64, u64),
        mut n: usize,
        mut max: usize,
        mark: usize,
        out: &mut Vec<u32>,
    ) {
        while n > 0 {
            let Some((id, len)) = map.longest_key_prefix(lo, hi, max) else {
                out.truncate(mark);
                out.push(self.unk_id);
                return;
            };
            out.push(id);
            (lo, hi) = pieces::drop_prefix(lo, hi, len);
            n -= len;
            max = n;
            map = &self.cont;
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

    fn word_to_ids(&self, word: &str, out: &mut Vec<u32>) {
        if word.len() > self.max_input_chars_per_word
            && word.chars().count() > self.max_input_chars_per_word
        {
            out.push(self.unk_id);
            return;
        }
        let mut rest = word.as_bytes();
        if let &[byte] = rest {
            out.push(self.first.get_byte(byte).unwrap_or(self.unk_id));
            return;
        }

        if rest.len() <= pieces::KEY_BYTES {
            if !rest.is_empty() {
                let (lo, hi) = pieces::pack(rest);
                self.key_to_ids(lo, hi, rest.len(), out);
            }
            return;
        }

        let mark = out.len();
        let mut map = &self.first;
        while rest.len() > pieces::KEY_BYTES {
            let Some((id, len)) = map.longest_prefix(&self.pieces, rest) else {
                out.truncate(mark);
                out.push(self.unk_id);
                return;
            };
            out.push(id);
            rest = &rest[len..];
            map = &self.cont;
        }
        let n = rest.len();
        self.split_key(map, pieces::pack(rest), n, n, mark, out);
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

/// The first `max` characters of `s`.
fn truncate_chars(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s; // no more bytes than allowed characters
    }
    s.char_indices().nth(max).map_or(s, |(end, _)| &s[..end])
}

/// A table over the Basic Multilingual Plane, filled one page of 256 code
/// points at a time on first use.
struct Paged<T: 'static>([OnceLock<Box<[T]>>; 256]);

impl<T> Paged<T> {
    const fn new() -> Self {
        Self([const { OnceLock::new() }; 256])
    }

    /// The entry of `cp <= 0xFFFF`, computed with `entry` if its page is new.
    #[inline(always)]
    fn get(&self, cp: u32, entry: impl Fn(u32) -> T) -> &T {
        let page = self.0[(cp >> 8) as usize].get_or_init(|| {
            let start = cp & !0xFF;
            (start..start + 0x100).map(&entry).collect()
        });
        &page[(cp & 0xFF) as usize]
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
        let mut rest = input;
        while let Some(first) = rest.chars().next() {
            let class = self.class_of(first);
            let end = rest
                .char_indices()
                .find(|&(_, c)| self.class_of(c) != class)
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
        let staged = input
            .chars()
            .flat_map(|c| self.stage(c).into_iter().flatten());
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

    /// How a BMP character maps to its normalized form.
    #[inline(always)]
    fn mapped(self, cp: u32) -> &'static Mapped {
        static TABLES: [Paged<Mapped>; 16] = [const { Paged::new() }; 16];
        TABLES[self.index()].get(cp, |cp| self.map_char(cp))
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

    #[inline(always)]
    fn class_of(self, c: char) -> u8 {
        static TABLES: [Paged<u8>; 16] = [const { Paged::new() }; 16];
        match c as u32 {
            cp @ 0..=0xFFFF => *TABLES[self.index()].get(cp, |cp| self.classify(cp)),
            _ => OTHER,
        }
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
        SPACE
    } else if c.is_ascii_punctuation() || c.is_punctuation() {
        PUNCT
    } else {
        WORD
    }
}

/// [`char_class`], from a table for BMP characters.
#[inline(always)]
fn cached_char_class(c: char) -> u8 {
    static TABLE: Paged<u8> = Paged::new();
    match c as u32 {
        cp @ 0..=0xFFFF => *TABLE.get(cp, |cp| char::from_u32(cp).map_or(WORD, char_class)),
        _ => char_class(c),
    }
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
            (cached_char_class(c), c.len_utf8())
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
        let tok =
            FastWordPiece::from_json_bytes(test_tokenizer_json(true, None).as_bytes()).unwrap();
        assert_eq!(tok.unk_id(), 0);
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
        let tok =
            FastWordPiece::from_json_bytes(test_tokenizer_json(false, None).as_bytes()).unwrap();
        let mut ids = Vec::new();
        tok.encode_ids_into("Café", &mut ids);
        assert_eq!(ids, vec![6]);
    }

    #[test]
    fn enforces_max_input_chars_per_word_and_fixed_length() {
        let tok =
            FastWordPiece::from_json_bytes(test_tokenizer_json(true, Some(5)).as_bytes()).unwrap();
        let mut ids = Vec::new();
        tok.encode_ids_into("hellohello", &mut ids);
        assert_eq!(ids, vec![1, 1]);

        let tok_no_fix =
            FastWordPiece::from_json_bytes(test_tokenizer_json(true, None).as_bytes()).unwrap();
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
        assert!(
            err.to_string().contains("unsupported legacy tokenizer"),
            "{err}"
        );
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
        let tok =
            FastWordPiece::from_json_bytes(test_tokenizer_json(true, None).as_bytes()).unwrap();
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

    #[test]
    fn encode_input_truncates_like_model2vec() {
        let tok =
            FastWordPiece::from_json_bytes(test_tokenizer_json(true, None).as_bytes()).unwrap();
        assert_eq!(tok.median_token_length(), 4);
        let ids = |text: &str, max: Option<usize>| {
            let mut out = vec![99];
            tok.encode_input(text, max, &mut out);
            out
        };
        assert_eq!(ids("zzz hello world", None), vec![1, 2]);
        // An unk token uses up one of the `max_length` tokens.
        assert_eq!(ids("z hello world", Some(2)), vec![1]);
        // The character budget is 1 * 4: exact, and counting leading spaces.
        assert_eq!(ids("playing", Some(1)), vec![3]);
        assert_eq!(ids("    play", Some(1)), Vec::<u32>::new());
    }

    #[test]
    fn rejects_an_id_shared_by_two_tokens() {
        let json = test_tokenizer_json(true, None).replace(r#""world":2"#, r#""world":1"#);
        let err = FastWordPiece::from_json_bytes(json.as_bytes()).unwrap_err();
        assert!(
            format!("{err:#}").contains("more than one token"),
            "{err:#}"
        );
    }
}

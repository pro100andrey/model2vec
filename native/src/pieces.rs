//! Token strings and the hash tables that look them up.
//!
//! [`Pieces`] interns every token once, addressed by token ID. A [`PieceMap`]
//! is an index over it: each slot is one `u32` holding a token ID and a few
//! hash bits. Strings of up to [`KEY_BYTES`] are compared as two integers,
//! longer ones in place in [`Pieces`]. That keeps an index small and quick to
//! build, with no sorting.
//!
//! WordPiece needs the longest token that starts a word. Rather than walk a
//! trie, a map records which token lengths exist for each few leading bytes,
//! and probes only those, longest first: usually one or two.

/// Bits of a slot that hold the token ID; the rest is a hash tag.
const ID_BITS: u32 = 22;
const TAG_BITS: u32 = 32 - ID_BITS;
const ID_MASK: u32 = (1 << ID_BITS) - 1;
const EMPTY: u32 = u32::MAX;

/// Largest supported token ID. One below what the slot could hold, so that no
/// occupied slot equals [`EMPTY`]; also bounds the tables an untrusted
/// `tokenizer.json` can make us allocate.
pub(crate) const MAX_TOKEN_ID: u32 = ID_MASK - 1;

/// Longest string that fits a packed `(lo, hi)` key. The sixteenth byte is left
/// for the length, so that keys which differ only in trailing NULs differ.
pub(crate) const KEY_BYTES: usize = 15;

const MUL_A: u64 = 0x9E37_79B9_7F4A_7C15;
const MUL_B: u64 = 0xC2B2_AE3D_27D4_EB4F;

/// A byte range of the arena in [`Pieces`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Span {
    start: u32,
    len: u32,
}

const ABSENT: Span = Span {
    start: u32::MAX,
    len: 0,
};

/// Token strings addressed by token ID. IDs may have gaps.
#[derive(Clone, Debug, Default)]
pub(crate) struct Pieces {
    bytes: Vec<u8>,
    spans: Vec<Span>,
}

impl Pieces {
    /// Stores `text` without an ID yet; `None` when the arena is full.
    pub(crate) fn push_text(&mut self, text: &str) -> Option<Span> {
        let start = u32::try_from(self.bytes.len()).ok()?;
        let len = u32::try_from(text.len()).ok()?;
        start.checked_add(len)?;
        self.bytes.extend_from_slice(text.as_bytes());
        Some(Span { start, len })
    }

    /// Gives `span` the token ID `id`. Returns `false` when the ID already
    /// belongs to a different string.
    pub(crate) fn bind(&mut self, id: u32, span: Span) -> bool {
        let slot = id as usize;
        if slot >= self.spans.len() {
            self.spans.resize(slot + 1, ABSENT);
        }
        if self.spans[slot] != ABSENT {
            return self.slice(self.spans[slot]) == self.slice(span);
        }
        self.spans[slot] = span;
        true
    }

    pub(crate) fn unbind(&mut self, id: u32) {
        self.spans[id as usize] = ABSENT;
        while self.spans.last() == Some(&ABSENT) {
            self.spans.pop();
        }
    }

    fn slice(&self, span: Span) -> &[u8] {
        &self.bytes[span.start as usize..][..span.len as usize]
    }

    pub(crate) fn contains(&self, id: u32) -> bool {
        self.spans.get(id as usize).is_some_and(|&s| s != ABSENT)
    }

    /// The string of token `id`, or `""` for an unknown ID.
    pub(crate) fn get(&self, id: u32) -> &str {
        match self.spans.get(id as usize) {
            Some(&span) if span != ABSENT => {
                std::str::from_utf8(self.slice(span)).unwrap_or_default()
            }
            _ => "",
        }
    }

    /// One past the largest ID in use.
    pub(crate) fn id_bound(&self) -> usize {
        self.spans.len()
    }

    /// Median length in characters over all tokens, at least 1.
    pub(crate) fn median_chars(&self) -> usize {
        let mut histogram: Vec<usize> = Vec::new();
        let mut total = 0;
        for &span in self.spans.iter().filter(|&&span| span != ABSENT) {
            let chars = self.slice(span).iter().filter(|&&b| !is_inner(b)).count();
            if chars >= histogram.len() {
                histogram.resize(chars + 1, 0);
            }
            histogram[chars] += 1;
            total += 1;
        }
        if total == 0 {
            return 1;
        }
        let nth = |rank: usize| {
            let mut seen = 0;
            histogram
                .iter()
                .position(|&count| {
                    seen += count;
                    seen > rank
                })
                .unwrap_or(0)
        };
        ((nth((total - 1) / 2) + nth(total / 2)) / 2).max(1)
    }

    pub(crate) fn shrink(&mut self) {
        self.bytes.shrink_to_fit();
        self.spans.shrink_to_fit();
    }
}

/// An index from strings to the IDs of the [`Pieces`] it was built over.
#[derive(Clone, Debug)]
pub(crate) struct PieceMap {
    /// Power-of-two length, at most half full.
    slots: Box<[u32]>,
    shift: u32,
    /// [`sealed`] keys of the indexed tokens by ID; zero for those too long to
    /// have one. Vocabularies list frequent tokens first, so the keys that
    /// matter share few cache lines.
    keys: Box<[(u64, u64)]>,
    /// Leading bytes of every indexed piece that are not part of its key, so
    /// the continuation pieces `##ing` can be looked up as `ing`.
    skip: usize,
    /// Token IDs of the one-byte keys.
    single: [u32; 256],
    /// Key lengths `2..head` by hash of the first two bytes, bit `len`.
    short_lens: Box<[u8]>,
    short_shift: u32,
    /// Key lengths `head..` by hash of the first `head` bytes, bit `len - head`;
    /// [`LAST_BIT`] stands for every longer length too. Prefixes that share an
    /// entry in either table only cost extra probes.
    long_lens: Box<[u32]>,
    long_shift: u32,
    head: usize,
    max_len: usize,
}

const LAST_BIT: usize = 31;

impl PieceMap {
    /// An index for up to `count` pieces with IDs below `id_bound`. `head` (3 to 8) is the number of
    /// leading bytes that narrow down the lengths to probe: enough to tell
    /// tokens apart, but less than most of them are long.
    pub(crate) fn with_capacity(count: usize, id_bound: usize, skip: usize, head: usize) -> Self {
        let size = (2 * count + 1).next_power_of_two().max(16);
        let narrow = count.next_power_of_two().max(16);
        let short = (4 * count).next_power_of_two().clamp(16, 1 << 16);
        Self {
            slots: vec![EMPTY; size].into_boxed_slice(),
            shift: 64 - size.trailing_zeros(),
            keys: vec![(0, 0); id_bound].into_boxed_slice(),
            skip,
            single: [EMPTY; 256],
            short_lens: vec![0; short].into_boxed_slice(),
            short_shift: 64 - short.trailing_zeros(),
            long_lens: vec![0; narrow].into_boxed_slice(),
            long_shift: 64 - narrow.trailing_zeros(),
            head,
            max_len: 0,
        }
    }

    /// Indexes token `id`. When an equal key is present, the new ID takes its
    /// place and the old one is returned. Empty keys are ignored.
    pub(crate) fn insert(&mut self, pieces: &Pieces, id: u32) -> Option<u32> {
        let key = self.key(pieces, id);
        let len = key.len();
        match len {
            0 => return None,
            1 => self.single[key[0] as usize] = id,
            _ if len < self.head => {
                let at = self.short_slot(load(key, 0));
                self.short_lens[at] |= 1 << len;
            }
            _ => {
                let at = self.long_slot(load(key, 0));
                self.long_lens[at] |= 1 << (len - self.head).min(LAST_BIT);
            }
        }
        self.max_len = self.max_len.max(len);
        if len <= KEY_BYTES {
            let (lo, hi) = pack(key);
            self.keys[id as usize] = sealed(lo, hi, len);
        }
        let (mut i, tag) = self.slot(hash_bytes(key));
        loop {
            let slot = self.slots[i];
            let old = slot & ID_MASK;
            if slot == EMPTY {
                self.slots[i] = tag | id;
                return None;
            }
            if slot & !ID_MASK == tag && self.key(pieces, old) == key {
                self.slots[i] = tag | id;
                return Some(old);
            }
            i = (i + 1) & (self.slots.len() - 1);
        }
    }

    #[inline(always)]
    fn key<'p>(&self, pieces: &'p Pieces, id: u32) -> &'p [u8] {
        &pieces.slice(pieces.spans[id as usize])[self.skip..]
    }

    #[inline(always)]
    fn short_slot(&self, lo: u64) -> usize {
        ((lo & 0xFFFF).wrapping_mul(MUL_A) >> self.short_shift) as usize
    }

    #[inline(always)]
    fn long_slot(&self, lo: u64) -> usize {
        ((lo & low_bytes(self.head)).wrapping_mul(MUL_A) >> self.long_shift) as usize
    }

    /// The token spelled by the single byte `b`.
    #[inline(always)]
    pub(crate) fn get_byte(&self, b: u8) -> Option<u32> {
        let id = self.single[b as usize];
        (id != EMPTY).then_some(id)
    }

    #[inline(always)]
    fn slot(&self, hash: u64) -> (usize, u32) {
        let tag = ((hash >> (self.shift - TAG_BITS)) as u32) << ID_BITS;
        ((hash >> self.shift) as usize, tag)
    }

    #[inline(always)]
    fn find(&self, hash: u64, matches: impl Fn(u32) -> bool) -> Option<u32> {
        let (mut i, tag) = self.slot(hash);
        loop {
            let slot = self.slots[i];
            if slot == EMPTY {
                return None;
            }
            if slot & !ID_MASK == tag && matches(slot & ID_MASK) {
                return Some(slot & ID_MASK);
            }
            i = (i + 1) & (self.slots.len() - 1);
        }
    }

    /// The token spelled by the `len <= KEY_BYTES` bytes packed in `(lo, hi)`,
    /// whose bytes past `len` must be zero.
    #[inline(always)]
    pub(crate) fn get_key(&self, lo: u64, hi: u64, len: usize) -> Option<u32> {
        let key = sealed(lo, hi, len);
        self.find(hash_key(key), |id| self.keys[id as usize] == key)
    }

    /// The token spelled by `key`.
    pub(crate) fn get(&self, pieces: &Pieces, key: &[u8]) -> Option<u32> {
        if key.is_empty() {
            return None;
        }
        self.find(hash_bytes(key), |id| self.key(pieces, id) == key)
    }

    /// Longest token of at most `max <= KEY_BYTES` bytes that is a prefix of
    /// the packed key, as `(id, length)`.
    #[inline(always)]
    pub(crate) fn longest_key_prefix(&self, lo: u64, hi: u64, max: usize) -> Option<(u32, usize)> {
        let probe = |len: usize| {
            let (lo, hi) = prefix(lo, hi, len);
            self.get_key(lo, hi, len).map(|id| (id, len))
        };
        if max >= self.head {
            let mut lens = self.long_lens[self.long_slot(lo)] & ((2 << (max - self.head)) - 1);
            while lens != 0 {
                let bit = lens.ilog2();
                if let Some(hit) = probe(self.head + bit as usize) {
                    return Some(hit);
                }
                lens ^= 1 << bit;
            }
        }
        if max >= 2 {
            let mut lens = self.short_lens[self.short_slot(lo)];
            if max < 7 {
                lens &= (2 << max) - 1;
            }
            while lens != 0 {
                let len = lens.ilog2();
                if let Some(hit) = probe(len as usize) {
                    return Some(hit);
                }
                lens ^= 1 << len;
            }
        }
        if max == 0 {
            return None;
        }
        self.get_byte(lo as u8).map(|id| (id, 1))
    }

    /// Longest token that is a prefix of `text`, as `(id, length)`.
    #[inline]
    pub(crate) fn longest_prefix(&self, pieces: &Pieces, text: &[u8]) -> Option<(u32, usize)> {
        let lo = load(text, 0);
        if text.len() > KEY_BYTES {
            // The bits of lengths that do not fit a packed key.
            let lens = self.long_lens[self.long_slot(lo)] >> (KEY_BYTES + 1 - self.head);
            if lens != 0 {
                let hit = self.longest_long_prefix(pieces, text, lens);
                if hit.is_some() {
                    return hit;
                }
            }
        }
        self.longest_key_prefix(lo, load(text, 8), text.len().min(KEY_BYTES))
    }

    /// Longest token with one of the lengths in `lens`, where bit 0 is
    /// `KEY_BYTES + 1`.
    fn longest_long_prefix(&self, pieces: &Pieces, text: &[u8], lens: u32) -> Option<(u32, usize)> {
        let open_end = self.head + LAST_BIT;
        let probe = |len: usize| self.get(pieces, text.get(..len)?).map(|id| (id, len));
        (KEY_BYTES + 1..=open_end)
            .rev()
            .filter(|len| lens >> (len - KEY_BYTES - 1) & 1 != 0)
            .find_map(|len| {
                if len == open_end {
                    let top = text.len().min(self.max_len);
                    return (open_end..=top).rev().find_map(probe);
                }
                probe(len)
            })
    }
}

/// Finds added tokens (such as `[UNK]`) anywhere in a text.
#[derive(Clone, Debug)]
pub(crate) struct AddedTokens {
    texts: Pieces,
    /// Token ID of every string in `texts`.
    ids: Vec<u32>,
    map: PieceMap,
    first_bytes: [bool; 256],
}

impl AddedTokens {
    /// Two CJK characters: multilingual models add tens of thousands of CJK
    /// words, and few of them share their first two characters.
    const HEAD: usize = 6;

    /// Builds from `(text, id)` pairs. The smallest ID wins for equal texts.
    /// `None` when the texts are too large to index.
    pub(crate) fn build(mut tokens: Vec<(&str, u32)>) -> Option<Self> {
        tokens.retain(|(text, _)| !text.is_empty());
        tokens.sort_unstable_by_key(|&(_, id)| std::cmp::Reverse(id));
        let mut added = Self {
            texts: Pieces::default(),
            ids: Vec::with_capacity(tokens.len()),
            map: PieceMap::with_capacity(tokens.len(), tokens.len(), 0, Self::HEAD),
            first_bytes: [false; 256],
        };
        for (index, (text, id)) in (0..).zip(tokens) {
            let span = added.texts.push_text(text)?;
            added.texts.bind(index, span);
            added.map.insert(&added.texts, index);
            added.ids.push(id);
            added.first_bytes[text.as_bytes()[0] as usize] = true;
        }
        added.texts.shrink();
        Some(added)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The first token at or after byte `from`, preferring the longest one at
    /// its position, as `(start, end, id)`.
    #[inline]
    pub(crate) fn next_match(&self, bytes: &[u8], from: usize) -> Option<(usize, usize, u32)> {
        let mut i = from;
        loop {
            i += bytes
                .get(i..)?
                .iter()
                .position(|&b| self.first_bytes[b as usize])?;
            if let Some((index, len)) = self.map.longest_prefix(&self.texts, &bytes[i..]) {
                return Some((i, i + len, self.ids[index as usize]));
            }
            i += 1;
        }
    }
}

/// Whether `b` continues a UTF-8 character rather than starting one.
#[inline(always)]
fn is_inner(b: u8) -> bool {
    b & 0xC0 == 0x80
}

/// The key `(lo, hi)` of `len` bytes, with the length in its last byte.
#[inline(always)]
fn sealed(lo: u64, hi: u64, len: usize) -> (u64, u64) {
    (lo, hi | (len as u64) << 56)
}

#[inline(always)]
fn hash_key((lo, hi): (u64, u64)) -> u64 {
    (lo ^ hi.wrapping_mul(MUL_B)).wrapping_mul(MUL_A)
}

#[inline(always)]
fn hash_step(state: u64, word: u64) -> u64 {
    (state.rotate_left(32) ^ word).wrapping_mul(MUL_A)
}

#[inline]
fn hash_bytes(key: &[u8]) -> u64 {
    if key.len() <= KEY_BYTES {
        let (lo, hi) = pack(key);
        return hash_key(sealed(lo, hi, key.len()));
    }
    let first = hash_key((load(key, 0), load(key, 8)));
    (16..key.len())
        .step_by(8)
        .fold(first, |state, i| hash_step(state, load(key, i)))
}

/// Mask keeping the low `n <= 8` bytes of a `u64`.
#[inline(always)]
pub(crate) fn low_bytes(n: usize) -> u64 {
    if n >= 8 {
        u64::MAX
    } else {
        (1 << (8 * n)) - 1
    }
}

/// The key of the first `len <= KEY_BYTES` bytes of `(lo, hi)`.
#[inline(always)]
fn prefix(lo: u64, hi: u64, len: usize) -> (u64, u64) {
    if len <= 8 {
        (lo & low_bytes(len), 0)
    } else {
        (lo, hi & low_bytes(len - 8))
    }
}

/// Drops the first `n <= KEY_BYTES` bytes of the key `(lo, hi)`.
#[inline(always)]
pub(crate) fn drop_prefix(lo: u64, hi: u64, n: usize) -> (u64, u64) {
    let key = u128::from(hi) << 64 | u128::from(lo);
    let rest = key.checked_shr(8 * n as u32).unwrap_or(0);
    (rest as u64, (rest >> 64) as u64)
}

/// Up to eight bytes of `s` from `i`, little-endian, zero-padded past the end.
#[inline(always)]
pub(crate) fn load(s: &[u8], i: usize) -> u64 {
    match s.get(i..i + 8) {
        Some(b) => u64::from_le_bytes(b.try_into().unwrap()),
        None => load_short(s.get(i..).unwrap_or_default()),
    }
}

/// [`load`] for fewer than eight bytes, as overlapping fixed-size reads: a
/// copy of unknown length would cost a call.
#[inline(always)]
fn load_short(s: &[u8]) -> u64 {
    let n = s.len();
    if let (Some(a), Some(b)) = (s.first_chunk::<4>(), s.last_chunk::<4>()) {
        let (a, b) = (u32::from_le_bytes(*a), u32::from_le_bytes(*b));
        return u64::from(a) | u64::from(b) << (8 * (n - 4));
    }
    if n == 0 {
        return 0;
    }
    u64::from(s[0]) | u64::from(s[n / 2]) << (8 * (n / 2)) | u64::from(s[n - 1]) << (8 * (n - 1))
}

/// Packs all of `s`, at most [`KEY_BYTES`] long, into a `(lo, hi)` key.
#[inline(always)]
pub(crate) fn pack(s: &[u8]) -> (u64, u64) {
    debug_assert!(s.len() <= KEY_BYTES);
    match (s.first_chunk::<8>(), s.last_chunk::<8>()) {
        (Some(a), Some(b)) => {
            let unused = 8 * (16 - s.len()) as u32;
            let hi = u64::from_le_bytes(*b).checked_shr(unused).unwrap_or(0);
            (u64::from_le_bytes(*a), hi)
        }
        _ => (load_short(s), 0),
    }
}

/// Counts the leading ASCII letters and digits of eight packed bytes, and
/// returns the bytes with ASCII uppercase letters lowercased.
#[inline(always)]
pub(crate) fn scan_alnum(x: u64) -> (usize, u64) {
    const ONES: u64 = u64::MAX / 0xFF;
    const HIGH: u64 = ONES << 7;
    // Per byte with the top bit clear: sets the top bit when `b >= bound`.
    let at_least = |bytes: u64, bound: u8| bytes + ONES * u64::from(0x80 - bound);
    let ascii = !x & HIGH;
    let low = x & !HIGH;
    let folded = low | (ONES * 0x20);
    let letters = at_least(folded, b'a') & !at_least(folded, b'z' + 1) & ascii;
    let digits = at_least(low, b'0') & !at_least(low, b'9' + 1) & ascii;
    let other = !(letters | digits) & HIGH;
    // 0x80 >> 2 is the 0x20 that separates the cases.
    (other.trailing_zeros() as usize / 8, x | (letters >> 2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn index(words: &[&str], skip: usize, head: usize) -> (Pieces, PieceMap) {
        let mut pieces = Pieces::default();
        let mut map = PieceMap::with_capacity(words.len(), 8 + words.len(), skip, head);
        for (id, word) in words.iter().enumerate() {
            let span = pieces.push_text(word).unwrap();
            assert!(pieces.bind(id as u32, span));
            map.insert(&pieces, id as u32);
        }
        (pieces, map)
    }

    /// Deterministic words over a tiny alphabet, so prefixes collide a lot.
    fn words(count: usize, max_chars: usize, mut seed: u64) -> Vec<String> {
        let mut next = move || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as usize
        };
        (0..count)
            .map(|_| {
                let len = 1 + next() % max_chars;
                (0..len)
                    .map(|_| ['a', 'b', 'я', '語', '😀'][next() % 5])
                    .collect()
            })
            .collect()
    }

    #[test]
    fn packs_every_length() {
        let bytes: Vec<u8> = (1..=16).collect();
        for n in 0..=16 {
            let mut padded = [0_u8; 16];
            padded[..n].copy_from_slice(&bytes[..n]);
            let want = u128::from_le_bytes(padded);
            if n <= KEY_BYTES {
                let (lo, hi) = pack(&bytes[..n]);
                assert_eq!(u128::from(hi) << 64 | u128::from(lo), want, "{n}");
            }
            assert_eq!(load(&bytes[..n], 0), want as u64, "{n}");
        }
    }

    #[test]
    fn longest_prefix_matches_a_naive_scan() {
        let mut vocab = words(3000, 5, 1);
        // Keys longer than the packed form and than the length bits.
        vocab.extend(words(300, 40, 2));
        vocab.extend(["a".repeat(400), "a".repeat(290), "語".repeat(60)]);
        vocab.sort();
        vocab.dedup();
        let refs: Vec<&str> = vocab.iter().map(String::as_str).collect();
        let known: HashMap<&str, u32> = refs.iter().copied().zip(0..).collect();

        let mut texts = words(2000, 60, 3);
        texts.extend(vocab.iter().map(|w| format!("{w}b")));
        texts.extend(vocab.iter().cloned());
        texts.extend(["a".repeat(500), "語".repeat(61), "x".to_string()]);
        for head in [4, AddedTokens::HEAD] {
            let (pieces, map) = index(&refs, 0, head);
            for text in &texts {
                let naive = (1..=text.len())
                    .rev()
                    .filter(|&len| text.is_char_boundary(len))
                    .find_map(|len| known.get(&text[..len]).map(|&id| (id, len)));
                let bytes = text.as_bytes();
                assert_eq!(map.longest_prefix(&pieces, bytes), naive, "{text}");
                let whole = known.get(text.as_str()).copied();
                assert_eq!(map.get(&pieces, bytes), whole);
            }
        }
    }

    #[test]
    fn packed_keys_agree_with_slices() {
        let refs = [
            "a",
            "ab",
            "abcdefgh",
            "abcdefghi",
            "abcdefghijklmno",
            "x",
            "x\0",
        ];
        let (pieces, map) = index(&refs, 0, 4);
        for probe in refs
            .iter()
            .copied()
            .chain(["abc", "abcdefghij", "x\0\0", "b"])
        {
            let b = probe.as_bytes();
            let packed = map.get_key(load(b, 0), load(b, 8), b.len());
            assert_eq!(packed, map.get(&pieces, b), "{probe:?}");
            assert_eq!(packed.is_some(), refs.contains(&probe), "{probe:?}");
            assert_eq!(
                map.longest_key_prefix(load(b, 0), load(b, 8), b.len()),
                map.longest_prefix(&pieces, b),
                "{probe:?}"
            );
        }
    }

    #[test]
    fn skipped_prefixes_are_not_part_of_the_key() {
        let (pieces, map) = index(&["##ing", "##", "##ed"], 2, 4);
        assert_eq!(map.longest_prefix(&pieces, b"ingot"), Some((0, 3)));
        assert_eq!(map.get(&pieces, b"ed"), Some(2));
        assert_eq!(map.get(&pieces, b"##ed"), None);
    }

    #[test]
    fn reinserted_key_replaces_the_old_id() {
        let (mut pieces, mut map) = index(&["same"], 0, 4);
        let span = pieces.push_text("same").unwrap();
        assert!(pieces.bind(5, span));
        assert_eq!(map.insert(&pieces, 5), Some(0));
        assert_eq!(map.get(&pieces, b"same"), Some(5));
        pieces.unbind(5);
        assert_eq!(pieces.id_bound(), 1);
    }

    #[test]
    fn ids_are_bound_once() {
        let (mut pieces, _) = index(&["a"], 0, 4);
        let same = pieces.push_text("a").unwrap();
        let other = pieces.push_text("b").unwrap();
        assert!(pieces.bind(0, same));
        assert!(!pieces.bind(0, other));
    }

    #[test]
    fn added_tokens_prefer_the_leftmost_then_longest() {
        let long = "長".repeat(30);
        let tokens = vec![
            ("你", 1),
            ("你好", 2),
            ("[UNK]", 0),
            (long.as_str(), 3),
            ("你", 9),
        ];
        let added = AddedTokens::build(tokens).unwrap();
        let scan = |text: &str| {
            let mut at = 0;
            let mut out = Vec::new();
            while let Some((start, end, id)) = added.next_match(text.as_bytes(), at) {
                out.push((&text[start..end], id));
                at = end;
            }
            out.iter()
                .map(|&(t, id)| (t.to_string(), id))
                .collect::<Vec<_>>()
        };
        let own = |v: &[(&str, u32)]| {
            v.iter()
                .map(|&(t, i)| (t.to_string(), i))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            scan("x你好你 [UNK][UN"),
            own(&[("你好", 2), ("你", 1), ("[UNK]", 0)])
        );
        assert_eq!(scan(&format!("長{long}")), own(&[(&long, 3)]));
        assert_eq!(scan("plain"), own(&[]));
    }

    #[test]
    fn median_counts_characters() {
        let (pieces, _) = index(&["a", "日本", "abcd"], 0, 4);
        assert_eq!(pieces.median_chars(), 2);
        let (even, _) = index(&["ab", "abcd"], 0, 4);
        assert_eq!(even.median_chars(), 3);
        assert_eq!(Pieces::default().median_chars(), 1);
    }

    #[test]
    fn scan_alnum_matches_bytewise() {
        for b in 0..=255_u8 {
            for pos in [0_usize, 3, 7] {
                let mut bytes = *b"Ab9zZ0aQ";
                bytes[pos] = b;
                let (n, lowered) = scan_alnum(u64::from_le_bytes(bytes));
                let want = bytes.iter().position(|c| !c.is_ascii_alphanumeric());
                assert_eq!(n, want.unwrap_or(8), "byte {b:#x} at {pos}");
                assert_eq!(lowered.to_le_bytes()[..n], bytes.to_ascii_lowercase()[..n]);
            }
        }
    }

    #[test]
    fn drop_prefix_drops_leading_bytes() {
        let s = b"abcdefghijklmnop";
        for n in 0..=16 {
            let want = (load(&s[n..], 0), load(&s[n..], 8));
            assert_eq!(drop_prefix(load(s, 0), load(s, 8), n), want, "n = {n}");
        }
    }
}

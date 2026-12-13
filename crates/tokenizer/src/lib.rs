//! # ferrum-tokenizer
//!
//! A byte-level Byte-Pair-Encoding tokenizer.
//!
//! * IDs `0..=255` are the raw bytes `0x00..=0xFF`, so any input can be encoded.
//! * IDs `256..=258` are the special tokens `<BOS>`, `<EOS>` and `<PAD>`.
//! * IDs `259..V` are learned merges, numbered by rank (`259 + rank`).
//!
//! A tokenizer can also be imported from a Hugging Face `tokenizer.json` (byte-level BPE,
//! as used by SmolLM2, GPT-2 and Qwen2; see [`hf`]). Such a tokenizer keeps that file's id
//! layout, special tokens and pre-tokenizer, and encodes and decodes exactly like it.
//!
//! See `docs/02-tokenizer.md` for the full design.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::fs;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use rayon::prelude::*;
use regex::Regex;
use serde::{Deserialize, Serialize};

pub mod hf;

/// Number of raw byte tokens.
pub const NUM_BYTE_TOKENS: u32 = 256;
/// Beginning-of-sequence token id.
pub const BOS_ID: u32 = 256;
/// End-of-sequence token id.
pub const EOS_ID: u32 = 257;
/// Padding token id (also the conventional `ignore_index` for the loss).
pub const PAD_ID: u32 = 258;
/// First id assigned to a learned merge.
pub const FIRST_MERGE_ID: u32 = 259;

/// Special tokens with their textual names, in id order.
pub const SPECIAL_TOKENS: [(&str, u32); 3] = [("<BOS>", BOS_ID), ("<EOS>", EOS_ID), ("<PAD>", PAD_ID)];

/// GPT-2-style pre-tokenization pattern adapted to the `regex` crate (no look-around).
///
/// Splits contractions, words (with an optional leading space), numbers, punctuation runs
/// and whitespace runs. The alternation is exhaustive, so pre-tokenization is lossless.
pub const PRETOKENIZE_PATTERN: &str = r"'(?i:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+";

/// Returns `true` if `id` is one of the special tokens.
#[inline]
pub fn is_special(id: u32) -> bool {
    (BOS_ID..FIRST_MERGE_ID).contains(&id)
}

/// Byte-level BPE tokenizer.
#[derive(Debug, Clone)]
pub struct ByteLevelBpeTokenizer {
    /// Ordered merge table: `(left, right, new_id)`. The index is the merge rank.
    merges: Vec<(u32, u32, u32)>,
    /// `(left, right) -> (new_id, rank)` for O(1) merge lookup while encoding.
    merge_map: HashMap<(u32, u32), (u32, usize)>,
    /// `id -> bytes`. Special tokens map to an empty byte string.
    vocab: Vec<Vec<u8>>,
    /// Compiled pre-tokenizer.
    pattern: Regex,
    /// Everything that differs between a native and an imported tokenizer.
    layout: Layout,
}

/// Id layout, special tokens and pre-tokenization. [`Layout::Native`] is FerrumLM's own
/// fixed layout (see the crate docs); [`Layout::Imported`] comes from a `tokenizer.json`.
#[derive(Debug, Clone)]
enum Layout {
    Native,
    Imported(Box<hf::Imported>),
}

impl Default for ByteLevelBpeTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl ByteLevelBpeTokenizer {
    /// Creates an untrained tokenizer: 256 byte tokens plus 3 specials, no merges.
    pub fn new() -> Self {
        let mut vocab: Vec<Vec<u8>> = (0..NUM_BYTE_TOKENS).map(|b| vec![b as u8]).collect();
        vocab.extend(SPECIAL_TOKENS.iter().map(|_| Vec::new()));
        Self {
            merges: Vec::new(),
            merge_map: HashMap::new(),
            vocab,
            pattern: Regex::new(PRETOKENIZE_PATTERN).expect("pre-tokenizer regex is valid"),
            layout: Layout::Native,
        }
    }

    /// Whether this is a FerrumLM-trained tokenizer (fixed id layout; can be trained
    /// further and saved) rather than one imported from a `tokenizer.json`.
    pub fn is_native(&self) -> bool {
        matches!(self.layout, Layout::Native)
    }

    /// The id prepended by `encode(.., add_bos = true, ..)`, if this tokenizer uses one.
    /// Imported tokenizers prepend nothing, matching Hugging Face `tokenizers` for models
    /// (such as SmolLM2) whose `tokenizer.json` has no post-processor.
    pub fn bos_id(&self) -> Option<u32> {
        match &self.layout {
            Layout::Native => Some(BOS_ID),
            Layout::Imported(i) => i.bos,
        }
    }

    /// The id appended by `encode(.., add_eos = true)`, and the first of [`Self::stop_ids`].
    pub fn eos_id(&self) -> u32 {
        match &self.layout {
            Layout::Native => EOS_ID,
            Layout::Imported(i) => i.stop[0],
        }
    }

    /// Ids that end generation.
    pub fn stop_ids(&self) -> &[u32] {
        match &self.layout {
            Layout::Native => &[EOS_ID],
            Layout::Imported(i) => &i.stop,
        }
    }

    /// Id of a special token by its text (`<BOS>`, or `<|im_end|>` for an imported one).
    pub fn special_id(&self, text: &str) -> Option<u32> {
        match &self.layout {
            Layout::Native => SPECIAL_TOKENS.iter().find(|(s, _)| *s == text).map(|&(_, id)| id),
            Layout::Imported(i) => i.added.iter().find(|a| a.content == text).map(|a| a.id),
        }
    }

    /// Whether `id` is a special token, which decodes to nothing.
    pub fn is_special_id(&self, id: u32) -> bool {
        match &self.layout {
            Layout::Native => is_special(id),
            Layout::Imported(i) => i.added.iter().any(|a| a.id == id && a.special),
        }
    }

    /// Total vocabulary size: `259 + merges.len()`.
    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// The ordered merge table `(left, right, new_id)`.
    pub fn merges(&self) -> &[(u32, u32, u32)] {
        &self.merges
    }

    /// Raw bytes of a token (empty for specials and out-of-range ids).
    #[inline]
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.vocab.get(id as usize).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Splits `text` into pre-tokens. The pre-tokens concatenate back to `text` exactly.
    pub fn pre_tokenize<'a>(&self, text: &'a str) -> Vec<&'a str> {
        if let Layout::Imported(i) = &self.layout {
            return i.pre_tokenize(text);
        }
        let mut out = Vec::new();
        let mut last = 0;
        for m in self.pattern.find_iter(text) {
            if m.start() > last {
                // Defensive: the pattern is exhaustive, but never drop input.
                out.push(&text[last..m.start()]);
            }
            out.push(m.as_str());
            last = m.end();
        }
        if last < text.len() {
            out.push(&text[last..]);
        }
        out
    }

    /// Decodes ids to text by direct `vocab[id]` lookup and byte concatenation.
    ///
    /// Special tokens and unknown ids contribute no bytes; invalid UTF-8 becomes U+FFFD.
    pub fn decode(&self, ids: &[u32]) -> String {
        let total: usize = ids.iter().map(|&id| self.token_bytes(id).len()).sum();
        let mut bytes = Vec::with_capacity(total);
        for &id in ids {
            bytes.extend_from_slice(self.token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Trains a tokenizer on `corpus` until the vocabulary reaches `vocab_size`
    /// (or no adjacent pairs remain, whichever comes first).
    ///
    /// Word and initial pair frequencies are counted in parallel with Rayon (per-thread
    /// maps, tree-reduced). After each merge only the words containing the merged pair are
    /// updated, so a merge costs time proportional to how often its pair occurs rather than
    /// to the corpus size. Ties are broken by the smallest `(left, right)` pair, so training
    /// is deterministic regardless of thread count.
    pub fn train(corpus: &str, vocab_size: usize) -> Self {
        // Always native: an imported tokenizer's layout cannot grow by training.
        let mut tok = Self::new();
        let num_merges = vocab_size.saturating_sub(FIRST_MERGE_ID as usize);
        if num_merges == 0 {
            return tok;
        }

        // 1. Unique pre-tokens with frequencies.
        let word_counts = tok.count_words(corpus);
        let mut words: Vec<(Vec<u32>, u64)> = word_counts
            .into_iter()
            .filter(|(w, _)| w.len() >= 2)
            .map(|(w, c)| (w.bytes().map(u32::from).collect(), c))
            .collect();

        // 2. Pair counts (in parallel), which words contain each pair, and a max-heap of
        //    (count, smallest pair first) candidates.
        let mut counts = count_pairs(&words);
        let mut containing: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for (i, (w, _)) in words.iter().enumerate() {
            for pair in w.windows(2) {
                let list = containing.entry((pair[0], pair[1])).or_default();
                if list.last() != Some(&i) {
                    list.push(i);
                }
            }
        }
        let mut heap: BinaryHeap<(u64, Reverse<(u32, u32)>)> = counts.iter().map(|(&p, &c)| (c, Reverse(p))).collect();

        // 3. Greedy merge loop. Only words containing the merged pair are touched: their old
        //    pairs are subtracted, the merge applied, and their new pairs added back. Heap
        //    entries whose count is stale are skipped when popped (lazy deletion).
        for _ in 0..num_merges {
            let best = loop {
                match heap.pop() {
                    None => break None,
                    Some((c, Reverse(pair))) if c > 0 && counts.get(&pair) == Some(&c) => break Some(pair),
                    Some(_) => {}
                }
            };
            let Some((left, right)) = best else { break };
            let new_id = tok.push_merge(left, right);

            let mut touched: HashMap<(u32, u32), u64> = HashMap::new();
            for i in containing.remove(&(left, right)).unwrap_or_default() {
                let (w, c) = &mut words[i];
                for pair in w.windows(2) {
                    let key = (pair[0], pair[1]);
                    *counts.get_mut(&key).expect("pair of a tracked word is counted") -= *c;
                    touched.insert(key, 0);
                }
                merge_pair_in_place(w, left, right, new_id);
                for pair in w.windows(2) {
                    let key = (pair[0], pair[1]);
                    *counts.entry(key).or_default() += *c;
                    touched.insert(key, 0);
                    if key.0 == new_id || key.1 == new_id {
                        let list = containing.entry(key).or_default();
                        if list.last() != Some(&i) {
                            list.push(i);
                        }
                    }
                }
            }
            counts.remove(&(left, right));
            for key in touched.into_keys() {
                match counts.get(&key) {
                    Some(&0) => {
                        counts.remove(&key);
                    }
                    Some(&c) => heap.push((c, Reverse(key))),
                    None => {}
                }
            }
        }
        tok
    }

    /// Counts pre-token frequencies over newline-aligned corpus slices, in parallel.
    fn count_words<'a>(&self, corpus: &'a str) -> HashMap<&'a str, u64> {
        split_at_newlines(corpus, TRAIN_SLICE_BYTES)
            .par_iter()
            .fold(HashMap::new, |mut acc: HashMap<&'a str, u64>, slice| {
                for w in self.pre_tokenize(slice) {
                    *acc.entry(w).or_default() += 1;
                }
                acc
            })
            .reduce(HashMap::new, merge_count_maps)
    }

    /// Rebuilds a tokenizer from an ordered merge table, validating every entry.
    pub fn from_merges(merges: &[(u32, u32, u32)]) -> Result<Self> {
        let mut tok = Self::new();
        for (rank, &(left, right, new_id)) in merges.iter().enumerate() {
            let expected = FIRST_MERGE_ID + rank as u32;
            ensure!(new_id == expected, "merge {rank}: id {new_id} != expected {expected}");
            for part in [left, right] {
                ensure!(part < new_id, "merge {rank}: operand {part} is not an earlier id");
                ensure!(!is_special(part), "merge {rank}: operand {part} is a special token");
            }
            ensure!(!tok.merge_map.contains_key(&(left, right)), "merge {rank}: duplicate pair");
            tok.push_merge(left, right);
        }
        Ok(tok)
    }

    /// Saves the tokenizer as JSON (`version`, `special_tokens`, `merges`). Only native
    /// tokenizers can be saved; an imported one is loaded from its `tokenizer.json`.
    pub fn save(&self, path: &Path) -> Result<()> {
        ensure!(self.is_native(), "an imported tokenizer is not saved in FerrumLM's format; keep its tokenizer.json");
        let file = TokenizerFile {
            version: TOKENIZER_FILE_VERSION,
            special_tokens: SPECIAL_TOKENS.iter().map(|&(s, id)| (s.to_string(), id)).collect(),
            merges: self.merges.iter().map(|&(l, r, id)| [l, r, id]).collect(),
        };
        let json = serde_json::to_string(&file)?;
        fs::write(path, json).with_context(|| format!("writing tokenizer to {}", path.display()))
    }

    /// Loads a tokenizer saved with [`ByteLevelBpeTokenizer::save`].
    pub fn load(path: &Path) -> Result<Self> {
        let json = fs::read_to_string(path).with_context(|| format!("reading tokenizer {}", path.display()))?;
        let file: TokenizerFile = serde_json::from_str(&json).context("parsing tokenizer JSON")?;
        ensure!(file.version == TOKENIZER_FILE_VERSION, "unsupported tokenizer version {}", file.version);
        for &(name, id) in &SPECIAL_TOKENS {
            match file.special_tokens.get(name) {
                Some(&found) if found == id => {}
                Some(&found) => bail!("special token {name} has id {found}, expected {id}"),
                None => bail!("special token {name} missing"),
            }
        }
        let merges: Vec<(u32, u32, u32)> = file.merges.iter().map(|m| (m[0], m[1], m[2])).collect();
        Self::from_merges(&merges)
    }

    /// Appends the merge `(left, right)` with the next rank and returns its new id.
    fn push_merge(&mut self, left: u32, right: u32) -> u32 {
        let rank = self.merges.len();
        let new_id = FIRST_MERGE_ID + rank as u32;
        let mut bytes = self.vocab[left as usize].clone();
        bytes.extend_from_slice(&self.vocab[right as usize]);
        self.vocab.push(bytes);
        self.merges.push((left, right, new_id));
        self.merge_map.insert((left, right), (new_id, rank));
        new_id
    }

    /// Encodes `text` to token ids, replaying merges in strict rank order per pre-token.
    ///
    /// Inputs of at least [`PARALLEL_ENCODE_THRESHOLD`] bytes are encoded in parallel
    /// across pre-tokens; output order is always preserved.
    pub fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 2);
        if let (true, Some(bos)) = (add_bos, self.bos_id()) {
            ids.push(bos);
        }
        match &self.layout {
            Layout::Native => self.encode_text(text, &mut ids),
            // Added tokens (`<|im_end|>`, ...) are matched literally first; the text between
            // them is encoded normally.
            Layout::Imported(i) => {
                for piece in i.split_added(text) {
                    match piece {
                        hf::Piece::Added(id) => ids.push(id),
                        hf::Piece::Text(t) => self.encode_plain(t, &mut ids),
                    }
                }
            }
        }
        if add_eos {
            ids.push(self.eos_id());
        }
        ids
    }

    /// Appends the encoding of `text` to `ids`, treating it as plain text throughout: where
    /// [`Self::encode`] turns a special token's text (`<|im_end|>`) into that token, this
    /// encodes its characters. Use it for text from outside, which must not be able to write
    /// control tokens.
    pub fn encode_plain(&self, text: &str, ids: &mut Vec<u32>) {
        match &self.layout {
            Layout::Imported(i) if i.nfc && !unicode_normalization::is_nfc(text) => {
                let normalized: String = unicode_normalization::UnicodeNormalization::nfc(text).collect();
                self.encode_text(&normalized, ids)
            }
            _ => self.encode_text(text, ids),
        }
    }

    /// Pre-tokenizes `text` and appends the BPE encoding of every pre-token to `ids`.
    fn encode_text(&self, text: &str, ids: &mut Vec<u32>) {
        let chunks = self.pre_tokenize(text);
        if text.len() >= PARALLEL_ENCODE_THRESHOLD {
            let parts: Vec<Vec<u32>> = chunks.par_iter().map(|c| self.encode_chunk(c)).collect();
            for p in parts {
                ids.extend_from_slice(&p);
            }
        } else {
            for c in chunks {
                ids.extend(self.encode_chunk(c));
            }
        }
    }

    /// Applies BPE merges to a single pre-token: repeatedly merge the lowest-rank pair.
    fn encode_chunk(&self, chunk: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = match &self.layout {
            Layout::Native => chunk.bytes().map(u32::from).collect(),
            Layout::Imported(i) if !i.whole.is_empty() && i.whole.contains_key(chunk.as_bytes()) => {
                return vec![i.whole[chunk.as_bytes()]];
            }
            Layout::Imported(i) => {
                chunk.bytes().map(|b| i.byte_ids[b as usize]).filter(|&id| id != hf::NO_TOKEN).collect()
            }
        };
        while ids.len() >= 2 {
            // Find the adjacent pair with the minimum merge rank.
            let best = ids
                .windows(2)
                .filter_map(|w| self.merge_map.get(&(w[0], w[1])).map(|&(id, rank)| (rank, w[0], w[1], id)))
                .min_by_key(|&(rank, ..)| rank);
            let Some((_, left, right, new_id)) = best else { break };
            merge_pair_in_place(&mut ids, left, right, new_id);
        }
        ids
    }
}

/// Text length (bytes) from which [`ByteLevelBpeTokenizer::encode`] runs in parallel.
pub const PARALLEL_ENCODE_THRESHOLD: usize = 64 * 1024;

/// On-disk format version written by [`ByteLevelBpeTokenizer::save`].
pub const TOKENIZER_FILE_VERSION: u32 = 1;

/// Serialized form. Only merges are stored; `vocab` and `merge_map` are derived on load.
#[derive(Serialize, Deserialize)]
struct TokenizerFile {
    version: u32,
    special_tokens: BTreeMap<String, u32>,
    merges: Vec<[u32; 3]>,
}

/// Approximate size of the corpus slices that word counting distributes over threads.
const TRAIN_SLICE_BYTES: usize = 256 * 1024;

/// Splits `text` into slices of roughly `target` bytes, cutting only after a `'\n'`.
fn split_at_newlines(text: &str, target: usize) -> Vec<&str> {
    let mut slices = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let tentative = (start + target).min(text.len());
        let end = match text[tentative..].find('\n') {
            Some(off) => tentative + off + 1,
            None => text.len(),
        };
        slices.push(&text[start..end]);
        start = end;
    }
    slices
}

/// Merges two frequency maps, consuming the smaller into the larger.
fn merge_count_maps<K: std::hash::Hash + Eq>(mut a: HashMap<K, u64>, mut b: HashMap<K, u64>) -> HashMap<K, u64> {
    if a.len() < b.len() {
        std::mem::swap(&mut a, &mut b);
    }
    for (k, v) in b {
        *a.entry(k).or_default() += v;
    }
    a
}

/// Frequency of every adjacent symbol pair, weighted by word count (Rayon fold + reduce).
fn count_pairs(words: &[(Vec<u32>, u64)]) -> HashMap<(u32, u32), u64> {
    words
        .par_iter()
        .fold(HashMap::new, |mut acc: HashMap<(u32, u32), u64>, (w, c)| {
            for pair in w.windows(2) {
                *acc.entry((pair[0], pair[1])).or_default() += c;
            }
            acc
        })
        .reduce(HashMap::new, merge_count_maps)
}

/// Replaces every non-overlapping occurrence of `(left, right)` (scanning left to right)
/// with `new_id`, compacting `ids` in place.
fn merge_pair_in_place(ids: &mut Vec<u32>, left: u32, right: u32, new_id: u32) {
    let mut read = 0;
    let mut write = 0;
    let n = ids.len();
    while read < n {
        if read + 1 < n && ids[read] == left && ids[read + 1] == right {
            ids[write] = new_id;
            read += 2;
        } else {
            ids[write] = ids[read];
            read += 1;
        }
        write += 1;
    }
    ids.truncate(write);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_vocabulary_layout() {
        let tok = ByteLevelBpeTokenizer::new();
        assert_eq!(tok.vocab_size(), 259);
        assert_eq!(tok.token_bytes(0), &[0u8]);
        assert_eq!(tok.token_bytes(255), &[255u8]);
        for (_, id) in SPECIAL_TOKENS {
            assert!(is_special(id));
            assert!(tok.token_bytes(id).is_empty());
        }
        assert!(!is_special(255) && !is_special(FIRST_MERGE_ID));
    }

    #[test]
    fn pre_tokenize_splits_words_numbers_punctuation() {
        let tok = ByteLevelBpeTokenizer::new();
        let parts = tok.pre_tokenize("Hello, world! It's 2024.");
        assert_eq!(parts, vec!["Hello", ",", " world", "!", " It", "'s", " 2024", "."]);
    }

    #[test]
    fn pre_tokenize_is_lossless() {
        let tok = ByteLevelBpeTokenizer::new();
        for text in [
            "",
            "   leading and trailing   ",
            "tabs\tand\nnewlines\r\n\n",
            "fn main() { println!(\"{}\", 1 + 2); }",
            "naïve café — 日本語テキスト 🦀🔥",
            "they'll we've I'M",
        ] {
            assert_eq!(tok.pre_tokenize(text).concat(), text);
        }
    }

    #[test]
    fn decode_skips_specials_and_unknown_ids() {
        let tok = ByteLevelBpeTokenizer::new();
        let ids = [BOS_ID, b'h' as u32, b'i' as u32, EOS_ID, PAD_ID, 99_999];
        assert_eq!(tok.decode(&ids), "hi");
    }

    #[test]
    fn decode_invalid_utf8_is_lossy() {
        let tok = ByteLevelBpeTokenizer::new();
        // First two bytes of a three-byte sequence.
        assert_eq!(tok.decode(&[0xE6, 0x97]), "\u{FFFD}");
    }

    #[test]
    fn untrained_encode_is_raw_bytes() {
        let tok = ByteLevelBpeTokenizer::new();
        let ids = tok.encode("hé", true, true);
        assert_eq!(ids, vec![BOS_ID, b'h' as u32, 0xC3, 0xA9, EOS_ID]);
    }

    #[test]
    fn merge_pair_is_left_to_right_non_overlapping() {
        let mut ids = vec![1, 1, 1, 2, 1, 1];
        merge_pair_in_place(&mut ids, 1, 1, 9);
        assert_eq!(ids, vec![9, 1, 2, 9]);
    }

    #[test]
    fn parallel_encode_matches_sequential() {
        let tok = ByteLevelBpeTokenizer::new();
        let text = "parallel encoding keeps order. ".repeat(4000);
        assert!(text.len() >= PARALLEL_ENCODE_THRESHOLD);
        let ids = tok.encode(&text, false, false);
        assert_eq!(ids.len(), text.len());
        assert_eq!(tok.decode(&ids), text);
    }

    const CORPUS: &str = "The quick brown fox jumps over the lazy dog.\n\
        The dog sleeps; the fox runs! Isn't it lovely? We'll see, they've said.\n\
        fn main() { let x = vec![1, 2, 3]; println!(\"{:?}\", x); }\n\
        Numbers: 3.14159, 2718, 1_000_000 and 42.\n\
        Unicode: naïve café, Grüße, 日本語のテキスト, emoji 🦀🔥✨.\n\
        the the the then there these those the the the\n";

    #[test]
    fn train_reaches_requested_vocab_and_compresses() {
        let tok = ByteLevelBpeTokenizer::train(&CORPUS.repeat(20), 400);
        assert_eq!(tok.vocab_size(), 400);
        let ids = tok.encode(CORPUS, false, false);
        assert!(ids.len() * 2 < CORPUS.len(), "{} tokens for {} bytes", ids.len(), CORPUS.len());
        for (rank, &(l, r, id)) in tok.merges().iter().enumerate() {
            assert_eq!(id, FIRST_MERGE_ID + rank as u32);
            assert!(l < id && r < id, "merge {rank} refers to a later id");
            assert!(!is_special(l) && !is_special(r));
        }
    }

    #[test]
    fn round_trip_utf8_code_and_punctuation() {
        let tok = ByteLevelBpeTokenizer::train(&CORPUS.repeat(10), 500);
        for text in [
            CORPUS,
            "Unseen words: zygote, xylophone, quokka!!!",
            "日本語 한국어 العربية Ελληνικά — “quotes” …",
            "🦀 + 🔥 = 🚀; ✨\u{200D}✨",
            "impl<T: Clone> Foo<T> { fn bar(&self) -> Option<&T> { None } }",
            "?!?!... ;;; ::: <<<>>> \"\"'' ```",
            "  multiple   spaces\t\ttabs\n\n\nnewlines  ",
            "",
        ] {
            let ids = tok.encode(text, false, false);
            assert_eq!(tok.decode(&ids), text);
            let with_specials = tok.encode(text, true, true);
            assert_eq!(with_specials.first(), Some(&BOS_ID));
            assert_eq!(with_specials.last(), Some(&EOS_ID));
            assert_eq!(tok.decode(&with_specials), text);
        }
    }

    #[test]
    fn merge_order_on_repeated_bytes() {
        let tok = ByteLevelBpeTokenizer::train("aaaa", 261);
        assert_eq!(tok.merges(), &[(97, 97, 259), (259, 259, 260)]);
        assert_eq!(tok.encode("aaaa", false, false), vec![260]);
        assert_eq!(tok.encode("aaa", false, false), vec![259, 97]);
        assert_eq!(tok.encode("aaaaa", false, false), vec![260, 97]);
    }

    #[test]
    fn encode_applies_lowest_rank_first_not_leftmost() {
        let mut tok = ByteLevelBpeTokenizer::new();
        let bc = tok.push_merge(b'b' as u32, b'c' as u32); // rank 0
        let _ab = tok.push_merge(b'a' as u32, b'b' as u32); // rank 1
                                                            // Leftmost-first would yield [ab, c]; rank order yields [a, bc].
        assert_eq!(tok.encode("abc", false, false), vec![b'a' as u32, bc]);
    }

    #[test]
    fn training_stops_when_no_pairs_remain() {
        let tok = ByteLevelBpeTokenizer::train("ab", 1000);
        assert_eq!(tok.vocab_size(), 260);
        assert_eq!(ByteLevelBpeTokenizer::train(CORPUS, 100).vocab_size(), 259);
    }

    /// The original algorithm: recount every pair from scratch for each merge.
    fn train_by_full_recount(corpus: &str, vocab_size: usize) -> Vec<(u32, u32, u32)> {
        let mut tok = ByteLevelBpeTokenizer::new();
        let num_merges = vocab_size.saturating_sub(FIRST_MERGE_ID as usize);
        let mut words: Vec<(Vec<u32>, u64)> = tok
            .count_words(corpus)
            .into_iter()
            .filter(|(w, _)| w.len() >= 2)
            .map(|(w, c)| (w.bytes().map(u32::from).collect(), c))
            .collect();
        for _ in 0..num_merges {
            let best = count_pairs(&words).into_iter().max_by(|(pa, ca), (pb, cb)| ca.cmp(cb).then_with(|| pb.cmp(pa)));
            let Some(((left, right), _)) = best else { break };
            let new_id = tok.push_merge(left, right);
            words.iter_mut().for_each(|(w, _)| merge_pair_in_place(w, left, right, new_id));
        }
        tok.merges
    }

    #[test]
    fn incremental_training_matches_full_recount() {
        let corpora = [
            CORPUS.repeat(7),
            "aaaaaaaaaa aaaa aaa aa a bbbb abab ababab aabbaabb ".repeat(13),
            "the the the then there these those 日本語 🦀🦀🦀 \n\t  ,,,..;;".repeat(11),
        ];
        for corpus in &corpora {
            for vocab in [262, 300, 420, 800] {
                let fast = ByteLevelBpeTokenizer::train(corpus, vocab);
                assert_eq!(fast.merges(), train_by_full_recount(corpus, vocab).as_slice(), "vocab {vocab}");
            }
        }
    }

    #[test]
    fn training_is_deterministic() {
        let corpus = CORPUS.repeat(5);
        let a = ByteLevelBpeTokenizer::train(&corpus, 350);
        let b = ByteLevelBpeTokenizer::train(&corpus, 350);
        assert_eq!(a.merges(), b.merges());
    }

    #[test]
    fn split_at_newlines_covers_input() {
        let text = "line one\nline two\nthree\n\nfive";
        for target in [1, 4, 10, 1000] {
            let slices = split_at_newlines(text, target);
            assert_eq!(slices.concat(), text);
            for s in &slices[..slices.len() - 1] {
                assert!(s.ends_with('\n'));
            }
        }
    }

    #[test]
    fn save_load_round_trip() {
        let tok = ByteLevelBpeTokenizer::train(&CORPUS.repeat(10), 420);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        tok.save(&path).unwrap();
        let loaded = ByteLevelBpeTokenizer::load(&path).unwrap();
        assert_eq!(loaded.merges(), tok.merges());
        assert_eq!(loaded.vocab_size(), tok.vocab_size());
        for id in 0..tok.vocab_size() as u32 {
            assert_eq!(loaded.token_bytes(id), tok.token_bytes(id));
        }
        assert_eq!(loaded.encode(CORPUS, true, true), tok.encode(CORPUS, true, true));
    }

    #[test]
    fn load_rejects_corrupt_merge_tables() {
        assert!(ByteLevelBpeTokenizer::from_merges(&[(97, 98, 300)]).is_err()); // wrong id
        assert!(ByteLevelBpeTokenizer::from_merges(&[(97, 259, 259)]).is_err()); // self-reference
        assert!(ByteLevelBpeTokenizer::from_merges(&[(256, 97, 259)]).is_err()); // special operand
        assert!(ByteLevelBpeTokenizer::from_merges(&[(97, 98, 259), (97, 98, 260)]).is_err()); // duplicate

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.json");
        fs::write(&path, r#"{"version":1,"special_tokens":{"<BOS>":1},"merges":[]}"#).unwrap();
        assert!(ByteLevelBpeTokenizer::load(&path).is_err());
        fs::write(&path, "not json").unwrap();
        assert!(ByteLevelBpeTokenizer::load(&path).is_err());
    }
}

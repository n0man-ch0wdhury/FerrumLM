//! # ferrum-tokenizer
//!
//! A byte-level Byte-Pair-Encoding tokenizer.
//!
//! * IDs `0..=255` are the raw bytes `0x00..=0xFF`, so any input can be encoded.
//! * IDs `256..=258` are the special tokens `<BOS>`, `<EOS>` and `<PAD>`.
//! * IDs `259..V` are learned merges, numbered by rank (`259 + rank`).
//!
//! See `docs/02-tokenizer.md` for the full design.

use std::collections::HashMap;

use rayon::prelude::*;
use regex::Regex;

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
pub const PRETOKENIZE_PATTERN: &str =
    r"'(?i:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+";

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

    /// Encodes `text` to token ids, replaying merges in strict rank order per pre-token.
    ///
    /// Inputs of at least [`PARALLEL_ENCODE_THRESHOLD`] bytes are encoded in parallel
    /// across pre-tokens; output order is always preserved.
    pub fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
        let chunks = self.pre_tokenize(text);
        let mut ids = Vec::with_capacity(text.len() / 3 + 2);
        if add_bos {
            ids.push(BOS_ID);
        }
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
        if add_eos {
            ids.push(EOS_ID);
        }
        ids
    }

    /// Applies BPE merges to a single pre-token: repeatedly merge the lowest-rank pair.
    fn encode_chunk(&self, chunk: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = chunk.bytes().map(u32::from).collect();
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
}

//! Import of Hugging Face `tokenizer.json` files (byte-level BPE).
//!
//! Supported: a `BPE` model over GPT-2's byte-to-unicode alphabet (SmolLM2, GPT-2, Qwen2,
//! Llama 3), with `ByteLevel`, `Split` and `Digits` pre-tokenizers (alone or in a
//! `Sequence`), added tokens matched literally, and a `TemplateProcessing` post-processor
//! that prepends a BOS token. Anything else (normalizers, SentencePiece-style models with
//! byte fallback, `add_prefix_space`) is rejected with an error rather than encoded wrongly.
//!
//! Encoding works on bytes, not on GPT-2's printable stand-in characters: every vocabulary
//! entry is mapped back to its bytes once, at load. The two are equivalent because the
//! mapping is a bijection between bytes and characters.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use fancy_regex::Regex as FancyRegex;
use regex::Regex;
use serde_json::Value;

use crate::{ByteLevelBpeTokenizer, Layout, PRETOKENIZE_PATTERN};

/// GPT-2's pre-tokenizer pattern, used by `ByteLevel { use_regex: true }`. Unlike
/// [`PRETOKENIZE_PATTERN`] it needs look-ahead (`\s+(?!\S)`), hence `fancy-regex`.
pub const GPT2_PATTERN: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// `byte_ids` entry of a byte without a token. Such bytes are dropped when encoding, as
/// `tokenizers` does for a BPE model without `unk_token` (SmolLM2 has no token for 21 byte
/// values: six control characters and bytes that never occur in UTF-8).
pub(crate) const NO_TOKEN: u32 = u32::MAX;

/// A token from `added_tokens`, matched literally in the input before pre-tokenization.
#[derive(Debug, Clone)]
pub(crate) struct Added {
    pub(crate) id: u32,
    pub(crate) content: String,
    /// Special tokens decode to nothing (like `skip_special_tokens=True`).
    pub(crate) special: bool,
}

/// One pre-tokenization step; each splits every piece produced by the step before.
#[derive(Debug, Clone)]
enum Step {
    /// Regex split keeping both the matches and the text between them (`Isolated`).
    Isolate(FancyRegex),
    /// Digits apart from everything else; each digit alone when `individual`.
    Digits { individual: bool },
}

/// The parts of an imported tokenizer that a native one does not have.
#[derive(Debug, Clone)]
pub(crate) struct Imported {
    /// Id of the single-byte token for each byte value, or [`NO_TOKEN`].
    pub(crate) byte_ids: [u32; 256],
    pub(crate) added: Vec<Added>,
    pub(crate) bos: Option<u32>,
    /// Ids that end generation; never empty.
    pub(crate) stop: Vec<u32>,
    steps: Vec<Step>,
    /// `ignore_merges` (Llama 3): a pre-token that is itself in the vocabulary is emitted as
    /// that token without running merges. Maps token bytes to ids; empty when off.
    pub(crate) whole: HashMap<Vec<u8>, u32>,
    /// Whether text (not added tokens) is put in Unicode NFC before pre-tokenization (Qwen2).
    pub(crate) nfc: bool,
}

/// A run of input text, or an added token found in it.
pub(crate) enum Piece<'a> {
    Text(&'a str),
    Added(u32),
}

impl Imported {
    pub(crate) fn pre_tokenize<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut pieces = vec![text];
        for step in &self.steps {
            let mut next = Vec::with_capacity(pieces.len() * 2);
            for p in pieces {
                match step {
                    Step::Isolate(re) => isolate(re, p, &mut next),
                    Step::Digits { individual } => split_digits(p, *individual, &mut next),
                }
            }
            pieces = next;
        }
        pieces.retain(|p| !p.is_empty());
        pieces
    }

    /// Splits `text` at added tokens: at each position the leftmost occurrence wins, and the
    /// longest token among those starting there.
    pub(crate) fn split_added<'a>(&self, text: &'a str) -> Vec<Piece<'a>> {
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < text.len() {
            let rest = &text[pos..];
            let found = self
                .added
                .iter()
                .filter(|a| !a.content.is_empty())
                .filter_map(|a| rest.find(&a.content).map(|at| (at, std::cmp::Reverse(a.content.len()), a.id)))
                .min();
            match found {
                None => {
                    out.push(Piece::Text(rest));
                    break;
                }
                Some((at, std::cmp::Reverse(len), id)) => {
                    if at > 0 {
                        out.push(Piece::Text(&rest[..at]));
                    }
                    out.push(Piece::Added(id));
                    pos += at + len;
                }
            }
        }
        out
    }
}

/// Splits `text` into the matches of `re` and the text between them.
fn isolate<'a>(re: &FancyRegex, text: &'a str, out: &mut Vec<&'a str>) {
    let mut last = 0;
    for m in re.find_iter(text) {
        let Ok(m) = m else {
            // Backtracking limit: keep the rest whole rather than drop input.
            break;
        };
        if m.start() > last {
            out.push(&text[last..m.start()]);
        }
        out.push(m.as_str());
        last = m.end();
    }
    if last < text.len() {
        out.push(&text[last..]);
    }
}

/// `Digits` pre-tokenizer: numeric characters apart from the rest, one per piece when
/// `individual`, as runs otherwise.
fn split_digits<'a>(text: &'a str, individual: bool, out: &mut Vec<&'a str>) {
    let mut start = 0;
    let mut prev_numeric: Option<bool> = None;
    for (i, c) in text.char_indices() {
        let numeric = c.is_numeric();
        let boundary = match prev_numeric {
            None => false,
            Some(p) => p != numeric || (numeric && individual),
        };
        if boundary {
            out.push(&text[start..i]);
            start = i;
        }
        prev_numeric = Some(numeric);
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
}

/// GPT-2's map from bytes to printable characters (`bytes_to_unicode`).
pub fn byte_to_char() -> [char; 256] {
    let mut printable: Vec<u32> = (u32::from('!')..=u32::from('~')).collect();
    printable.extend(u32::from('¡')..=u32::from('¬'));
    printable.extend(u32::from('®')..=u32::from('ÿ'));
    let mut map = ['\0'; 256];
    let mut extra = 0;
    for b in 0..256u32 {
        map[b as usize] = if printable.contains(&b) {
            char::from_u32(b).expect("printable byte is a char")
        } else {
            extra += 1;
            char::from_u32(255 + extra).expect("shifted byte is a char")
        };
    }
    map
}

/// Bytes of a vocabulary entry written in GPT-2's byte characters.
fn token_to_bytes(token: &str, char_to_byte: &HashMap<char, u8>) -> Result<Vec<u8>> {
    token
        .chars()
        .map(|c| {
            char_to_byte
                .get(&c)
                .copied()
                .with_context(|| format!("token {token:?}: {c:?} is not a byte-level character"))
        })
        .collect()
}

fn as_u32(v: &Value, what: &str) -> Result<u32> {
    v.as_u64().and_then(|n| u32::try_from(n).ok()).with_context(|| format!("{what}: expected a token id, got {v}"))
}

/// Builds the pre-tokenization steps from a `pre_tokenizer` value.
fn parse_pre_tokenizer(v: &Value, steps: &mut Vec<Step>) -> Result<()> {
    if v.is_null() {
        return Ok(());
    }
    let kind = v["type"].as_str().unwrap_or("");
    match kind {
        "Sequence" => {
            for p in v["pretokenizers"].as_array().context("Sequence without pretokenizers")? {
                parse_pre_tokenizer(p, steps)?;
            }
        }
        "ByteLevel" => {
            ensure!(!v["add_prefix_space"].as_bool().unwrap_or(false), "ByteLevel add_prefix_space is not supported");
            if v["use_regex"].as_bool().unwrap_or(true) {
                steps.push(Step::Isolate(FancyRegex::new(GPT2_PATTERN).expect("GPT-2 pattern is valid")));
            }
        }
        "Split" => {
            let pattern = match (&v["pattern"]["Regex"], &v["pattern"]["String"]) {
                (Value::String(r), _) => r.clone(),
                (_, Value::String(s)) => fancy_regex::escape(s).into_owned(),
                _ => bail!("Split pre-tokenizer without a pattern"),
            };
            let behavior = v["behavior"].as_str().unwrap_or("");
            ensure!(behavior == "Isolated", "Split behavior {behavior:?} is not supported (only Isolated)");
            ensure!(!v["invert"].as_bool().unwrap_or(false), "inverted Split is not supported");
            let re = FancyRegex::new(&pattern).with_context(|| format!("Split pattern {pattern:?}"))?;
            steps.push(Step::Isolate(re));
        }
        "Digits" => steps.push(Step::Digits { individual: v["individual_digits"].as_bool().unwrap_or(false) }),
        other => bail!("pre-tokenizer {other:?} is not supported"),
    }
    Ok(())
}

/// The BOS id a `post_processor` prepends to a single sequence, if any.
fn parse_post_processor(v: &Value, ids_by_text: &HashMap<&str, u32>) -> Result<Option<u32>> {
    match v["type"].as_str() {
        None | Some("ByteLevel") => Ok(None),
        Some("Sequence") => {
            let mut bos = None;
            for p in v["processors"].as_array().context("Sequence without processors")? {
                if let Some(id) = parse_post_processor(p, ids_by_text)? {
                    bos = Some(id);
                }
            }
            Ok(bos)
        }
        Some("TemplateProcessing") => {
            let single = v["single"].as_array().context("TemplateProcessing without single")?;
            let mut before = Vec::new();
            for item in single {
                if item.get("Sequence").is_some() {
                    break;
                }
                let name = item["SpecialToken"]["id"].as_str().context("TemplateProcessing item")?;
                before.push(
                    *ids_by_text
                        .get(name)
                        .with_context(|| format!("template token {name} is not in the vocabulary"))?,
                );
            }
            ensure!(before.len() <= 1, "templates adding more than one leading token are not supported");
            let after = single.iter().skip_while(|i| i.get("Sequence").is_none()).skip(1).count();
            ensure!(after == 0, "templates appending tokens are not supported");
            Ok(before.first().copied())
        }
        Some(other) => bail!("post-processor {other:?} is not supported"),
    }
}

impl ByteLevelBpeTokenizer {
    /// Imports a byte-level BPE tokenizer from the text of a Hugging Face `tokenizer.json`.
    ///
    /// `stop` names the tokens that end generation, by text (for example `<|im_end|>`) or
    /// by id; the first is the EOS that `encode(.., add_eos = true)` appends. At least one
    /// must resolve.
    pub fn from_hf_json(json: &str, stop: &[StopToken]) -> Result<Self> {
        let root: Value = serde_json::from_str(json).context("parsing tokenizer.json")?;
        let nfc = match root["normalizer"]["type"].as_str() {
            None => false,
            Some("NFC") => true,
            Some(other) => bail!("normalizer {other:?} is not supported (only NFC)"),
        };
        let model = &root["model"];
        ensure!(model["type"].as_str() == Some("BPE"), "only BPE tokenizers are supported, got {}", model["type"]);
        ensure!(
            !model["byte_fallback"].as_bool().unwrap_or(false),
            "byte_fallback (SentencePiece-style) BPE is not supported"
        );
        for key in ["continuing_subword_prefix", "end_of_word_suffix"] {
            ensure!(model[key].is_null() || model[key] == "", "BPE {key} is not supported");
        }
        let decoder = root["decoder"]["type"].as_str().unwrap_or("");
        ensure!(decoder == "ByteLevel", "decoder {decoder:?} is not supported (only ByteLevel)");

        let char_to_byte: HashMap<char, u8> = byte_to_char().iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let vocab_obj = model["vocab"].as_object().context("BPE vocab")?;
        let mut added = Vec::new();
        for a in root["added_tokens"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
            let content = a["content"].as_str().context("added token content")?.to_string();
            ensure!(
                !a["lstrip"].as_bool().unwrap_or(false) && !a["rstrip"].as_bool().unwrap_or(false),
                "added token {content}: lstrip/rstrip are not supported"
            );
            ensure!(
                !a["single_word"].as_bool().unwrap_or(false),
                "added token {content}: single_word is not supported"
            );
            added.push(Added {
                id: as_u32(&a["id"], "added token")?,
                content,
                special: a["special"].as_bool().unwrap_or(false),
            });
        }

        let max_id = vocab_obj
            .values()
            .map(|v| as_u32(v, "vocab"))
            .chain(added.iter().map(|a| Ok(a.id)))
            .try_fold(0u32, |m, id| id.map(|id| m.max(id)))?;
        let mut vocab: Vec<Vec<u8>> = vec![Vec::new(); max_id as usize + 1];
        let mut ids_by_text: HashMap<&str, u32> = HashMap::with_capacity(vocab_obj.len() + added.len());
        for (text, id) in vocab_obj {
            let id = as_u32(id, "vocab")?;
            ids_by_text.insert(text, id);
            if !added.iter().any(|a| a.id == id) {
                vocab[id as usize] = token_to_bytes(text, &char_to_byte)?;
            }
        }
        for a in &added {
            ids_by_text.insert(&a.content, a.id);
            // Added tokens decode to their literal text, except special ones (to nothing).
            vocab[a.id as usize] = if a.special { Vec::new() } else { a.content.as_bytes().to_vec() };
        }

        let byte_chars = byte_to_char();
        let mut byte_ids = [NO_TOKEN; 256];
        for (b, c) in byte_chars.iter().enumerate() {
            if let Some(&id) = ids_by_text.get(c.to_string().as_str()) {
                byte_ids[b] = id;
            }
        }
        ensure!(byte_ids.iter().filter(|&&id| id != NO_TOKEN).count() >= 128, "not a byte-level vocabulary");

        let mut merges = Vec::new();
        let mut merge_map = HashMap::new();
        for (rank, m) in model["merges"].as_array().context("BPE merges")?.iter().enumerate() {
            let (l, r) = match m {
                Value::String(s) => s.split_once(' ').with_context(|| format!("merge {rank}: {s:?}"))?,
                Value::Array(pair) if pair.len() == 2 => {
                    (pair[0].as_str().context("merge operand")?, pair[1].as_str().context("merge operand")?)
                }
                other => bail!("merge {rank}: unexpected {other}"),
            };
            let id = |t: &str| {
                ids_by_text.get(t).copied().with_context(|| format!("merge {rank}: {t:?} is not in the vocabulary"))
            };
            let (left, right, new_id) = (id(l)?, id(r)?, id(&format!("{l}{r}"))?);
            // A later duplicate never fires (the earlier rank always wins), as in `tokenizers`.
            merge_map.entry((left, right)).or_insert((new_id, rank));
            merges.push((left, right, new_id));
        }

        // Added tokens never come out of BPE, so they are not candidates for whole matches.
        let whole: HashMap<Vec<u8>, u32> = if model["ignore_merges"].as_bool().unwrap_or(false) {
            vocab
                .iter()
                .enumerate()
                .filter(|(id, b)| !b.is_empty() && !added.iter().any(|a| a.id as usize == *id))
                .map(|(id, b)| (b.clone(), id as u32))
                .collect()
        } else {
            HashMap::new()
        };

        let mut steps = Vec::new();
        parse_pre_tokenizer(&root["pre_tokenizer"], &mut steps)?;
        let bos = parse_post_processor(&root["post_processor"], &ids_by_text)?;

        let mut stop_ids = Vec::new();
        for s in stop {
            let id = match s {
                StopToken::Id(id) => Some(*id),
                StopToken::Text(t) => ids_by_text.get(t.as_str()).copied(),
            };
            if let Some(id) = id.filter(|&id| (id as usize) < vocab.len() && !stop_ids.contains(&id)) {
                stop_ids.push(id);
            }
        }
        ensure!(!stop_ids.is_empty(), "none of the stop tokens {stop:?} is in the vocabulary");

        Ok(Self {
            merges,
            merge_map,
            vocab,
            pattern: Regex::new(PRETOKENIZE_PATTERN).expect("pre-tokenizer regex is valid"),
            layout: Layout::Imported(Box::new(Imported { byte_ids, added, bos, stop: stop_ids, steps, whole, nfc })),
        })
    }

    /// Imports the tokenizer of a Hugging Face model directory: `tokenizer.json`, with stop
    /// tokens from `tokenizer_config.json` (`eos_token`) and `generation_config.json`
    /// (`eos_token_id`, a number or a list).
    pub fn from_hf_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("tokenizer.json");
        let json = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let read_json = |name: &str| -> Result<Option<Value>> {
            match std::fs::read_to_string(dir.join(name)) {
                Ok(s) => Ok(Some(serde_json::from_str(&s).with_context(|| format!("parsing {name}"))?)),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(e).with_context(|| format!("reading {name}")),
            }
        };
        let mut stop = Vec::new();
        if let Some(cfg) = read_json("tokenizer_config.json")? {
            match &cfg["eos_token"] {
                Value::String(s) => stop.push(StopToken::Text(s.clone())),
                Value::Object(o) => {
                    if let Some(Value::String(s)) = o.get("content") {
                        stop.push(StopToken::Text(s.clone()));
                    }
                }
                _ => {}
            }
        }
        if let Some(gen) = read_json("generation_config.json")? {
            match &gen["eos_token_id"] {
                Value::Array(ids) => {
                    stop.extend(ids.iter().filter_map(|v| as_u32(v, "eos_token_id").ok()).map(StopToken::Id))
                }
                v @ Value::Number(_) => stop.push(StopToken::Id(as_u32(v, "eos_token_id")?)),
                _ => {}
            }
        }
        if stop.is_empty() {
            stop.push(StopToken::Text("<|endoftext|>".into()));
        }
        Self::from_hf_json(&json, &stop).with_context(|| format!("importing {}", path.display()))
    }
}

/// A token that ends generation, by text or by id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopToken {
    Text(String),
    Id(u32),
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small `tokenizer.json` in SmolLM2's format: GPT-2 bytes, `Digits` then
    /// `ByteLevel`, two special added tokens.
    fn smol_like() -> ByteLevelBpeTokenizer {
        smol_like_with(false)
    }

    /// [`smol_like`], with `Ġhello` (id 263) in the vocabulary although no merge builds it,
    /// and `ignore_merges` as given.
    fn smol_like_with(ignore_merges: bool) -> ByteLevelBpeTokenizer {
        smol_like_normalized(ignore_merges, serde_json::Value::Null)
    }

    /// [`smol_like_with`] with the given `normalizer`.
    fn smol_like_normalized(ignore_merges: bool, normalizer: serde_json::Value) -> ByteLevelBpeTokenizer {
        let chars = byte_to_char();
        // Added tokens first (ids 0, 1), then the 256 byte tokens, then the merges.
        let mut vocab = serde_json::Map::new();
        vocab.insert("<|endoftext|>".into(), 0.into());
        vocab.insert("<|im_end|>".into(), 1.into());
        for (b, c) in chars.iter().enumerate() {
            vocab.insert(c.to_string(), (b + 2).into());
        }
        let merges = ["Ġ t", "h e", "Ġt he", "l l", "e ll"];
        for (i, m) in merges.iter().enumerate() {
            vocab.insert(m.replace(' ', ""), (258 + i).into());
        }
        vocab.insert("Ġhello".into(), 263.into());
        let json = serde_json::json!({
            "added_tokens": [
                {"id": 0, "content": "<|endoftext|>", "special": true, "lstrip": false, "rstrip": false, "single_word": false},
                {"id": 1, "content": "<|im_end|>", "special": true, "lstrip": false, "rstrip": false, "single_word": false},
            ],
            "normalizer": normalizer,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Digits", "individual_digits": true},
                {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
            ]},
            "post_processor": null,
            "decoder": {"type": "ByteLevel"},
            "model": {"type": "BPE", "vocab": vocab, "merges": merges, "byte_fallback": false, "ignore_merges": ignore_merges},
        });
        ByteLevelBpeTokenizer::from_hf_json(&json.to_string(), &[StopToken::Text("<|im_end|>".into())]).unwrap()
    }

    #[test]
    fn byte_map_is_gpt2s() {
        let m = byte_to_char();
        assert_eq!(m[b'!' as usize], '!');
        assert_eq!(m[b' ' as usize], 'Ġ');
        assert_eq!(m[b'\n' as usize], 'Ċ');
        assert_eq!(m[0], 'Ā');
        let distinct: std::collections::HashSet<char> = m.iter().copied().collect();
        assert_eq!(distinct.len(), 256);
    }

    #[test]
    fn gpt2_pre_tokenizer_keeps_one_space_for_the_next_word() {
        let tok = smol_like();
        // `\s+(?!\S)` leaves the last space of a run to prefix the following word.
        assert_eq!(tok.pre_tokenize("a   b"), ["a", "  ", " b"]);
        assert_eq!(tok.pre_tokenize("it's 2024!"), ["it", "'s", " ", "2", "0", "2", "4", "!"]);
        assert_eq!(tok.pre_tokenize("x\n\n"), ["x", "\n\n"]);
    }

    #[test]
    fn encodes_with_merges_added_tokens_and_ids_of_the_file() {
        let tok = smol_like();
        assert!(!tok.is_native());
        assert_eq!(tok.vocab_size(), 264);
        // " the": Ġ t → Ġt (rank 0), h e → he (1), Ġt he → 260 (2): one token.
        // " hello": h e → he (1), l l → ll (3); "e ll" never applies, since e is in he.
        let ids = tok.encode(" the hello<|im_end|>7", true, false);
        let byte = |c: u8| 2 + u32::from(c);
        assert_eq!(ids, [260, byte(b' '), 259, 261, byte(b'o'), 1, byte(b'7')]);
        assert_eq!(tok.decode(&ids), " the hello7", "special tokens decode to nothing");
        assert_eq!(tok.bos_id(), None);
        assert_eq!(tok.stop_ids(), &[1]);
        assert_eq!(tok.special_id("<|endoftext|>"), Some(0));
    }

    #[test]
    fn ignore_merges_emits_whole_vocabulary_pre_tokens() {
        // " hello" is a vocabulary entry that the merges cannot build; checked against
        // `tokenizers` with the same vocabulary.
        let byte = |c: u8| 2 + u32::from(c);
        assert_eq!(smol_like_with(false).encode(" hello", false, false), [byte(b' '), 259, 261, byte(b'o')]);
        assert_eq!(smol_like_with(true).encode(" hello", false, false), [263]);
        // Pre-tokens that are not whole entries still go through the merges.
        assert_eq!(smol_like_with(true).encode(" the", false, false), [260]);
    }

    #[test]
    fn nfc_normalizer_composes_text_but_not_added_tokens() {
        let nfc = smol_like_normalized(false, serde_json::json!({"type": "NFC"}));
        let plain = smol_like();
        let (composed, decomposed) = ("caf\u{e9}<|im_end|>", "cafe\u{301}<|im_end|>");
        // With NFC, e + combining acute encodes as the precomposed é.
        assert_eq!(nfc.encode(decomposed, false, false), nfc.encode(composed, false, false));
        assert_ne!(plain.encode(decomposed, false, false), plain.encode(composed, false, false));
        assert_eq!(nfc.encode(composed, false, false), plain.encode(composed, false, false));
        assert_eq!(*nfc.encode(decomposed, false, false).last().unwrap(), 1, "added token still matched");
        let other = serde_json::json!({"type": "NFKC"});
        let json = serde_json::json!({"normalizer": other, "model": {"type": "BPE"}}).to_string();
        let err = ByteLevelBpeTokenizer::from_hf_json(&json, &[]).unwrap_err().to_string();
        assert!(err.contains("NFKC"), "{err}");
    }
}

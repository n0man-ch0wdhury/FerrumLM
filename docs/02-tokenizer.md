# 02 — Byte-Level BPE Tokenizer

Crate: `crates/tokenizer` (`ferrum-tokenizer`)

## 1. Vocabulary layout

The tokenizer works on **raw bytes**, not Unicode code points. Any input can therefore
be encoded, including invalid UTF-8, emoji and binary data, and no `<UNK>` token is needed.

| ID range       | Meaning                                    | Bytes stored in `vocab[id]`        |
| -------------- | ------------------------------------------ | ---------------------------------- |
| `0 ..= 255`    | the single byte `0x00 ..= 0xFF`            | `[id as u8]`                       |
| `256`          | `<BOS>` beginning of sequence              | none (special)                     |
| `257`          | `<EOS>` end of sequence                    | none (special)                     |
| `258`          | `<PAD>` padding / ignore                   | none (special)                     |
| `259 .. V`     | learned merges, in rank order              | `vocab[a] ++ vocab[b]`             |

```text
vocab: Vec<Vec<u8>>     (indexed directly by token id)
 ┌─────┬─────┬─────┬─────┬───────┬───────┬───────┬──────────┬──────────┬─────
 │ 0x00│ 0x01│ ... │ 0xFF│ <BOS> │ <EOS> │ <PAD> │ "th"     │ "the"    │ ...
 └─────┴─────┴─────┴─────┴───────┴───────┴───────┴──────────┴──────────┴─────
   0     1          255    256     257     258      259        260
```

`vocab_size() = 259 + merges.len()`.

## 2. Pre-tokenization

Merges never cross the boundaries of *pre-tokens*. Without that rule BPE would learn
tokens like `"e t"` or `". T"`, which spend vocabulary on accidents of the corpus.
FerrumLM splits text with a GPT-2-style regex adapted to the `regex` crate, which has
no look-around:

```text
'(?i:[sdmt]|ll|ve|re)                        contractions  ('s 't 'm 'd 'll 've 're)
| ?\p{L}+                                    words, optionally with one leading space
| ?\p{N}+                                    numbers, optionally with one leading space
| ?[^\s\p{L}\p{N}]+                          punctuation / symbols runs
|\s+                                         remaining whitespace runs
```

Pre-tokenization is **lossless**. Every character falls into exactly one class, and any
gap between matches would be emitted as its own chunk (the alternation is exhaustive, so
none appears in practice). Concatenating the pre-tokens gives back the input byte for byte.

Example: `"Hello, world! It's 2024."` →
`["Hello", ",", " world", "!", " It", "'s", " 2024", "."]`

## 3. Training: `train(corpus, vocab_size)`

```text
1. pre-tokenize corpus  ──▶  word → frequency map  (Rayon: per-line-chunk maps, merged)
2. words: Vec<(Vec<u32> symbols, count)>  initialised to raw byte ids
3. repeat (vocab_size − 259) times:
     a. pair counts  = Σ_words Σ_adjacent (a,b) count(word)   (Rayon fold + reduce)
     b. best         = argmax_count, ties → smallest (a,b)     (deterministic)
     c. if no pairs remain: stop early
     d. new_id       = 259 + rank;  merges.push((a, b, new_id))
     e. replace every (a,b) by new_id in every word, left-to-right, non-overlapping
                                                               (Rayon par_iter_mut)
```

### Rayon parallel pair counting

```rust
words.par_iter()
     .fold(HashMap::new, |mut acc, (syms, cnt)| {
         for w in syms.windows(2) { *acc.entry((w[0], w[1])).or_default() += cnt; }
         acc
     })
     .reduce(HashMap::new, merge_maps)
```

Each Rayon worker builds a private map over its share of the unique words. The maps are
merged pairwise in a tree. There is no lock contention, and the cost is
`O(total_symbols / threads + unique_pairs · log threads)`.

Training works on unique words weighted by frequency, not on the raw corpus. That makes
it about 10–100× faster on natural text.

The pair counts are then maintained incrementally. After the parallel initial count, the
trainer keeps:

* `counts: (a, b) → weighted frequency`,
* `containing: (a, b) → indices of the words that contain the pair`,
* a max-heap of `(count, Reverse((a, b)))` candidates with lazy deletion: a popped entry
  is used only if its count still matches `counts`.

A merge of `(a, b)` revisits only the words in `containing[(a, b)]`. It subtracts their
old pairs, merges in place, adds their new pairs, and pushes the changed counts onto the
heap. Only pairs that involve the new id are new to a word, so only those index entries
need adding. A merge therefore costs time proportional to how often its pair occurs, not
to the corpus size. A 4096-vocab tokenizer on a 519 KB corpus trains in 0.02 s instead of
1.17 s with the full recount. A test checks that the merge table is identical to the
full-recount algorithm.

### Tie-breaking

When two pairs have the same count, the one with the smallest `(a, b)` tuple wins.
Training therefore produces the same merges whatever the thread count or `HashMap`
iteration order.

## 4. Data structures

```rust
pub struct ByteLevelBpeTokenizer {
    merges:    Vec<(u32, u32, u32)>,            // (left, right, new_id), index == rank
    merge_map: HashMap<(u32, u32), (u32, usize)>, // (left, right) -> (new_id, rank)
    vocab:     Vec<Vec<u8>>,                    // id -> bytes  (O(1) decode)
    pattern:   Regex,                           // pre-tokenizer
}
```

## 5. Encoding: merge-rank replay

At inference time the rule is: **always apply the lowest-rank merge first.** This
reproduces the order in which training created the merges.

```text
for each pre-token chunk:
    ids = chunk bytes as u32
    loop:
        find adjacent pair (ids[i], ids[i+1]) with minimum rank in merge_map
        if none: break
        replace all non-overlapping occurrences of that pair (left-to-right) by new_id
    output ids
```

Each pass costs `O(len)` HashMap lookups and removes at least one symbol, so a chunk costs
`O(len²)` in the worst case. Chunks are short (words), so this is effectively linear in
the text length. `encode` runs chunks in parallel with Rayon when the input is large
(≥ 64 KiB). The output order is preserved.

```rust
fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32>
```

`add_bos` puts `256` first and `add_eos` puts `257` last.

## 6. Decoding: O(1) lookup

```rust
fn decode(&self, ids: &[u32]) -> String
```

Each id is resolved by indexing `vocab[id]` directly. That is one bounds-checked array
access, with no search and no hashing. The byte slices are concatenated into one
pre-sized `Vec<u8>` and converted with `String::from_utf8_lossy`. Invalid sequences
(for example, a generation cut off mid-character) become `U+FFFD` instead of causing a
panic. Special tokens (`256..=258`) contain no bytes, so they vanish from decoded text.
Ids outside the vocabulary are skipped.

For streaming, `token_bytes(id) -> &[u8]` gives the raw bytes of one token, so callers
can buffer incomplete UTF-8 sequences (see `docs/06`).

## 7. Serialization

`save(path)` writes JSON:

```json
{
  "version": 1,
  "special_tokens": { "<BOS>": 256, "<EOS>": 257, "<PAD>": 258 },
  "merges": [[116, 104, 259], [259, 101, 260], ...]
}
```

JSON object keys must be strings, so only the merges list is stored. `load(path)` rebuilds
`merge_map` and `vocab` from it in `O(V)` and checks that every merge refers to earlier
ids and that `new_id` equals `259 + rank`.

## 8. Tests

* Round trip `decode(encode(s)) == s` on ASCII, multi-byte UTF-8 (CJK, emoji, accents),
  Rust source code, punctuation runs and whitespace runs.
* Merge order: on `"aaaa..."` the first merge is `(a, a)` and the second is
  `(aa, aa)`. The encoder applies the lower rank first.
* Specials: BOS/EOS placement, specials skipped in decode.
* Save/load round trip gives identical encodings.
* Determinism: training twice gives identical merge tables.

## 9. Imported tokenizers

`ByteLevelBpeTokenizer::from_hf_dir` imports a Hugging Face `tokenizer.json` (byte-level
BPE, as in SmolLM2 and GPT-2). Everything above about merges and rank-ordered encoding
applies unchanged. What differs is kept in the tokenizer instead of fixed by convention:
the file's id layout (bytes, specials and merges are not at `0..=255`, `256..=258` and
`259..`), its added tokens (matched literally in the input), its pre-tokenizer pipeline
(`Digits`, `Split`, GPT-2's look-ahead regex through `fancy-regex`), and its BOS and stop
tokens, which callers read through `bos_id`, `eos_id` and `stop_ids`. Imported tokenizers
cannot be trained further or saved in the native format. See
[08 — Running Pretrained Models](08-pretrained-models.md).

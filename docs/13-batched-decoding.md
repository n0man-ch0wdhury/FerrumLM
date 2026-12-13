# 13 — Batched Decoding

Crates: `crates/infer` (`ferrum-infer`), `crates/gpu` (`ferrum-gpu`)

A decode step reads every weight to produce one token, and on a GPU that reading takes most of
the time. Several sequences can share it: one pass takes a token of each, reads the weights
once, and returns a row of logits for each. This chapter covers the engine's side.
`ferrum-cli serve` does not use it yet; its requests still run one after another
([docs/10](10-serving.md)).

## 1. Several sequences in one engine

```rust
let mut engine = engine.with_sequences(4)?;   // a KV-cache for each, forgets what was cached
engine.select(2);                              // the other methods now work on sequence 2
engine.prefill_reusing(&prompt);               // or `extend`, to process a prompt in parts
engine.decode_batch(&[(0, a), (2, b)]);        // a token each, in one pass
let logits = engine.logits_of(2);
```

Each sequence has its own tokens, logits and KV-cache positions. All earlier methods work on the
selected sequence, so an engine with one sequence behaves as before. Sequences join and leave
freely: a batch is simply the list of those that take a step now, at whatever lengths they have.

The KV-cache is `[layer, sequence, position]`, with room for the whole context in every
sequence. Its memory is therefore `n` times that of one, used or not.

## 2. One pass on the GPU

The matrix products do not care which sequence a row belongs to. Three kernels do, since each
token has its own position and its own history. They read both from a table that is written next
to the token ids:

| Kernel | Takes from the table |
| --- | --- |
| `rope_rows` | the token's position |
| `kv_store_rows` | the cache row for its key and value |
| `attention_rows` | both: the sequence's rows end at that one, and there are position + 1 of them |

They share their code with `rope`, `kv_store` and `attention`. Because everything that changes
between steps is in the table and the ids, a batch replays its recorded plan without updating
it. There is one plan per batch size.

The projections use `gemv_rows` ([docs/11](11-speculative-decoding.md) §3), which reads each
weight once for 4 rows. A batch of one takes the ordinary step with the fused kernels.

On the CPU, `decode_batch` runs the sequences one after the other. The results are right, but
there is no gain. If the GPU fails, every sequence is rebuilt on the CPU from its tokens.

## 3. Tests

* The table-driven kernels give the same bits as the ordinary ones run on one token at a time,
  in every cache format.
* 20 sequences of unequal length, in batches whose members change, with a rewind and a sequence
  that starts over, match an engine that holds only that sequence. This runs on the CPU with f32
  and quantized weights, on the GPU in three combinations of formats, with and without Q, K and
  V biases, and with a GPU failure during a batch.

## 4. Measurements

RTX 2050, f16 KV-cache, greedy, 64 steps, all sequences with a prompt of the given length:

| Model | Prompt | 1 | 2 | 4 | 8 | 16 |
| --- | --- | --- | --- | --- | --- | --- |
| Llama 3.2 1B, q8 | 200 | 58 tok/s | 103 | 180 | 197 | 194 |
| Llama 3.2 1B, q8 | 1,500 | 39 tok/s | 69 | 94 | 112 | 113 |
| Qwen2.5 0.5B, f16 | 200 | 75 tok/s | 118 | 213 | 267 | 294 |
| Qwen2.5 0.5B, f16 | 1,500 | 41 tok/s | 70 | 125 | 141 | 168 |

These are totals over all sequences. With 200-token prompts, four sequences together are about
three times as fast as one, and each still gets 45 tok/s (Llama) or 53 (Qwen). From there on,
more sequences mostly divide the same total, because the weights are read once per 4 rows. With
long prompts attention takes a larger share, which grows with every sequence, so the gain is
smaller.

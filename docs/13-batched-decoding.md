# 13 — Batched Decoding

Crates: `crates/infer` (`ferrum-infer`), `crates/gpu` (`ferrum-gpu`)

A decode step reads every weight to produce one token, and on a GPU that reading takes most of
the time. Several sequences can share it: one pass takes a token of each, reads the weights
once, and returns a row of logits for each. This chapter covers the engine's side.
How `ferrum-cli serve` schedules requests on it is in [docs/10](10-serving.md) §2.

## 1. Several sequences in one engine

```rust
let mut engine = engine.with_sequences(4)?;   // room for 4 contexts; forgets what was cached
engine.select(2);                              // the other methods now work on sequence 2
engine.prefill_reusing(&prompt);               // or `extend`, to process a prompt in parts
engine.decode_batch(&[(0, a), (2, b)]);        // a token each, in one pass
engine.decode_batch_with(&[(0, a)], Some((1, &part))); // and a part of a prompt
let logits = engine.logits_of(2);
```

Each sequence has its own tokens, logits and KV-cache positions. All earlier methods work on the
selected sequence, so an engine with one sequence behaves as before. Sequences join and leave
freely: a batch is simply the list of those that take a step now, at whatever lengths they have.

On the GPU the sequences share one pool of KV-cache pages
([docs/09](09-quantization-and-long-context.md) §4). `with_sequences(n)` makes it large enough for
`n` whole contexts. `with_kv_pool(n, tokens)` sets its size, and `reserve(len)` then tells whether a
sequence can grow. `share_prefix(from, len)` makes the selected sequence the first `len` tokens of
another one without running them.

## 2. One pass on the GPU

The matrix products do not care which sequence a row belongs to. Three kernels do, since each
token has its own position and its own history. They read both from a table that is written next
to the token ids, and use the same table for the tokens of a single sequence:

| Kernel | Takes from the table |
| --- | --- |
| `rope` | the token's position |
| `kv_store` | the cache row for its key and value |
| attention | the position, up to which it reads, and the sequence's page table |

Because everything that changes
between steps is in the table and the ids, a batch replays its recorded plan without updating
it. There is one plan per batch size.

The projections use `gemv_rows` ([docs/11](11-speculative-decoding.md) §3), which reads each
weight once for 4 rows. A batch of one takes the ordinary step with the fused kernels.

`decode_batch_with` adds a part of one prompt to the pass. The tiled matrix kernel works on blocks of
64 rows, so a token next to 63 of a prompt costs little, while a pass of its own reads all the weights
again. The prompt's tokens come first, then one of each other sequence. Attention is two dispatches: the
tiled kernel for the prompt, whose tokens share what they read, and the one for single tokens for the
others. The logits needed are those of the prompt's last token and of all that follow it, which are
simply the last rows of the pass.

`extend_batch_into` runs several tokens of each of several sequences and returns the logits of all of
them. Speculative decoding for two generations uses it ([docs/11](11-speculative-decoding.md) §5).

On the CPU, `decode_batch` runs the sequences one after the other. The results are right, but
there is no gain. If the GPU fails, every sequence is rebuilt on the CPU from its tokens.

## 3. Tests

* Tokens of five sequences in one pass match an `f64` reference, in every cache format, and change
  no other cache row.
* 20 sequences of unequal length, in batches whose members change, with a rewind and a sequence
  that starts over, match an engine that holds only that sequence. This runs on the CPU with f32
  and quantized weights, on the GPU in three combinations of formats, with and without Q, K and
  V biases, and with a GPU failure during a batch. Most of the batches also carry a part of a prompt,
  of 1 to 130 tokens, for a sequence that takes no step.

## 4. Measurements

RTX 2050, f16 KV-cache, greedy, 64 steps, all sequences with a prompt of the given length:

| Model | Prompt | 1 | 2 | 4 | 8 | 16 |
| --- | --- | --- | --- | --- | --- | --- |
| Llama 3.2 1B, q8 | 200 | 62 tok/s | 112 | 202 | 218 | 212 |
| Llama 3.2 1B, q8 | 1,500 | 57 tok/s | 97 | 163 | 178 | 175 |
| Qwen2.5 0.5B, f16 | 200 | 90 tok/s | 133 | 245 | 308 | 327 |
| Qwen2.5 0.5B, f16 | 1,500 | 75 tok/s | 116 | 203 | 248 | 271 |

These are totals over all sequences. Four sequences together are about three times as fast as one,
and with 200-token prompts each still gets 51 tok/s (Llama) or 61 (Qwen). From there on, more
sequences mostly divide the same total, because the weights are read once per 4 rows.

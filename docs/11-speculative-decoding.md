# 11 — Speculative Decoding

A decode step reads every weight of the model to produce one token, and reading them takes
most of the time. Checking several *proposed* tokens in one pass reads the weights once for
all of them. Speculative decoding gets its proposals from a much smaller **draft model**.

```bash
ferrum-cli chat --model SmolLM2-1.7B-Instruct --gpu-weights q8 \
  --draft-model SmolLM2-135M-Instruct --prompt "Write a Python function that checks for primes."
```

The code is in `crates/infer/src/speculative.rs`. Both models must have the same vocabulary;
this is checked token by token when they are paired.

## 1. A round

Both KV-caches hold every token so far except the newest.

1. The draft model generates `k` tokens, one at a time (`--draft-tokens`, default 3).
2. The target model runs the newest known token and the `k` proposals in one pass, which
   gives `k + 1` rows of logits (`InferenceEngine::extend_into`).
3. The proposals are checked in order. The first one rejected is replaced, and those after it
   are dropped. If all are accepted, the last row of logits gives one more token.
4. `rewind` removes the dropped positions from both caches.

So a round yields 1 to `k + 1` tokens, all decided by the target model.

## 2. Why the output is the target's

**Greedy.** A proposal is accepted if it is the target's most likely token, so the text is the
same as without a draft. Rounding is the one exception: a pass over several tokens uses other
kernels than a pass over one, so two logits that are equal up to rounding could be ordered
differently. In the measurements below, every text was identical.

**Sampled.** Let `p` be the target's distribution and `q` the draft's, both after temperature,
top-k and top-p. A proposal `x` drawn from `q` is accepted with probability
`min(1, p(x) / q(x))`, and otherwise replaced by a draw from `max(0, p − q)`, normalized.
The accepted part contributes `min(p, q)` to each token and the replacement exactly what is
missing, `p − min(p, q)`, so the result has distribution `p` (Leviathan et al., 2023). The
random numbers are used differently, so a seed gives another text than it does without a draft.

Tests compare greedy output with plain decoding on all three backends, with a draft that is
always right and one that is nearly always wrong, up to the end of the context. They also
check the distribution of 200,000 verified tokens, and the whole loop against plain sampling.

## 3. Products of a few rows

The first version was five times *slower* than plain decoding. The algorithm was right, but
every matrix product was built for either one row or many:

| Backend | What a product of 4 rows cost | Now |
| --- | --- | --- |
| GPU | The tiled kernel computes tiles of 64 rows, however few are used: 8 single-row products in q8 | `gemv_rows`: reads each weight once for 4 rows, at the cost of 1 |
| CPU, f32 | SGEMM packs a copy of the whole weight matrix first | `gemv_rows`: streams the matrix once |
| CPU, quantized | Went through all the weights once per row | Each task computes its columns for up to 16 rows |

One `[2048, 8192]` product on the RTX 2050 (`cargo run --release -p ferrum-gpu --example rows_bench`):

| Rows | f16 | q8 | q4 |
| --- | --- | --- | --- |
| 1 | 0.43 ms | 0.22 ms | 0.16 ms |
| 4 | 0.39 ms | 0.24 ms | 0.21 ms |
| 8 | 0.76 ms | 0.44 ms | 0.37 ms |
| 16 | 1.56 ms | 0.91 ms | 0.71 ms |
| up to 64, tiled | about 1.75 ms | about 1.8 ms | about 1.8 ms |

Since `gemv_rows` works in groups of 4, `k = 3` and `k = 7` use it fully.

**Where to switch.** Short prompts, such as the next message of a chat, take the same path. The
time of `gemv_rows` grows with the rows and that of a tile does not, so one of them wins up to some
number of rows. `gemv_rows` reads the weights once per 4 rows, so this number depends on their size:

| Weights | Up to this many rows | Rows left over after full tiles |
| --- | --- | --- |
| f32 | 12 | 8 |
| f16 | 20 | 8 |
| q8 | 32 | 24 |
| q4, q4g16 | 44 | 36 |

A product of 65 rows is one tile and one row, which go to the kernel that suits each. The second
limit is lower, because a second tile costs less than the first. Before, the limit was 16 rows for
every format, and 65 rows took two tiles.

A whole pass after an empty cache, before and now:

| Tokens | Qwen2.5 0.5B, f16 | Llama 3.2 1B, q8 | SmolLM2 1.7B, q8 |
| --- | --- | --- | --- |
| 16 | 33 ms | 56 ms | 85 ms |
| 17 | 77 → 39 ms | 140 → 70 ms | 211 → 108 ms |
| 24 | 78 ms | 141 → 89 ms | 212 → 135 ms |
| 32 | 79 ms | 142 → 120 ms | 214 → 186 ms |
| 64 | 86 ms | 150 ms | 226 ms |
| 65 | 107 → 96 ms | 237 → 164 ms | 376 → 245 ms |
| 200 | | 451 → 382 ms | 740 → 622 ms |

## 4. Measurements

Draft: SmolLM2-135M. Greedy, 200 tokens on the GPU and 120 on the CPU, `k = 3`. "Accepted" is
the share of proposals kept. (Measured before the faster attention kernels of
[docs/09](09-quantization-and-long-context.md) §1.)

| Target | Prompt | Plain | Speculative | Change | Accepted |
| --- | --- | --- | --- | --- | --- |
| 1.7B, GPU q8 | story | 47.4 tok/s | 54.3 tok/s | +15% | 42% |
| 1.7B, GPU q8 | code | 47.4 tok/s | 83.3 tok/s | +76% | 83% |
| 360M, GPU f16 | story | 96.8 tok/s | 75.3 tok/s | −22% | 49% |
| 360M, GPU f16 | code | 96.2 tok/s | 106.1 tok/s | +10% | 84% |
| 1.7B, CPU q8_0 | story | 12.6 tok/s | 10.5 tok/s | −17% | 34% |
| 1.7B, CPU q8_0 | code | 12.5 tok/s | 18.0 tok/s | +44% | 84% |
| 1.7B, CPU q4_0 | story | 18.7 tok/s | 11.9 tok/s | −36% | 42% |
| 1.7B, CPU q4_0 | code | 18.8 tok/s | 13.4 tok/s | −29% | 63% |
| 360M, CPU f32 | story | 15.5 tok/s | 9.7 tok/s | −37% | 47% |
| 360M, CPU f32 | code | 15.4 tok/s | 13.8 tok/s | −10% | 79% |

Two things decide the result:

* **How much cheaper the draft is.** On the GPU the 135M model runs at 191 tok/s, four times
  the 1.7B's speed but only twice the 360M's. Three proposals then cost more than one step of
  the 360M model before anything is checked.
* **How predictable the text is.** Code repeats itself and stories do not. Longer rounds do
  not help with low acceptance: with `k = 7`, the 1.7B model writes the story at 30.5 tok/s.

Use it for a large target on the GPU. It does not pay with `q4_0` weights on the CPU, or with
a target only a few times larger than the draft.

**Limits.** `k` is fixed rather than adapted to the acceptance rate. `ferrum-cli serve` does
not use a draft model yet. Both models take GPU memory, and both use the same formats.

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

1. The draft model generates `k` tokens, one at a time. `--draft-tokens` sets `k`; without it, the
   engine chooses (§5).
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
differently. In the measurements below, 13 of 14 texts were identical. The other one changes at
token 175, where the two best logits were 26.1781 and 26.1777. The kernels' rounding moves logits by
up to 0.02 there.

**Sampled.** Let `p` be the target's distribution and `q` the draft's, both after temperature,
top-k and top-p. A proposal `x` drawn from `q` is accepted with probability
`min(1, p(x) / q(x))`, and otherwise replaced by a draw from `max(0, p − q)`, normalized.
The accepted part contributes `min(p, q)` to each token and the replacement exactly what is
missing, `p − min(p, q)`, so the result has distribution `p` (Leviathan et al., 2023). The
random numbers are used differently, so a seed gives another text than it does without a draft.
When the engine chooses `k`, the choice depends on measured times, so the same seed can even give
another text each time. With `--draft-tokens` it does not.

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
| up to 64, tiled | about 1.0 ms | about 1.0 ms | about 1.0 ms |

The tiled kernel took about 1.8 ms when speculative decoding was added
([docs/07](07-gpu-backend.md) §6).

Since `gemv_rows` works in groups of 4, `k = 3` and `k = 7` use it fully.

**Where to switch.** Short prompts, such as the next message of a chat, take the same path. The
time of `gemv_rows` grows with the rows and the columns of the weight matrix. That of one row of tiles
does not depend on the number of rows, and grows little with the columns until the tiles fill the GPU. So
`gemv_rows` wins up to some number of rows, which is larger for narrow matrices and for small weights, as
it reads them once per 4 rows. `a + b / columns` fits the measurements:

| Weights | Switch at | 960 columns | 2,048 | 8,192 | Rows left over after full tiles |
| --- | --- | --- | --- | --- | --- |
| f32 | 4 + 12,000 / columns | 16 | 9 | 5 | 0 |
| f16 | 8 + 14,000 / columns | 22 | 14 | 9 | 4 |
| q8 | 12 + 22,000 / columns | 34 | 22 | 14 | 8 |
| q4, q4g16 | 15 + 40,000 / columns | 56 | 34 | 19 | 8 |

A product of 65 rows is one tile and one row, which go to the kernel that suits each. For matrices
with fewer than 2,048 columns a second row of tiles is nearly free, so it takes the rest.

One limit per format, whatever the width, was not enough. It made passes of 9 to 16 tokens of SmolLM2
360M twice as slow (53 instead of 27 ms).

A whole pass after an empty cache, before the faster tiled kernel and now:

| Tokens | Qwen2.5 0.5B, f16 | Llama 3.2 1B, q8 | SmolLM2 1.7B, q8 |
| --- | --- | --- | --- |
| 16 | 33 → 27 ms | 56 → 55 ms | 85 ms |
| 24 | 78 → 45 ms | 89 → 68 ms | 135 → 108 ms |
| 32 | 79 → 46 ms | 120 → 70 ms | 186 → 109 ms |
| 64 | 86 → 54 ms | 150 → 80 ms | 226 → 115 ms |
| 65 | 96 → 57 ms | 164 → 91 ms | 245 → 135 ms |
| 200 | 173 → 100 ms | 382 → 196 ms | 622 → 313 ms |

## 4. Measurements

Draft: SmolLM2-135M. Greedy. "Accepted" is the share of proposals kept at `k = 3`.

### GPU

RTX 2050, f16 KV-cache, 200 tokens. The long prompts have 3,100 to 3,600 tokens. Speeds in tok/s,
without the time for the prompt:

| Target | Prompt | Plain | `k = 1` | `k = 2` | `k = 3` | `k = 7` | Accepted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.7B, q8 | story | 49 | 55 | **61** | **61** | 33 | 42% |
| 1.7B, q8 | code | 48 | 64 | 81 | **90** | 76 | 83% |
| 1.7B, q8 | long, story | 35 | **39** | 38 | 34 | 23 | 55% |
| 1.7B, q8 | long, code | 37 | 46 | 48 | **49** | 42 | 86% |
| 360M, f16 | story | **110** | 91 | 90 | 86 | 56 | 49% |
| 360M, f16 | code | 110 | 98 | 114 | **122** | 109 | 84% |
| 360M, f16 | long, story | **67** | 54 | 54 | 48 | 29 | 59% |
| 360M, f16 | long, code | **70** | 63 | 69 | **70** | 55 | 93% |

Three things decide the result:

* **How much cheaper the draft is.** Three proposals cost a large part of one step of the 360M
  model, before anything is checked.
* **How predictable the text is.** Code repeats itself and stories do not. Longer rounds do not
  help with low acceptance.
* **How long the context is.** A pass reads the weights once for all its tokens, but each token
  reads the whole history for itself. The longer the history, the less a round saves.

**The prompt costs more.** The draft model has to process it too. For the long prompts that takes
1.2 to 1.5 s, next to 10 to 12 s for the 1.7B model. It pays off after about 180 tokens of code, and
after about 500 of the story with `k = 1`.

### CPU

A 12-thread laptop CPU, 120 tokens, `k = 3`, short prompts:

| Target | Prompt | Plain | Speculative | Change | Accepted |
| --- | --- | --- | --- | --- | --- |
| 1.7B, q8_0 | story | 12.6 tok/s | 10.5 tok/s | −17% | 34% |
| 1.7B, q8_0 | code | 12.5 tok/s | 18.0 tok/s | +44% | 84% |
| 1.7B, q4_0 | story | 18.7 tok/s | 11.9 tok/s | −36% | 42% |
| 1.7B, q4_0 | code | 18.8 tok/s | 13.4 tok/s | −29% | 63% |
| 360M, f32 | story | 15.5 tok/s | 9.7 tok/s | −37% | 47% |
| 360M, f32 | code | 15.4 tok/s | 13.8 tok/s | −10% | 79% |

### When to use a fixed `k`

| Case | Recommendation |
| --- | --- |
| 1.7B on the GPU, short prompt | Yes, `k = 3`: +25% on prose, +86% on code |
| 1.7B on the GPU, long prompt, code | Yes, if the answer has more than about 200 tokens |
| 1.7B on the GPU, long prompt, prose | Hardly: `k = 1` gains 12%, and only pays off in long answers |
| 360M on the GPU | No. At best 10% faster, on code |
| CPU | Only for code with a large target in `q8_0` |

## 5. Choosing `k` while generating

The best `k` depends on the models, the device, the length of the context and the text, so by
default the engine finds it (`crates/infer/src/draft_length.rs`). If a proposal is accepted with
probability `a`, a round of `k` yields `1 + a + … + a^k` tokens, for `k` draft steps and one pass of
the target. The engine keeps running estimates of `a` and of these times, and takes the fastest of
`k` = 0, 1, 2, 3 and 7. With `k = 0` it decodes without the draft.

* **Start.** Two rounds with 3 proposals and two without give the first estimates. Times of other
  lengths are interpolated until they are measured.
* **Coming back.** Without proposals there is nothing to accept or reject, so the engine would never
  notice that the text has become predictable. After 15, 60 and then every 240 such rounds, the draft
  catches up with the text in one pass, or a few. Its logits show what it would have proposed for
  each token. The mean of `min(1, q/p)` over the tokens is an unbiased estimate of `a`, and one pass
  gives up to 64 samples of it.
* **Cost.** Catching up is not free. With a draft that never pays, this costs about 5 to 10%.

Same setup as in §4, tok/s; "best fixed" is the best of the `k` above, or plain decoding:

| Target, GPU | Prompt | Plain | Best fixed | Chosen by the engine |
| --- | --- | --- | --- | --- |
| 1.7B, q8 | story | 48 | 59 | 59 |
| 1.7B, q8 | code | 47 | 89 | 88 |
| 1.7B, q8 | long, story | 34 | 37 | 36 |
| 1.7B, q8 | long, code | 35 | 47 | 45 |
| 360M, f16 | story | 104 | 104 (plain) | 95 |
| 360M, f16 | code | 104 | 113 | 104 |
| 360M, f16 | long, story | 64 | 64 (plain) | 59 |
| 360M, f16 | long, code | 67 | 67 (plain) | 60 |

On the CPU, the 1.7B model in `q4_0` writes the story at about 15 tok/s (plain 14.5 to 16.8, `k = 3`
8.9 to 10.5).

So the engine keeps nearly all of the gain where there is one, and limits the loss to about 10%
where there is none. A fixed `k = 3` loses up to 37% there, and `k = 7` up to 57%. If you know that a
pair of models pays, `--draft-tokens 3` is slightly faster.

The tests run the chooser against simulated times, with every share of accepted proposals and with
text that changes.

`ferrum-cli serve` takes the same options and uses the draft model while one or two requests run
([docs/10](10-serving.md) §2).

**Two generations at once** (`Speculator::round_two`). The GPU reads the weights once for 4 rows, and
without proposals two generations use 2 of them. Times of a pass with prompts of 200 tokens:

| Rows | 1 | 2 | 3 | 4 | 6 | 8 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.7B, q8 | 20.4 ms | 24.2 | 26.0 | 27.1 | 48.8 | 51.1 | 76.9 |
| 135M, f16 (draft) | 4.7 ms | 7.2 | 7.6 | 8.2 | | | |

So one proposal for each costs 3 ms in the target and about 8 ms in the draft, while three for each would
double the target's pass. `PairChoice` therefore chooses between a proposal for both, for the one
where more are accepted, and for none. It compares `(2 + a₁ + a₂) / time` with measured times.
A fixed `--draft-tokens` counts as 1 here. The draft's KV-cache holds one context for all. If two long
conversations do not fit, the second goes on without proposals.

**Limits.** In `ferrum-cli chat`, the draft model processes the prompt even if it is not used
afterwards. Both models take GPU memory, and both use the same formats.

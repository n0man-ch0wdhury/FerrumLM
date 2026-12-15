# 09 — Quantization & Long Context

A 1–2B-parameter model in f32 does not fit a 4 GB GPU or a laptop's spare RAM, and the
KV-cache grows with every token of context. This chapter covers what FerrumLM does about
both:

1. Attention with no context limit (an online softmax over tiles of keys).
2. Block-quantized number formats on the CPU (`ferrum-quant`).
3. Quantized weights on the CPU (`InferenceEngine::on_cpu_from`, `--cpu-weights`).
4. Quantized and paged KV-caches (`ferrum-kv`, `--kv-cache`).
5. Measurements.

The GPU's weight formats (`--gpu-weights f16|q8|q4|q4g16`) came earlier and are described
in [docs/07](07-gpu-backend.md) §6.

## 1. Attention without a length limit

The GPU attention kernel used to compute a whole row of scores, `q · k_s` for every
cached position `s`, into workgroup memory, take its max and sum, and then weight the
values. Workgroup memory holds only a few thousand floats, so the row, and the context,
stopped at 2048.

It now walks the keys in tiles of 256, one key per lane, keeping only a running max `m`,
a running sum `l` and, in lane `d`, output dimension `d`'s running weighted sum `acc`:

```text
for each tile of keys s0..s0+256:
    score_s = q·k_s / √d_head                    (one lane per key)
    m_new   = max(m, max_s score_s)              (wg_max)
    p_s     = exp(score_s − m_new)
    c       = exp(m − m_new)                     rescales everything accumulated so far
    l       = l·c + Σ_s p_s                      (wg_sum)
    acc_d   = acc_d·c + Σ_s p_s · v_s[d]          (lane d)
    m       = m_new
out_d = acc_d / l
```

This is FlashAttention's online softmax. Each step's terms are relative to the max seen so
far; when the max grows, `c < 1` shrinks the old terms by exactly the factor that would
have applied had the new max been known from the start, so the result equals the ordinary
softmax. Nothing the length of the context is stored, so any context fits. The cost is one
lane per output dimension (`d_head ≤ 256`; every supported model has 64 or 128). Decode
speed did not change.

**Prompts: 64 queries per workgroup.** With one workgroup per (head, token), every token of a
prompt reads all the keys before it from video memory again, and only `d_head` of the 256
lanes work on the values. Passes of 5 tokens or more therefore use `attention_tile.wgsl`,
which takes 64 query tokens at once. For each tile of 128 keys it computes

```text
S = Q · Kᵀ / √d_head      [64 queries, 128 keys]    16 dimensions at a time
P = exp(S − m_new)        masked where key > query; m, l and O rescaled per query as above
O = O·c + P · V           [64 queries, d_head]      2 × 16 keys at a time
```

Both products have the shape of `matmul_weights` ([docs/07](07-gpu-backend.md) §6): slices staged in
workgroup memory, and an 8×4 block of `S` and one of `O` in each lane's registers. `O` is at most 64
values wide, which is work for half of the lanes, so each half of them adds up half of the keys and
the two sums are put together at the end. Each key and value is read once for 64
queries. One layer's pass of 512 tokens over a 4,096-token context, with Llama 3.2 1B's heads
(`cargo run --release -p ferrum-gpu --example attention_bench`):

| KV format | One token per workgroup | Tiled, 4×4 blocks, 64 keys | Tiled, 8×4 blocks, 128 keys |
| --- | --- | --- | --- |
| f32 | 328 ms | 15.4 ms | 11.2 ms |
| f16 | 278 ms | 14.7 ms | 10.8 ms |
| q8 | 312 ms | 14.6 ms | 11.0 ms |

A pass of 64 tokens or fewer takes 1.5 instead of 2.2 ms. The kernel does about 1.6 TFLOP/s, where
`matmul_weights` reaches 2.5. With the cache reads, the exponentials and both products removed, about 4 of
its 11 ms remained. Fewer registers, fewer barriers and fused multiply-adds for the scores
changed little, so what takes that time is still open.

The tiled kernel does the work of 64 queries however few there are, so it does not suit
shorter passes.

**Decoding.** A single token has no other queries to share its keys with, but it can use the
lanes better. `attention_decode.wgsl` takes passes of up to 4 tokens, and batches of
different sequences ([docs/13](13-batched-decoding.md)):

* All 256 lanes work on the values too: each adds 4 output dimensions for 16 of the 256 keys,
  where 64 lanes went through all 256 keys before.
* Keys and values are loaded four at a time, which is one word in q8 and two in f16.
* Each group of 16 lanes runs an online softmax over its own keys. They are put together once
  at the end, rescaled to the largest `m`, instead of a maximum and a sum over the whole
  workgroup in every tile.

One layer's attention for one token at 4,096 positions:

| KV format | Before | Now |
| --- | --- | --- |
| f32 | 1.64 ms | 0.53 ms |
| f16 | 1.65 ms | 0.33 ms |
| q8 | 1.63 ms | 0.33 ms |

Heads wider than 64, or not a multiple of 4, keep the first kernel for everything.

Long prompts run in chunks of 512 tokens, each attending to the cache rows the earlier ones
wrote. In one pass, Llama 3.2 1B's FFN activation (8,192 wide) would exceed the 65,535
workgroups a dispatch may have from 2,048 tokens on. Chunks also bound the activation
buffers, which would otherwise grow with the prompt.

The test compares against a float64 reference at up to 5,000 positions, including queries
scaled so scores reach the hundreds, where the running max jumps by more than `exp`'s
range between tiles and any mistake in the rescaling shows.

## 2. Block-quantized formats (`ferrum-quant`)

GGML's two basic formats. A row is cut into blocks of 32 values; each block stores one f16
scale `d` and 32 small integers, and value `i` is `d · q_i`:

| Format | Block | Bytes / value | Scale |
| --- | --- | --- | --- |
| `Q8_0` | f16 + 32 × i8 | 1.0625 | `max|x| / 127`, so `q ∈ −127..=127` |
| `Q4_0` | f16 + 16 bytes (32 nibbles) | 0.5625 | chosen per block, `q ∈ −8..=7` |

`Q4_0` stores values 0–15 in the low nibbles and 16–31 in the high nibbles, each as `q + 8`.

A scale per 32 values confines an outlier to its block. With one scale per tensor, a
single large weight would coarsen every other one.

**Choosing `Q4_0`'s scale.** `max|x| / 7` wastes the `−8` code and rounds every value to
steps of `max/7`. Each block instead tries scales from `max/7` to `max/8.5` and keeps the
one with the least squared error. On N(0, 0.02²) weights that lowers the relative error
from 0.098 to 0.086. An exhaustive search over scales reaches only 0.0864, so 16 levels
and one scale per 32 values cannot do much better. (A target of 0.085 is out of reach for
this format.)

**Rounding the scale.** The scale is stored as an f16. If rounding takes it below
`max/127`, the largest value needs more than 127 steps and is clamped. That matters for
small blocks (under about 0.008), whose scales are subnormal f16s with coarse spacing. The
GPU's rounding is the device's choice, and an NVIDIA driver rounded such scales down. So
both the CPU and the GPU quantize with the stored scale, raised one f16 step when needed.

**Dot products.** `vec_dot_q8_0_q8_0` and `vec_dot_q4_0_q8_0` multiply integers, sum each
block in `i32`, and apply the two scales once per block, so the weights are never
expanded. On x86-64 with AVX2, a kernel in GGML's style runs, chosen at run time.
`maddubs` multiplies unsigned bytes by signed ones, so each pair `(a, b)` is fed as
`(|a|, sign(a)·b)`, whose product is the same. `madd` then sums pairs to `i32`.
(`FERRUM_NO_AVX2=1` forces the portable loop.)

`QMatrix` stores a weight matrix `W[k, n]` as `n` quantized rows of `k` values (one per
output), so the blocks lie along the reduction dimension. Its matmul quantizes each
activation row to `Q8_0` once, then takes one dot product per output. Per thread on this
machine's CPU (AVX2, no VNNI), for one activation row:

| Shape `[k, n]` | f32 GEMV (the engine's) | `Q8_0` | `Q4_0` |
| --- | --- | --- | --- |
| 2048 × 2048 | 0.71 ms | 0.48 ms (1.5×) | 0.47 ms (1.5×) |
| 2048 × 8192 | 3.23 ms | 2.15 ms (1.5×) | 1.92 ms (1.7×) |
| 8192 × 2048 | 4.20 ms | 2.09 ms (2.0×) | 1.98 ms (2.1×) |

On all 12 threads the quantized matmuls take 0.09–0.45 ms, 7–10× the single-threaded f32
GEMV. The f32 path is single-threaded, so part of that is threads; the rest is the 4–7×
smaller weights. Each operation still needs two sign instructions per 32 values that VNNI
CPUs (`vpdpbusd`) do not, so the per-core gain is below the 3–4× sometimes quoted.

Tests: round-trip error (`Q8_0` < 0.015, `Q4_0` < 0.09 and at least 10% below `max/7`),
blocks of zeros, an outlier and alternating signs, subnormal scales, the integer dot
product against the f32 dot of the dequantized rows (both code paths), and the matmul
against an f32 matmul at Llama's shapes (`[2048, 2048]`, `[2048, 5632]`; cosine > 0.995).

## 3. Quantized weights on the CPU

`InferenceEngine::on_cpu_from(source, tokenizer, sampler, CpuWeights::Q4_0 | Q8_0)`
(`--cpu-weights q4_0|q8_0`) builds a CPU engine like the GPU's `on_gpu_from`. It reads a
`WeightSource` (a host model, or a Hugging Face checkpoint on disk) one tensor at a time
and keeps only the quantized form:

| Tensor | Format |
| --- | --- |
| Q, K, V, O, gate, up, down projections (over 90% of the parameters) | `Q4_0` or `Q8_0` |
| Embedding table and output head | `Q8_0`: few tensors, and sensitive to error |
| RMSNorm weights, Q/K/V biases, RoPE tables | f32 |

The embedding table is quantized as `[V, d]` rows. Row `t` is token `t`'s embedding,
dequantized on lookup, and it is also row `t` of the transposed output head. So a tied
model keeps one matrix for both, as on the GPU.

Every matrix's input width (`d_model`, `H_q·d_head`, `ffn_dim`) must be a multiple of 32.
That is checked at load, so the hot loops never handle a partial block. The forward pass
mirrors the f32 kernel path and uses the same `KvCacheStorage`, so it works with any
KV-cache format. Its buffers, including the quantized activations, are reused, so a decode
step makes no allocations of its own. Matmuls of under 64K multiply-adds run on the calling
thread, since spreading a few microseconds of work over the pool costs more than it saves.
Larger ones run on rayon's pool, whose job queue allocates a small block every 63 or so
jobs.

## 4. KV-cache formats and pages

### Formats (`--kv-cache`)

| Format | Bytes / value | CPU | GPU |
| --- | --- | --- | --- |
| `f32` (default) | 4 | contiguous rows | one value per word |
| `f16` | 2 | (kept as f32) | two values per word |
| `q8` | 1.0625 | `Q8_0` pages (`ferrum_kv`) | `Q8_0` rows |

For Llama 3.2 1B (16 layers, 8 KV heads of 64) the cache costs 64 KiB per position in f32:
512 MiB at 8,192 tokens. That is 256 MiB in f16 and 136 MiB in q8.

On the GPU each position's row of `H_kv·d_head` values is `row_words` 32-bit words:

```text
f32:  [v0][v1] …                               kv_dim words
f16:  [v1|v0][v3|v2] …                         kv_dim / 2 words
q8:   [q3 q2 q1 q0][q7 q6 q5 q4] … [d1|d0][d3|d2] …
      kv_dim / 4 words of i8                   ceil(kv_dim / 64) words of f16 scales
```

The attention kernel is generated per format (`attention.wgsl`, with each format's
`load_k`/`load_v` from `kv.rs`), as are the weight kernels per weight format.

The projections produce K and V in f32. They go to a small f32 buffer, are rotated
there, and `kv_store` puts them into their cache rows in the cache's format, one invocation per
value (f32), pair of values (f16) or pair of blocks sharing a scale word (q8). Only the fused
kernels of a single token write straight into an f32 cache.

The CPU's paged `Q8_0` and the GPU's q8 rows quantize the same way, and their logits agree
to 10⁻³ of the largest logit.

**q8 suits some models better than others.** Qwen2.5 has biases on its K projection, and in
the first two layers a few of them are huge (up to 130 and 147, against medians of 6 and 1).
Such a key value sets the scale of its whole block, so its 31 neighbours are rounded to
steps of about 1. Both implementations show the loss (§5). Llama 3.2 and SmolLM2 have no
such biases and lose almost nothing. Use f16 for Qwen.

**The format is chosen before allocating.** `on_gpu_from` takes the KV format as a
parameter: at a long context an f32 cache may not fit where a q8 one does, so it must not be
allocated first and then replaced.

### Pages on the CPU (`ferrum-kv`)

A contiguous cache reserves `max_seq_len` positions per sequence whether they are used or
not. `ferrum-kv` instead allocates a fixed **pool of pages** of 16 positions once, and
gives each sequence a **page table**:

```text
SequenceCache { token_len, page_table: [PageId] }     logical page i = positions 16i..16i+16
PageAllocator { free: [PageId] }                      a stack: alloc = pop, release = push
PagedKvCache  { storage: [page][layer][K|V][slot][blocks] in Q8_0 }
```

* **Append.** A sequence takes a page from the free list only when it crosses into a new
  one. When none is left, it gets `CacheError::OutOfPages` (all-or-none for a multi-page
  reserve), never a panic or a reallocation.
* **Truncate and release.** Rewinding (a restarted prompt, or rejected speculative tokens)
  returns only pages wholly past the new end. A finished sequence returns all of its pages.
* **Attention.** For each page, the page's keys and values for one layer are dequantized
  into a `[16, kv_dim]` scratch buffer once. Then every (query, head) pair's online softmax
  (as in §1) advances over its visible slots. No score row and no f32 copy of the cache
  exist.

The CPU engine gives each sequence a pool of its own with `⌈max_seq_len / 16⌉` pages, so there
the format saves memory, and the pages do not.

### Pages on the GPU

The GPU's cache is always paged, in every format, and all sequences of an engine share one pool
(`InferenceEngine::with_kv_pool`). It uses the same `PageAllocator`, with pages of **256**
positions:

```text
k_cache, v_cache   [layer][page][slot 0..256][row_words]
kv_pages           [sequence][logical page] → page
tokens             (position, cache row, page table) of each token in the pass
```

* **Why 256.** The attention kernels read 256 keys per tile, or 64 (`attention_tile`). With pages
  of that size a tile never spans two, so a kernel looks up one page per tile instead of one per
  key. A sequence wastes at most 255 positions. The lookups cost about 1% of the decode speed at
  4,096 tokens, and nothing measurable for prompts and batches.
* **One path.** `rope`, `kv_store` and the attention kernels take each token's place from
  `tokens`. Tokens of one sequence and of several are the same to them, so batches need no kernels
  of their own ([docs/13](13-batched-decoding.md)).
* **Sharing.** Sequences that begin with the same tokens can use the same pages for them
  (`InferenceEngine::share_prefix`). Their page tables then name the same pages, and the allocator
  counts the owners of each, so that a page is free once the last has released it.
* **Copy on write.** The shared part rarely ends at a page boundary, so the last shared page is
  usually partly filled, and both sequences would continue in it. Before a sequence writes to a page
  that another one has too, `reserve` gives it a copy. WebGPU cannot copy within one buffer, so the
  rows go through a small scratch buffer.
* **Running out.** `reserve(len)` takes all pages that a sequence needs, or none and returns
  `false`. Whoever runs several sequences decides what to do then;
  [docs/10](10-serving.md) §2 describes the server's way. With one sequence, or a whole context
  for each, it cannot happen.

Tests (`crates/kv`):
- **Wrap-around:** a 4-page pool filled by two interleaved sequences. The 65th position is
  refused, one sequence is freed, and 32 more positions fit, with every row reading back
  exactly as quantized.
- **Truncation:** frees whole pages only.
- **Paged attention (CPU):** equals contiguous attention over the same rows, across page
  boundaries, with the sequence's pages out of order.

Tests for the GPU (`crates/gpu`, `crates/infer`):
- **Kernels:** attention matches an `f64` reference with the pages handed out from last to first
  and interleaved between sequences, in every format.
- **Pool:** three sequences grow in turns until the pool is empty. One is refused a page and gets
  it after another rewinds. All logits match those of an engine with only that sequence.
- **Sharing:** sequences take prefixes from each other, at and off page boundaries, then go on with
  different tokens. Each matches an engine that ran its text alone, as does the one they took it
  from, and no page is lost. The test fails if the copy is left out.

## 5. Measurements

Measured on an RTX 2050 (4 GB) and a 12-thread AVX2 laptop CPU, with sleep blocked (a
suspend wipes GPU memory: [docs/07](07-gpu-backend.md) §6). The prompt fills the context
except for the last 64 tokens, which are decoded greedily. TTFT is the time to run the prompt.

**GPU, Llama 3.2 1B, q8 weights:**

| Context | KV format | KV-cache | TTFT, one token per workgroup | TTFT, tiled attention | TTFT, faster products | TTFT, 8×4 attention | Decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 512 | f16 | 16 MiB | | | 0.38 s | | 60.8 tok/s |
| 2048 | f32 | 128 MiB | 8.13 s | 3.67 s | 1.90 s | 1.84 s | 51.9 tok/s |
| 2048 | q8 | 34 MiB | 7.35 s | 3.68 s | 1.89 s | 1.83 s | 53.1 tok/s |
| 4096 | f32 | 256 MiB | 25.9 s | 8.02 s | 4.41 s | 4.13 s | 44.1 tok/s |
| 4096 | q8 | 68 MiB | 25.4 s | 7.96 s | 4.31 s | 4.05 s | 48.0 tok/s |
| 8192 | f16 | 256 MiB | | 18.1 s | 10.8 s | 9.70 s | 40.8 tok/s |
| 16384 | f16 | 512 MiB | | 44.5 s | 29.7 s | 25.3 s | 30.9 tok/s |

(The last three columns are from one run each.) The products with the weights are described in
[docs/07](07-gpu-backend.md) §6. Qwen2.5-0.5B, q8 weights and an f16 cache, at 4,096: 15.1 s, then
3.42 s and 2.09 s, now 1.90 s.

The KV format hardly changes the prompt's time. At a 40,960-token context the f32 cache (2.5 GiB)
does not fit beside the weights and loading fails with an out-of-memory error. The f16
(1,280 MiB) and q8 (680 MiB) caches load and run.

**Prompts.** From 2,048 to 4,096 tokens, TTFT grows 2.3×, where it grew 3.2× with one
workgroup per token: most of the time goes to products with the weights, which grow linearly. Above
that attention takes over: at 16,384 tokens it is still more than 40% of the time.

**Decode.** The kernel of §1 keeps more of the speed as the context grows (Llama 3.2 1B with q8
weights; Qwen2.5 0.5B with f16 weights):

| Model, context | KV format | Before | Now |
| --- | --- | --- | --- |
| Llama, 512 | f16 | 52 tok/s | 60 tok/s |
| Llama, 2048 | f16 | 35 tok/s | 55 tok/s |
| Llama, 4096 | f16 | 24 tok/s | 49 tok/s |
| Llama, 16384 | f16 | 8.3 tok/s | 31 tok/s |
| Qwen, 4096 | f16 | 22 tok/s | 62 tok/s |

Every step still reads the whole history, so the bytes per value now count: at 4,096 tokens,
Llama reaches 44 tok/s with an f32 cache, 49 with f16 and 47 with q8.

**CPU, Qwen2.5-0.5B, `q4_0` weights:**

| Context | KV format | KV-cache | TTFT | Decode |
| --- | --- | --- | --- | --- |
| 512 | f32 | 12 MiB | 7.1 s | 34.9 tok/s |
| 512 | q8 | 3.2 MiB | 7.7 s | 30.4 tok/s |
| 2048 | f32 | 48 MiB | 57.0 s | 19.7 tok/s |
| 2048 | q8 | 12.8 MiB | 64.2 s | 13.9 tok/s |

On the CPU the q8 cache does cost speed (13% at 512 tokens, 29% at 2,048), because every
page is dequantized at each step. 4,096 tokens was not measured on the CPU.

**CPU weight formats, Qwen2.5-0.5B, short prompt** (peak memory includes the mapped
checkpoint):

| Weights | Decode | Peak memory |
| --- | --- | --- |
| f32 | 9.6 tok/s | 3.8 GB |
| `q8_0` | 34.6 tok/s | 1.5 GB |
| `q4_0` | 43.9 tok/s | 1.3 GB |

**Accuracy.** Perplexity on this repository's own documentation, in 512-token windows
(lower is better; rows with different token counts are not comparable):

| Model and weights | Tokens | KV f32 | KV f16 | KV q8 |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B, GPU f16 | 16,352 | 20.441 | 20.440 | 20.947 |
| Llama 3.2 1B, GPU q8 | 1,022 | 26.168 | 26.168 | 26.114 |
| SmolLM2-1.7B, GPU q4 | 1,022 | 15.950 | – | 15.912 |
| Qwen2.5-0.5B, GPU f16 | 1,022 | 19.653 | 19.647 | 20.075 |
| Qwen2.5-0.5B, CPU `q8_0` | 1,022 | 19.597 | – | 19.976 |
| Qwen2.5-0.5B, CPU `q4_0` | 1,022 | 23.543 | – | – |

`q8_0` weights are close to lossless. `q4_0` costs Qwen2.5-0.5B about 20%.

These runs feed one token at a time, so they do not use the kernels for prompts. The same text in
passes of 256 tokens does, here in windows of 2,048 tokens. "Before" is the version before the larger blocks in
`matmul_weights` and `attention_tile`:

| Model, weights, KV-cache | Tokens | Before | Now |
| --- | --- | --- | --- |
| SmolLM2-135M, f32, f32 (CPU: 19.2460) | 8,188 | 19.2460 | 19.2460 |
| SmolLM2-135M, f16, f16 | 8,188 | 19.2462 | 19.2461 |
| Qwen2.5-0.5B, f16, f16 | 16,376 | 15.4163 | 15.4161 |
| Qwen2.5-0.5B, q8, f16 | 16,376 | 15.4185 | 15.4185 |
| Qwen2.5-0.5B, q4, f16 | 16,376 | 18.1932 | 18.1934 |
| Qwen2.5-0.5B, f16, q8 | 16,376 | 15.7094 | 15.7001 |
| Llama 3.2 1B, q8, f16 | 16,376 | 19.2110 | 19.2111 |
| SmolLM2-1.7B, q8, f16 | 8,188 | 8.9945 | 8.9944 |
| SmolLM2-1.7B, q4, f16 | 8,188 | 10.3005 | 10.3006 |

The faster kernels cost no accuracy. With the q8 cache, rounding can move a stored value by a whole step, so
that row differs more, by 0.06%.

**Longer context.** With 8,192-token windows, Qwen2.5-0.5B's perplexity (GPU, f16 weights,
f32 cache, 16,382 tokens) falls from 20.44 to 12.81, so the model uses the extra context.
The f16 and q8 caches were not measured at that length.

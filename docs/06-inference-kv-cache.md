# 06 — Inference Runtime & KV-Cache

Crate: `crates/infer` (`ferrum-infer`)

## 1. Prefill vs. decode

Autoregressive generation has two phases with very different compute profiles:

| Phase       | Input                 | Work per call                                  | Bound by           |
| ----------- | --------------------- | ---------------------------------------------- | ------------------ |
| **Prefill** | whole prompt (P tok.) | `P×d @ d×n` GEMMs, causal attention `O(P²)`    | compute (FLOPs)    |
| **Decode**  | 1 new token           | `1×d @ d×n` GEMVs, attention over `pos+1` rows | memory bandwidth   |

```text
prompt: [t0 t1 t2 … t_{P−1}]
           │ prefill: one batched pass, writes KV rows 0..P, returns logits(P−1)
           ▼
        sample t_P ─▶ decode_step(t_P, P)   writes KV row P,   returns logits
        sample t_{P+1} ─▶ decode_step(t_{P+1}, P+1) …
        stop on <EOS> (257), max_tokens, or a full cache
```

Without a cache, generating token `n` would recompute K and V for all `n` previous tokens:
`O(n²)` projection work over the whole generation. With the cache, every token's K/V is
computed exactly once.

```rust
impl InferenceEngine {
    fn new(model: FerrumForCausalLM, tokenizer: ByteLevelBpeTokenizer, sampler: Sampler) -> Self; // GPU if usable
    fn on_device(model, tokenizer, sampler, device: Device) -> Self;   // explicit backend
    fn device(&self) -> Device;                                       // backend actually in use
    fn prefill(&mut self, prompt_tokens: &[u32]) -> Vec<f32>;          // logits of last prompt pos
    fn decode_step(&mut self, token: u32, pos: usize) -> Vec<f32>;     // owned copy
    fn decode_step_into(&mut self, token: u32, pos: usize) -> &[f32];  // zero-alloc hot path
    fn generate_stream(&mut self, prompt: &str, max_tokens: usize, callback: impl FnMut(&str)) -> GenerationStats;
}
```

`prefill` resets the cache (`pos = 0`) and runs every prompt token through all layers in
one batched pass. Only the **last** row goes through the final norm and `lm_head`, which
saves `(P−1)·d·V` FLOPs. `decode_step(token, pos)` requires `pos == engine.pos()`, so tokens
cannot be appended out of order. It panics if `pos ≥ max_seq_len`.

### Backends

| Backend | Chosen when | Weights | KV-cache | Per-token host work |
| --- | --- | --- | --- | --- |
| **GPU** (`GpuRunner`) | a hardware GPU can be opened and the model fits | one packed device buffer | device buffers `[L, T_max, H_kv, d_head]` | upload 1 id, replay the decode plan, read `V` logits |
| **CPU** (kernel path) | no usable GPU, or `--device cpu` | borrowed from the model's tensors | `KvCache` (host) | none; fully allocation-free |

Both backends implement the same prefill/decode contract. A GPU request falls back to the
CPU, with a warning, only if the GPU cannot be used. A GPU error during a forward pass
also moves the engine to the CPU: it keeps the token history (preallocated to
`max_seq_len`), rebuilds the KV-cache from it, and returns the correct logits. Token ids
are range-checked on the host for both backends. The details are in
[`07-gpu-backend.md`](07-gpu-backend.md).

When a prompt is longer than the context, `generate_stream` keeps the leading `<BOS>` and
the most recent `max_seq_len − 2` tokens.

## 2. Static KV-cache

```rust
pub struct KvCache {
    k_cache: Vec<Vec<f32>>,   // per layer: [max_seq_len, n_kv_heads, d_head]
    v_cache: Vec<Vec<f32>>,
    pos:     usize,           // number of valid rows
    max_seq_len, n_kv_heads, d_head
}
```

Memory layout of one layer's `k_cache` (row-major):

```text
           head 0             head 1           …   head H_kv−1
pos 0   [d0 d1 … d_{h−1}] [d0 d1 … d_{h−1}]   …
pos 1   [ …            ] [ …            ]
 ⋮
pos T−1
         ◀────────── n_kv_heads · d_head floats per row ──────────▶
```

* Writing token `pos` is one contiguous `copy_from_slice` of `H_kv·d_h` floats into row `pos`.
* For query head `h` at position `t`, attention reads the strided column
  `k_cache[s, h / n_rep, :]` for `s ∈ 0..=t`. GQA sharing means the cache stores only `H_kv` heads.
* K is stored **after** RoPE, so cached keys never need to be rotated again.

### Memory equation

```text
bytes = 2 × N_layers × H_kv × d_head × T_max × 4 bytes
         ▲                                     ▲
         K and V                               f32
```

| Preset    | N_layers | H_kv | d_head | T_max | KV-cache                  |
| --------- | -------- | ---- | ------ | ----- | ------------------------- |
| Tiny      | 2        | 2    | 16     | 128   | 65,536 B = 65.5 KB        |
| Nano-15M  | 6        | 2    | 64     | 512   | 3,145,728 B = 3.15 MB     |
| Small-45M | 8        | 2    | 64     | 1024  | **8,388,608 B = 8.39 MB** |

All of it is allocated once in `KvCache::new`. `KvCache::memory_bytes()` reports this figure,
and `ferrum-cli bench` prints it.

This is the default, f32 layout. `KvCache::with_format` (and
`InferenceEngine::with_kv_format`, `--kv-cache`) can instead keep the cache in `Q8_0`
blocks, as pages of 16 positions from a fixed pool (`ferrum_kv`): about a quarter of the
memory, `× 1.0625 / 4` in the equation above. The GPU also offers f16. Formats, layouts and
their accuracy are in [docs/09](09-quantization-and-long-context.md).

## 3. Zero-allocation decode (CPU backend)

`InferenceScratch` (in `ferrum-model`) owns every intermediate buffer, sized for `n` tokens
of capacity. Before prefill the engine calls `scratch.ensure_capacity(P)`. Decode needs
`n = 1`, which is always within capacity, so the decode loop performs:

* no `Vec` growth: KV rows, scratch and logits are all fixed-size,
* no `String` creation: streamed text comes from a reusable UTF-8 byte buffer,
* no graph nodes: the kernel path never constructs a `Tensor`,
* no sampling allocations: the sampler's index and probability buffers are sized to `V` once.

## 4. Sampling pipeline

```rust
Sampler::new(temperature: f32, top_k: usize, top_p: f32, seed: u64)
sampler.sample(&logits) -> u32
```

```text
logits ─▶ ÷ temperature ─▶ keep top-k ─▶ softmax ─▶ keep top-p nucleus ─▶ renormalise ─▶ multinomial
```

1. **Temperature** `τ`: `z ← z / τ`. `τ < 1` sharpens and `τ > 1` flattens. `τ ≤ 0` (or
   `1e-6`) means greedy `argmax`, which skips every later stage.
2. **Top-K** (`k = 0` disables): keep the `k` largest logits.
   `select_nth_unstable_by` partitions in `O(V)` average time with no allocation.
3. **Softmax** over the survivors, with the max subtracted for stability.
4. **Top-P / nucleus** (`p ≥ 1` disables): sort the survivors by probability, descending,
   and keep the smallest prefix whose cumulative mass reaches `p`. At least one token
   is always kept.
5. **Multinomial**: draw `u ~ U[0, Σ kept)` from a seeded `StdRng` and return the first
   index whose running sum exceeds `u`.

With the same seed, prompt and model, the output is bit-for-bit reproducible.

## 5. Streaming detokenization

A token's bytes can end partway through a UTF-8 character. For example, a 3-byte CJK
character can be split across two BPE tokens. The engine appends
`tokenizer.token_bytes(id)` to a pending byte buffer and calls
`std::str::from_utf8(&pending)`:

* `Ok(s)`: emit `s`, clear the buffer.
* `Err(e)` with `e.error_len() == None` (the input ends mid-character): emit the valid
  prefix `..e.valid_up_to()` and keep the tail for the next token.
* `Err(e)` with an invalid sequence: emit `U+FFFD` for the bad bytes and continue.

## 6. Correctness test

`prefill(t[0..P])` followed by `decode_step(t[i], i)` for `i ∈ P..n` must produce the same
logits as the graph path `model.forward(t[0..n])` at positions `P−1, P, …, n−1`, to within
`1e-4` absolute. The test runs once on the CPU backend and once on the GPU backend; the
GPU run skips itself on machines without a GPU. The paths share only the weights. They use
different kernels, different memory layouts and different attention implementations
(masked batched matmul, a CPU cache scan, a WGSL workgroup per head), so agreement is
strong evidence that all three are correct.

## 7. Benchmark (`ferrum-cli bench`)

```text
ferrum-cli bench --preset nano --prompt-len 128 --gen-tokens 128          # GPU if usable
ferrum-cli --device cpu bench --preset nano --prompt-len 128 --gen-tokens 128
```

It reports the device in use, and then:

* **Prefill latency (ms)** for a `prompt-len` prompt, and the matching prefill tokens/s,
* **Decode throughput (tokens/s)** over `gen-tokens` greedy steps,
* **KV-cache footprint** from the memory equation, and the bytes actually used at the end.

# 01 — Architecture

FerrumLM is a Cargo workspace of five libraries and one binary. Each crate does one
job, and dependencies only point "downward", so the numerical core can be tested by
itself.

## 1. Crate DAG

```text
ferrum-cli
 ├── tokenizer
 ├── train ──▶ model ──▶ tensor ──▶ gpu
 │     └────▶ tokenizer
 ├── serve ──▶ infer
 └── infer ──▶ model ──▶ tensor ──▶ gpu
       ├────▶ kv ──▶ model, quant
       ├────▶ quant
       ├────▶ gpu
       └────▶ tokenizer
```

| Crate              | Depends on                          | Public surface (abridged)                                                   |
| ------------------ | ----------------------------------- | --------------------------------------------------------------------------- |
| `ferrum-tokenizer` | `regex`, `rayon`, `serde_json`      | `ByteLevelBpeTokenizer::{train, encode, decode, save, load}`                |
| `ferrum-gpu`       | `wgpu`, `pollster`, `bytemuck`      | `GpuContext`, `GpuBuffer`, `Kernels` (`GpuBatch`, `GpuPlan`), `MatmulDims`  |
| `ferrum-tensor`    | `gpu`, `matrixmultiply`, `rayon`    | `Tensor`, `no_grad()`, ops, `backward()`, `kernels::*`, `device::*`         |
| `ferrum-model`     | `tensor`, `serde`                   | `ModelConfig`, `RmsNorm`, `Rope`, `GroupedQueryAttention`, `SwiGlu`, `TransformerBlock`, `FerrumForCausalLM`, `KvCacheStorage`, `InferenceScratch` |
| `ferrum-quant`     | `half`, `rayon`                     | `QFormat`, `BlockQ8_0`, `BlockQ4_0`, `QMatrix`, `vec_dot_*`                 |
| `ferrum-kv`        | `model`, `quant`                    | `PageAllocator`, `SequenceCache`, `PagedKvCache`, `CacheError`              |
| `ferrum-train`     | `model`, `tokenizer`, `safetensors` | `TextDataset`, `cross_entropy_loss`, `AdamW`, `clip_grad_norm`, `CosineScheduler`, `save_checkpoint`, `load_checkpoint`, `hf::load_hf_model` |
| `ferrum-infer`     | `model`, `gpu`, `quant`, `kv`, `tokenizer`, `rand` | `KvCache`, `Sampler`, `InferenceEngine::{prefill, decode_step, generate_stream}` |
| `ferrum-serve`     | `infer`, `tokenizer`, `tiny_http`   | `Server::{bind, run}`, `ServeConfig`                                        |
| `ferrum-cli`       | all of the above, `clap`            | `train-tok`, `pretrain`, `chat`, `serve`, `bench`                           |

`train` and `infer` also depend on `tokenizer`. `TextDataset` turns raw text into
token streams, and `generate_stream` takes a prompt string and streams decoded text.
Neither job can be done without a tokenizer.

**Device rule:** compute runs on the GPU whenever a hardware GPU can be opened, and on
the CPU only when it cannot (or when `--device cpu` / `FERRUM_DEVICE=cpu` forces it).
See [`07-gpu-backend.md`](07-gpu-backend.md).

## 2. Three execution paths over one set of weights

The model has three forward implementations over the same `Tensor` parameters. (A fourth,
the CPU runner for block-quantized weights, mirrors the kernel path:
[docs/09](09-quantization-and-long-context.md) §3.)

| Path            | Entry point                               | Uses autograd | Runs on                                  | Used by                       |
| --------------- | ----------------------------------------- | ------------- | ---------------------------------------- | ----------------------------- |
| **Graph path**  | `FerrumForCausalLM::forward(ids, B, T)`   | yes           | projection matmuls on GPU (CPU fallback); fused attention and the rest on CPU | training, reference logits    |
| **GPU runner**  | `ferrum_infer` `GpuRunner::forward`       | no            | GPU: resident weights + KV-cache         | inference when a GPU is usable |
| **Kernel path** | `FerrumForCausalLM::forward_cached(...)`  | no            | CPU: caller-owned scratch + static cache | inference without a GPU       |

Training needs a graph to differentiate through. Decoding needs none of that: it needs
predictable latency and a fixed memory footprint. Keeping the paths separate lets each
be built for its job. Tests in `ferrum-infer` check both inference paths against the
graph path: prefill followed by decode must reproduce its logits to within `1e-4`.

## 3. Zero-allocation decode principles (CPU backend)

On the CPU backend, the decode loop in `InferenceEngine::generate_stream` does not touch
the heap after the first token. (The GPU backend instead keeps everything resident and
replays a pre-built dispatch plan. Each token still creates a few small command objects
on the host; see `07-gpu-backend.md`.) These rules make the CPU guarantee possible:

1. **Static KV-cache.** `KvCache::new` allocates every layer's `k_cache`/`v_cache` once,
   sized `[max_seq_len, n_kv_heads, d_head]`. Appending a token is a `copy_from_slice`
   into row `pos`. Nothing is pushed, so nothing is reallocated.
2. **Caller-owned scratch.** `InferenceScratch` holds every intermediate a block needs
   (`x`, normalised `x`, `q`, `k`, `v`, attention scores, attention output, gate/up FFN
   activations). Its capacity is set once to cover the longest prefill. Decode always
   needs capacity 1, so it never grows the buffers.
3. **In-place kernels.** RMSNorm, RoPE, SiLU-gating and residual adds write into
   destination slices. Multi-row products (prefill) call `matrixmultiply::sgemm` straight into
   scratch. Single-row products (every decode matmul) take an allocation-free GEMV path,
   because SGEMM allocates packing buffers on each call. A test with a counting global
   allocator (`decode_loop_performs_zero_heap_allocations`) checks that 50 decode steps
   make zero allocations.
4. **Pre-allocated logits and sampler buffers.** The engine owns a `[vocab]` logits buffer.
   The sampler owns `[vocab]` index and probability buffers. Top-k uses
   `select_nth_unstable_by`, and top-p partial sorts sort in place.
5. **Streaming without `String` churn.** Each token's bytes go into a reusable byte buffer.
   The longest valid UTF-8 prefix is passed to the callback as `&str` through
   `std::str::from_utf8`, and incomplete multi-byte sequences wait for the next token.
6. **Weights are borrowed, never copied.** Kernels borrow parameter storage through
   `Tensor::data()`, which returns a read guard. A guard is an atomic reference-count
   operation, not an allocation.

`decode_step(token, pos) -> Vec<f32>` is a convenience wrapper that returns an owned
copy of the logits. The hot loop calls `decode_step_into`, which returns `&[f32]`.

## 4. SafeTensors interoperability

Checkpoints are directories:

```text
checkpoints/
├── config.json          # serde_json of ModelConfig
└── model.safetensors    # every named parameter, dtype F32, little-endian
```

Tensor names follow Hugging Face's Llama naming:

| Name                                               | Shape                    |
| -------------------------------------------------- | ------------------------ |
| `model.embed_tokens.weight`                        | `[vocab, d_model]`       |
| `model.layers.{i}.input_layernorm.weight`          | `[d_model]`              |
| `model.layers.{i}.self_attn.q_proj.weight`         | `[d_model, H_q·d_head]`  |
| `model.layers.{i}.self_attn.k_proj.weight`         | `[d_model, H_kv·d_head]` |
| `model.layers.{i}.self_attn.v_proj.weight`         | `[d_model, H_kv·d_head]` |
| `model.layers.{i}.self_attn.o_proj.weight`         | `[H_q·d_head, d_model]`  |
| `model.layers.{i}.post_attention_layernorm.weight` | `[d_model]`              |
| `model.layers.{i}.mlp.gate_proj.weight`            | `[d_model, ffn]`         |
| `model.layers.{i}.mlp.up_proj.weight`              | `[d_model, ffn]`         |
| `model.layers.{i}.mlp.down_proj.weight`            | `[ffn, d_model]`         |
| `model.norm.weight`                                | `[d_model]`              |
| `lm_head.weight`                                   | `[d_model, vocab]`       |

Linear weights are stored as `[in, out]`, so `y = x @ W` needs no transpose. Hugging
Face stores them as `[out, in]`. The file can be read by any SafeTensors reader
(Python `safetensors`, candle, etc.). To import it into a Hugging Face `LlamaForCausalLM`,
transpose every linear weight. Also permute the Q/K projection columns, because
FerrumLM's RoPE rotates interleaved pairs `(x_{2i}, x_{2i+1})` and HF rotates halves.

## 5. Memory profiles for a 4 GB VRAM budget

These budgets cap the working set so the configurations fit on an RTX 2050 (4 GB), and
they keep host RAM use modest when running on the CPU. GPU inference holds the packed
weights, the KV-cache and a few activation rows in VRAM: for `small`, about 180 MB of
weights plus 8.4 MB of cache.

### Parameters and optimizer state (FP32)

AdamW keeps four FP32 values per parameter: weight, gradient, `m` and `v`.

| Preset (default vocab) | Params `N` | Weights `4N` | Weights + grads + m + v `16N` |
| ---------------------- | ---------- | ------------ | ----------------------------- |
| `tiny` (512)           | 139,584    | 0.56 MB      | 2.2 MB                        |
| `nano` (8192)          | 15,733,632 | 62.9 MB      | 251.7 MB                      |
| `small` (20480)        | 45,097,472 | 180.4 MB     | 721.6 MB                      |

### Activations (dominant terms, per micro-batch)

With `B·T` tokens per micro-batch, the graph path keeps these alive until `backward()`:

* logits plus the cross-entropy softmax: `2 · B·T·V · 4 B`
* attention scores, masked scores and probabilities: `3 · L · H_q · B · T² · 4 B`
* per-block linear activations: about `L · B·T · (8·d_model + 3·ffn) · 4 B`

| Preset  | Micro-batch  | Logits + CE | Attention (×3) | Block activations | Total incl. optimizer |
| ------- | ------------ | ----------- | -------------- | ----------------- | --------------------- |
| `nano`  | `B=8, T=256` | 134 MB      | 226 MB         | 302 MB            | ≈ 0.9 GB              |
| `small` | `B=4, T=256` | 168 MB      | 201 MB         | 285 MB            | ≈ 1.4 GB              |

Both stay well under 4 GB. The headroom covers allocator fragmentation and the
temporary gradient buffers made during `backward()`. To fit a larger effective batch,
accumulate gradients over several micro-batches instead of raising `B`.

### KV-cache (inference)

`bytes = 2 · N_layers · H_kv · d_head · T_max · 4`

| Preset  | Calculation                | KV-cache |
| ------- | -------------------------- | -------- |
| `tiny`  | 2 · 2 · 2 · 16 · 128 · 4   | 65.5 KB  |
| `nano`  | 2 · 6 · 2 · 64 · 512 · 4   | 3.15 MB  |
| `small` | 2 · 8 · 2 · 64 · 1024 · 4  | 8.39 MB  |

GQA (2 KV heads instead of 8) shrinks the cache 4× compared with full multi-head attention.

## 6. Concurrency model

* `Tensor` is `Arc<RwLock<TensorInner>>`. That makes it `Send + Sync`, so tensors can be
  shared freely, while borrowing stays checked at runtime.
* Inside ops, Rayon parallelises independent rows (softmax, cross-entropy, BPE pair counting).
  `matrixmultiply`'s `threading` feature parallelises large GEMMs.
* Autograd state (the `no_grad` flag) is thread-local, so inference threads never record
  graph nodes by accident.
* The device preference is process-wide. `device::with_device` overrides it for one thread
  and one scope. The GPU context is shared, and its staging buffers sit behind a `Mutex`,
  so concurrent host-side matmuls take turns on the device.

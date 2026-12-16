# 07 — GPU Backend

Crate: `crates/gpu` (`ferrum-gpu`), used by `ferrum-tensor` (training) and `ferrum-infer`
(inference).

**Rule: run on the GPU whenever one can be used. Use the CPU only when it cannot.**

## 1. Why wgpu (Vulkan / Metal / DX12)

FerrumLM targets an NVIDIA RTX 2050, but the backend is written against `wgpu`, not CUDA:

| | wgpu (chosen) | CUDA |
| --- | --- | --- |
| NVIDIA (RTX 2050) | yes, via the Vulkan driver | yes |
| AMD / Intel GPUs | yes | no |
| Build requirements | none (driver at runtime) | CUDA toolkit or runtime libraries |
| Kernel language | WGSL, compiled by the driver at start-up | CUDA C / PTX |

One code path covers every hardware GPU. The test suite runs the GPU kernels on whatever
adapter the machine has: an AMD Radeon 780M during development, the RTX 2050 once its
driver is installed.

## 2. Device selection

```text
FERRUM_DEVICE / --device ──▶ DevicePreference { Auto (default), Gpu, Cpu }
                                    │
          GpuContext::new()  ◀──────┘  (opened lazily, once per process)
   enumerate adapters (Vulkan, Metal, DX12)
   score: DiscreteGpu 30 > IntegratedGpu 20 > Virtual/Other 10; +2 for Vulkan/Metal/DX12
   reject DeviceType::Cpu (llvmpipe, SwiftShader…)
```

* `Auto`: the GPU if `GpuContext::new()` succeeds, otherwise the CPU.
* `Gpu`: same, but the CLI exits with an error if no GPU can be used.
* `Cpu`: never opens a GPU.

Software rasterisers are rejected on purpose. Emulating a GPU on the CPU is slower than
FerrumLM's native CPU kernels, so "no hardware GPU" means "use the CPU".

`ferrum_tensor::device::with_device(Device::Cpu, || …)` pins one thread to a device for a
scope. The CPU inference backend uses it so its slice kernels never route to the GPU.

### When the CPU is used despite a GPU

Every kernel checks its dispatch against `max_compute_workgroups_per_dimension` and every
buffer against `max_storage_buffer_binding_size` before recording, and returns
`GpuError::TooLarge` instead of triggering a wgpu validation error. What happens next
depends on the path:

* **Training matmuls** (`kernels::gemm`): that one operation runs on the CPU. The first
  such fallback in a process prints a warning.
* **Inference engine construction** (`InferenceEngine::on_device`): if no GPU is usable,
  the model's weights or KV-cache do not fit, or its `d_head` exceeds 256,
  the engine is built on the CPU and says so on stderr. `InferenceEngine::device()` reports
  where it really runs. A CPU request never opens the GPU.
* **Inference forward passes**: a GPU error returned to the engine switches it to the CPU for
  good. It rebuilds the KV-cache from the token history and returns the correct logits for
  the failing call, with a warning on stderr. Four kinds of error are returned this way:
  * an allocation failing with out-of-memory (for example when a longer prompt grows the
    activation buffers), caught with an error scope,
  * a dispatch or buffer exceeding a device limit,
  * a failed readback,
  * an asynchronous device error (below).

  Errors that wgpu raises asynchronously, such as a validation error found at submit or a
  lost device, would by default reach wgpu's uncaptured-error handler, which panics.
  `GpuContext` installs its own handler and a device-lost callback, which record the first
  such error. `GpuContext::health()` reports it, and every later operation returns it,
  including the readback that ends each inference step. The engine therefore falls back on
  the very step that hit the error, and a context that failed this way stays failed
  instead of returning results from a broken device.

`ferrum-cli --device gpu` exits with an error if no GPU can be opened at all.

## 3. Training path: matmul offload

Every matrix product in the autograd engine goes through two functions:

```rust
ferrum_tensor::kernels::gemm(m, k, n, a, a_trans, b, b_trans, c, accumulate)
ferrum_tensor::kernels::batched_gemm(batch, m, k, n, …)   // one dispatch for all batch elements
```

On the GPU these call `GpuContext::matmul`, which:

1. uploads `A` and `B` (and `C` when accumulating) into grow-only pooled buffers,
2. dispatches `matmul.wgsl`, a strided, batched SGEMM. Each 32×8 workgroup computes a
   64×128 output tile, and each invocation keeps an 8×4 register block, with 64×16 / 16×128
   slices of A and B in workgroup memory. Products without transposes or batches take
   the faster `matmul_weights.wgsl` (§6),
3. copies `C` to a staging buffer and maps it back.

Transposes (`Aᵀ`, `Bᵀ` in the backward pass) and batch layouts are expressed through
element strides, so nothing is materialised. Element-wise ops, softmax, RMSNorm, RoPE and
the loss stay on the CPU, because their cost is linear in the activations.

The backward pass of a linear layer, `C = A·W`, needs both `dA = G·Wᵀ` and `dW = Aᵀ·G`.
`kernels::linear_backward` computes both with `GpuContext::linear_backward`: `G` is
uploaded once and both results come back in one readback, where two `matmul` calls would
upload `G` twice and wait for the GPU twice.

**Where a training step goes.** Measured on the nano preset at batch 4 × 256 (RTX 2050,
12-thread CPU), before `linear_backward`:

| Part | Time |
| --- | --- |
| GPU matmuls (upload, compute, readback) | ~217 ms, 129 calls, 635 MB over PCIe |
| matmul compute alone, at the resident SGEMM rate | ~55 ms |
| causal attention backward (CPU) | ~38 ms |
| other CPU ops (SwiGLU, residual adds, RMSNorm, RoPE, loss) | ~60 ms |
| graph teardown, gradient clipping and AdamW | ~70 ms |
| **step** | **~514 ms** |

The matmuls run at about 300 GFLOP/s effective, against about 1,100 on device-resident
data. They are bound by moving activations and gradients across PCIe, not by compute,
and weights are only about a tenth of that traffic. So caching weights on the device, or
merging the two gradient products (`linear_backward`, about +4% for nano), helps only a
little. The CPU-side work bounds the rest: even free matmuls would give at most about
1.6×. The kernel for weight products that is twice as fast (§6) confirms this. Forty steps
at batch 4 × 256 took 23.2 to 25.1 s before and 22.1 to 23.2 s after it (nano), and 39.3 to 41.3 s and
39.6 to 40.0 s (small), which is within the noise. The printed losses are the same.

**The same measurement later,** with timers in the code, batch 4 × 256 and random tokens:

| Part | nano | small |
| --- | --- | --- |
| Products on the GPU, in total | 336 ms | 739 ms |
| – copying to the GPU and back | 119 ms, 638 MB | 275 ms, 1,361 MB |
| – waiting for the GPU | 179 ms | 379 ms |
| – of which arithmetic, estimated from the kernels' speed | ~55 ms | ~150 ms |
| Attention, forward and backward (CPU) | 69 ms | 115 ms |
| Other operations, forward and backward (CPU) | ~80 ms | ~125 ms |
| Storing gradients, clipping, AdamW, freeing memory (CPU) | 153 ms | 413 ms |
| **step, with the timers** | **667 ms** | **1,453 ms** |

A step that stays on the GPU would need little more than the arithmetic, so it could be roughly 5 to 7 times as fast.

The last row was mostly single-threaded and partly avoidable. Now a gradient that arrives first at a tensor
is moved there instead of copied. AdamW, clipping, additions and RMSNorm run on all cores, and the results of
`linear_backward` are no longer copied twice. Time per step, without timers:

| Preset, device | Before | Now |
| --- | --- | --- |
| nano, GPU | 539–564 ms | 426–446 ms |
| small, GPU | 1,153 ms | 815–821 ms |
| nano, CPU | 697–710 ms | 616 ms |
| small, CPU | 1,583–1,608 ms | 1,310–1,333 ms |

**A faster kernel alone does not help.** The two products of `linear_backward` later got the larger blocks
of §6 and now run about twice as fast on resident data:

| Product | Before | Now |
| --- | --- | --- |
| `G · Wᵀ`, layer (1024 × 1536 × 512) | 895 GFLOP/s | 1,903 GFLOP/s |
| `Aᵀ · G`, layer (512 × 1024 × 1536) | 1,026 | 2,298 |
| `G · Wᵀ`, output head (1024 × 20480 × 512) | 928 | 2,014 |
| `Aᵀ · G`, output head (512 × 1024 × 20480) | 1,123 | 2,556 |

Training did not get faster: 40 steps of nano took 15.6 to 15.9 s (before: 15.9 to 17.2 s), and 25 steps of
small 16.9 to 18.9 s (17.5 to 17.8 s). The GPU is busy for only about 28% of a step, so the driver lowers its
clock. It averaged about 640 MHz in three runs with the faster kernel, and 876 to 1,264 MHz in
three without it. The gain needs a step that stays on the GPU.

**Forward pass and loss on the GPU.** `GpuModel` (`crates/train/src/gpu.rs`) is the first part of such a step.
Every parameter has a buffer of its own, in the layout training uses, and a pass records all its kernels into one
command buffer. It has most kernels in common with inference (§4). New in `train.wgsl` are `gather_rows`, which
reads the `[V, d]` embedding table, and `cross_entropy`, one workgroup per token. `attention_tile` computes all sequences of a
batch in one dispatch and reads the fresh keys and values directly, without a KV-cache. The output head runs in parts
of at most 16M logits, as all of them can take more memory than the model.

Evaluation needs nothing else, so `evaluate` uses it already. 36,352 tokens in windows of 256, 8 at a time:

| Preset | CPU | GPU, one operation at a time | GPU, whole pass |
| --- | --- | --- | --- |
| nano | 8.9 s | 6.4 s | 0.6 s |
| small | 20.5 s | 12.7 s | 1.2 s |

10,240 tokens, 4 windows at a time: SmolLM2-135M 20.9 → 2.1 s, SmolLM2-360M 37.6 → 5.7 s, Qwen2.5-0.5B 50.6 →
7.2 s. On SmolLM2-135M and Qwen2.5-0.5B the loss of a token differs from the CPU's by about 1e-5 (RMS).

## 4. Inference path: everything resident

`InferenceEngine::new` (on the GPU) builds a `GpuRunner`:

```text
weights (f32):                 norms (and Q/K/V biases) of each layer | final norm | RoPE cos | RoPE sin
projections (weight format):   embed^T | per layer Wq Wk Wv Wo W_gate W_up W_down | lm_head
                               (embed^T and lm_head in the head format; one copy when tied)
k_cache, v_cache:              [L, pages · 256, H_kv, d_head]
kv_pages:                      page table of each sequence (docs/09 §4)
activations (cap tokens):      x, xn, q, att, proj, gate, up, ids, tokens (position, cache row, page table)
logits:                        [V]
```

Per forward pass, only token ids and their places go up (`n × 20` bytes) and one logits row comes down
(`V × 4` bytes).

The runner reads the model through `ferrum_model::WeightSource`, one parameter at a time,
encoding each into its format as it goes. The source is the host model, or for
`InferenceEngine::on_gpu_from` a checkpoint on disk (`docs/08` §2), in which case no f32
copy of the model ever exists on the host. Many GPUs bind at most 2 GiB per storage buffer
(the RTX 2050 among them), less than Llama 3.2 1B's 2.5 GB in f16. The projections are
therefore split into several buffers within that limit, cut between groups (the embedding
table, each layer, the head), so a layer's matrices always share a buffer as the fused
decode kernels need.

| Kernel (`transformer.wgsl`) | Work split |
| --- | --- |
| `embed` (`embed.wgsl`) | one invocation per output element, reading a column of the `[d, V]` table |
| `rms_norm` | one 256-wide workgroup per row, `wg_sum` reduction |
| `gemv` (decode, `m = 1`; `gemv.wgsl`) | 4 column threads × 8 columns each, 64 contiguous k-runs per workgroup, shared-memory reduction |
| `gemv_rows` (a few rows, `gemv_rows.wgsl`) | as `gemv` for 4 rows at once; up to a number of rows that depends on the weights, and for rows left over by full tiles ([docs/11](11-speculative-decoding.md) §3) |
| `matmul_weights` (prefill, more rows; `matmul_weights.wgsl`) | tiles of 64 rows × 128 columns, 8 × 4 values per thread (§6) |
| `rope` | one invocation per rotated pair, in place; each token's position comes from `tokens` |
| `attention` (`attention.wgsl`, per KV format) | one workgroup per (query head, token), over positions `0..=pos` in tiles of 256 keys, a page each, with an online softmax: no length limit ([docs/09](09-quantization-and-long-context.md)) |
| `attention_tile` (`attention_tile.wgsl`, per KV format) | the same for 5 tokens or more: one workgroup per (query head, 64 tokens), as two matrix products per tile of 128 keys ([docs/09](09-quantization-and-long-context.md) §1) |
| `attention_decode` (`attention_decode.wgsl`, per KV format) | the same for up to 4 tokens, or tokens of different sequences: every lane works on the values too, loading 4 at a time ([docs/09](09-quantization-and-long-context.md) §1) |
| `kv_store` (`attention.wgsl`) | new f32 K/V rows into their cache rows, in the cache's format |
| `silu_mul`, `add_assign` | one invocation per element |

**Fused decode kernels (`decode.wgsl`).** A single-token step does not use the table above
layer by layer. It runs four dispatches per layer instead of thirteen:

| Dispatch | Replaces |
| --- | --- |
| `norm_qkv_rope` | `rms_norm`, Q/K/V `gemv`s, two `rope`s; K and V land in their cache rows |
| `attention` | (unchanged) |
| output projection, accumulating into `x` | `gemv` + `add_assign` |
| `norm_swiglu` | `rms_norm`, gate and up `gemv`s, `silu_mul` |
| down projection, accumulating into `x` | `gemv` + `add_assign` |

RMSNorm folds into the product: `Σ_q (x_q·r·γ_q)·W_qj = r·Σ_q (x_q·γ_q)·W_qj`, so the
reciprocal RMS is reduced alongside the dot products and applied once. Like `gemv`, each
thread owns 8 adjacent output columns (see weight formats below), and RoPE rotates the
four pairs among them. They therefore require Q, K/V and FFN widths that are multiples of
8 and an even head size, which every preset and SmolLM2 have. Any other model keeps the
general kernels; a test covers that fallback. Prompts (prefill) also keep them, since tiles
are the better shape there.

**Workgroup reductions.** Whole-workgroup sums and maxima (`wg_sum`, `wg_max`) come from a
prelude prepended to the kernel modules. When the adapter supports subgroups
(`wgpu::Features::SUBGROUP`; most Vulkan, DX12 and Metal GPUs, and lavapipe), it is
`reduce_subgroup.wgsl`: `subgroupAdd`/`subgroupMax`, then one barrier to combine one
partial per subgroup. Otherwise it is `reduce.wgsl`, an 8-level shared-memory tree.
`FERRUM_GPU_SUBGROUPS=0` forces the tree; CI tests both. The adapter description ends in
`, subgroups` when they are in use.

**Weight formats.** `InferenceEngine::on_device_with(.., GpuWeights::X)` (`chat` and
`bench --gpu-weights x`) chooses how the projection buffer stores its matrices
(`ferrum_gpu::WeightFormat`, `crates/gpu/src/weights.rs`). The output head and the
embedding table use the same format, except with 4-bit projections, where they stay `q8`:

| Format | Bits per weight | Stored as |
| --- | --- | --- |
| `f32` (library default) | 32 | the model's weights: exact parity with the CPU |
| `f16` (`chat`/`bench` default) | 16 | IEEE halves, two per word |
| `q8` | 8.5 | signed bytes, four per word, plus an f16 scale per 32 rows and column |
| `q4` | 4.5 | signed nibbles (−8…7), eight per word, plus an f16 scale per 32 rows and column |
| `q4g16` | 5 | as `q4`, with an f16 scale per 16 rows and column |

Quantization groups run along `k`, the dimension the kernels sum over, so a column's
scale changes only every 32 rows (16 for `q4g16`; the group size is a property of the
format, `WeightFormat::group`). `q8` uses `max|x| / 127`. `q4` maps the value of
largest magnitude to −8, then tries nine nearby scales, refits each by least squares and
keeps the one with the smallest squared error (as llama.cpp's `make_qx_quants` does).
Encoding runs on the host in parallel, as the model is uploaded, and adds about 0.1 s
(`q8`) or 1–2 s (`q4`, `q4g16`) for SmolLM2-360M. Rows are padded to a multiple of 8 columns, and
the scales follow each matrix's integers, so a matrix is addressed by one word offset and
its shape.

Every kernel that reads weights (`gemv`, `gemv_rows`, `matmul_weights`, both fused decode kernels, `embed`) is compiled
once per format, on first use, from the same WGSL: the weight binding becomes
`array<u32>`, and generated loaders replace a marker. These are `load_w` per element for
odd shapes, and `w8_raw`/`w8_scale` for 8 adjacent columns. Unpacking uses
only core WGSL (`unpack2x16float`, shifts), so no optional device feature is needed. All
arithmetic stays f32. Norms and RoPE tables stay f32 in every format.

Each decode thread owns 8 columns (one `q4` word, two `q8` words) and walks a contiguous
run of rows, reloading its scales only when it enters the next group. The first version
gave each thread one or two columns, so a warp used only a few bytes of every word and
scale it loaded. Decode was then limited by those loads rather than by memory bandwidth,
and SmolLM2-360M ran at 103 (`q8`) and 113 (`q4`) tok/s against 129 and 155 now.

The `q4` and `q4g16` output head stays 8-bit. It is one large matrix whose errors land
on every logit, and keeping it at 8 bits cut `q4`'s perplexity increase by more than half
(see the table in §6).

**Embedding table.** The table is stored transposed, `[d, V]`, in the head's format, and
`embed` gathers token `t`'s embedding as column `t` (`load_w(off, i, t, V, d)` for each
`i < d`). In that layout each token's embedding is quantized in groups along `d`, its own
scales, and the table has the output head's shape. A model with tied embeddings
(SmolLM2, most small pretrained models) has an output head equal to the transposed table:
the engine detects that (`lm_head == embed^T`, exactly) and encodes the matrix once, so the
gather and the head read the same words. Column reads are strided, but the gather touches
only `n · d` values per step, so decode speed did not change measurably.

A test checks every format against a CPU forward pass of the same model with its
projections, head and embeddings replaced by what the GPU decodes, to `1e-4`, on the fused
and the unfused path; another checks that a tied model gets one copy and the same logits.

The K and V projections write straight into their cache rows (`c_off = layer·T_max·kvd + pos·kvd`),
and RoPE then rotates the new K rows in place. No copy kernels are needed.

### Replayable decode plan

Decode runs one token about 100 times per sequence. A naive recorder creates a parameter
buffer, a bind group and a compute pass for every dispatch, which is about 100 objects per
token. `GpuPlan` records the decode step once:

```text
GpuPlan::build(ctx, |b| runner.record(b, 1, pos))   // bind groups created once
loop {
    plan.update(ctx, |u| runner.record(u, 1, pos))   // only the 64-byte parameter blocks change
    plan.run(ctx)                                    // one uniform write + one compute pass
}
```

`record` is generic over `KernelSink`, so plan building (`PlanBuilder`), plan updating
(`PlanUpdater`) and immediate recording (`GpuBatch`) share one description of the forward
pass. Prefill records a one-off plan for its prompt length, so it too runs as a single
compute pass. The updater checks that each replay issues the same kernels with the same workgroup
counts.

## 5. Correctness

| Test | Checks |
| --- | --- |
| `ferrum-gpu` unit tests | SGEMM against an f64 reference: ragged shapes, every transpose, accumulate, batches, shared RHS. GEMV, SGEMM and the embedding gather in every weight format against the host decoding of the same words; encode/decode round trips; the `q4` scale search; `q4g16`'s lower error and 10/9 size. RMSNorm, RoPE, attention, SwiGLU and add against CPU references. Plan replay with updated parameters. Every generated shader variant parsed and validated with naga, which needs no GPU |
| `ferrum-tensor` | `gemm`/`batched_gemm` agree on both devices. Matmul gradients pass finite differences on both devices |
| `ferrum-infer` | prefill + decode on the GPU reproduces the CPU graph-path logits within `1e-4`, in every weight format (on the weights the GPU decodes) and with tied embeddings |

More engine tests cover a mid-sequence GPU failure falling back to the CPU with correct
logits, decode → longer prefill (which rebuilds the plan) → decode, and `generate_stream`
producing identical text on both devices.

GPU tests skip themselves (with a message) on machines without a usable GPU. With
`FERRUM_REQUIRE_GPU=1` they fail instead, so a CI machine that should have a GPU cannot pass
by comparing the CPU with itself. `FERRUM_ALLOW_SOFTWARE_GPU=1` lets a software Vulkan
adapter (Mesa lavapipe) count as a GPU. It ranks below every hardware adapter, and CI uses
it to run every GPU test on runners without a GPU.

## 6. Performance notes

Measured with `ferrum-cli bench --prompt-len 128 --gen-tokens 128` on an NVIDIA GeForce
RTX 2050 (4 GB GDDR6, Vulkan) against a 12-thread CPU:

| Preset | GPU prefill | GPU decode | CPU prefill | CPU decode |
| --- | --- | --- | --- | --- |
| nano  | 7.8 ms  | 626 tok/s | 32 ms | 372 tok/s |
| small | 14.6 ms | 310 tok/s | 68 ms | 145 tok/s |

(Measured before the fused decode kernels and `matmul_weights`; see below. Prefill is now 5.5 ms for
nano and 9.8 ms for small.)

With f16 projection weights (`--gpu-weights f16`), decode rises to about 640–670 tok/s
(nano) and 385–395 tok/s (small), and prefill is unchanged. These models are small enough
that per-dispatch overhead, not weight bandwidth, bounds decode. The gain therefore grows
with model size (+7% for nano, +24% for small), and is far from the 2× that halving the
bytes would give a bandwidth-bound model.

**Fused decode.** Cutting dispatches per layer from 13 to 4 (residual adds folded into the
projections, then the two fused kernels) raised GPU decode, measured with
`--prompt-len 128 --gen-tokens 256` (median of three runs):

| Preset, weights | Before | Residual fold | Fused kernels |
| --- | --- | --- | --- |
| nano, f32  | 545 tok/s | 553 | 657 (+21%) |
| nano, f16  | 591 tok/s | 609 | 743 (+26%) |
| small, f32 | 303 tok/s | 326 | 361 (+19%) |
| small, f16 | 348 tok/s | 383 | 449 (+29%) |

**Weight formats.** With 8 columns per decode thread (`--prompt-len 128 --gen-tokens 256`,
median of three runs):

| Preset | f32 | f16 | q8 | q4 |
| --- | --- | --- | --- | --- |
| nano  | 622 tok/s | 807 | 874 | 900 |
| small | 342 tok/s | 467 | 587 | 603 |

f16 gained 4–9% over the pair-per-thread kernels above, and f32 lost about 5%: eight
f32 loads per thread coalesce less well than adjacent threads reading adjacent columns.
Prefill does not change. On real models, where weights dominate, the formats matter more.
Decode of 200 tokens with `chat --temp 0` on SmolLM2 (see `docs/08`):

| Model | f32 | f16 | q8 | q4 | q4g16 |
| --- | --- | --- | --- | --- | --- |
| SmolLM2-135M-Instruct | 110 tok/s | 169 | 207 | 220 | 216 |
| SmolLM2-360M-Instruct | 54 tok/s | 94 | 129 | 155 | 151 |

`q4g16` decodes 3–4% slower than `q4` (median of three alternating runs), as it reads
twice the scales. Rates vary by about ±4% from run to run. Weight memory on the GPU, all
matrices (the projections, and the tied embedding table and output head stored once):

| Model | f32 | f16 | q8 | q4 | q4g16 |
| --- | --- | --- | --- | --- | --- |
| 135M | 513 MiB | 256 | 137 | 86 | 92 |
| 360M | 1380 MiB | 690 | 367 | 217 | 236 |

Before the table moved into the weight format, every format also held an f32 table
(108 MiB for 135M, 180 MiB for 360M) beside the head: with `q4`, 360M took 397 MiB (1.8× as
much) and 135M 194 MiB (2.3×). For an untied model, the table is a second matrix in the
head's format. Accuracy, as perplexity on 4,088 tokens of this repository's docs (decode
path, 512-token windows) and how often the top token matches `f32`:

| Model | f32 | f16 | q8 | q4 | q4g16 |
| --- | --- | --- | --- | --- | --- |
| 135M perplexity | 24.11 | 24.11 | 24.18 | 28.99 | 27.70 |
| 135M top-1 = f32 | – | 100% | 97.4% | 76.1% | 79.7% |
| 360M perplexity | 17.45 | 17.45 | 17.50 | 19.78 | 18.75 |
| 360M top-1 = f32 | – | 100% | 98.2% | 82.0% | 84.8% |

Quantizing the embedding table to 8 bits moved no perplexity by more than 0.01 (with an
f32 table, `q8` measured 24.17 and 17.51). `q8` is close to lossless. `q4` is not, at
this model size: small models are known to be the most sensitive to 4-bit weights, and
the larger model loses less. With its head also at 4 bits, `q4` measured 36.0 (135M) and
21.3 (360M). `q4g16` recovers about a quarter (135M) to nearly half (360M) of `q4`'s
perplexity increase for 7–9% more weight memory and 3–4% of the speed. Prefer `q8`
unless memory or speed matters most; among the 4-bit formats, `q4g16` unless every
megabyte counts.

Subgroup reductions change little on this GPU: within run-to-run noise at a 128-token
prompt, and about +2% for `small` decoding at 256–1016 tokens of context, where attention's
reductions grow. The barriers they remove were not the bottleneck.

`cargo run --release -p ferrum-gpu --example matmul_bench` reports 1.3–2.2 TFLOP/s for
device-resident products (1024³: about 2.05 TFLOP/s).

**SGEMM register block.** The kernel's 4×4 accumulator and its per-k A/B fragments are
`vec4` variables, never function-local arrays. Arrays indexed by loop variables get
bounds-checked dynamic indexing from the shader compiler, which moves them out of
registers into local memory. In the earlier array version the RTX 2050 reached only
27–59 GFLOP/s at full clock, and GPU prefill was slower than the CPU.

**Products with the weights.** A prompt of 3,600 tokens took SmolLM2 1.7B over 11 s. Timing it in
parts of 512 tokens showed 1.46 s for the first and 1.75 s for the last. Only attention grows with the
position, so the products took 83–97% of the time. q4 weights were as slow as q8, so reading them was
not the limit, and `matmul.wgsl` reached 1.2 TFLOP/s of a peak near 6.

The limit was workgroup memory. A thread with a 4×4 block reads 8 values from it for 16
multiply-adds. `matmul_weights.wgsl` gives each thread 8 rows × 4 columns, so it reads 12 values for 32,
and it loads 8 packed weights at a time instead of one. Shapes tried, for a `[2048, 8192]` q8 matrix and 512
rows:

| Block per thread | Tile | GFLOP/s |
| --- | --- | --- |
| 4 × 4, `matmul.wgsl` then | 64 × 64 | 1,200 |
| 4 × 8 | 64 × 128 | 2,350 |
| 8 × 4 | 64 × 128 | 2,620 |
| 8 × 8 | 64 × 128 | 2,650 |
| 8 × 8 | 128 × 128 | 2,790 |

These are prototypes with unrolled loops; the kernel in use, 8 × 4 with a loop, reaches 2,510. The
largest tile needs all 16 KiB of workgroup memory that WebGPU guarantees and wastes half its work on the
64-token parts of the server, so it was not worth 6%. wgpu's bounds checks and loop guards cost up to
10%, and stay.

Time for a prompt in parts of 512 tokens, f16 KV-cache:

| Model | First part | Seventh part |
| --- | --- | --- |
| SmolLM2 1.7B, q8 | 1,461 → 729 ms | 1,754 → 1,015 ms |
| Llama 3.2 1B, q8 | 897 → 439 ms | 1,080 → 627 ms |
| SmolLM2 360M, f16 | 318 → 179 ms | 506 → 364 ms |
| Qwen2.5 0.5B, f16 | 344 → 194 ms | 467 → 317 ms |

The attention kernel for prompts has since got larger blocks as well
([docs/09](09-quantization-and-long-context.md) §1). The seventh part now takes 943 ms with SmolLM2 1.7B
and 306 ms with 360M.

Known limits and next steps:

* **Training round trips.** Activations and gradients live on the host, so each training
  matmul moves its operands across PCIe (see "Where a training step goes" in section 3).
  The real fix is device-resident training: every op's forward and backward (attention,
  RMSNorm, RoPE, SwiGLU, cross-entropy), the autograd tape and AdamW, all as WGSL kernels
  over device buffers. Only token ids and the loss would cross PCIe. That is a rewrite of
  the tensor crate's execution model, not an incremental change.
* **SGEMM efficiency.** The kernels do FP32 math only. Tensor cores (FP16/TF32) are not
  reachable from WGSL today, so peak throughput stays below what cuBLAS reaches.
* **System suspend wipes GPU memory on some drivers.** NVIDIA's Linux driver does not save
  video memory across a suspend unless it is told to (`NVreg_PreserveVideoMemoryAllocations=1`
  plus its suspend/resume services), and it reports no error afterwards. In our runs, an
  engine that lived through a suspend returned the same value for every logit from then on:
  its perplexity became exactly the vocabulary size. A new engine uploads its weights again
  and works. `ferrum-cli serve` detects a suspend and loads the model again
  ([docs/10](10-serving.md) §4). Nothing else does yet, so restart other commands after a
  suspend, and block sleep during long runs (`systemd-inhibit --what=sleep:idle <command>`).
* **Zero-allocation decode is CPU-only.** The GPU decode loop allocates a few small
  command objects per token (encoder, command buffer). The plan keeps everything else
  fixed.

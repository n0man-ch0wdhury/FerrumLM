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
  the model's weights do not fit, or its context exceeds `MAX_ATTENTION_CONTEXT = 2048`,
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
2. dispatches `matmul.wgsl`, a strided, batched SGEMM. Each 16×16 workgroup computes a
   64×64 output tile, and each invocation keeps a 4×4 register block, with 64×16 / 16×64
   operand slices staged in workgroup memory,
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
1.6×.

## 4. Inference path: everything resident

`InferenceEngine::new` (on the GPU) builds a `GpuRunner`:

```text
weights (f32):                 embed | norms of each layer | final norm | RoPE cos | RoPE sin
projections (f32 or f16):      per layer Wq Wk Wv Wo W_gate W_up W_down | lm_head
k_cache, v_cache:              [L, T_max, H_kv, d_head]
activations (cap tokens):      x, xn, q, att, proj, gate, up, ids
logits:                        [V]
```

Per forward pass, only token ids go up (`n × 4` bytes) and one logits row comes down
(`V × 4` bytes).

| Kernel (`transformer.wgsl`) | Work split |
| --- | --- |
| `embed` | one invocation per output element |
| `rms_norm` | one 256-wide workgroup per row, `wg_sum` reduction |
| `gemv` (decode, `m = 1`) | 16 output columns × 16 k-slices per workgroup, shared-memory reduction |
| SGEMM (prefill, `m > 1`) | `matmul.wgsl` |
| `rope` | one invocation per rotated pair, in place |
| `attention` | one workgroup per (query head, token): scores → `wg_max` → exp/`wg_sum` → weighted V, causal over cache rows `0..=pos` |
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
reciprocal RMS is reduced alongside the dot products and applied once. Each invocation
computes a column pair, which RoPE needs and which is exactly one packed word with f16
weights. They therefore require even widths and offsets, which every preset has. A model
with an odd width keeps the general kernels; a test covers that fallback. Prompts
(prefill) also keep them, since the SGEMM is the better shape there.

**Workgroup reductions.** Whole-workgroup sums and maxima (`wg_sum`, `wg_max`) come from a
prelude prepended to the kernel modules. When the adapter supports subgroups
(`wgpu::Features::SUBGROUP`; most Vulkan, DX12 and Metal GPUs, and lavapipe), it is
`reduce_subgroup.wgsl`: `subgroupAdd`/`subgroupMax`, then one barrier to combine one
partial per subgroup. Otherwise it is `reduce.wgsl`, an 8-level shared-memory tree.
`FERRUM_GPU_SUBGROUPS=0` forces the tree; CI tests both. The adapter description ends in
`, subgroups` when they are in use.

**f16 weights.** `InferenceEngine::on_device_with(.., GpuWeights::F16)` (`chat` and
`bench --gpu-weights f16`, their default) stores the projection buffer as f16 pairs packed
into `u32` words (`GpuContext::upload_f16`). `gemv_f16` and an f16 variant of the SGEMM
unpack them with WGSL's `unpack2x16float`. That is core WGSL, so the optional
`shader-f16` device feature is not needed. All arithmetic stays f32, and embeddings, norms
and RoPE tables stay f32. The projections take half the memory, and decode reads half the
weight bytes per token. Logits then differ from the f32 model by the f16 rounding of the
weights. A test checks that they match a CPU forward pass of the same model with rounded
projections to `1e-4`. `GpuWeights::F32`, the library default, keeps exact parity with the
CPU.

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
| `ferrum-gpu` unit tests | SGEMM against an f64 reference: ragged shapes, every transpose, accumulate, batches, shared RHS. GEMV, RMSNorm, RoPE, attention, SwiGLU, add and embed against CPU references. Plan replay with updated parameters |
| `ferrum-tensor` | `gemm`/`batched_gemm` agree on both devices. Matmul gradients pass finite differences on both devices |
| `ferrum-infer` | prefill + decode on the GPU reproduces the CPU graph-path logits within `1e-4` |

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

(Measured before the fused decode kernels; see below.)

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

Subgroup reductions change little on this GPU: within run-to-run noise at a 128-token
prompt, and about +2% for `small` decoding at 256–1016 tokens of context, where attention's
reductions grow. The barriers they remove were not the bottleneck.

`cargo run --release -p ferrum-gpu --example matmul_bench` reports 0.9–1.3 TFLOP/s for
device-resident SGEMM (1024³: about 1.07 TFLOP/s).

**SGEMM register block.** The kernel's 4×4 accumulator and its per-k A/B fragments are
`vec4` variables, never function-local arrays. Arrays indexed by loop variables get
bounds-checked dynamic indexing from the shader compiler, which moves them out of
registers into local memory. In the earlier array version the RTX 2050 reached only
27–59 GFLOP/s at full clock, and GPU prefill was slower than the CPU.

Known limits and next steps:

* **Training round trips.** Activations and gradients live on the host, so each training
  matmul moves its operands across PCIe (see "Where a training step goes" in section 3).
  The real fix is device-resident training: every op's forward and backward (attention,
  RMSNorm, RoPE, SwiGLU, cross-entropy), the autograd tape and AdamW, all as WGSL kernels
  over device buffers. Only token ids and the loss would cross PCIe. That is a rewrite of
  the tensor crate's execution model, not an incremental change.
* **SGEMM efficiency.** The kernel does FP32 math only. Tensor cores (FP16/TF32) are not
  reachable from WGSL today, so peak throughput stays below what cuBLAS reaches.
  Vectorised global loads and subgroup operations are the next steps.
* **Zero-allocation decode is CPU-only.** The GPU decode loop allocates a few small
  command objects per token (encoder, command buffer). The plan keeps everything else
  fixed.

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

An individual operation falls back to the CPU only if the GPU rejects it. The cases are:
a buffer larger than `max_storage_buffer_binding_size`, a dispatch beyond
`max_compute_workgroups_per_dimension`, an allocation failing with out-of-memory, or a
model whose context exceeds `MAX_ATTENTION_CONTEXT = 2048`. The first fallback prints one
warning, so a silent CPU run is never mistaken for a GPU run.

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

## 4. Inference path: everything resident

`InferenceEngine::new` (on the GPU) builds a `GpuRunner`:

```text
weights (one buffer, packed):  embed | layer 0 … layer L-1 | final norm | lm_head | RoPE cos | RoPE sin
k_cache, v_cache:              [L, T_max, H_kv, d_head]
activations (cap tokens):      x, xn, q, att, proj, gate, up, ids
logits:                        [V]
```

Per forward pass, only token ids go up (`n × 4` bytes) and one logits row comes down
(`V × 4` bytes).

| Kernel (`transformer.wgsl`) | Work split |
| --- | --- |
| `embed` | one invocation per output element |
| `rms_norm` | one 256-wide workgroup per row, tree reduction in shared memory |
| `gemv` (decode, `m = 1`) | 16 output columns × 16 k-slices per workgroup, shared-memory reduction |
| SGEMM (prefill, `m > 1`) | `matmul.wgsl` |
| `rope` | one invocation per rotated pair, in place |
| `attention` | one workgroup per (query head, token): scores → max → exp/sum → weighted V, causal over cache rows `0..=pos` |
| `silu_mul`, `add_assign` | one invocation per element |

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

GPU tests skip themselves (with a message) on machines without a usable GPU.

## 6. Performance notes

Measured with `ferrum-cli bench --prompt-len 128 --gen-tokens 128` on an AMD Radeon 780M
(integrated, shares DDR5 with the CPU) against a 16-thread Zen 4 CPU:

| Preset | GPU prefill | GPU decode | CPU prefill | CPU decode |
| --- | --- | --- | --- | --- |
| nano  | 31 ms | 290 tok/s | 27 ms | 333 tok/s |
| small | 41 ms | 131 tok/s | 66 ms | 131 tok/s |

`cargo run --release -p ferrum-gpu --example matmul_bench` reports about 375 GFLOP/s for
device-resident 1024³ SGEMM. An integrated GPU shares memory bandwidth with a strong CPU,
so the two are close here; the GPU already wins on `small` prefill. A discrete card such as the RTX 2050 has its own GDDR6 and
should pull ahead, especially for decode, which is bandwidth-bound.

Known limits and next steps:

* **Training round trips.** Each training matmul uploads its operands and reads back the
  result, because activations and gradients live on the host. Keeping weights resident
  between the forward and backward passes would remove most of this traffic.
* **SGEMM efficiency.** The kernel reaches about 10% of the 780M's peak. Vectorised
  (`vec4`) loads and subgroup operations are the next step.
* **Zero-allocation decode is CPU-only.** The GPU decode loop allocates a few small
  command objects per token (encoder, command buffer). The plan keeps everything else
  fixed.

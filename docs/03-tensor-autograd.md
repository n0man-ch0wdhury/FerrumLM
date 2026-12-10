# 03 — Strided Tensors & Reverse-Mode Autograd

Crate: `crates/tensor` (`ferrum-tensor`)

## 1. The `Tensor` handle

```rust
#[derive(Clone)]
pub struct Tensor(Arc<RwLock<TensorInner>>);

pub struct TensorInner {
    data:          Arc<Vec<f32>>,        // row-major storage, shared copy-on-write
    grad:          Option<Vec<f32>>,     // same length as data, lazily allocated
    shape:         Vec<usize>,
    strides:       Vec<usize>,           // element strides
    requires_grad: bool,
    op:            Option<Arc<BackwardOp>>, // how this tensor was produced
}

pub struct BackwardOp {
    pub name:     &'static str,
    pub inputs:   Vec<Tensor>,
    pub backward: Box<dyn Fn(&[f32], &[Tensor]) -> Vec<Option<Vec<f32>>> + Send + Sync>,
}
```

* **Cloning a `Tensor` is cheap.** It bumps the `Arc` count, so graph nodes, parameters
  and optimizers can all hold the same storage.
* **`RwLock`** lets many kernels read a weight at once (for example during inference),
  while the optimizer can still take exclusive write access to update it in place.
* **Identity**: two handles are the same graph node exactly when `Arc::ptr_eq` holds.
  The topological sort relies on this.

### Memory layout and strides

```text
shape   = [2, 3, 4]
strides = [12, 4, 1]          offset(i, j, k) = 12·i + 4·j + k

data: ┌─────────── i=0 ───────────┐┌─────────── i=1 ───────────┐
      │ j=0:k0..3 │ j=1 │ j=2     ││ j=0       │ j=1 │ j=2     │
      └───────────────────────────┘└───────────────────────────┘
```

Every op writes a contiguous, row-major result, so a stored tensor always has standard
strides. Because of that, `reshape` and `detach` need no new data: the result shares the
input's `Arc` buffer. Every in-place write (`data_mut`, `copy_from_slice`, the optimizer's
`with_data_and_grad_mut`) goes through `Arc::make_mut`, which copies first if the buffer
is still shared, so no tensor ever sees another's writes. `shares_storage_with` reports
whether two tensors currently share a buffer. Strides matter in two places:

1. **Broadcasting.** An operand dimension of size 1 that is broadcast against size `n`
   gets stride `0`. One odometer loop then walks every operand with
   `offset += stride[d]`, and no data is copied for the broadcast.
2. **Transposed GEMM.** `matmul` and its backward pass hand row/column strides straight
   to `matrixmultiply::sgemm`. `Aᵀ` and `Bᵀ` are read in place by swapping the strides
   (`rsa ↔ csa`) instead of being materialised.

## 2. Graph construction and `no_grad`

An op records a `BackwardOp` only when **both** of these hold:

1. gradient recording is enabled on the current thread, and
2. at least one input has `requires_grad == true`.

```rust
thread_local! { static GRAD_ENABLED: Cell<bool> = Cell::new(true); }

pub fn no_grad() -> NoGradGuard;          // RAII: disables recording until dropped
pub fn is_grad_enabled() -> bool;
```

```rust
let _g = ferrum_tensor::no_grad();
let logits = model.forward(&ids, 1, t);   // no graph, no saved activations
```

The guard saves the previous state and restores it on drop, so guards can be nested.
The flag is thread-local, so one thread's inference never affects another thread's
training.

## 3. Ops and their analytical gradients

`g` is the upstream gradient `∂L/∂y`.

| Op                        | Forward                                   | Backward                                                      |
| ------------------------- | ----------------------------------------- | ------------------------------------------------------------- |
| `add(a, b)`               | `y = a + b` (broadcast)                   | `ga = reduce(g)`, `gb = reduce(g)`                            |
| `sub(a, b)`               | `y = a − b`                               | `ga = reduce(g)`, `gb = −reduce(g)`                           |
| `mul(a, b)`               | `y = a ⊙ b`                               | `ga = reduce(g ⊙ b)`, `gb = reduce(g ⊙ a)`                    |
| `scale(a, s)`             | `y = s·a`                                 | `ga = s·g`                                                    |
| `matmul(A, B)`            | `C = A B`                                 | `gA = g Bᵀ`, `gB = Aᵀ g` (summed over batch if `B` is shared) |
| `silu(x)`                 | `y = x·σ(x)`                              | `gx = g·σ(x)·(1 + x(1 − σ(x)))`                               |
| `softmax(x)` (last dim)   | `yᵢ = e^{xᵢ−m} / Σⱼ e^{xⱼ−m}`              | `gx = y ⊙ (g − Σ(g ⊙ y))`                                     |
| `log_softmax(x)`          | `yᵢ = xᵢ − m − log Σⱼ e^{xⱼ−m}`            | `gx = g − softmax(x) · Σ g`                                   |
| `sum(x)`                  | scalar `Σ x`                              | `gx = g · 1`                                                  |
| `mean(x)`                 | scalar `Σ x / n`                          | `gx = g / n`                                                  |
| `transpose(x, d0, d1)`    | swap two axes                             | transpose `g` back                                            |
| `reshape(x, shape)`       | same (shared) data, new shape             | reshape `g` back                                              |
| `repeat_interleave(x,a,r)`| repeat every slice on axis `a` `r` times  | sum the `r` copies                                            |
| `embedding_lookup(W, idx)`| `yₜ = W[idxₜ]`                            | scatter-add: `gW[idxₜ] += gₜ`                                  |

`reduce(·)` sums the gradient over every broadcast dimension so that it gets back the
operand's original shape. This is what makes `x + bias` or `x ⊙ γ` differentiable when
the operands have different shapes.

`m = max(x)` along the row. Subtracting it keeps `exp` from overflowing for large
logits, and it guarantees that the largest term is `e⁰ = 1`, so the denominator is never 0.

### Matmul shapes

| `A`            | `B`            | `C`            | Implementation                                     |
| -------------- | -------------- | -------------- | -------------------------------------------------- |
| `[M, K]`       | `[K, N]`       | `[M, N]`       | one SGEMM                                          |
| `[..., M, K]`  | `[K, N]`       | `[..., M, N]`  | `A` viewed as `[(…)·M, K]`, one SGEMM              |
| `[..., M, K]`  | `[..., K, N]`  | `[..., M, N]`  | one SGEMM per batch element (leading dims equal)   |

### `embedding_lookup` sparse scatter-add

```text
W: [V, D]   idx: [n]   y: [n, D]
backward: gW = zeros(V, D);  for t in 0..n { gW[idx[t], :] += g[t, :] }
```

Only the rows that appear in `idx` are touched (`O(n·D)` work, not `O(V·D)`).

### Custom ops

Model-specific fused kernels (RMSNorm, RoPE, cross-entropy) live in other crates and use
the same mechanism through the public constructor:

```rust
Tensor::from_op(data, shape, inputs, "rms_norm", move |g, inputs| { ... })
```

## 4. `backward()`

```text
backward(root):
  1. topo = post-order DFS from root over `op.inputs`  (iterative, visited = HashSet<ptr>)
  2. root.grad = [1.0; root.numel()]          // ∂L/∂L = 1
  3. for node in topo.reversed():             // root first, leaves last
       if node.op is None: continue           // leaf: its grad is final
       g = node.grad.take()                   // free intermediate grads eagerly
       input_grads = (node.op.backward)(g, node.op.inputs)
       for (input, gi) in zip(inputs, input_grads):
           if input.requires_grad and gi is Some:
               input.grad += gi               // ACCUMULATE, never overwrite
```

### Why post-order DFS gives a valid order

In post order a node is emitted only after all its inputs. Reversing the list puts every
node before its inputs. So by the time a node's backward closure runs, every consumer of
that node has already pushed its contribution into `node.grad`, and the gradient is
complete.

### Gradient accumulation across residual branches

```text
        x ───────────────┐
        │                ▼
        └──▶ f(x) ──▶ (+) ──▶ y
```

`x` feeds two consumers: the residual add and `f`. Reverse-topological order processes `y`,
then `f`, then `x`. `x` receives `∂y/∂x` from the identity branch and `f'(x)·g` from the
`f` branch. Because `input.grad += gi` accumulates, the result is
`gx = g + f'(x)ᵀ g`, which is the multivariate chain rule. The same holds for `x ⊙ x`
(one node used as both inputs) and for parameters shared across positions (embeddings).

### Memory behaviour

* Intermediate (non-leaf) gradients are released (`take()`) as soon as they have been
  propagated, so the peak gradient memory is roughly one "wavefront" of the graph.
* Leaf gradients (parameters) persist until `zero_grad()`.
* The graph itself is freed when the root (the loss) is dropped, because only the
  `Arc`s chain it together.

## 5. Raw kernels (`ferrum_tensor::kernels`)

The inference path shares the graph path's numerics but must not allocate. It calls
slice-level kernels directly:

```rust
pub fn gemm(m, k, n, a: &[f32], a_trans: bool, b: &[f32], b_trans: bool,
            c: &mut [f32], accumulate: bool);
pub fn silu(x: f32) -> f32;
pub fn softmax_inplace(row: &mut [f32]);
pub fn batched_gemm(batch, m, k, n, a, a_trans, b, b_trans, c, accumulate);
pub fn gemm_cpu(...);   // always the CPU implementation
```

`gemm` and `batched_gemm` run on the **current device** (`ferrum_tensor::device`). When a
hardware GPU is open they dispatch the WGSL SGEMM, with one dispatch covering every batch
element. They fall back to the CPU only if no GPU can be used or the GPU rejects the
operation (see `07-gpu-backend.md`). `device::with_device(Device::Cpu, …)` pins a thread
to the CPU for a scope.

On the CPU, `gemm` sends `m == 1` (a single row, the decode case) to an in-place GEMV
loop, because `matrixmultiply` allocates packing buffers on every call. Larger products
use SGEMM.

## 6. Verification: finite differences

Each differentiable op is checked against the central difference

```text
∂L/∂xᵢ ≈ (L(x + ε eᵢ) − L(x − ε eᵢ)) / 2ε,      ε = 1e-4
```

with `L = Σ (op(x) ⊙ w)` for a fixed random `w`. The random weighting makes every output
element contribute a distinct coefficient, so a transposed or permuted gradient cannot
pass by accident. f32 has about 7 significant digits, so the check uses a tolerance of
`abs ≤ 2e-2 ∨ rel ≤ 2e-2`. The tests cover:

* `matmul` (2-D, batched, shared-RHS), `silu`, `softmax`, `log_softmax`
* broadcast `add` / `mul` (`[2,3,4] ⊕ [4]`, `[2,1,4] ⊕ [3,1]`)
* `transpose`, `reshape`, `repeat_interleave`, `embedding_lookup`, `sum`, `mean`
* residual accumulation (`y = x + x ⊙ x`) and `no_grad` (no graph recorded)

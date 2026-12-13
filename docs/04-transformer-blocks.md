# 04 — Transformer Blocks

Crate: `crates/model` (`ferrum-model`)

FerrumLM implements the modern decoder-only recipe shared by Llama-3 and Qwen-2:
pre-normalisation with RMSNorm, rotary position embeddings, grouped-query attention, a
SwiGLU feed-forward network, no biases anywhere, and an untied output projection.

## 1. Hyperparameter presets

```rust
pub struct ModelConfig {
    pub vocab_size:  usize,
    pub d_model:     usize,
    pub n_layers:    usize,
    pub n_q_heads:   usize,
    pub n_kv_heads:  usize,
    pub ffn_dim:     usize,
    pub max_seq_len: usize,
    pub rope_theta:  f32,   // 10000.0
    pub norm_eps:    f32,   // 1e-5
}
```

| Preset                     | Layers | `d_model` | Q heads | KV heads | `d_head` | FFN  | Context | Default vocab | Params     |
| -------------------------- | ------ | --------- | ------- | -------- | -------- | ---- | ------- | ------------- | ---------- |
| `ModelConfig::tiny_test()` | 2      | 64        | 4       | 2        | 16       | 128  | 128     | 512           | 139,584    |
| `ModelConfig::nano_15m()`  | 6      | 384       | 6       | 2        | 64       | 1024 | 512     | 8192          | 15,733,632 |
| `ModelConfig::small_45m()` | 8      | 512       | 8       | 2        | 64       | 1536 | 1024    | 20480         | 45,097,472 |

`d_head = d_model / n_q_heads`. `ModelConfig::validate()` rejects configurations where
`d_model % n_q_heads ≠ 0`, `n_q_heads % n_kv_heads ≠ 0`, or `d_head` is odd (RoPE
rotates pairs).

### Parameter count

```text
per layer = d·(H_q·d_h)            (wq)
          + 2·d·(H_kv·d_h)         (wk, wv)
          + (H_q·d_h)·d            (wo)
          + 3·d·ffn                (w_gate, w_up, w_down)
          + 2·d                    (two RMSNorm γ)
total     = 2·V·d + L·per_layer + d
```

Nano: `2·8192·384 + 6·1,573,632 + 384 = 15,733,632`.

## 2. RMSNorm

```text
RMSNorm(x) = x / sqrt(mean(x²) + ε) ⊙ γ,          ε = 1e-5,  γ ∈ ℝ^{d_model} (init 1)
```

Unlike LayerNorm, RMSNorm does not subtract the mean and has no bias. That saves one
reduction and has been shown to match LayerNorm's quality. It is a single fused autograd
op. With `r = (mean(x²)+ε)^{-1/2}` and `ĝ = g ⊙ γ`:

```text
∂L/∂x = r · ĝ − x · r³ · (Σ ĝ ⊙ x) / d
∂L/∂γ = Σ_rows g ⊙ x · r
```

## 3. Rotary Position Embedding (RoPE)

The tables are precomputed once per model, shaped `[max_seq_len, d_head/2]`:

```text
ω_i  = θ^{−2i/d_head},          θ = 10000.0,   i = 0 .. d_head/2 − 1
cos[p][i] = cos(p · ω_i)
sin[p][i] = sin(p · ω_i)
```

Each consecutive pair `(x_{2i}, x_{2i+1})` of a query/key head vector at position `p` is
rotated by angle `p·ω_i`:

```text
⎡x'_{2i}  ⎤   ⎡cos  −sin⎤ ⎡x_{2i}  ⎤
⎣x'_{2i+1}⎦ = ⎣sin   cos⎦ ⎣x_{2i+1}⎦
```

Rotations preserve the dot product up to the relative angle, so
`⟨R_p q, R_s k⟩ = ⟨q, R_{s−p} k⟩`. Attention scores therefore depend only on the
relative position `s − p`. RoPE is applied to Q and K only, never to V. Its backward pass
is the inverse rotation (the transpose of an orthogonal matrix):

```text
g_{2i}   =  g'_{2i}·cos + g'_{2i+1}·sin
g_{2i+1} = −g'_{2i}·sin + g'_{2i+1}·cos
```

`start_pos` shifts the table lookup. During decode, a single token at absolute position
`pos` is rotated with row `pos`.

## 4. Grouped-Query Attention (GQA)

```text
x: [B, T, d]
Q = x Wq  → [B, T, H_q,  d_h] → RoPE
K = x Wk  → [B, T, H_kv, d_h] → RoPE
V = x Wv  → [B, T, H_kv, d_h]

for each batch b and query head h (KV head g = h / n_rep):     causal_attention(Q, K, V)
    S = Q_h K_gᵀ / √d_h          masked: S[t, s] for s > t is never used   (causal)
    P = softmax(S[t, 0..=t])     per row t; P[t, s] = 0 for s > t
    O_h = P V_g
O → [B, T, H_q·d_h] → O Wo → [B, T, d]
```

On the training graph, attention is one fused op, `causal_attention`, with an analytical
backward pass:

```text
dV_g += Pᵀ dO_h      dP = dO_h V_gᵀ      dS = P ⊙ (dP − rowsum(dP ⊙ P)) / √d_h
dQ_h  = dS K_g       dK_g += dSᵀ Q_h
```

It reads Q/K/V in their `[B, T, H, d_h]` layout and maps query heads to KV heads by index.
So it needs no transposes, no `repeat_interleave` and no mask tensor. It saves only `P` for
the backward pass, one `[B, H_q, T, T]` tensor where the composed version held several.
On the nano preset at batch 4 × 256 tokens, peak memory drops from 689 MB to 488 MB.
Batch-heads run in parallel. The backward pass runs one task per (batch, KV head), so the
query heads sharing a KV head accumulate its gradient without locking.

Query head `h` reads KV head `h / n_rep` (integer division). For Nano, 6 query heads share
2 KV heads (`n_rep = 3`). That cuts K/V projection parameters and KV-cache memory by 3×
compared with MHA, with little loss in quality.

The softmax runs only over the live prefix `0..=t` of each row, which always contains the
diagonal. Future positions get probability exactly `0`. (`causal_mask(t)`, the additive
`0 / −∞` mask, is still available for building attention from individual ops.)

### KV-cache integration

Besides the graph-path `forward`, the attention module has a kernel path:

```rust
fn forward_cached(&self, x: &[f32], n_tokens: usize, start_pos: usize, layer: usize,
                  rope: &Rope, cache: &mut dyn KvCacheStorage,
                  scratch: &mut InferenceScratch, out: &mut [f32])
```

It projects only the **new** tokens, rotates them at positions
`start_pos .. start_pos+n`, hands their K/V to the cache (`store`), and asks the cache to
attend over rows `0 ..= start_pos + t` for each new token `t` (`attend`). The cache owns
both because it owns the layout: `ferrum_infer::KvCache` keeps f32 rows and runs
`attend_contiguous` (a score row, softmax, weighted values), while `ferrum_kv`'s paged
`Q8_0` cache dequantizes one page at a time under an online softmax
([docs/09](09-quantization-and-long-context.md)). `KvCacheStorage` is defined in `model`, so
`model` depends on neither.

## 5. SwiGLU feed-forward

```text
SwiGLU(x) = (silu(x W_gate) ⊙ (x W_up)) W_down
silu(z)   = z · σ(z)
```

`W_gate, W_up: [d, ffn]` and `W_down: [ffn, d]`. The gated linear unit lets the network
switch features on and off multiplicatively. The three projections are why the FFN width
is about `8/3·d` instead of `4·d` at the same parameter budget.

On the training graph the gate is one fused op, `swiglu(gate, up)`, with the analytical
backward `d gate = dh ⊙ up ⊙ σ(g)(1 + g(1 − σ(g)))` and `d up = dh ⊙ silu(g)`. It never
stores `silu(gate)`, and it replaces two graph nodes with one. A nano training step at
batch 4 × 256 drops from 648 ms to 523 ms on the CPU.

## 6. Block & model

```text
TransformerBlock(x):
    h = x + GQA(RMSNorm₁(x))
    y = h + SwiGLU(RMSNorm₂(h))

FerrumForCausalLM(ids: [B, T]):
    x      = embedding_lookup(E, ids)             [B, T, d]
    x      = block_L(… block_1(x))
    logits = RMSNorm_f(x) W_lm                    [B, T, V]
```

## 7. Initialisation

* All linear weights and the embedding table: `N(0, 0.02²)` (Box–Muller from a seeded RNG).
* Residual output projections (`wo`, `w_down`): `N(0, (0.02/√(2L))²)`, as in GPT-2.
  Each block adds two residual branches, and this scaling keeps the residual stream's
  variance roughly constant with depth.
* RMSNorm `γ`: ones.

## 8. Tests

* Shape tests: block output `[B, T, d]`, model logits `[B, T, V]`.
* RoPE: preserves norms, rotation at position 0 is the identity, and the relative-position
  property `⟨R_p q, R_s k⟩ = ⟨R_{p+δ} q, R_{s+δ} k⟩`.
* GQA: matches a naive loop reference with the `h / n_rep` head mapping. With `H_kv = H_q`
  it matches plain MHA.
* Fused attention: forward and all three input gradients match the unfused composition
  (transpose, `repeat_interleave`, matmul, mask, softmax) for several head layouts, and
  pass a finite-difference check.
* Causality: changing a future token does not change past logits.
* Backward: every parameter receives a finite, non-zero gradient. RMSNorm and RoPE
  gradients match finite differences.

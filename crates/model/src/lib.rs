//! # ferrum-model
//!
//! A Llama-3 / Qwen-style decoder-only transformer built on `ferrum-tensor`:
//! RMSNorm, rotary position embeddings, grouped-query attention (with optional Q/K/V
//! biases, as in Qwen2), SwiGLU, untied `lm_head`.
//!
//! Every module has two forward paths over the same weights:
//! * a **graph path** (`forward`) that records autograd nodes for training, and
//! * a **kernel path** (`forward_cached` / `forward_rows`) that works on raw slices with a
//!   KV-cache and caller-owned scratch, for allocation-free decoding.
//!
//! See `docs/04-transformer-blocks.md`.

use anyhow::{ensure, Result};
use ferrum_tensor::{kernels, Tensor};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------------------------

/// Architecture hyperparameters. Serialized as `config.json` in checkpoints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Vocabulary size `V`.
    pub vocab_size: usize,
    /// Residual stream width `d_model`.
    pub d_model: usize,
    /// Number of transformer blocks.
    pub n_layers: usize,
    /// Number of query heads `H_q`.
    pub n_q_heads: usize,
    /// Number of key/value heads `H_kv` (divides `H_q`).
    pub n_kv_heads: usize,
    /// SwiGLU hidden width.
    pub ffn_dim: usize,
    /// Maximum context length (RoPE table and KV-cache size).
    pub max_seq_len: usize,
    /// RoPE base `θ`.
    pub rope_theta: f32,
    /// RMSNorm `ε`.
    pub norm_eps: f32,
    /// Rescaling of the RoPE frequencies for long contexts (Llama 3.1+), if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_scaling: Option<RopeScaling>,
    /// Whether the Q, K and V projections add a bias (Qwen2).
    #[serde(default, skip_serializing_if = "is_false")]
    pub qkv_bias: bool,
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// Llama 3's RoPE frequency rescaling (`rope_type: "llama3"` in Hugging Face configs).
///
/// Frequencies whose wavelength is shorter than `original_max_position_embeddings /
/// high_freq_factor` are kept, those longer than `original_max_position_embeddings /
/// low_freq_factor` are divided by `factor`, and those in between are interpolated
/// smoothly between the two.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RopeScaling {
    /// Divisor of the low frequencies.
    pub factor: f32,
    /// Wavelengths above `original / low_freq_factor` are fully scaled.
    pub low_freq_factor: f32,
    /// Wavelengths below `original / high_freq_factor` are kept.
    pub high_freq_factor: f32,
    /// Context the model was pretrained with before the extension.
    pub original_max_position_embeddings: usize,
}

impl RopeScaling {
    /// The rescaled angular frequency `ω`.
    pub fn apply(&self, omega: f64) -> f64 {
        let original = self.original_max_position_embeddings as f64;
        let (low, high) = (self.low_freq_factor as f64, self.high_freq_factor as f64);
        let wavelen = 2.0 * std::f64::consts::PI / omega;
        if wavelen < original / high {
            omega
        } else if wavelen > original / low {
            omega / self.factor as f64
        } else {
            let smooth = (original / wavelen - low) / (high - low);
            (1.0 - smooth) * omega / self.factor as f64 + smooth * omega
        }
    }
}

impl ModelConfig {
    /// Tiny model for fast unit tests (~0.14M parameters at V = 512).
    pub fn tiny_test() -> Self {
        Self {
            vocab_size: 512,
            d_model: 64,
            n_layers: 2,
            n_q_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 128,
            max_seq_len: 128,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
            rope_scaling: None,
            qkv_bias: false,
        }
    }

    /// Nano-15M: 6 layers, d_model 384, 6 Q heads, 2 KV heads, FFN 1024, context 512.
    pub fn nano_15m() -> Self {
        Self {
            vocab_size: 8192,
            d_model: 384,
            n_layers: 6,
            n_q_heads: 6,
            n_kv_heads: 2,
            ffn_dim: 1024,
            max_seq_len: 512,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
            rope_scaling: None,
            qkv_bias: false,
        }
    }

    /// Small-45M: 8 layers, d_model 512, 8 Q heads, 2 KV heads, FFN 1536, context 1024.
    pub fn small_45m() -> Self {
        Self {
            vocab_size: 20480,
            d_model: 512,
            n_layers: 8,
            n_q_heads: 8,
            n_kv_heads: 2,
            ffn_dim: 1536,
            max_seq_len: 1024,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
            rope_scaling: None,
            qkv_bias: false,
        }
    }

    /// Looks up a preset by name: `tiny`, `nano` or `small`.
    pub fn preset(name: &str) -> Option<Self> {
        match name {
            "tiny" => Some(Self::tiny_test()),
            "nano" => Some(Self::nano_15m()),
            "small" => Some(Self::small_45m()),
            _ => None,
        }
    }

    /// Per-head width `d_model / n_q_heads`.
    pub fn d_head(&self) -> usize {
        self.d_model / self.n_q_heads
    }

    /// Query heads served by each KV head.
    pub fn n_rep(&self) -> usize {
        self.n_q_heads / self.n_kv_heads
    }

    /// Width of the concatenated query projection.
    pub fn q_dim(&self) -> usize {
        self.n_q_heads * self.d_head()
    }

    /// Width of the concatenated key (or value) projection.
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.d_head()
    }

    /// Checks structural constraints.
    pub fn validate(&self) -> Result<()> {
        ensure!(self.vocab_size > 0 && self.d_model > 0 && self.n_layers > 0, "sizes must be positive");
        ensure!(self.n_q_heads > 0 && self.n_kv_heads > 0, "head counts must be positive");
        ensure!(
            self.d_model.is_multiple_of(self.n_q_heads),
            "d_model {} not divisible by n_q_heads {}",
            self.d_model,
            self.n_q_heads
        );
        ensure!(
            self.n_q_heads.is_multiple_of(self.n_kv_heads),
            "n_q_heads {} not divisible by n_kv_heads {}",
            self.n_q_heads,
            self.n_kv_heads
        );
        ensure!(self.d_head().is_multiple_of(2), "d_head {} must be even for RoPE", self.d_head());
        ensure!(self.ffn_dim > 0 && self.max_seq_len > 0, "ffn_dim and max_seq_len must be positive");
        ensure!(self.rope_theta > 0.0 && self.norm_eps > 0.0, "rope_theta and norm_eps must be positive");
        if let Some(r) = &self.rope_scaling {
            ensure!(
                r.factor > 0.0 && r.low_freq_factor > 0.0 && r.high_freq_factor > r.low_freq_factor,
                "rope_scaling needs factor > 0 and high_freq_factor > low_freq_factor > 0"
            );
            ensure!(r.original_max_position_embeddings > 0, "rope_scaling needs original_max_position_embeddings > 0");
        }
        Ok(())
    }

    /// Exact parameter count implied by the configuration.
    pub fn num_parameters(&self) -> usize {
        let d = self.d_model;
        let biases = if self.qkv_bias { self.q_dim() + 2 * self.kv_dim() } else { 0 };
        let per_layer =
            d * self.q_dim() + 2 * d * self.kv_dim() + self.q_dim() * d + 3 * d * self.ffn_dim + 2 * d + biases;
        2 * self.vocab_size * d + self.n_layers * per_layer + d
    }

    /// Bytes of a full static KV-cache: `2 · L · H_kv · d_head · T_max · 4`.
    pub fn kv_cache_bytes(&self) -> usize {
        2 * self.n_layers * self.n_kv_heads * self.d_head() * self.max_seq_len * std::mem::size_of::<f32>()
    }
}

// ---------------------------------------------------------------------------------------------
// Initialisation
// ---------------------------------------------------------------------------------------------

/// Seeded Gaussian initialiser (Box–Muller over `StdRng`).
///
/// The seed makes initialisation reproducible; it is not meant to be unpredictable, so a
/// fixed seed is intended here.
pub struct Initializer {
    /// `None` produces zeros instead of samples (for models whose weights are loaded
    /// afterwards), without creating a random number generator at all.
    rng: Option<StdRng>,
}

impl Initializer {
    /// Creates an initialiser with a fixed seed.
    pub fn new(seed: u64) -> Self {
        Self { rng: Some(StdRng::seed_from_u64(seed)) }
    }

    /// An initialiser whose samples are all zero.
    pub fn zeros() -> Self {
        Self { rng: None }
    }

    /// One sample from `N(0, 1)`, or `0.0` for [`Self::zeros`].
    pub fn standard_normal(&mut self) -> f32 {
        let Some(rng) = &mut self.rng else { return 0.0 };
        // Box–Muller; 1 - u keeps the logarithm's argument in (0, 1].
        let u1: f64 = 1.0 - rng.random::<f64>();
        let u2: f64 = rng.random::<f64>();
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }

    /// A trainable tensor with i.i.d. `N(0, std²)` entries (zeros for [`Self::zeros`]).
    pub fn normal(&mut self, shape: &[usize], std: f32) -> Tensor {
        if self.rng.is_none() {
            return Tensor::zeros(shape).requires_grad(true);
        }
        let n: usize = shape.iter().product();
        let data = (0..n).map(|_| self.standard_normal() * std).collect();
        Tensor::new(data, shape).requires_grad(true)
    }

    /// A trainable tensor of ones (RMSNorm gains).
    pub fn ones(&mut self, shape: &[usize]) -> Tensor {
        Tensor::ones(shape).requires_grad(true)
    }
}

/// Standard deviation for linear weights and embeddings.
pub const INIT_STD: f32 = 0.02;

// ---------------------------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------------------------

/// Root-mean-square normalisation: `x / sqrt(mean(x²) + ε) ⊙ γ`.
#[derive(Clone)]
pub struct RmsNorm {
    /// Learnable gain `γ`, shape `[d_model]`.
    pub weight: Tensor,
    /// Stabiliser `ε`.
    pub eps: f32,
}

impl RmsNorm {
    /// Creates a norm with `γ = 1`.
    pub fn new(dim: usize, eps: f32) -> Self {
        Self { weight: Tensor::ones(&[dim]).requires_grad(true), eps }
    }

    /// Graph path over the last dimension of `x` (fused op with analytical backward).
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let shape = x.shape();
        let d = *shape.last().expect("RmsNorm input must have at least one dimension");
        assert_eq!(self.weight.numel(), d, "RmsNorm width mismatch");
        use rayon::prelude::*;
        /// Rows that a Rayon worker takes at once.
        const ROWS: usize = 32;
        let eps = self.eps;
        let (out, inv_rms) = {
            let (xd, w) = (x.data(), self.weight.data());
            let mut out = vec![0.0; xd.len()];
            let mut inv_rms = vec![0.0; xd.len() / d];
            let rows = xd.par_chunks(d).zip(out.par_chunks_mut(d)).zip(&mut inv_rms);
            rows.with_min_len(ROWS).for_each(|((row, orow), r)| {
                *r = rms_inverse(row, eps);
                for ((o, &xi), &wi) in orow.iter_mut().zip(row).zip(w.iter()) {
                    *o = xi * *r * wi;
                }
            });
            (out, inv_rms)
        };
        Tensor::from_op(out, &shape, vec![x.clone(), self.weight.clone()], "rms_norm", move |g, inputs| {
            let (x_t, w_t) = (&inputs[0], &inputs[1]);
            let (xd, w) = (x_t.data(), w_t.data());
            let rows = || xd.par_chunks(d).zip(g.par_chunks(d)).zip(&inv_rms);
            let gx = x_t.is_requires_grad().then(|| {
                let mut gx = vec![0.0; xd.len()];
                rows().zip(gx.par_chunks_mut(d)).with_min_len(ROWS).for_each(|(((row, grow), r), gx)| {
                    // ∂L/∂x = r·(g⊙γ) − x·r³·Σ(g⊙γ⊙x)/d
                    let dot: f32 = grow.iter().zip(w.iter()).zip(row).map(|((gi, wi), xi)| gi * wi * xi).sum();
                    let coeff = r * r * r * dot / d as f32;
                    for (j, gx) in gx.iter_mut().enumerate() {
                        *gx = r * grow[j] * w[j] - row[j] * coeff;
                    }
                });
                gx
            });
            let gw = w_t.is_requires_grad().then(|| {
                // Parts of a fixed size, summed in their order, so that the result is the same each time.
                let parts = xd.par_chunks(ROWS * d).zip(g.par_chunks(ROWS * d)).zip(inv_rms.par_chunks(ROWS));
                let sums = parts.map(|((x, g), r)| {
                    let mut sum = vec![0.0; d];
                    for ((row, grow), r) in x.chunks(d).zip(g.chunks(d)).zip(r) {
                        for j in 0..d {
                            sum[j] += grow[j] * row[j] * r;
                        }
                    }
                    sum
                });
                let mut gw = vec![0.0; d];
                for sum in sums.collect::<Vec<_>>() {
                    gw.iter_mut().zip(sum).for_each(|(a, b)| *a += b);
                }
                gw
            });
            vec![gx, gw]
        })
    }

    /// Kernel path: normalises each `d`-wide row of `x` into `out` (no allocation).
    pub fn forward_rows(&self, x: &[f32], out: &mut [f32]) {
        let w = self.weight.data();
        let d = w.len();
        for (row, orow) in x.chunks(d).zip(out.chunks_mut(d)) {
            let r = rms_inverse(row, self.eps);
            for ((o, &xi), &wi) in orow.iter_mut().zip(row).zip(w.iter()) {
                *o = xi * r * wi;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Rotary position embedding
// ---------------------------------------------------------------------------------------------

/// Precomputed rotary tables, `[max_seq_len, d_head / 2]`, rotating `(x_{2i}, x_{2i+1})`.
#[derive(Clone)]
pub struct Rope {
    cos: std::sync::Arc<Vec<f32>>,
    sin: std::sync::Arc<Vec<f32>>,
    half: usize,
    max_seq_len: usize,
}

impl Rope {
    /// Builds tables with `ω_i = θ^{−2i/d_head}` and angle `p·ω_i`.
    pub fn new(d_head: usize, max_seq_len: usize, theta: f32) -> Self {
        Self::with_scaling(d_head, max_seq_len, theta, None)
    }

    /// The tables a model with configuration `cfg` uses (including any frequency scaling).
    pub fn for_config(cfg: &ModelConfig) -> Self {
        Self::with_scaling(cfg.d_head(), cfg.max_seq_len, cfg.rope_theta, cfg.rope_scaling)
    }

    /// [`Self::new`] with the frequencies rescaled by `scaling`.
    pub fn with_scaling(d_head: usize, max_seq_len: usize, theta: f32, scaling: Option<RopeScaling>) -> Self {
        assert!(d_head.is_multiple_of(2), "RoPE needs an even head dimension");
        let half = d_head / 2;
        let mut cos = Vec::with_capacity(max_seq_len * half);
        let mut sin = Vec::with_capacity(max_seq_len * half);
        let omegas: Vec<f64> = (0..half)
            .map(|i| {
                let omega = (theta as f64).powf(-2.0 * i as f64 / d_head as f64);
                scaling.map_or(omega, |s| s.apply(omega))
            })
            .collect();
        for p in 0..max_seq_len {
            for &omega in &omegas {
                let angle = p as f64 * omega;
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        Self { cos: cos.into(), sin: sin.into(), half, max_seq_len }
    }

    /// The `cos` and `sin` tables, each `[max_seq_len, d_head / 2]` row-major.
    pub fn tables(&self) -> (&[f32], &[f32]) {
        (&self.cos, &self.sin)
    }

    /// Head dimension the tables were built for.
    pub fn d_head(&self) -> usize {
        self.half * 2
    }

    /// Rotates `data`, laid out `[batch, seq, heads, d_head]`, in place. Token `t` gets
    /// position `start_pos + t`. `inverse` rotates by `−angle` (the backward pass).
    fn rotate(&self, data: &mut [f32], seq: usize, heads: usize, start_pos: usize, inverse: bool) {
        let dh = self.d_head();
        assert!(
            start_pos + seq <= self.max_seq_len,
            "position {} exceeds RoPE table ({})",
            start_pos + seq,
            self.max_seq_len
        );
        let sign = if inverse { -1.0 } else { 1.0 };
        for (row_idx, row) in data.chunks_mut(dh).enumerate() {
            let t = (row_idx / heads) % seq;
            let table = (start_pos + t) * self.half;
            for i in 0..self.half {
                let (c, s) = (self.cos[table + i], sign * self.sin[table + i]);
                let (a, b) = (row[2 * i], row[2 * i + 1]);
                row[2 * i] = a * c - b * s;
                row[2 * i + 1] = a * s + b * c;
            }
        }
    }

    /// Graph path: rotates `x` of shape `[B, T, H, d_head]` starting at `start_pos`.
    pub fn apply(&self, x: &Tensor, start_pos: usize) -> Tensor {
        let shape = x.shape();
        assert_eq!(shape.len(), 4, "RoPE expects [B, T, H, d_head], got {shape:?}");
        assert_eq!(shape[3], self.d_head(), "RoPE head dimension mismatch");
        let (seq, heads) = (shape[1], shape[2]);
        let mut out = x.to_vec();
        self.rotate(&mut out, seq, heads, start_pos, false);
        let rope = self.clone();
        Tensor::from_op(out, &shape, vec![x.clone()], "rope", move |g, _| {
            // Rotations are orthogonal: the gradient is the inverse rotation.
            let mut gx = g.to_vec();
            rope.rotate(&mut gx, seq, heads, start_pos, true);
            vec![Some(gx)]
        })
    }

    /// Kernel path: rotates `x` laid out `[n_tokens, heads, d_head]` in place.
    pub fn apply_rows(&self, x: &mut [f32], n_tokens: usize, heads: usize, start_pos: usize) {
        self.rotate(x, n_tokens, heads, start_pos, false);
    }
}

// ---------------------------------------------------------------------------------------------
// SwiGLU feed-forward
// ---------------------------------------------------------------------------------------------

/// Scratch buffers for the SwiGLU kernel path (`[capacity, ffn_dim]` each).
#[derive(Debug, Default)]
pub struct FfnScratch {
    /// Gate activations, then `silu(gate) ⊙ up`.
    pub gate: Vec<f32>,
    /// Up-projection activations.
    pub up: Vec<f32>,
}

/// `(silu(x W_gate) ⊙ (x W_up)) W_down`, no biases.
#[derive(Clone)]
pub struct SwiGlu {
    /// `[d_model, ffn_dim]`
    pub w_gate: Tensor,
    /// `[d_model, ffn_dim]`
    pub w_up: Tensor,
    /// `[ffn_dim, d_model]`
    pub w_down: Tensor,
    d_model: usize,
    ffn_dim: usize,
}

impl SwiGlu {
    /// Initialises the three projections; `w_down` uses the depth-scaled std.
    pub fn new(cfg: &ModelConfig, init: &mut Initializer) -> Self {
        let resid_std = INIT_STD / (2.0 * cfg.n_layers as f32).sqrt();
        Self {
            w_gate: init.normal(&[cfg.d_model, cfg.ffn_dim], INIT_STD),
            w_up: init.normal(&[cfg.d_model, cfg.ffn_dim], INIT_STD),
            w_down: init.normal(&[cfg.ffn_dim, cfg.d_model], resid_std),
            d_model: cfg.d_model,
            ffn_dim: cfg.ffn_dim,
        }
    }

    /// Graph path: `x` is `[..., d_model]`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        swiglu(&x.matmul(&self.w_gate), &x.matmul(&self.w_up)).matmul(&self.w_down)
    }

    /// Kernel path over `n` rows of `x` (`[n, d_model]`) into `out` (`[n, d_model]`).
    pub fn forward_rows(&self, n: usize, x: &[f32], s: &mut FfnScratch, out: &mut [f32]) {
        let (wg, wu, wd) = (self.w_gate.data(), self.w_up.data(), self.w_down.data());
        let (d, ffn) = (self.d_model, self.ffn_dim);
        let (gate, up) = (&mut s.gate[..n * ffn], &mut s.up[..n * ffn]);
        kernels::gemm(n, d, ffn, x, false, &wg, false, gate, false);
        kernels::gemm(n, d, ffn, x, false, &wu, false, up, false);
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            *g = kernels::silu(*g) * u;
        }
        kernels::gemm(n, ffn, d, gate, false, &wd, false, &mut out[..n * d], false);
    }
}

// ---------------------------------------------------------------------------------------------
// Grouped-query attention
// ---------------------------------------------------------------------------------------------

/// Multi-head attention where `n_q_heads / n_kv_heads` query heads share each KV head.
#[derive(Clone)]
pub struct GroupedQueryAttention {
    /// `[d_model, H_q·d_head]`
    pub wq: Tensor,
    /// `[d_model, H_kv·d_head]`
    pub wk: Tensor,
    /// `[d_model, H_kv·d_head]`
    pub wv: Tensor,
    /// `[H_q·d_head, d_model]`
    pub wo: Tensor,
    /// Q, K and V biases (`[H_q·d_head]`, `[H_kv·d_head]`, `[H_kv·d_head]`) when the
    /// configuration has `qkv_bias`.
    pub qkv_bias: Option<[Tensor; 3]>,
    d_model: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    d_head: usize,
}

/// Additive causal mask `[t, t]`: `0` on and below the diagonal, `−∞` above.
pub fn causal_mask(t: usize) -> Tensor {
    Tensor::from_fn(&[t, t], |i| if i % t > i / t { f32::NEG_INFINITY } else { 0.0 })
}

impl GroupedQueryAttention {
    /// Initialises the projections; `wo` uses the depth-scaled std.
    pub fn new(cfg: &ModelConfig, init: &mut Initializer) -> Self {
        let resid_std = INIT_STD / (2.0 * cfg.n_layers as f32).sqrt();
        Self {
            wq: init.normal(&[cfg.d_model, cfg.q_dim()], INIT_STD),
            wk: init.normal(&[cfg.d_model, cfg.kv_dim()], INIT_STD),
            wv: init.normal(&[cfg.d_model, cfg.kv_dim()], INIT_STD),
            wo: init.normal(&[cfg.q_dim(), cfg.d_model], resid_std),
            // Sampled like the weights rather than zero, so that tests of random models
            // exercise them; loaded models overwrite them.
            qkv_bias: cfg
                .qkv_bias
                .then(|| [cfg.q_dim(), cfg.kv_dim(), cfg.kv_dim()].map(|n| init.normal(&[n], INIT_STD))),
            d_model: cfg.d_model,
            n_q_heads: cfg.n_q_heads,
            n_kv_heads: cfg.n_kv_heads,
            d_head: cfg.d_head(),
        }
    }

    /// Graph path: causal self-attention over `x` of shape `[B, T, d_model]`.
    pub fn forward(&self, x: &Tensor, rope: &Rope) -> Tensor {
        let shape = x.shape();
        assert_eq!(shape.len(), 3, "attention expects [B, T, d_model], got {shape:?}");
        let (b, t) = (shape[0], shape[1]);
        let (hq, hkv, dh) = (self.n_q_heads, self.n_kv_heads, self.d_head);

        let project = |w: &Tensor, i: usize| {
            let y = x.matmul(w);
            match &self.qkv_bias {
                Some(b) => y.add(&b[i]),
                None => y,
            }
        };
        let q = rope.apply(&project(&self.wq, 0).reshape(&[b, t, hq, dh]), 0);
        let k = rope.apply(&project(&self.wk, 1).reshape(&[b, t, hkv, dh]), 0);
        let v = project(&self.wv, 2).reshape(&[b, t, hkv, dh]);
        causal_attention(&q, &k, &v).matmul(&self.wo)
    }
}

/// Gradients produced by one (batch, KV head) task in [`causal_attention`]'s backward pass:
/// the query heads sharing that KV head, then the K and V head.
type HeadGroupGrads = (Vec<Vec<f32>>, Vec<f32>, Vec<f32>);

/// Copies head `h` of batch element `bi` out of a `[B, T, heads, d_head]` buffer as `[T, d_head]`.
fn gather_head(src: &[f32], bi: usize, t: usize, heads: usize, dh: usize, h: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(t * dh);
    for i in 0..t {
        out.extend_from_slice(&src[((bi * t + i) * heads + h) * dh..][..dh]);
    }
    out
}

/// Adds a `[T, d_head]` head back into a `[B, T, heads, d_head]` buffer.
fn scatter_head(dst: &mut [f32], head: &[f32], bi: usize, t: usize, heads: usize, dh: usize, h: usize) {
    for i in 0..t {
        let row = &mut dst[((bi * t + i) * heads + h) * dh..][..dh];
        row.iter_mut().zip(&head[i * dh..(i + 1) * dh]).for_each(|(d, s)| *d += s);
    }
}

/// Fused SwiGLU gate: `silu(gate) ⊙ up`, elementwise over equal shapes. The analytical
/// backward is `d gate = dh ⊙ up ⊙ σ(g)(1 + g(1 − σ(g)))` and `d up = dh ⊙ silu(g)`. It
/// replaces the `silu` and `mul` graph nodes, so the `silu(gate)` intermediate is never
/// stored and each backward is one streaming pass.
pub fn swiglu(gate: &Tensor, up: &Tensor) -> Tensor {
    assert_eq!(gate.shape(), up.shape(), "swiglu: gate and up shapes differ");
    use rayon::prelude::*;
    const CHUNK: usize = 4096;
    let out: Vec<f32> = {
        let (g, u) = (gate.data(), up.data());
        let mut out = vec![0.0; g.len()];
        out.par_chunks_mut(CHUNK).zip(g.par_chunks(CHUNK).zip(u.par_chunks(CHUNK))).for_each(|(o, (g, u))| {
            for ((o, &g), &u) in o.iter_mut().zip(g).zip(u) {
                *o = kernels::silu(g) * u;
            }
        });
        out
    };
    Tensor::from_op(out, &gate.shape(), vec![gate.clone(), up.clone()], "swiglu", |dh, inputs| {
        let (g, u) = (inputs[0].data(), inputs[1].data());
        let (want_g, want_u) = (inputs[0].is_requires_grad(), inputs[1].is_requires_grad());
        let mut dg = if want_g { vec![0.0; g.len()] } else { Vec::new() };
        let mut du = if want_u { vec![0.0; g.len()] } else { Vec::new() };
        // One streaming pass per requested gradient.
        if want_g {
            dg.par_chunks_mut(CHUNK).enumerate().for_each(|(c, dg)| {
                let base = c * CHUNK;
                for (i, d) in dg.iter_mut().enumerate() {
                    let (x, y, t) = (g[base + i], u[base + i], dh[base + i]);
                    let s = kernels::sigmoid(x);
                    // d silu(x)/dx = σ(x) (1 + x (1 − σ(x)))
                    *d = t * y * s * (1.0 + x * (1.0 - s));
                }
            });
        }
        if want_u {
            du.par_chunks_mut(CHUNK).enumerate().for_each(|(c, du)| {
                let base = c * CHUNK;
                for (i, d) in du.iter_mut().enumerate() {
                    *d = dh[base + i] * kernels::silu(g[base + i]);
                }
            });
        }
        vec![want_g.then_some(dg), want_u.then_some(du)]
    })
}

/// Fused causal grouped-query attention with an analytical backward pass.
///
/// `q` is `[B, T, H_q, d_head]`; `k` and `v` are `[B, T, H_kv, d_head]` with `H_kv` dividing
/// `H_q` (query head `h` reads KV head `h / (H_q / H_kv)`). Returns `[B, T, H_q · d_head]`.
///
/// Compared with composing matmul, scale, mask, softmax and matmul ops, this keeps one
/// `[B, H_q, T, T]` tensor (the probabilities saved for backward) instead of several, needs
/// no causal-mask tensor, no repeated K/V and no transposes. Batch-heads run in parallel.
/// Its matrix products use the CPU kernels.
pub fn causal_attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Tensor {
    use rayon::prelude::*;
    let (qs, ks) = (q.shape(), k.shape());
    assert!(qs.len() == 4 && ks.len() == 4, "causal_attention expects 4-D inputs, got {qs:?} and {ks:?}");
    assert_eq!(v.shape(), ks, "k and v shapes differ");
    let (b, t, hq, dh) = (qs[0], qs[1], qs[2], qs[3]);
    let hkv = ks[2];
    assert!(ks[0] == b && ks[1] == t && ks[3] == dh, "q {qs:?} and k {ks:?} are incompatible");
    assert!(hkv > 0 && hq % hkv == 0, "H_q {hq} must be a multiple of H_kv {hkv}");
    let n_rep = hq / hkv;
    let scale = 1.0 / (dh as f32).sqrt();
    let tt = t * t;

    let mut probs = vec![0.0f32; b * hq * tt];
    let heads: Vec<Vec<f32>> = {
        let (qd, kd, vd) = (q.data(), k.data(), v.data());
        probs
            .par_chunks_mut(tt.max(1))
            .enumerate()
            .map(|(bh, p)| {
                let (bi, h) = (bh / hq, bh % hq);
                let kh = h / n_rep;
                let (qh, kk, vv) = (
                    gather_head(&qd, bi, t, hq, dh, h),
                    gather_head(&kd, bi, t, hkv, dh, kh),
                    gather_head(&vd, bi, t, hkv, dh, kh),
                );
                kernels::gemm_cpu(t, dh, t, &qh, false, &kk, true, p, false); // Q·Kᵀ
                for (i, row) in p.chunks_mut(t).enumerate() {
                    let live = &mut row[..=i];
                    live.iter_mut().for_each(|s| *s *= scale);
                    kernels::softmax_inplace(live);
                    row[i + 1..].fill(0.0); // causal: future positions get zero weight
                }
                let mut o = vec![0.0; t * dh];
                kernels::gemm_cpu(t, t, dh, p, false, &vv, false, &mut o, false); // P·V
                o
            })
            .collect()
    };
    let mut out = vec![0.0; b * t * hq * dh];
    for (bh, o) in heads.iter().enumerate() {
        scatter_head(&mut out, o, bh / hq, t, hq, dh, bh % hq);
    }

    let inputs = vec![q.clone(), k.clone(), v.clone()];
    Tensor::from_op(out, &[b, t, hq * dh], inputs, "causal_attention", move |g, inputs| {
        let (qd, kd, vd) = (inputs[0].data(), inputs[1].data(), inputs[2].data());
        // One task per (batch, KV head): it owns the gradients of that K/V head and of the
        // query heads that share it.
        let groups: Vec<HeadGroupGrads> = (0..b * hkv)
            .into_par_iter()
            .map(|bk| {
                let (bi, kh) = (bk / hkv, bk % hkv);
                let (kk, vv) = (gather_head(&kd, bi, t, hkv, dh, kh), gather_head(&vd, bi, t, hkv, dh, kh));
                let (mut gk, mut gv) = (vec![0.0; t * dh], vec![0.0; t * dh]);
                let mut gqs = Vec::with_capacity(n_rep);
                let mut dp = vec![0.0; tt];
                for h in kh * n_rep..(kh + 1) * n_rep {
                    let p = &probs[(bi * hq + h) * tt..][..tt];
                    let (qh, go) = (gather_head(&qd, bi, t, hq, dh, h), gather_head(g, bi, t, hq, dh, h));
                    kernels::gemm_cpu(t, t, dh, p, true, &go, false, &mut gv, true); // dV += Pᵀ·dO
                    kernels::gemm_cpu(t, dh, t, &go, false, &vv, true, &mut dp, false); // dP = dO·Vᵀ
                                                                                        // dS = P ⊙ (dP − rowsum(dP ⊙ P)), times the score scale.
                    for (prow, drow) in p.chunks(t).zip(dp.chunks_mut(t)) {
                        let dot: f32 = prow.iter().zip(drow.iter()).map(|(a, b)| a * b).sum();
                        for (d, &pv) in drow.iter_mut().zip(prow) {
                            *d = pv * (*d - dot) * scale;
                        }
                    }
                    let mut gq = vec![0.0; t * dh];
                    kernels::gemm_cpu(t, t, dh, &dp, false, &kk, false, &mut gq, false); // dQ = dS·K
                    kernels::gemm_cpu(t, t, dh, &dp, true, &qh, false, &mut gk, true); // dK += dSᵀ·Q
                    gqs.push(gq);
                }
                (gqs, gk, gv)
            })
            .collect();
        let mut gq = vec![0.0; qd.len()];
        let (mut gk, mut gv) = (vec![0.0; kd.len()], vec![0.0; vd.len()]);
        for (bk, (gqs, gkh, gvh)) in groups.iter().enumerate() {
            let (bi, kh) = (bk / hkv, bk % hkv);
            for (r, gqh) in gqs.iter().enumerate() {
                scatter_head(&mut gq, gqh, bi, t, hq, dh, kh * n_rep + r);
            }
            scatter_head(&mut gk, gkh, bi, t, hkv, dh, kh);
            scatter_head(&mut gv, gvh, bi, t, hkv, dh, kh);
        }
        let need = |i: usize| inputs[i].is_requires_grad();
        vec![need(0).then_some(gq), need(1).then_some(gk), need(2).then_some(gv)]
    })
}

// ---------------------------------------------------------------------------------------------
// Transformer block & full model
// ---------------------------------------------------------------------------------------------

/// Pre-norm block: `h = x + GQA(norm₁(x))`, `y = h + SwiGLU(norm₂(h))`.
#[derive(Clone)]
pub struct TransformerBlock {
    /// Norm before attention.
    pub attn_norm: RmsNorm,
    /// Self-attention.
    pub attn: GroupedQueryAttention,
    /// Norm before the feed-forward network.
    pub ffn_norm: RmsNorm,
    /// Feed-forward network.
    pub ffn: SwiGlu,
}

impl TransformerBlock {
    /// Initialises one block.
    pub fn new(cfg: &ModelConfig, init: &mut Initializer) -> Self {
        Self {
            attn_norm: RmsNorm::new(cfg.d_model, cfg.norm_eps),
            attn: GroupedQueryAttention::new(cfg, init),
            ffn_norm: RmsNorm::new(cfg.d_model, cfg.norm_eps),
            ffn: SwiGlu::new(cfg, init),
        }
    }

    /// Graph path over `[B, T, d_model]`.
    pub fn forward(&self, x: &Tensor, rope: &Rope) -> Tensor {
        let h = x.add(&self.attn.forward(&self.attn_norm.forward(x), rope));
        h.add(&self.ffn.forward(&self.ffn_norm.forward(&h)))
    }

    fn named_parameters(&self, prefix: &str, out: &mut Vec<(String, Tensor)>) {
        let p = |name: &str| format!("{prefix}.{name}");
        out.push((p("input_layernorm.weight"), self.attn_norm.weight.clone()));
        out.push((p("self_attn.q_proj.weight"), self.attn.wq.clone()));
        out.push((p("self_attn.k_proj.weight"), self.attn.wk.clone()));
        out.push((p("self_attn.v_proj.weight"), self.attn.wv.clone()));
        out.push((p("self_attn.o_proj.weight"), self.attn.wo.clone()));
        if let Some([bq, bk, bv]) = &self.attn.qkv_bias {
            out.push((p("self_attn.q_proj.bias"), bq.clone()));
            out.push((p("self_attn.k_proj.bias"), bk.clone()));
            out.push((p("self_attn.v_proj.bias"), bv.clone()));
        }
        out.push((p("post_attention_layernorm.weight"), self.ffn_norm.weight.clone()));
        out.push((p("mlp.gate_proj.weight"), self.ffn.w_gate.clone()));
        out.push((p("mlp.up_proj.weight"), self.ffn.w_up.clone()));
        out.push((p("mlp.down_proj.weight"), self.ffn.w_down.clone()));
    }
}

/// Decoder-only causal language model.
#[derive(Clone)]
pub struct FerrumForCausalLM {
    /// Architecture.
    pub config: ModelConfig,
    /// Token embeddings `[V, d_model]`.
    pub embed_tokens: Tensor,
    /// Transformer blocks.
    pub layers: Vec<TransformerBlock>,
    /// Final norm.
    pub norm: RmsNorm,
    /// Output projection `[d_model, V]` (untied).
    pub lm_head: Tensor,
    /// Shared rotary tables.
    pub rope: Rope,
}

impl FerrumForCausalLM {
    /// Builds a randomly initialised model (seeded, reproducible).
    pub fn new(config: ModelConfig, seed: u64) -> Result<Self> {
        Self::build(config, Initializer::new(seed))
    }

    /// Builds a model with zero linear weights and embeddings (unit norm gains), skipping
    /// random sampling. Meant for loading a checkpoint, which overwrites every weight.
    pub fn zeros(config: ModelConfig) -> Result<Self> {
        Self::build(config, Initializer::zeros())
    }

    fn build(config: ModelConfig, mut init: Initializer) -> Result<Self> {
        config.validate()?;
        let embed_tokens = init.normal(&[config.vocab_size, config.d_model], INIT_STD);
        let layers = (0..config.n_layers).map(|_| TransformerBlock::new(&config, &mut init)).collect();
        let norm = RmsNorm::new(config.d_model, config.norm_eps);
        let lm_head = init.normal(&[config.d_model, config.vocab_size], INIT_STD);
        let rope = Rope::for_config(&config);
        Ok(Self { config, embed_tokens, layers, norm, lm_head, rope })
    }

    /// Graph path: `input_ids` is row-major `[batch, seq]`; returns logits `[batch, seq, V]`.
    pub fn forward(&self, input_ids: &[u32], batch: usize, seq: usize) -> Tensor {
        assert_eq!(input_ids.len(), batch * seq, "input_ids length must equal batch * seq");
        assert!(seq <= self.config.max_seq_len, "sequence length {seq} exceeds context {}", self.config.max_seq_len);
        let mut x = Tensor::embedding_lookup(&self.embed_tokens, input_ids).reshape(&[batch, seq, self.config.d_model]);
        for layer in &self.layers {
            x = layer.forward(&x, &self.rope);
        }
        self.norm.forward(&x).matmul(&self.lm_head)
    }

    /// Every parameter with its Llama-style name, in a stable order.
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = vec![(EMBED_TOKENS.to_string(), self.embed_tokens.clone())];
        for (i, layer) in self.layers.iter().enumerate() {
            layer.named_parameters(&format!("model.layers.{i}"), &mut out);
        }
        out.push(("model.norm.weight".to_string(), self.norm.weight.clone()));
        out.push((LM_HEAD.to_string(), self.lm_head.clone()));
        out
    }

    /// All trainable tensors (same order as [`Self::named_parameters`]).
    pub fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters().into_iter().map(|(_, t)| t).collect()
    }

    /// Total number of scalar parameters.
    pub fn num_parameters(&self) -> usize {
        self.parameters().iter().map(Tensor::numel).sum()
    }

    /// Clears every parameter's gradient.
    pub fn zero_grad(&self) {
        for p in self.parameters() {
            p.zero_grad();
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Weight sources
// ---------------------------------------------------------------------------------------------

/// The weights of a model, read one parameter at a time, so that a consumer (the GPU
/// backend) can convert each and drop it without ever holding the whole model in f32.
///
/// Names are those of [`FerrumForCausalLM::named_parameters`], and values are in FerrumLM's
/// layout (`[in, out]` projections, interleaved RoPE pairs). Implemented by the model itself
/// and by `ferrum_train::hf::HfCheckpoint`, which reads a checkpoint lazily.
pub trait WeightSource {
    /// The architecture.
    fn config(&self) -> &ModelConfig;

    /// Parameter `name`, row-major.
    fn read(&self, name: &str) -> Result<Vec<f32>>;

    /// The embedding table transposed to `[d_model, V]`.
    fn read_embedding_transposed(&self) -> Result<Vec<f32>> {
        let c = self.config();
        Ok(transpose(&self.read(EMBED_TOKENS)?, c.vocab_size, c.d_model))
    }

    /// Whether `lm_head.weight` is exactly the transposed embedding table (tied
    /// embeddings), so that one copy can serve both.
    fn tied_embeddings(&self) -> Result<bool>;
}

/// Name of the embedding table.
pub const EMBED_TOKENS: &str = "model.embed_tokens.weight";
/// Name of the output projection.
pub const LM_HEAD: &str = "lm_head.weight";

impl WeightSource for FerrumForCausalLM {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn read(&self, name: &str) -> Result<Vec<f32>> {
        match self.named_parameters().into_iter().find(|(n, _)| n == name) {
            Some((_, t)) => Ok(t.to_vec()),
            None => anyhow::bail!("no parameter {name}"),
        }
    }

    fn tied_embeddings(&self) -> Result<bool> {
        let (d, v) = (self.config.d_model, self.config.vocab_size);
        let (embed, head) = (self.embed_tokens.data(), self.lm_head.data());
        Ok((0..d).all(|i| (0..v).all(|t| head[i * v + t].to_bits() == embed[t * d + i].to_bits())))
    }
}

/// The row-major `[rows, cols]` matrix `data`, transposed to `[cols, rows]`.
pub fn transpose(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(data.len(), rows * cols, "matrix data does not match its shape");
    let mut out = vec![0.0; data.len()];
    // In square tiles, so both sides are walked in cache-sized pieces.
    const TILE: usize = 32;
    for r0 in (0..rows).step_by(TILE) {
        for c0 in (0..cols).step_by(TILE) {
            for r in r0..rows.min(r0 + TILE) {
                for c in c0..cols.min(c0 + TILE) {
                    out[c * rows + r] = data[r * cols + c];
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Kernel path: KV-cache interface and scratch buffers
// ---------------------------------------------------------------------------------------------

/// Where the kernel path keeps keys and values, and how it attends over them: the cache
/// owns its layout (contiguous f32 in `ferrum_infer::KvCache`, quantized pages in
/// `ferrum_kv`), so attention lives with it. Defined here so `model` depends on neither.
pub trait KvCacheStorage {
    /// Maximum number of positions the cache can hold.
    fn capacity(&self) -> usize;
    /// Stores the rotated keys and the values of `n` new tokens (each `[n, H_kv·d_head]`) at
    /// positions `start_pos..start_pos + n` of `layer`.
    fn store(&mut self, layer: usize, start_pos: usize, k: &[f32], v: &[f32]);
    /// Causal GQA: query rows `q` (`[n, H_q·d_head]`, at positions `start_pos..`) attend over
    /// positions `0..=start_pos + t` of `layer`; head outputs go to `out` (`[n, H_q·d_head]`).
    fn attend(&mut self, layer: usize, q: &[f32], start_pos: usize, shape: AttnShape, out: &mut [f32]);
}

/// Head counts and sizes for [`KvCacheStorage::attend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnShape {
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub d_head: usize,
}

impl AttnShape {
    pub fn of(cfg: &ModelConfig) -> Self {
        Self { n_q_heads: cfg.n_q_heads, n_kv_heads: cfg.n_kv_heads, d_head: cfg.d_head() }
    }
}

/// [`KvCacheStorage::attend`] over contiguous f32 caches laid out `[positions, H_kv·d_head]`:
/// a full score row per query head, softmax, then the weighted sum of values. `scores` must
/// hold `start_pos + n` values.
pub fn attend_contiguous(
    k_cache: &[f32],
    v_cache: &[f32],
    q: &[f32],
    start_pos: usize,
    shape: AttnShape,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let AttnShape { n_q_heads: hq, n_kv_heads: hkv, d_head: dh } = shape;
    let (qd, kvd, n_rep) = (hq * dh, hkv * dh, hq / hkv);
    let n = q.len() / qd;
    let scale = 1.0 / (dh as f32).sqrt();
    for t in 0..n {
        let len = start_pos + t + 1; // causal: positions 0..=start_pos+t
        for h in 0..hq {
            let kh = h / n_rep;
            let qv = &q[t * qd + h * dh..][..dh];
            let scores = &mut scores[..len];
            for (p, sc) in scores.iter_mut().enumerate() {
                let kv = &k_cache[p * kvd + kh * dh..][..dh];
                *sc = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
            }
            kernels::softmax_inplace(scores);
            let oh = &mut out[t * qd + h * dh..][..dh];
            oh.fill(0.0);
            for (p, &w) in scores.iter().enumerate() {
                let vv = &v_cache[p * kvd + kh * dh..][..dh];
                oh.iter_mut().zip(vv).for_each(|(acc, &val)| *acc += w * val);
            }
        }
    }
}

/// Scratch buffers for the attention kernel path.
#[derive(Debug, Default)]
pub struct AttnScratch {
    /// Queries `[n, H_q·d_head]`.
    pub q: Vec<f32>,
    /// New keys `[n, H_kv·d_head]`.
    pub k: Vec<f32>,
    /// New values `[n, H_kv·d_head]`.
    pub v: Vec<f32>,
    /// Concatenated head outputs `[n, H_q·d_head]`.
    pub out: Vec<f32>,
}

/// Every intermediate buffer the kernel path needs, sized for `capacity` tokens per call.
#[derive(Debug, Default)]
pub struct InferenceScratch {
    capacity: usize,
    /// Residual stream `[n, d_model]`.
    pub x: Vec<f32>,
    /// Normalised activations `[n, d_model]`.
    pub xn: Vec<f32>,
    /// Sub-layer output `[n, d_model]`.
    pub proj: Vec<f32>,
    /// Attention buffers.
    pub attn: AttnScratch,
    /// Feed-forward buffers.
    pub ffn: FfnScratch,
    cfg: Option<ModelConfig>,
}

impl InferenceScratch {
    /// Allocates scratch for up to `capacity` tokens per forward call.
    pub fn new(cfg: &ModelConfig, capacity: usize) -> Self {
        let mut s = Self { cfg: Some(cfg.clone()), ..Self::default() };
        s.ensure_capacity(capacity);
        s
    }

    /// Current per-call token capacity.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Grows the buffers to hold `n` tokens. A no-op (no allocation) when `n <= capacity`.
    pub fn ensure_capacity(&mut self, n: usize) {
        if n <= self.capacity {
            return;
        }
        let cfg = self.cfg.as_ref().expect("scratch built with InferenceScratch::new");
        let (d, q, kv, f) = (cfg.d_model, cfg.q_dim(), cfg.kv_dim(), cfg.ffn_dim);
        self.x.resize(n * d, 0.0);
        self.xn.resize(n * d, 0.0);
        self.proj.resize(n * d, 0.0);
        self.attn.q.resize(n * q, 0.0);
        self.attn.k.resize(n * kv, 0.0);
        self.attn.v.resize(n * kv, 0.0);
        self.attn.out.resize(n * q, 0.0);
        self.ffn.gate.resize(n * f, 0.0);
        self.ffn.up.resize(n * f, 0.0);
        self.capacity = n;
    }
}

impl GroupedQueryAttention {
    /// Kernel path: attends `n` new tokens (`x` is `[n, d_model]`, positions
    /// `start_pos..start_pos+n`) over the cache, writing `[n, d_model]` into `out`.
    /// The new tokens' rotated keys and values are stored in the cache first.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_cached(
        &self,
        x: &[f32],
        n: usize,
        start_pos: usize,
        layer: usize,
        rope: &Rope,
        cache: &mut dyn KvCacheStorage,
        s: &mut AttnScratch,
        out: &mut [f32],
    ) {
        let (d, hq, hkv, dh) = (self.d_model, self.n_q_heads, self.n_kv_heads, self.d_head);
        let (qd, kvd) = (hq * dh, hkv * dh);
        let (q, k, v) = (&mut s.q[..n * qd], &mut s.k[..n * kvd], &mut s.v[..n * kvd]);
        kernels::gemm(n, d, qd, x, false, &self.wq.data(), false, q, false);
        kernels::gemm(n, d, kvd, x, false, &self.wk.data(), false, k, false);
        kernels::gemm(n, d, kvd, x, false, &self.wv.data(), false, v, false);
        if let Some(biases) = &self.qkv_bias {
            for (out, b) in [&mut *q, &mut *k, &mut *v].into_iter().zip(biases) {
                let b = b.data();
                for row in out.chunks_mut(b.len()) {
                    row.iter_mut().zip(b.iter()).for_each(|(o, &bi)| *o += bi);
                }
            }
        }
        rope.apply_rows(q, n, hq, start_pos);
        rope.apply_rows(k, n, hkv, start_pos);

        cache.store(layer, start_pos, k, v);
        let o = &mut s.out[..n * qd];
        let shape = AttnShape { n_q_heads: hq, n_kv_heads: hkv, d_head: dh };
        cache.attend(layer, q, start_pos, shape, o);
        kernels::gemm(n, qd, d, o, false, &self.wo.data(), false, &mut out[..n * d], false);
    }
}

impl TransformerBlock {
    /// Kernel path over the first `n` rows of `s.x`, updated in place.
    pub fn forward_cached(
        &self,
        n: usize,
        start_pos: usize,
        layer: usize,
        rope: &Rope,
        cache: &mut dyn KvCacheStorage,
        s: &mut InferenceScratch,
    ) {
        let d = self.attn.d_model;
        let rows = n * d;
        self.attn_norm.forward_rows(&s.x[..rows], &mut s.xn[..rows]);
        self.attn.forward_cached(&s.xn[..rows], n, start_pos, layer, rope, cache, &mut s.attn, &mut s.proj);
        s.x[..rows].iter_mut().zip(&s.proj[..rows]).for_each(|(x, p)| *x += p);
        self.ffn_norm.forward_rows(&s.x[..rows], &mut s.xn[..rows]);
        self.ffn.forward_rows(n, &s.xn[..rows], &mut s.ffn, &mut s.proj);
        s.x[..rows].iter_mut().zip(&s.proj[..rows]).for_each(|(x, p)| *x += p);
    }
}

impl FerrumForCausalLM {
    /// Kernel path: runs `tokens` at positions `start_pos..start_pos+n` through every layer,
    /// appending their K/V to `cache`, and writes the **last** token's logits into
    /// `logits_out` (`[vocab_size]`). Allocates only if `scratch` must grow.
    pub fn forward_cached(
        &self,
        tokens: &[u32],
        start_pos: usize,
        cache: &mut dyn KvCacheStorage,
        scratch: &mut InferenceScratch,
        logits_out: &mut [f32],
    ) {
        let n = tokens.len();
        let (d, vocab) = (self.config.d_model, self.config.vocab_size);
        assert!(n > 0, "forward_cached needs at least one token");
        assert!(start_pos + n <= cache.capacity(), "KV-cache overflow: {} > {}", start_pos + n, cache.capacity());
        let rows = logits_out.len() / vocab;
        assert!(logits_out.len() == rows * vocab && (1..=n).contains(&rows), "logits must be 1 to {n} rows of {vocab}");
        scratch.ensure_capacity(n);
        {
            let emb = self.embed_tokens.data();
            for (t, &id) in tokens.iter().enumerate() {
                let id = id as usize;
                assert!(id < vocab, "token id {id} out of range");
                scratch.x[t * d..(t + 1) * d].copy_from_slice(&emb[id * d..(id + 1) * d]);
            }
        }
        for (l, layer) in self.layers.iter().enumerate() {
            layer.forward_cached(n, start_pos, l, &self.rope, cache, scratch);
        }
        self.norm.forward_rows(&scratch.x[(n - rows) * d..n * d], &mut scratch.xn[..rows * d]);
        kernels::gemm(rows, d, vocab, &scratch.xn[..rows * d], false, &self.lm_head.data(), false, logits_out, false);
    }
}

/// `1 / sqrt(mean(row²) + ε)`.
#[inline]
fn rms_inverse(row: &[f32], eps: f32) -> f32 {
    let ms = row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32;
    1.0 / (ms + eps).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_match_documented_parameter_counts() {
        assert_eq!(ModelConfig::tiny_test().num_parameters(), 139_584);
        assert_eq!(ModelConfig::nano_15m().num_parameters(), 15_733_632);
        assert_eq!(ModelConfig::small_45m().num_parameters(), 45_097_472);
        for name in ["tiny", "nano", "small"] {
            ModelConfig::preset(name).unwrap().validate().unwrap();
        }
        assert!(ModelConfig::preset("huge").is_none());
    }

    #[test]
    fn llama3_rope_scaling_keeps_high_frequencies_and_divides_low_ones() {
        // Llama 3.2's values.
        let s = RopeScaling {
            factor: 32.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_position_embeddings: 8192,
        };
        let tau = 2.0 * std::f64::consts::PI;
        // Wavelength 100 < 8192 / 4: unchanged. Wavelength 10⁵ > 8192: divided by 32.
        assert_eq!(s.apply(tau / 100.0), tau / 100.0);
        assert!((s.apply(tau / 1e5) - tau / 1e5 / 32.0).abs() < 1e-15);
        // In between, the result lies between the two and moves continuously.
        let mid = tau / 4096.0;
        assert!(s.apply(mid) < mid && s.apply(mid) > mid / 32.0);
        // Continuous at the boundary wavelength original / high_freq_factor = 2048.
        let edge = tau / 2048.0;
        assert!((s.apply(edge * 0.999_999) - edge).abs() < 1e-5 * edge);
        // Configs without the field still parse, and the field round-trips.
        let mut cfg = ModelConfig::tiny_test();
        let plain: ModelConfig = serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(plain, cfg);
        assert!(!serde_json::to_string(&cfg).unwrap().contains("rope_scaling"));
        cfg.rope_scaling = Some(s);
        let back: ModelConfig = serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(back, cfg);
        let (scaled, plain) = (Rope::for_config(&cfg), Rope::new(cfg.d_head(), cfg.max_seq_len, cfg.rope_theta));
        assert_ne!(scaled.tables().0, plain.tables().0);
    }

    #[test]
    fn derived_dimensions() {
        let c = ModelConfig::nano_15m();
        assert_eq!((c.d_head(), c.n_rep(), c.q_dim(), c.kv_dim()), (64, 3, 384, 128));
    }

    #[test]
    fn kv_cache_bytes_matches_memory_equation() {
        assert_eq!(ModelConfig::small_45m().kv_cache_bytes(), 8_388_608);
        assert_eq!(ModelConfig::nano_15m().kv_cache_bytes(), 3_145_728);
    }

    #[test]
    fn validate_rejects_bad_head_layouts() {
        let mut c = ModelConfig::tiny_test();
        c.n_kv_heads = 3;
        assert!(c.validate().is_err());
        let mut c = ModelConfig::tiny_test();
        c.n_q_heads = 5;
        assert!(c.validate().is_err());
        let mut c = ModelConfig::tiny_test();
        c.d_model = 4 * 3; // d_head = 3 (odd)
        assert!(c.validate().is_err());
    }

    fn assert_grads(inputs: &[Tensor], f: impl Fn(&[Tensor]) -> Tensor) {
        if let Err(e) = ferrum_tensor::gradcheck::check_gradients(inputs, f, 1e-3, 2e-2) {
            panic!("gradient check failed: {e}");
        }
    }

    fn rand_tensor(shape: &[usize], seed: u64) -> Tensor {
        let n = shape.iter().product();
        Tensor::new(ferrum_tensor::gradcheck::pseudo_random(n, seed), shape).requires_grad(true)
    }

    #[test]
    fn rms_norm_normalises_rows() {
        let norm = RmsNorm::new(4, 1e-5);
        let x = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, -2.0, 0.0, 2.0, 0.0], &[2, 4]);
        let y = norm.forward(&x).to_vec();
        for row in y.chunks(4) {
            let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / 4.0;
            assert!((ms - 1.0).abs() < 1e-3, "mean square {ms}");
        }
        let mut rows = vec![0.0; 8];
        norm.forward_rows(&x.to_vec(), &mut rows);
        assert_eq!(rows, y);
    }

    #[test]
    fn rms_norm_gradients() {
        let norm = RmsNorm::new(6, 1e-5);
        norm.weight.copy_from_slice(&[0.5, 1.5, -1.0, 2.0, 0.7, 1.1]);
        let x = rand_tensor(&[3, 6], 1);
        let w = norm.weight.clone();
        assert_grads(&[x, w], |t| RmsNorm { weight: t[1].clone(), eps: 1e-5 }.forward(&t[0]));
    }

    /// More rows than one parallel part has give the same as each row alone.
    #[test]
    fn rms_norm_of_many_rows_matches_single_rows() {
        let (rows, d) = (75, 6);
        let x = rand_tensor(&[rows, d], 3).to_vec();
        let run = |x: &[f32]| {
            let norm = RmsNorm::new(d, 1e-5);
            norm.weight.copy_from_slice(&[0.5, 1.5, -1.0, 2.0, 0.7, 1.1]);
            let x = Tensor::new(x.to_vec(), &[x.len() / d, d]).requires_grad(true);
            let y = norm.forward(&x);
            y.mul(&y).sum().backward(); // its gradient 2y differs from row to row
            (y.to_vec(), x.grad().unwrap(), norm.weight.grad().unwrap())
        };
        let (y, gx, gw) = run(&x);
        let mut want = vec![0.0; d];
        for (i, row) in x.chunks(d).enumerate() {
            let (y1, gx1, gw1) = run(row);
            assert_eq!((&y[i * d..][..d], &gx[i * d..][..d]), (&y1[..], &gx1[..]), "row {i}");
            want.iter_mut().zip(gw1).for_each(|(a, b)| *a += b);
        }
        assert!(gw.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-3 * b.abs().max(1.0)), "{gw:?} vs {want:?}");
    }

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn rope_position_zero_is_identity_and_preserves_norm() {
        let rope = Rope::new(8, 32, 10_000.0);
        let x = rand_tensor(&[1, 3, 2, 8], 2);
        let y = rope.apply(&x, 0);
        let (xd, yd) = (x.to_vec(), y.to_vec());
        // Token 0 sits at position 0: unchanged.
        assert_eq!(&yd[..16], &xd[..16]);
        for (xr, yr) in xd.chunks(8).zip(yd.chunks(8)) {
            assert!((dot(xr, xr) - dot(yr, yr)).abs() < 1e-5);
        }
    }

    #[test]
    fn rope_scores_depend_only_on_relative_position() {
        let rope = Rope::new(8, 64, 10_000.0);
        let q = ferrum_tensor::gradcheck::pseudo_random(8, 3);
        let k = ferrum_tensor::gradcheck::pseudo_random(8, 4);
        let score = |p: usize, s: usize| {
            let (mut qr, mut kr) = (q.clone(), k.clone());
            rope.apply_rows(&mut qr, 1, 1, p);
            rope.apply_rows(&mut kr, 1, 1, s);
            dot(&qr, &kr)
        };
        let base = score(5, 2);
        for delta in [1, 7, 20] {
            assert!((score(5 + delta, 2 + delta) - base).abs() < 1e-4);
        }
        assert!((score(5, 2) - score(5, 4)).abs() > 1e-4, "different offsets must differ");
    }

    #[test]
    fn rope_graph_and_kernel_paths_agree_with_offset() {
        let rope = Rope::new(4, 16, 10_000.0);
        let x = rand_tensor(&[1, 3, 2, 4], 5);
        let y = rope.apply(&x, 4).to_vec();
        let mut rows = x.to_vec();
        rope.apply_rows(&mut rows, 3, 2, 4);
        assert_eq!(rows, y);
    }

    #[test]
    fn rope_gradients() {
        let rope = Rope::new(6, 16, 10_000.0);
        let x = rand_tensor(&[2, 3, 2, 6], 6);
        assert_grads(&[x], |t| rope.apply(&t[0], 3));
    }

    #[test]
    fn swiglu_graph_and_kernel_paths_agree_and_backprop() {
        let cfg = ModelConfig::tiny_test();
        let ffn = SwiGlu::new(&cfg, &mut Initializer::new(1));
        let x = rand_tensor(&[2, 3, cfg.d_model], 7);
        let y = ffn.forward(&x);
        assert_eq!(y.shape(), vec![2, 3, cfg.d_model]);
        let mut s = FfnScratch { gate: vec![0.0; 6 * cfg.ffn_dim], up: vec![0.0; 6 * cfg.ffn_dim] };
        let mut out = vec![0.0; 6 * cfg.d_model];
        ffn.forward_rows(6, &x.to_vec(), &mut s, &mut out);
        for (a, b) in out.iter().zip(y.to_vec()) {
            assert!((a - b).abs() < 1e-5);
        }
        y.sum().backward();
        for w in [&ffn.w_gate, &ffn.w_up, &ffn.w_down] {
            assert!(w.grad().unwrap().iter().any(|g| *g != 0.0));
        }
    }

    /// Reference attention with explicit loops and the `h / n_rep` KV-head mapping.
    fn naive_gqa(attn: &GroupedQueryAttention, rope: &Rope, x: &[f32], t: usize) -> Vec<f32> {
        let (d, hq, hkv, dh) = (attn.d_model, attn.n_q_heads, attn.n_kv_heads, attn.d_head);
        let proj = |w: &Tensor, cols: usize| {
            let mut out = vec![0.0; t * cols];
            kernels::gemm(t, d, cols, x, false, &w.data(), false, &mut out, false);
            out
        };
        let (mut q, mut k, v) = (proj(&attn.wq, hq * dh), proj(&attn.wk, hkv * dh), proj(&attn.wv, hkv * dh));
        rope.apply_rows(&mut q, t, hq, 0);
        rope.apply_rows(&mut k, t, hkv, 0);
        let mut o = vec![0.0; t * hq * dh];
        for i in 0..t {
            for h in 0..hq {
                let kh = h / (hq / hkv);
                let qi = &q[(i * hq + h) * dh..][..dh];
                let mut sc: Vec<f32> =
                    (0..=i).map(|j| dot(qi, &k[(j * hkv + kh) * dh..][..dh]) / (dh as f32).sqrt()).collect();
                kernels::softmax_inplace(&mut sc);
                for (j, p) in sc.iter().enumerate() {
                    for c in 0..dh {
                        o[(i * hq + h) * dh + c] += p * v[(j * hkv + kh) * dh + c];
                    }
                }
            }
        }
        let mut out = vec![0.0; t * d];
        kernels::gemm(t, hq * dh, d, &o, false, &attn.wo.data(), false, &mut out, false);
        out
    }

    #[test]
    fn gqa_matches_naive_reference() {
        let cfg = ModelConfig::tiny_test(); // 4 Q heads, 2 KV heads
        let attn = GroupedQueryAttention::new(&cfg, &mut Initializer::new(3));
        let rope = Rope::new(cfg.d_head(), cfg.max_seq_len, cfg.rope_theta);
        let x = Initializer::new(4).normal(&[1, 5, cfg.d_model], 1.0);
        let y = attn.forward(&x, &rope);
        assert_eq!(y.shape(), vec![1, 5, cfg.d_model]);
        let expect = naive_gqa(&attn, &rope, &x.to_vec(), 5);
        for (a, b) in y.to_vec().iter().zip(&expect) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    /// The previous unfused graph composition of attention, used as a reference.
    fn unfused_attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Tensor {
        let (qs, ks) = (q.shape(), k.shape());
        let (b, t, hq, dh, n_rep) = (qs[0], qs[1], qs[2], qs[3], qs[2] / ks[2]);
        let q = q.transpose(1, 2);
        let (mut k, mut v) = (k.transpose(1, 2), v.transpose(1, 2));
        if n_rep > 1 {
            k = k.repeat_interleave(1, n_rep);
            v = v.repeat_interleave(1, n_rep);
        }
        let scores = q.matmul(&k.transpose(2, 3)).scale(1.0 / (dh as f32).sqrt()).add(&causal_mask(t));
        scores.softmax().matmul(&v).transpose(1, 2).reshape(&[b, t, hq * dh])
    }

    #[test]
    fn fused_attention_matches_unfused_graph() {
        for (b, t, hq, hkv, dh) in [(2, 5, 4, 2, 6), (1, 1, 2, 1, 4), (3, 7, 3, 3, 2), (1, 9, 6, 2, 8)] {
            let q = rand_tensor(&[b, t, hq, dh], 61);
            let k = rand_tensor(&[b, t, hkv, dh], 62);
            let v = rand_tensor(&[b, t, hkv, dh], 63);
            let fused = causal_attention(&q, &k, &v);
            let reference = unfused_attention(&q, &k, &v);
            assert_eq!(fused.shape(), reference.shape());
            for (a, r) in fused.to_vec().iter().zip(reference.to_vec()) {
                assert!((a - r).abs() < 1e-5, "forward {a} vs {r} for {:?}", (b, t, hq, hkv, dh));
            }
            // Same gradients for every input under a random weighting of the output.
            let w = Tensor::new(ferrum_tensor::gradcheck::pseudo_random(fused.numel(), 64), &fused.shape());
            let grads = |f: &dyn Fn(&Tensor, &Tensor, &Tensor) -> Tensor| {
                for x in [&q, &k, &v] {
                    x.zero_grad();
                }
                f(&q, &k, &v).mul(&w).sum().backward();
                [q.grad().unwrap(), k.grad().unwrap(), v.grad().unwrap()]
            };
            let (gf, gr) = (grads(&causal_attention), grads(&unfused_attention));
            for (which, (a, r)) in ["q", "k", "v"].iter().zip(gf.iter().zip(&gr)) {
                for (x, y) in a.iter().zip(r.iter()) {
                    assert!((x - y).abs() < 1e-5, "d{which}: {x} vs {y}");
                }
            }
        }
    }

    #[test]
    fn fused_swiglu_matches_unfused_graph_and_gradients() {
        let g = rand_tensor(&[3, 5, 7], 81);
        let u = rand_tensor(&[3, 5, 7], 82);
        let fused = swiglu(&g, &u);
        let reference = g.silu().mul(&u);
        let diff = fused.to_vec().iter().zip(reference.to_vec()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(diff < 1e-6, "forward differs by {diff}");
        // Gradients against the unfused composition, through a non-trivial downstream use.
        let w = rand_tensor(&[3, 5, 7], 83);
        fused.mul(&w).sum().backward();
        let (fg, fu) = (g.grad().unwrap(), u.grad().unwrap());
        g.zero_grad();
        u.zero_grad();
        reference.mul(&w).sum().backward();
        for (a, b) in fg.iter().zip(g.grad().unwrap()).chain(fu.iter().zip(u.grad().unwrap())) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        assert_grads(&[rand_tensor(&[2, 9], 84), rand_tensor(&[2, 9], 85)], |t| swiglu(&t[0], &t[1]));
        // Only inputs that require gradients receive one.
        let frozen = Tensor::new(u.to_vec(), &u.shape());
        let g2 = rand_tensor(&[3, 5, 7], 86);
        swiglu(&g2, &frozen).sum().backward();
        assert!(g2.grad().is_some() && frozen.grad().is_none());
    }

    #[test]
    fn fused_attention_gradients() {
        let q = rand_tensor(&[2, 4, 4, 4], 71);
        let k = rand_tensor(&[2, 4, 2, 4], 72);
        let v = rand_tensor(&[2, 4, 2, 4], 73);
        assert_grads(&[q, k, v], |t| causal_attention(&t[0], &t[1], &t[2]));
    }

    #[test]
    fn causal_mask_layout() {
        assert_eq!(causal_mask(3).to_vec()[..3], [0.0, f32::NEG_INFINITY, f32::NEG_INFINITY]);
        assert_eq!(causal_mask(3).to_vec()[6..], [0.0, 0.0, 0.0]);
    }

    #[test]
    fn gqa_is_causal() {
        let cfg = ModelConfig::tiny_test();
        let attn = GroupedQueryAttention::new(&cfg, &mut Initializer::new(5));
        let rope = Rope::new(cfg.d_head(), cfg.max_seq_len, cfg.rope_theta);
        let x = Initializer::new(6).normal(&[1, 4, cfg.d_model], 1.0);
        let y1 = attn.forward(&x, &rope).to_vec();
        // Perturb only the last token.
        x.data_mut()[3 * cfg.d_model..].iter_mut().for_each(|v| *v += 1.0);
        let y2 = attn.forward(&x, &rope).to_vec();
        let past = 3 * cfg.d_model;
        assert_eq!(y1[..past], y2[..past]);
        assert_ne!(y1[past..], y2[past..]);
    }

    #[test]
    fn gqa_gradients() {
        let mut cfg = ModelConfig::tiny_test();
        cfg.d_model = 8;
        cfg.n_q_heads = 2;
        cfg.n_kv_heads = 1;
        let attn = GroupedQueryAttention::new(&cfg, &mut Initializer::new(7));
        let rope = Rope::new(cfg.d_head(), 16, cfg.rope_theta);
        let x = Initializer::new(8).normal(&[2, 3, 8], 1.0);
        let wk = attn.wk.clone();
        let base = attn.clone();
        assert_grads(&[x, wk], |t| GroupedQueryAttention { wk: t[1].clone(), ..base.clone() }.forward(&t[0], &rope));
    }

    #[test]
    fn model_forward_shapes_and_parameter_count() {
        let cfg = ModelConfig::tiny_test();
        let model = FerrumForCausalLM::new(cfg.clone(), 0).unwrap();
        assert_eq!(model.num_parameters(), cfg.num_parameters());
        let named = model.named_parameters();
        assert_eq!(named.len(), 1 + 9 * cfg.n_layers + 2);
        assert_eq!(named[1].0, "model.layers.0.input_layernorm.weight");
        let ids: Vec<u32> = (0..2 * 7).map(|i| (i * 37 % cfg.vocab_size) as u32).collect();
        let logits = model.forward(&ids, 2, 7);
        assert_eq!(logits.shape(), vec![2, 7, cfg.vocab_size]);
        assert!(logits.to_vec().iter().all(|v| v.is_finite()));
        let block_out = model.layers[0].forward(&Tensor::zeros(&[2, 7, cfg.d_model]), &model.rope);
        assert_eq!(block_out.shape(), vec![2, 7, cfg.d_model]);
    }

    #[test]
    fn model_is_causal() {
        let cfg = ModelConfig::tiny_test();
        let model = FerrumForCausalLM::new(cfg.clone(), 1).unwrap();
        let mut ids = vec![5, 17, 99, 3, 250, 42];
        let a = model.forward(&ids, 1, 6).to_vec();
        ids[5] = 7;
        let b = model.forward(&ids, 1, 6).to_vec();
        let past = 5 * cfg.vocab_size;
        assert_eq!(a[..past], b[..past]);
        assert_ne!(a[past..], b[past..]);
    }

    #[test]
    fn every_parameter_receives_finite_nonzero_gradient() {
        let cfg = ModelConfig::tiny_test();
        let model = FerrumForCausalLM::new(cfg, 2).unwrap();
        let ids = [1u32, 2, 3, 4, 5, 6, 7, 8];
        model.forward(&ids, 2, 4).mean().backward();
        for (name, p) in model.named_parameters() {
            let g = p.grad().unwrap_or_else(|| panic!("{name} has no gradient"));
            assert!(g.iter().all(|v| v.is_finite()), "{name} has non-finite gradient");
            assert!(g.iter().any(|v| *v != 0.0), "{name} has all-zero gradient");
        }
        model.zero_grad();
        assert!(model.parameters().iter().all(|p| p.grad().is_none()));
    }

    #[test]
    fn no_grad_forward_builds_no_graph() {
        let model = FerrumForCausalLM::new(ModelConfig::tiny_test(), 3).unwrap();
        let _g = ferrum_tensor::no_grad();
        let logits = model.forward(&[1, 2, 3], 1, 3);
        assert!(logits.is_leaf());
    }

    struct VecCache {
        k: Vec<Vec<f32>>,
        v: Vec<Vec<f32>>,
        cap: usize,
    }

    impl KvCacheStorage for VecCache {
        fn capacity(&self) -> usize {
            self.cap
        }
        fn store(&mut self, layer: usize, start_pos: usize, k: &[f32], v: &[f32]) {
            let w = k.len();
            let at = start_pos * (self.k[layer].len() / self.cap);
            self.k[layer][at..at + w].copy_from_slice(k);
            self.v[layer][at..at + w].copy_from_slice(v);
        }
        fn attend(&mut self, layer: usize, q: &[f32], start_pos: usize, shape: AttnShape, out: &mut [f32]) {
            let mut scores = vec![0.0; self.cap];
            attend_contiguous(&self.k[layer], &self.v[layer], q, start_pos, shape, &mut scores, out);
        }
    }

    #[test]
    fn kernel_path_matches_graph_path_token_by_token() {
        for qkv_bias in [false, true] {
            let cfg = ModelConfig { qkv_bias, ..ModelConfig::tiny_test() };
            kernel_path_matches_graph_path(&cfg);
        }
    }

    fn kernel_path_matches_graph_path(cfg: &ModelConfig) {
        let model = FerrumForCausalLM::new(cfg.clone(), 9).unwrap();
        assert_eq!(model.num_parameters(), cfg.num_parameters());
        let ids = [3u32, 141, 59, 26, 53, 58, 97];
        let full = model.forward(&ids, 1, ids.len()).to_vec();
        let size = cfg.max_seq_len * cfg.kv_dim();
        let mut cache = VecCache { k: vec![vec![0.0; size]; 2], v: vec![vec![0.0; size]; 2], cap: cfg.max_seq_len };
        let mut scratch = InferenceScratch::new(cfg, 1);
        let mut logits = vec![0.0; cfg.vocab_size];
        // Prefill 4 tokens at once, then one token at a time.
        model.forward_cached(&ids[..4], 0, &mut cache, &mut scratch, &mut logits);
        let check = |pos: usize, logits: &[f32]| {
            let expect = &full[pos * cfg.vocab_size..(pos + 1) * cfg.vocab_size];
            for (a, b) in logits.iter().zip(expect) {
                assert!((a - b).abs() < 1e-4, "pos {pos}: {a} vs {b}");
            }
        };
        check(3, &logits);
        assert_eq!(scratch.capacity(), 4);
        for pos in 4..ids.len() {
            model.forward_cached(&ids[pos..pos + 1], pos, &mut cache, &mut scratch, &mut logits);
            check(pos, &logits);
        }
    }

    #[test]
    fn initializer_is_seeded_and_roughly_standard() {
        let a = Initializer::new(7).normal(&[10_000], 1.0).to_vec();
        let b = Initializer::new(7).normal(&[10_000], 1.0).to_vec();
        assert_eq!(a, b);
        let mean: f32 = a.iter().sum::<f32>() / a.len() as f32;
        let var: f32 = a.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / a.len() as f32;
        assert!(mean.abs() < 0.05, "mean {mean}");
        assert!((var - 1.0).abs() < 0.05, "var {var}");
    }
}

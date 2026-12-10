//! # ferrum-model
//!
//! A Llama-3 / Qwen-style decoder-only transformer built on `ferrum-tensor`:
//! RMSNorm, rotary position embeddings, grouped-query attention, SwiGLU, untied `lm_head`.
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
use rand::{Rng, SeedableRng};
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
        ensure!(self.d_model % self.n_q_heads == 0, "d_model {} not divisible by n_q_heads {}", self.d_model, self.n_q_heads);
        ensure!(
            self.n_q_heads % self.n_kv_heads == 0,
            "n_q_heads {} not divisible by n_kv_heads {}",
            self.n_q_heads,
            self.n_kv_heads
        );
        ensure!(self.d_head() % 2 == 0, "d_head {} must be even for RoPE", self.d_head());
        ensure!(self.ffn_dim > 0 && self.max_seq_len > 0, "ffn_dim and max_seq_len must be positive");
        ensure!(self.rope_theta > 0.0 && self.norm_eps > 0.0, "rope_theta and norm_eps must be positive");
        Ok(())
    }

    /// Exact parameter count implied by the configuration.
    pub fn num_parameters(&self) -> usize {
        let d = self.d_model;
        let per_layer = d * self.q_dim() + 2 * d * self.kv_dim() + self.q_dim() * d + 3 * d * self.ffn_dim + 2 * d;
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
pub struct Initializer {
    rng: StdRng,
}

impl Initializer {
    /// Creates an initialiser with a fixed seed.
    pub fn new(seed: u64) -> Self {
        Self { rng: StdRng::seed_from_u64(seed) }
    }

    /// One sample from `N(0, 1)`.
    pub fn standard_normal(&mut self) -> f32 {
        // Box–Muller; 1 - u keeps the logarithm's argument in (0, 1].
        let u1: f64 = 1.0 - self.rng.gen::<f64>();
        let u2: f64 = self.rng.gen::<f64>();
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }

    /// A trainable tensor with i.i.d. `N(0, std²)` entries.
    pub fn normal(&mut self, shape: &[usize], std: f32) -> Tensor {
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
        let eps = self.eps;
        let (out, inv_rms) = {
            let (xd, w) = (x.data(), self.weight.data());
            let mut out = vec![0.0; xd.len()];
            let mut inv_rms = Vec::with_capacity(xd.len() / d.max(1));
            for (row, orow) in xd.chunks(d).zip(out.chunks_mut(d)) {
                let r = rms_inverse(row, eps);
                inv_rms.push(r);
                for ((o, &xi), &wi) in orow.iter_mut().zip(row).zip(w.iter()) {
                    *o = xi * r * wi;
                }
            }
            (out, inv_rms)
        };
        Tensor::from_op(out, &shape, vec![x.clone(), self.weight.clone()], "rms_norm", move |g, inputs| {
            let (x_t, w_t) = (&inputs[0], &inputs[1]);
            let (xd, w) = (x_t.data(), w_t.data());
            let mut gx = x_t.is_requires_grad().then(|| vec![0.0; xd.len()]);
            let mut gw = w_t.is_requires_grad().then(|| vec![0.0; d]);
            for (i, (row, grow)) in xd.chunks(d).zip(g.chunks(d)).enumerate() {
                let r = inv_rms[i];
                if let Some(gx) = gx.as_mut() {
                    // ∂L/∂x = r·(g⊙γ) − x·r³·Σ(g⊙γ⊙x)/d
                    let dot: f32 = grow.iter().zip(w.iter()).zip(row).map(|((gi, wi), xi)| gi * wi * xi).sum();
                    let coeff = r * r * r * dot / d as f32;
                    for (j, gxj) in gx[i * d..(i + 1) * d].iter_mut().enumerate() {
                        *gxj = r * grow[j] * w[j] - row[j] * coeff;
                    }
                }
                if let Some(gw) = gw.as_mut() {
                    for j in 0..d {
                        gw[j] += grow[j] * row[j] * r;
                    }
                }
            }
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
        assert!(d_head % 2 == 0, "RoPE needs an even head dimension");
        let half = d_head / 2;
        let mut cos = Vec::with_capacity(max_seq_len * half);
        let mut sin = Vec::with_capacity(max_seq_len * half);
        for p in 0..max_seq_len {
            for i in 0..half {
                let omega = (theta as f64).powf(-2.0 * i as f64 / d_head as f64);
                let angle = p as f64 * omega;
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        Self { cos: cos.into(), sin: sin.into(), half, max_seq_len }
    }

    /// Head dimension the tables were built for.
    pub fn d_head(&self) -> usize {
        self.half * 2
    }

    /// Rotates `data`, laid out `[batch, seq, heads, d_head]`, in place. Token `t` gets
    /// position `start_pos + t`. `inverse` rotates by `−angle` (the backward pass).
    fn rotate(&self, data: &mut [f32], seq: usize, heads: usize, start_pos: usize, inverse: bool) {
        let dh = self.d_head();
        assert!(start_pos + seq <= self.max_seq_len, "position {} exceeds RoPE table ({})", start_pos + seq, self.max_seq_len);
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
        let gate = x.matmul(&self.w_gate).silu();
        let up = x.matmul(&self.w_up);
        gate.mul(&up).matmul(&self.w_down)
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

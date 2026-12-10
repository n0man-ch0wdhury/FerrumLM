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
use ferrum_tensor::Tensor;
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

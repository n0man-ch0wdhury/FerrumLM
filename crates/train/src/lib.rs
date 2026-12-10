//! # ferrum-train
//!
//! Pre-training pipeline for `FerrumForCausalLM`:
//! * [`TextDataset`]: tokenized text stream yielding shifted `(inputs, targets)` batches.
//! * [`cross_entropy_loss`]: fused, numerically stable next-token loss.
//! * [`AdamW`], [`clip_grad_norm`], [`CosineScheduler`]: optimisation.
//! * [`save_checkpoint`] / [`load_checkpoint`]: `model.safetensors` + `config.json`.
//!
//! See `docs/05-training-pipeline.md`.

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use ferrum_model::{FerrumForCausalLM, ModelConfig};
use safetensors::{tensor::TensorView, Dtype, SafeTensors};
use ferrum_tensor::{kernels, Tensor};
use ferrum_tokenizer::{ByteLevelBpeTokenizer, EOS_ID};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

// ---------------------------------------------------------------------------------------------
// Dataset
// ---------------------------------------------------------------------------------------------

/// A contiguous `u32` token stream sampled as random `T + 1` windows.
pub struct TextDataset {
    tokens: Vec<u32>,
    seq_len: usize,
    batch_size: usize,
    rng: StdRng,
}

impl TextDataset {
    /// Tokenizes a UTF-8 text file. Blank-line-separated documents are encoded in parallel
    /// and each is followed by `<EOS>`.
    pub fn from_file(
        path: &Path,
        tokenizer: &ByteLevelBpeTokenizer,
        seq_len: usize,
        batch_size: usize,
        seed: u64,
    ) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading corpus {}", path.display()))?;
        Self::from_tokens(tokenize_documents(&text, tokenizer), seq_len, batch_size, seed)
    }

    /// Wraps an existing token stream.
    pub fn from_tokens(tokens: Vec<u32>, seq_len: usize, batch_size: usize, seed: u64) -> Result<Self> {
        ensure!(seq_len > 0 && batch_size > 0, "seq_len and batch_size must be positive");
        ensure!(
            tokens.len() > seq_len,
            "corpus has {} tokens; need at least seq_len + 1 = {}",
            tokens.len(),
            seq_len + 1
        );
        Ok(Self { tokens, seq_len, batch_size, rng: StdRng::seed_from_u64(seed) })
    }

    /// Number of tokens in the stream.
    pub fn num_tokens(&self) -> usize {
        self.tokens.len()
    }

    /// The underlying token stream.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Next batch: `(inputs, targets)`, each row-major `[batch_size, seq_len]`, where
    /// `targets` is `inputs` shifted left by one token.
    pub fn next_batch(&mut self) -> (Vec<u32>, Vec<u32>) {
        let (b, t) = (self.batch_size, self.seq_len);
        let max_start = self.tokens.len() - t - 1;
        let mut inputs = Vec::with_capacity(b * t);
        let mut targets = Vec::with_capacity(b * t);
        for _ in 0..b {
            let o = self.rng.gen_range(0..=max_start);
            inputs.extend_from_slice(&self.tokens[o..o + t]);
            targets.extend_from_slice(&self.tokens[o + 1..o + t + 1]);
        }
        (inputs, targets)
    }
}

/// Encodes blank-line-separated documents in parallel, wrapping each as `<BOS> … <EOS>`.
///
/// The leading `<BOS>` matches inference, where every prompt is encoded with `<BOS>`
/// first; without it the model would start generation from a token it never trained on.
pub fn tokenize_documents(text: &str, tokenizer: &ByteLevelBpeTokenizer) -> Vec<u32> {
    let docs: Vec<&str> = text.split("\n\n").map(str::trim).filter(|d| !d.is_empty()).collect();
    let encoded: Vec<Vec<u32>> = docs.par_iter().map(|d| tokenizer.encode(d, true, true)).collect();
    let mut out = Vec::with_capacity(encoded.iter().map(Vec::len).sum());
    for e in encoded {
        out.extend(e);
    }
    debug_assert!(out.last().is_none_or(|&t| t == EOS_ID));
    out
}

// ---------------------------------------------------------------------------------------------
// Cross-entropy
// ---------------------------------------------------------------------------------------------

/// Mean token-level cross-entropy of `logits` (`[B, T, V]` or `[N, V]`) against `targets`
/// (`N = B·T` ids). Rows whose target equals `ignore_index` add nothing.
///
/// Forward uses a max-shifted log-sum-exp. Backward is fused:
/// `∂loss/∂z = (softmax(z) − onehot(y)) / N_valid`.
pub fn cross_entropy_loss(logits: &Tensor, targets: &[u32], ignore_index: u32) -> Tensor {
    let shape = logits.shape();
    let vocab = *shape.last().expect("logits must have a vocabulary dimension");
    let rows = logits.numel() / vocab;
    assert_eq!(targets.len(), rows, "expected {rows} targets, got {}", targets.len());
    for &t in targets {
        assert!(t == ignore_index || (t as usize) < vocab, "target {t} out of range for vocabulary {vocab}");
    }
    let valid = targets.iter().filter(|&&t| t != ignore_index).count();

    let total: f64 = {
        let z = logits.data();
        z.par_chunks(vocab)
            .zip(targets.par_iter())
            .filter(|(_, &t)| t != ignore_index)
            .map(|(row, &t)| (kernels::log_sum_exp(row) - row[t as usize]) as f64)
            .sum()
    };
    let loss = if valid == 0 { 0.0 } else { (total / valid as f64) as f32 };

    let targets = targets.to_vec();
    Tensor::from_op(vec![loss], &[], vec![logits.clone()], "cross_entropy", move |g, inputs| {
        let z = inputs[0].data();
        let mut gz = vec![0.0; z.len()];
        if valid > 0 {
            let scale = g[0] / valid as f32;
            gz.par_chunks_mut(vocab).zip(z.par_chunks(vocab)).zip(targets.par_iter()).for_each(|((grow, zrow), &t)| {
                if t == ignore_index {
                    return;
                }
                grow.copy_from_slice(zrow);
                kernels::softmax_inplace(grow);
                grow[t as usize] -= 1.0;
                grow.iter_mut().for_each(|v| *v *= scale);
            });
        }
        vec![Some(gz)]
    })
}

// ---------------------------------------------------------------------------------------------
// Optimisation
// ---------------------------------------------------------------------------------------------

/// AdamW hyperparameters.
#[derive(Debug, Clone, Copy)]
pub struct AdamWConfig {
    /// First-moment decay `β₁`.
    pub beta1: f32,
    /// Second-moment decay `β₂`.
    pub beta2: f32,
    /// Denominator stabiliser `ε`.
    pub eps: f32,
    /// Decoupled weight decay `λ` (applied to 2-D tensors only).
    pub weight_decay: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self { beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay: 0.1 }
    }
}

/// Adam with decoupled weight decay (Loshchilov & Hutter).
pub struct AdamW {
    params: Vec<Tensor>,
    decay: Vec<bool>,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    t: u64,
    cfg: AdamWConfig,
}

impl AdamW {
    /// Tracks `params`; weight decay is enabled exactly for the 2-D ones.
    pub fn new(params: Vec<Tensor>, cfg: AdamWConfig) -> Self {
        let decay = params.iter().map(|p| p.ndim() == 2).collect();
        let m = params.iter().map(|p| vec![0.0; p.numel()]).collect();
        let v = params.iter().map(|p| vec![0.0; p.numel()]).collect();
        Self { params, decay, m, v, t: 0, cfg }
    }

    /// Number of steps taken.
    pub fn step_count(&self) -> u64 {
        self.t
    }

    /// One update with learning rate `lr`. Parameters without a gradient are left untouched.
    pub fn step(&mut self, lr: f32) {
        self.t += 1;
        let AdamWConfig { beta1, beta2, eps, weight_decay } = self.cfg;
        let bc1 = 1.0 - beta1.powi(self.t as i32);
        let bc2 = 1.0 - beta2.powi(self.t as i32);
        for (i, p) in self.params.iter().enumerate() {
            let (m, v, decay) = (&mut self.m[i], &mut self.v[i], self.decay[i]);
            p.with_data_and_grad_mut(|theta, grad| {
                let Some(g) = grad else { return };
                for j in 0..theta.len() {
                    if decay {
                        theta[j] -= lr * weight_decay * theta[j];
                    }
                    m[j] = beta1 * m[j] + (1.0 - beta1) * g[j];
                    v[j] = beta2 * v[j] + (1.0 - beta2) * g[j] * g[j];
                    let m_hat = m[j] / bc1;
                    let v_hat = v[j] / bc2;
                    theta[j] -= lr * m_hat / (v_hat.sqrt() + eps);
                }
            });
        }
    }

    /// Clears the gradients of every tracked parameter.
    pub fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }
}

/// Scales all gradients so their global L2 norm is at most `max_norm`.
/// Returns the norm measured before clipping.
pub fn clip_grad_norm(params: &[Tensor], max_norm: f32) -> f32 {
    let sq: f64 = params
        .iter()
        .map(|p| p.with_data_and_grad_mut(|_, g| g.map_or(0.0, |g| g.iter().map(|&x| (x as f64) * (x as f64)).sum())))
        .sum();
    let norm = sq.sqrt() as f32;
    if norm > max_norm {
        let scale = max_norm / (norm + 1e-6);
        for p in params {
            p.with_data_and_grad_mut(|_, g| {
                if let Some(g) = g {
                    g.iter_mut().for_each(|x| *x *= scale);
                }
            });
        }
    }
    norm
}

/// Linear warmup followed by cosine decay from `max_lr` to `min_lr`.
#[derive(Debug, Clone, Copy)]
pub struct CosineScheduler {
    /// Peak learning rate.
    pub max_lr: f32,
    /// Final learning rate.
    pub min_lr: f32,
    /// Warmup length in steps.
    pub warmup_steps: usize,
    /// Total schedule length in steps.
    pub total_steps: usize,
}

impl CosineScheduler {
    /// Explicit schedule.
    pub fn new(max_lr: f32, min_lr: f32, warmup_steps: usize, total_steps: usize) -> Self {
        Self { max_lr, min_lr, warmup_steps, total_steps }
    }

    /// The documented default: `3e-4 → 3e-5` with 5% warmup.
    pub fn with_defaults(total_steps: usize) -> Self {
        let warmup = ((total_steps as f32) * 0.05).ceil() as usize;
        Self::new(3e-4, 3e-5, warmup, total_steps)
    }

    /// Learning rate at 0-based step `s`.
    pub fn lr(&self, s: usize) -> f32 {
        if s < self.warmup_steps {
            return self.max_lr * (s + 1) as f32 / self.warmup_steps as f32;
        }
        if s >= self.total_steps {
            return self.min_lr;
        }
        let decay_len = (self.total_steps - self.warmup_steps).max(1) as f32;
        let progress = (s - self.warmup_steps) as f32 / decay_len;
        self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1.0 + (std::f32::consts::PI * progress).cos())
    }
}

// ---------------------------------------------------------------------------------------------
// Training step
// ---------------------------------------------------------------------------------------------

/// Statistics of one optimisation step.
#[derive(Debug, Clone, Copy)]
pub struct StepStats {
    /// Mean cross-entropy before the update.
    pub loss: f32,
    /// Global gradient norm before clipping.
    pub grad_norm: f32,
}

/// Forward, loss, backward, clip, AdamW update, zero-grad — for one `[batch, seq]` batch.
#[allow(clippy::too_many_arguments)]
pub fn train_step(
    model: &FerrumForCausalLM,
    opt: &mut AdamW,
    inputs: &[u32],
    targets: &[u32],
    batch: usize,
    seq: usize,
    lr: f32,
    max_grad_norm: f32,
) -> StepStats {
    let logits = model.forward(inputs, batch, seq);
    let loss = cross_entropy_loss(&logits, targets, ferrum_tokenizer::PAD_ID);
    let value = loss.item();
    loss.backward();
    drop(loss);
    drop(logits);
    let grad_norm = clip_grad_norm(&model.parameters(), max_grad_norm);
    opt.step(lr);
    opt.zero_grad();
    StepStats { loss: value, grad_norm }
}

// ---------------------------------------------------------------------------------------------
// Checkpointing
// ---------------------------------------------------------------------------------------------

/// File name of the weights inside a checkpoint directory.
pub const WEIGHTS_FILE: &str = "model.safetensors";
/// File name of the configuration inside a checkpoint directory.
pub const CONFIG_FILE: &str = "config.json";

/// Writes `config.json` and `model.safetensors` (all named parameters, F32 LE) into `dir`.
pub fn save_checkpoint(dir: &Path, model: &FerrumForCausalLM) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let config = serde_json::to_string_pretty(&model.config)?;
    std::fs::write(dir.join(CONFIG_FILE), config).context("writing config.json")?;

    let named = model.named_parameters();
    let buffers: Vec<(String, Vec<usize>, Vec<u8>)> = named
        .iter()
        .map(|(name, t)| (name.clone(), t.shape(), t.data().iter().flat_map(|v| v.to_le_bytes()).collect()))
        .collect();
    let views = buffers
        .iter()
        .map(|(name, shape, bytes)| Ok((name.as_str(), TensorView::new(Dtype::F32, shape.clone(), bytes)?)))
        .collect::<Result<Vec<_>>>()?;
    safetensors::serialize_to_file(views, &None, &dir.join(WEIGHTS_FILE))
        .with_context(|| format!("writing {}", dir.join(WEIGHTS_FILE).display()))?;
    Ok(())
}

/// Loads a checkpoint written by [`save_checkpoint`]. Every parameter must be present with
/// the exact shape and dtype; extra tensors are rejected.
pub fn load_checkpoint(dir: &Path) -> Result<FerrumForCausalLM> {
    let config_json = std::fs::read_to_string(dir.join(CONFIG_FILE))
        .with_context(|| format!("reading {}", dir.join(CONFIG_FILE).display()))?;
    let config: ModelConfig = serde_json::from_str(&config_json).context("parsing config.json")?;
    let model = FerrumForCausalLM::new(config, 0)?;

    let bytes = std::fs::read(dir.join(WEIGHTS_FILE))
        .with_context(|| format!("reading {}", dir.join(WEIGHTS_FILE).display()))?;
    let st = SafeTensors::deserialize(&bytes).context("parsing safetensors")?;
    let named = model.named_parameters();
    ensure!(
        st.names().len() == named.len(),
        "checkpoint has {} tensors, model expects {}",
        st.names().len(),
        named.len()
    );
    for (name, param) in &named {
        let view = st.tensor(name).with_context(|| format!("missing tensor {name}"))?;
        if view.dtype() != Dtype::F32 {
            bail!("tensor {name} has dtype {:?}, expected F32", view.dtype());
        }
        ensure!(view.shape() == param.shape().as_slice(), "tensor {name}: shape {:?} != {:?}", view.shape(), param.shape());
        let values: Vec<f32> =
            view.data().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        param.copy_from_slice(&values);
    }
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_tokenizer::BOS_ID;

    #[test]
    fn dataset_batches_are_shifted_windows() {
        let tokens: Vec<u32> = (0..100).collect();
        let mut ds = TextDataset::from_tokens(tokens, 8, 4, 0).unwrap();
        for _ in 0..20 {
            let (x, y) = ds.next_batch();
            assert_eq!((x.len(), y.len()), (32, 32));
            for r in 0..4 {
                let row = &x[r * 8..(r + 1) * 8];
                for i in 0..8 {
                    assert_eq!(y[r * 8 + i], row[i] + 1, "targets are inputs shifted by one");
                }
                assert!(row.windows(2).all(|w| w[1] == w[0] + 1), "windows are contiguous");
            }
        }
    }

    #[test]
    fn dataset_is_seeded_and_validates_length() {
        let tokens: Vec<u32> = (0..50).collect();
        let a = TextDataset::from_tokens(tokens.clone(), 5, 3, 9).unwrap().next_batch();
        let b = TextDataset::from_tokens(tokens, 5, 3, 9).unwrap().next_batch();
        assert_eq!(a, b);
        assert!(TextDataset::from_tokens(vec![1, 2, 3], 3, 1, 0).is_err());
        // Exactly seq_len + 1 tokens is enough for one window.
        let mut tight = TextDataset::from_tokens(vec![1, 2, 3, 4], 3, 2, 0).unwrap();
        assert_eq!(tight.next_batch(), (vec![1, 2, 3, 1, 2, 3], vec![2, 3, 4, 2, 3, 4]));
    }

    #[test]
    fn dataset_from_file_wraps_documents_in_bos_eos() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("corpus.txt");
        std::fs::write(&path, "first doc line\nstill first\n\nsecond doc\n\n\n").unwrap();
        let tok = ByteLevelBpeTokenizer::new();
        let ds = TextDataset::from_file(&path, &tok, 4, 1, 0).unwrap();
        let positions = |id: u32| -> Vec<usize> {
            ds.tokens().iter().enumerate().filter(|(_, &t)| t == id).map(|(i, _)| i).collect()
        };
        let (bos, eos) = (positions(BOS_ID), positions(EOS_ID));
        assert_eq!((bos.len(), eos.len()), (2, 2));
        // The stream starts with <BOS>, ends with <EOS>, and each <EOS> is followed by <BOS>.
        assert_eq!(bos[0], 0);
        assert_eq!(*eos.last().unwrap(), ds.num_tokens() - 1);
        assert_eq!(bos[1], eos[0] + 1);
        // Inference encodes prompts the same way, so a prompt matches a document's prefix.
        let prompt = tok.encode("second doc", true, false);
        assert_eq!(&ds.tokens()[bos[1]..bos[1] + prompt.len()], prompt.as_slice());
        assert_eq!(tok.decode(ds.tokens()), "first doc line\nstill firstsecond doc");
    }

    #[test]
    fn cross_entropy_matches_hand_computation() {
        // Row 0: logits [0, ln 3] -> p(1) = 3/4. Row 1: uniform over 2 -> p = 1/2.
        let logits = Tensor::new(vec![0.0, 3f32.ln(), 1.0, 1.0], &[1, 2, 2]);
        let loss = cross_entropy_loss(&logits, &[1, 0], u32::MAX).item();
        let expect = (-(0.75f32).ln() - (0.5f32).ln()) / 2.0;
        assert!((loss - expect).abs() < 1e-6, "{loss} vs {expect}");
    }

    #[test]
    fn cross_entropy_is_stable_for_huge_logits() {
        let logits = Tensor::new(vec![1e4, 0.0, -1e4], &[1, 3]);
        let loss = cross_entropy_loss(&logits, &[0], u32::MAX).item();
        assert!(loss.is_finite() && loss.abs() < 1e-3);
        let loss = cross_entropy_loss(&logits, &[2], u32::MAX).item();
        assert!(loss.is_finite() && (loss - 2e4).abs() < 1.0);
    }

    #[test]
    fn ignore_index_rows_contribute_nothing() {
        let logits = Tensor::new(vec![0.3, -1.2, 2.0, 5.0, 1.0, 0.0], &[2, 3]).requires_grad(true);
        let a = cross_entropy_loss(&logits, &[2, 258], 258);
        let b = cross_entropy_loss(&Tensor::new(vec![0.3, -1.2, 2.0], &[1, 3]), &[2], 258);
        assert!((a.item() - b.item()).abs() < 1e-6);
        a.backward();
        let g = logits.grad().unwrap();
        assert_eq!(&g[3..], &[0.0, 0.0, 0.0]);
        // All rows ignored: zero loss, zero gradient.
        logits.zero_grad();
        let none = cross_entropy_loss(&logits, &[258, 258], 258);
        assert_eq!(none.item(), 0.0);
        none.backward();
        assert!(logits.grad().unwrap().iter().all(|&v| v == 0.0));
    }

    #[test]
    fn adamw_first_step_moves_by_lr_and_decays_only_matrices() {
        let w = Tensor::new(vec![1.0, -1.0, 2.0, 0.5], &[2, 2]).requires_grad(true);
        let gain = Tensor::new(vec![1.0, 1.0], &[2]).requires_grad(true);
        let frozen = Tensor::new(vec![3.0], &[1]).requires_grad(true);
        w.mul(&Tensor::new(vec![1.0, -2.0, 0.5, 4.0], &[2, 2])).sum().backward();
        gain.mul(&Tensor::new(vec![0.1, -0.1], &[2])).sum().backward();
        let cfg = AdamWConfig { weight_decay: 0.0, ..Default::default() };
        let mut opt = AdamW::new(vec![w.clone(), gain.clone(), frozen.clone()], cfg);
        opt.step(0.01);
        // Bias correction makes the first step ≈ lr · sign(g).
        let expect = [1.0 - 0.01, -1.0 + 0.01, 2.0 - 0.01, 0.5 - 0.01];
        for (a, b) in w.to_vec().iter().zip(expect) {
            assert!((a - b).abs() < 1e-5);
        }
        assert_eq!(frozen.to_vec(), vec![3.0], "no grad, no update");
        assert_eq!(opt.step_count(), 1);

        // Pure weight decay: zero gradients, decay 0.5, lr 0.1 -> 2-D shrinks by 5%, 1-D untouched.
        let w2 = Tensor::new(vec![2.0; 4], &[2, 2]).requires_grad(true);
        let b2 = Tensor::new(vec![2.0; 2], &[2]).requires_grad(true);
        w2.mul(&Tensor::zeros(&[2, 2])).sum().backward();
        b2.mul(&Tensor::zeros(&[2])).sum().backward();
        let mut opt = AdamW::new(vec![w2.clone(), b2.clone()], AdamWConfig { weight_decay: 0.5, ..Default::default() });
        opt.step(0.1);
        assert!(w2.to_vec().iter().all(|&x| (x - 1.9).abs() < 1e-6));
        assert_eq!(b2.to_vec(), vec![2.0, 2.0]);
        opt.zero_grad();
        assert!(w2.grad().is_none());
    }

    #[test]
    fn clip_grad_norm_rescales_to_max_norm() {
        let a = Tensor::new(vec![0.0, 0.0], &[2]).requires_grad(true);
        let b = Tensor::new(vec![0.0], &[1]).requires_grad(true);
        a.mul(&Tensor::new(vec![3.0, 4.0], &[2])).sum().backward();
        b.mul(&Tensor::new(vec![12.0], &[1])).sum().backward();
        let params = [a.clone(), b.clone()];
        let norm = clip_grad_norm(&params, 1.0);
        assert!((norm - 13.0).abs() < 1e-5);
        let after: f32 = a.grad().unwrap().iter().chain(&b.grad().unwrap()).map(|x| x * x).sum::<f32>().sqrt();
        assert!((after - 1.0).abs() < 1e-4);
        // Below the threshold nothing changes.
        assert!((clip_grad_norm(&params, 5.0) - after).abs() < 1e-5);
        assert!((a.grad().unwrap()[0] - 3.0 / 13.0).abs() < 1e-4);
    }

    #[test]
    fn cosine_schedule_shape() {
        let s = CosineScheduler::with_defaults(100);
        assert_eq!(s.warmup_steps, 5);
        assert!((s.lr(0) - 3e-4 / 5.0).abs() < 1e-9);
        assert!((s.lr(4) - 3e-4).abs() < 1e-9);
        assert!((s.lr(5) - 3e-4).abs() < 1e-9);
        assert!((s.lr(100) - 3e-5).abs() < 1e-9);
        assert!((s.lr(1000) - 3e-5).abs() < 1e-9);
        for step in 5..100 {
            assert!(s.lr(step + 1) <= s.lr(step) + 1e-12, "non-increasing after warmup");
        }
        for step in 0..4 {
            assert!(s.lr(step + 1) > s.lr(step), "increasing during warmup");
        }
    }

    #[test]
    fn safetensors_round_trip_is_bit_exact() {
        let model = FerrumForCausalLM::new(ModelConfig::tiny_test(), 11).unwrap();
        let dir = tempfile::tempdir().unwrap();
        save_checkpoint(dir.path(), &model).unwrap();
        assert!(dir.path().join(WEIGHTS_FILE).exists() && dir.path().join(CONFIG_FILE).exists());
        let loaded = load_checkpoint(dir.path()).unwrap();
        assert_eq!(loaded.config, model.config);
        for ((n1, a), (n2, b)) in model.named_parameters().iter().zip(loaded.named_parameters()) {
            assert_eq!(n1, &n2);
            assert_eq!(a.to_vec(), b.to_vec(), "{n1} differs");
        }
        let ids = [4u32, 8, 15, 16, 23, 42];
        let _g = ferrum_tensor::no_grad();
        assert_eq!(model.forward(&ids, 1, 6).to_vec(), loaded.forward(&ids, 1, 6).to_vec());
    }

    #[test]
    fn load_rejects_mismatched_checkpoints() {
        let dir = tempfile::tempdir().unwrap();
        save_checkpoint(dir.path(), &FerrumForCausalLM::new(ModelConfig::tiny_test(), 1).unwrap()).unwrap();
        // Config claims a different vocabulary than the stored weights.
        let mut cfg = ModelConfig::tiny_test();
        cfg.vocab_size = 300;
        std::fs::write(dir.path().join(CONFIG_FILE), serde_json::to_string(&cfg).unwrap()).unwrap();
        assert!(load_checkpoint(dir.path()).is_err());
        assert!(load_checkpoint(&dir.path().join("missing")).is_err());
    }

    #[test]
    fn tiny_model_overfits_a_single_sequence() {
        let cfg = ModelConfig::tiny_test();
        let model = FerrumForCausalLM::new(cfg.clone(), 42).unwrap();
        let seq: Vec<u32> = (0..17).map(|i| ((i * 31 + 7) % 300) as u32).collect();
        let (inputs, targets) = (&seq[..16], &seq[1..]);
        let mut opt = AdamW::new(model.parameters(), AdamWConfig { weight_decay: 0.0, ..Default::default() });
        let steps = 300;
        let sched = CosineScheduler::new(1e-2, 1e-3, 10, steps);
        let first = train_step(&model, &mut opt, inputs, targets, 1, 16, sched.lr(0), 1.0).loss;
        assert!((first - (cfg.vocab_size as f32).ln()).abs() < 0.5, "initial loss {first} should be ≈ ln V");
        let mut last = first;
        for s in 1..steps {
            last = train_step(&model, &mut opt, inputs, targets, 1, 16, sched.lr(s), 1.0).loss;
        }
        assert!(last < 0.05, "loss after {steps} steps: {last} (start {first})");
    }

    #[test]
    fn cross_entropy_gradient_matches_finite_differences() {
        let z = Tensor::new(ferrum_tensor::gradcheck::pseudo_random(4 * 5, 3), &[2, 2, 5]).requires_grad(true);
        let targets = [4, 0, 258, 2];
        ferrum_tensor::gradcheck::check_gradients(&[z], |t| cross_entropy_loss(&t[0], &targets, 258), 1e-3, 1e-2)
            .unwrap();
    }
}

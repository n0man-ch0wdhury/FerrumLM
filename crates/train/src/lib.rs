//! # ferrum-train
//!
//! Pre-training pipeline for `FerrumForCausalLM`:
//! * [`TextDataset`]: tokenized text stream yielding shifted `(inputs, targets)` batches.
//! * [`cross_entropy_loss`]: fused, numerically stable next-token loss.
//!
//! See `docs/05-training-pipeline.md`.

use std::path::Path;

use anyhow::{ensure, Context, Result};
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

/// Encodes blank-line-separated documents in parallel, appending `<EOS>` after each.
pub fn tokenize_documents(text: &str, tokenizer: &ByteLevelBpeTokenizer) -> Vec<u32> {
    let docs: Vec<&str> = text.split("\n\n").map(str::trim).filter(|d| !d.is_empty()).collect();
    let encoded: Vec<Vec<u32>> = docs.par_iter().map(|d| tokenizer.encode(d, false, true)).collect();
    let mut out = Vec::with_capacity(encoded.iter().map(Vec::len).sum());
    for e in encoded {
        out.extend(e);
    }
    debug_assert!(out.last().map_or(true, |&t| t == EOS_ID));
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn dataset_from_file_inserts_eos_between_documents() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("corpus.txt");
        std::fs::write(&path, "first doc line\nstill first\n\nsecond doc\n\n\n").unwrap();
        let tok = ByteLevelBpeTokenizer::new();
        let ds = TextDataset::from_file(&path, &tok, 4, 1, 0).unwrap();
        let eos: Vec<usize> = ds.tokens().iter().enumerate().filter(|(_, &t)| t == EOS_ID).map(|(i, _)| i).collect();
        assert_eq!(eos.len(), 2);
        assert_eq!(*eos.last().unwrap(), ds.num_tokens() - 1);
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
    fn cross_entropy_gradient_matches_finite_differences() {
        let z = Tensor::new(ferrum_tensor::gradcheck::pseudo_random(4 * 5, 3), &[2, 2, 5]).requires_grad(true);
        let targets = [4, 0, 258, 2];
        ferrum_tensor::gradcheck::check_gradients(&[z], |t| cross_entropy_loss(&t[0], &targets, 258), 1e-3, 1e-2)
            .unwrap();
    }
}

//! # ferrum-train
//!
//! Pre-training pipeline for `FerrumForCausalLM`:
//! * [`cross_entropy_loss`]: fused, numerically stable next-token loss.
//!
//! See `docs/05-training-pipeline.md`.

use ferrum_tensor::{kernels, Tensor};
use rayon::prelude::*;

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

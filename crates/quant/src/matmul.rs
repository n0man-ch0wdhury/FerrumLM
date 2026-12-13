//! A block-quantized weight matrix and its matmul against f32 activations.

use crate::block::*;
use rayon::prelude::*;

/// Storage format of a [`QMatrix`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QFormat {
    Q8_0,
    Q4_0,
}

impl QFormat {
    pub fn name(self) -> &'static str {
        match self {
            QFormat::Q8_0 => "q8_0",
            QFormat::Q4_0 => "q4_0",
        }
    }

    /// Bytes per block of 32 values.
    pub fn block_bytes(self) -> usize {
        match self {
            QFormat::Q8_0 => std::mem::size_of::<BlockQ8_0>(),
            QFormat::Q4_0 => std::mem::size_of::<BlockQ4_0>(),
        }
    }
}

#[derive(Clone, Debug)]
enum Blocks {
    Q8(Vec<BlockQ8_0>),
    Q4(Vec<BlockQ4_0>),
}

/// The weights `W[k, n]` of a linear layer `y = x · W`, stored as `n` quantized rows of
/// `k` values (one per output, i.e. `Wᵀ`), so every output is one row-by-row dot product
/// along the reduction dimension, where the blocks lie.
#[derive(Clone, Debug)]
pub struct QMatrix {
    k: usize,
    n: usize,
    blocks: Blocks,
}

/// Outputs computed per parallel task (big enough to amortise the task, small enough to
/// spread a 576-wide layer over a dozen threads).
const COLUMNS_PER_TASK: usize = 32;

impl QMatrix {
    /// Quantizes `w`, laid out `[k, n]` row-major (FerrumLM's layout); `k` must be a
    /// multiple of 32.
    pub fn from_kn(w: &[f32], k: usize, n: usize, format: QFormat) -> Self {
        assert_eq!(w.len(), k * n, "weights are not [{k}, {n}]");
        let per_row = blocks_for(k);
        // Wᵀ, one output's k inputs per row.
        let rows: Vec<Vec<f32>> = (0..n).into_par_iter().map(|j| (0..k).map(|i| w[i * n + j]).collect()).collect();
        let blocks = match format {
            QFormat::Q8_0 => {
                let mut b = vec![BlockQ8_0::ZERO; n * per_row];
                b.par_chunks_mut(per_row).zip(&rows).for_each(|(dst, r)| quantize_row_q8_0(r, dst));
                Blocks::Q8(b)
            }
            QFormat::Q4_0 => {
                let mut b = vec![BlockQ4_0::ZERO; n * per_row];
                b.par_chunks_mut(per_row).zip(&rows).for_each(|(dst, r)| quantize_row_q4_0(r, dst));
                Blocks::Q4(b)
            }
        };
        Self { k, n, blocks }
    }

    pub fn format(&self) -> QFormat {
        match self.blocks {
            Blocks::Q8(_) => QFormat::Q8_0,
            Blocks::Q4(_) => QFormat::Q4_0,
        }
    }

    /// `(k, n)`.
    pub fn shape(&self) -> (usize, usize) {
        (self.k, self.n)
    }

    /// Bytes of block storage.
    pub fn bytes(&self) -> usize {
        self.n * blocks_for(self.k) * self.format().block_bytes()
    }

    /// The matrix expanded back to f32 in `[k, n]` layout (what [`Self::matmul`] multiplies by).
    pub fn dequantize(&self) -> Vec<f32> {
        let per_row = blocks_for(self.k);
        let mut row = vec![0.0; self.k];
        let mut out = vec![0.0; self.k * self.n];
        for j in 0..self.n {
            match &self.blocks {
                Blocks::Q8(b) => dequantize_row_q8_0(&b[j * per_row..][..per_row], &mut row),
                Blocks::Q4(b) => dequantize_row_q4_0(&b[j * per_row..][..per_row], &mut row),
            }
            for (i, v) in row.iter().enumerate() {
                out[i * self.n + j] = *v;
            }
        }
        out
    }

    /// `out[m, n] (+)= x[m, k] · W`: each row of `x` is quantized to `Q8_0` once, then every
    /// output is an integer dot product with one weight row. Adds into `out` when
    /// `accumulate`, overwrites it otherwise.
    pub fn matmul(&self, x: &[f32], m: usize, out: &mut [f32], accumulate: bool) {
        let (k, n) = (self.k, self.n);
        assert_eq!(x.len(), m * k, "activations are not [{m}, {k}]");
        assert_eq!(out.len(), m * n, "output is not [{m}, {n}]");
        let per_row = blocks_for(k);
        let mut xq = vec![BlockQ8_0::ZERO; m * per_row];
        xq.par_chunks_mut(per_row).zip(x.par_chunks(k)).for_each(|(dst, r)| quantize_row_q8_0(r, dst));
        let dot = |j: usize, xr: &[BlockQ8_0]| match &self.blocks {
            Blocks::Q8(b) => vec_dot_q8_0_q8_0(&b[j * per_row..][..per_row], xr),
            Blocks::Q4(b) => vec_dot_q4_0_q8_0(&b[j * per_row..][..per_row], xr),
        };
        for (xr, o) in xq.chunks(per_row).zip(out.chunks_mut(n)) {
            o.par_chunks_mut(COLUMNS_PER_TASK).enumerate().for_each(|(c, cols)| {
                for (i, y) in cols.iter_mut().enumerate() {
                    let v = dot(c * COLUMNS_PER_TASK + i, xr);
                    *y = if accumulate { *y + v } else { v };
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::tests::normal;

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let dot: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64) * (*y as f64)).sum();
        let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        dot / (na * nb)
    }

    fn reference(x: &[f32], w: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for r in 0..m {
            for i in 0..k {
                let xv = x[r * k + i];
                for (o, wv) in out[r * n..][..n].iter_mut().zip(&w[i * n..][..n]) {
                    *o += xv * wv;
                }
            }
        }
        out
    }

    #[test]
    fn quantized_matmul_tracks_the_f32_matmul() {
        // Llama-sized projections: [2048, 2048] and the FFN's [2048 → 5632].
        for (k, n) in [(2048, 2048), (2048, 5632)] {
            let m = 3;
            let w = normal(k * n, 0.02, k as u64 + n as u64);
            let x = normal(m * k, 1.0, 7);
            let want = reference(&x, &w, m, k, n);
            for format in [QFormat::Q8_0, QFormat::Q4_0] {
                let q = QMatrix::from_kn(&w, k, n, format);
                let mut got = vec![0.0; m * n];
                q.matmul(&x, m, &mut got, false);
                let c = cosine(&got, &want);
                assert!(c > 0.995, "{format:?} [{k}, {n}]: cosine {c}");
                // Accumulating adds the same product again.
                let mut twice = got.clone();
                q.matmul(&x, m, &mut twice, true);
                assert!(twice.iter().zip(&got).all(|(t, g)| (t - 2.0 * g).abs() <= 1e-5 * g.abs().max(1.0)));
            }
        }
    }

    #[test]
    fn dequantize_inverts_the_layout_and_sizes_add_up() {
        let (k, n) = (64, 3);
        let w = normal(k * n, 0.5, 9);
        let q = QMatrix::from_kn(&w, k, n, QFormat::Q8_0);
        let back = q.dequantize();
        assert!(w.iter().zip(&back).all(|(a, b)| (a - b).abs() < 0.02));
        assert_eq!(q.bytes(), 3 * 2 * 34);
        assert_eq!(QMatrix::from_kn(&w, k, n, QFormat::Q4_0).bytes(), 3 * 2 * 18);
        assert_eq!(q.shape(), (64, 3));
    }
}

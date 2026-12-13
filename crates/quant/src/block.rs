//! The block types, quantization of a row, dequantization and dot products.

use half::f16;

/// Values per block, and the divisor of every quantized row's length.
pub const BLOCK_SIZE: usize = 32;

/// 32 values as 8-bit integers in `-127..=127` with one f16 scale: 34 bytes.
///
/// `repr(C)` with a 2-byte-aligned `f16` first already packs it to 34 bytes, so no
/// `packed` (and none of its unaligned-reference pitfalls) is needed.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockQ8_0 {
    /// `d`: value `i` is `d · qs[i]`.
    pub scale: f16,
    pub qs: [i8; BLOCK_SIZE],
}

/// 32 values as 4-bit integers with one f16 scale: 18 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockQ4_0 {
    /// `d`: value `i` is `d · (nibble_i − 8)`.
    pub scale: f16,
    /// Value `j` (`j < 16`) in the low nibble of byte `j`, value `j + 16` in its high
    /// nibble, each stored as `q + 8` in `0..=15` (GGML's layout).
    pub qs: [u8; BLOCK_SIZE / 2],
}

const _: () = assert!(std::mem::size_of::<BlockQ8_0>() == 34);
const _: () = assert!(std::mem::size_of::<BlockQ4_0>() == 18);

impl BlockQ8_0 {
    pub const ZERO: Self = Self { scale: f16::ZERO, qs: [0; BLOCK_SIZE] };
}

impl BlockQ4_0 {
    pub const ZERO: Self = Self { scale: f16::ZERO, qs: [0x88; BLOCK_SIZE / 2] };

    /// The 32 integers `q` in `-8..=7`.
    #[inline]
    pub fn unpack(&self) -> [i8; BLOCK_SIZE] {
        let mut q = [0i8; BLOCK_SIZE];
        for j in 0..BLOCK_SIZE / 2 {
            q[j] = (self.qs[j] & 0x0f) as i8 - 8;
            q[j + BLOCK_SIZE / 2] = (self.qs[j] >> 4) as i8 - 8;
        }
        q
    }
}

/// Number of blocks holding `len` values; panics unless `len` is a multiple of
/// [`BLOCK_SIZE`] (rows are never padded, so the hot loops have no tail).
pub fn blocks_for(len: usize) -> usize {
    assert!(len.is_multiple_of(BLOCK_SIZE), "row length {len} is not a multiple of {BLOCK_SIZE}");
    len / BLOCK_SIZE
}

fn check_len(src: usize, dst: usize) {
    assert_eq!(blocks_for(src), dst, "{src} values need {} blocks, got {dst}", src / BLOCK_SIZE);
}

fn amax(x: &[f32]) -> f32 {
    x.iter().fold(0.0f32, |m, &v| m.max(v.abs()))
}

/// The f16 nearest `m / 127`, raised one step if rounding took it below: then no value of a
/// block whose largest magnitude is `m` falls outside `-127..=127` steps. (Subnormal scales,
/// for blocks under about 0.008, round coarsely enough for this to matter.)
fn q8_scale(m: f32) -> f16 {
    let d = f16::from_f32(m / 127.0);
    if d.to_f32() * 127.0 < m {
        f16::from_bits(d.to_bits() + 1)
    } else {
        d
    }
}

/// Quantizes `src` to `Q8_0`: per block, `d = max|x| / 127` (as an f16) and `q = round(x / d)`.
pub fn quantize_row_q8_0(src: &[f32], dst: &mut [BlockQ8_0]) {
    check_len(src.len(), dst.len());
    for (x, b) in src.as_chunks::<BLOCK_SIZE>().0.iter().zip(dst) {
        b.scale = q8_scale(amax(x));
        let d = b.scale.to_f32();
        let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
        for (q, &v) in b.qs.iter_mut().zip(x) {
            *q = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

/// Quantizes `src` to `Q4_0`.
///
/// The obvious scale, `d = max|x| / 7`, spends the code `-8` on nothing and rounds every
/// value to steps of `max/7`. Instead each block tries a few scales between `max/7` and
/// `max/8.5` (the largest value then rounds into the `-8` code, or clamps slightly) and keeps
/// the one with the least squared error. That lowers the error by about 10% on Gaussian
/// weights, at quantization time only.
pub fn quantize_row_q4_0(src: &[f32], dst: &mut [BlockQ4_0]) {
    check_len(src.len(), dst.len());
    for (x, b) in src.as_chunks::<BLOCK_SIZE>().0.iter().zip(dst) {
        let m = amax(x);
        if m == 0.0 {
            *b = BlockQ4_0::ZERO;
            continue;
        }
        let mut best = (f32::INFINITY, 0.0f32);
        for k in 0..=6 {
            // The stored scale is an f16, so judge the scale the reader will see.
            let d = f16::from_f32(m / (7.0 + 0.25 * k as f32)).to_f32();
            let inv = 1.0 / d;
            let err: f32 = x
                .iter()
                .map(|&v| {
                    let q = (v * inv).round().clamp(-8.0, 7.0);
                    (v - q * d) * (v - q * d)
                })
                .sum();
            if err < best.0 {
                best = (err, d);
            }
        }
        let d = best.1;
        let inv = 1.0 / d;
        b.scale = f16::from_f32(d);
        let q = |v: f32| ((v * inv).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
        for j in 0..BLOCK_SIZE / 2 {
            b.qs[j] = q(x[j]) | (q(x[j + BLOCK_SIZE / 2]) << 4);
        }
    }
}

/// Expands `Q8_0` blocks back to f32.
pub fn dequantize_row_q8_0(src: &[BlockQ8_0], dst: &mut [f32]) {
    check_len(dst.len(), src.len());
    for (b, out) in src.iter().zip(dst.as_chunks_mut::<BLOCK_SIZE>().0.iter_mut()) {
        let d = b.scale.to_f32();
        for (o, &q) in out.iter_mut().zip(&b.qs) {
            *o = d * q as f32;
        }
    }
}

/// Expands `Q4_0` blocks back to f32.
pub fn dequantize_row_q4_0(src: &[BlockQ4_0], dst: &mut [f32]) {
    check_len(dst.len(), src.len());
    for (b, out) in src.iter().zip(dst.as_chunks_mut::<BLOCK_SIZE>().0.iter_mut()) {
        let d = b.scale.to_f32();
        for (o, q) in out.iter_mut().zip(b.unpack()) {
            *o = d * q as f32;
        }
    }
}

/// Integer dot product of two 32-value blocks of integers, exact in `i32`.
#[inline(always)]
fn idot(a: &[i8; BLOCK_SIZE], b: &[i8; BLOCK_SIZE]) -> i32 {
    // Written so LLVM vectorizes it (widening multiplies and adds) on any target.
    let mut s = 0i32;
    for i in 0..BLOCK_SIZE {
        s += a[i] as i16 as i32 * b[i] as i16 as i32;
    }
    s
}

#[inline(always)]
fn dot_q8_q8(a: &[BlockQ8_0], b: &[BlockQ8_0]) -> f32 {
    a.iter().zip(b).map(|(x, y)| idot(&x.qs, &y.qs) as f32 * (x.scale.to_f32() * y.scale.to_f32())).sum()
}

#[inline(always)]
fn dot_q4_q8(w: &[BlockQ4_0], x: &[BlockQ8_0]) -> f32 {
    w.iter().zip(x).map(|(a, b)| idot(&a.unpack(), &b.qs) as f32 * (a.scale.to_f32() * b.scale.to_f32())).sum()
}

/// AVX2 kernels in GGML's style: `maddubs` multiplies unsigned by signed bytes, so each
/// pair `(a, b)` becomes `(|a|, sign(a)·b)`, whose product is the same; pairs of `i16`
/// products are then summed to `i32` with `madd`, converted, and scaled per block.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{BlockQ4_0, BlockQ8_0};
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn block_dot(a: __m256i, b: __m256i) -> __m256 {
        let ax = _mm256_sign_epi8(a, a);
        let sy = _mm256_sign_epi8(b, a);
        let dot16 = _mm256_maddubs_epi16(ax, sy);
        _mm256_cvtepi32_ps(_mm256_madd_epi16(dot16, _mm256_set1_epi16(1)))
    }

    #[inline(always)]
    unsafe fn hsum(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps::<1>(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
        _mm_cvtss_f32(s)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_q8_q8(a: &[BlockQ8_0], b: &[BlockQ8_0]) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for (x, y) in a.iter().zip(b) {
            let d = _mm256_set1_ps(x.scale.to_f32() * y.scale.to_f32());
            let qa = _mm256_loadu_si256(x.qs.as_ptr().cast());
            let qb = _mm256_loadu_si256(y.qs.as_ptr().cast());
            acc = _mm256_fmadd_ps(d, block_dot(qa, qb), acc);
        }
        hsum(acc)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_q4_q8(w: &[BlockQ4_0], x: &[BlockQ8_0]) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let low = _mm256_set1_epi8(0x0f);
        let eight = _mm256_set1_epi8(8);
        for (a, b) in w.iter().zip(x) {
            let d = _mm256_set1_ps(a.scale.to_f32() * b.scale.to_f32());
            // Bytes 0..16 hold values 0..16 (low nibbles) and 16..32 (high nibbles).
            let packed = _mm_loadu_si128(a.qs.as_ptr().cast());
            let both = _mm256_set_m128i(_mm_srli_epi16::<4>(packed), packed);
            let qa = _mm256_sub_epi8(_mm256_and_si256(both, low), eight);
            let qb = _mm256_loadu_si256(b.qs.as_ptr().cast());
            acc = _mm256_fmadd_ps(d, block_dot(qa, qb), acc);
        }
        hsum(acc)
    }
}

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    static AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVX2.get_or_init(|| {
        std::env::var_os("FERRUM_NO_AVX2").is_none()
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
    })
}

/// `Σ a_i · b_i` over two `Q8_0` rows of equal length.
pub fn vec_dot_q8_0_q8_0(a: &[BlockQ8_0], b: &[BlockQ8_0]) -> f32 {
    assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 and FMA are present, checked at runtime.
        return unsafe { avx2::dot_q8_q8(a, b) };
    }
    dot_q8_q8(a, b)
}

/// `Σ w_i · x_i` for a `Q4_0` weight row and a `Q8_0` activation row of equal length.
pub fn vec_dot_q4_0_q8_0(w: &[BlockQ4_0], x: &[BlockQ8_0]) -> f32 {
    assert_eq!(w.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 and FMA are present, checked at runtime.
        return unsafe { avx2::dot_q4_q8(w, x) };
    }
    dot_q4_q8(w, x)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Deterministic N(0, σ²) samples (Box–Muller over a 64-bit LCG).
    pub(crate) fn normal(n: usize, sigma: f32, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut uniform = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| {
                let (u, v) = (uniform(), uniform());
                ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32 * sigma
            })
            .collect()
    }

    fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
        let den: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum();
        (num / den).sqrt() as f32
    }

    #[test]
    fn round_trip_error_is_within_bounds() {
        let w = normal(1 << 16, 0.02, 1);
        let mut q8 = vec![BlockQ8_0::ZERO; blocks_for(w.len())];
        let mut q4 = vec![BlockQ4_0::ZERO; blocks_for(w.len())];
        quantize_row_q8_0(&w, &mut q8);
        quantize_row_q4_0(&w, &mut q4);
        let mut back = vec![0.0; w.len()];
        dequantize_row_q8_0(&q8, &mut back);
        let e8 = rel_l2(&w, &back);
        dequantize_row_q4_0(&q4, &mut back);
        let e4 = rel_l2(&w, &back);
        assert!(e8 < 0.015, "Q8_0 relative L2 error {e8}");
        // 16 levels and one scale per 32 Gaussian values cannot do much better: even the
        // best scale for every block (searched exhaustively) leaves about 0.086. What the
        // search here must do is beat the plain max/7 scale (about 0.098) clearly.
        assert!(e4 < 0.09, "Q4_0 relative L2 error {e4}");
        let plain: Vec<f32> = w
            .chunks(BLOCK_SIZE)
            .flat_map(|x| {
                let d = f16::from_f32(amax(x) / 7.0).to_f32();
                x.iter().map(move |&v| (v / d).round().clamp(-8.0, 7.0) * d)
            })
            .collect();
        let e_plain = rel_l2(&w, &plain);
        assert!(e4 < 0.9 * e_plain, "Q4_0 {e4} vs max/7 scale {e_plain}");
    }

    #[test]
    fn edge_values_round_trip() {
        // Zeros, a single outlier, all-equal and alternating-sign blocks.
        let mut x = vec![0.0f32; 4 * BLOCK_SIZE];
        x[BLOCK_SIZE + 5] = -3.5;
        x[2 * BLOCK_SIZE..3 * BLOCK_SIZE].fill(0.25);
        for (i, v) in x[3 * BLOCK_SIZE..].iter_mut().enumerate() {
            *v = if i % 2 == 0 { 1.0 } else { -1.0 };
        }
        let mut q8 = vec![BlockQ8_0::ZERO; 4];
        quantize_row_q8_0(&x, &mut q8);
        let mut back = vec![0.0; x.len()];
        dequantize_row_q8_0(&q8, &mut back);
        for (a, b) in x.iter().zip(&back) {
            assert!((a - b).abs() <= 1e-3 * a.abs().max(1e-6), "{a} vs {b}");
        }
        let mut q4 = vec![BlockQ4_0::ZERO; 4];
        quantize_row_q4_0(&x, &mut q4);
        dequantize_row_q4_0(&q4, &mut back);
        assert!(back[..BLOCK_SIZE].iter().all(|&v| v == 0.0));
        assert!((back[BLOCK_SIZE + 5] + 3.5).abs() < 3.5 / 7.0, "outlier {}", back[BLOCK_SIZE + 5]);
        assert!(back[2 * BLOCK_SIZE..3 * BLOCK_SIZE].iter().all(|&v| (v - 0.25).abs() < 0.25 / 7.0));
    }

    /// Blocks small enough for a subnormal f16 scale still round every value to within half
    /// a step of the scale actually stored.
    #[test]
    fn tiny_blocks_round_within_half_a_step() {
        for magnitude in [1e-3f32, 2e-4, 1e-5, 3e-7] {
            let x: Vec<f32> = normal(BLOCK_SIZE * 64, magnitude, 5);
            let mut q = vec![BlockQ8_0::ZERO; 64];
            quantize_row_q8_0(&x, &mut q);
            let mut back = vec![0.0; x.len()];
            dequantize_row_q8_0(&q, &mut back);
            for (b, (xs, gs)) in x.chunks(BLOCK_SIZE).zip(back.chunks(BLOCK_SIZE)).enumerate() {
                let d = q[b].scale.to_f32();
                for (v, g) in xs.iter().zip(gs) {
                    assert!((v - g).abs() <= 0.5 * d * 1.0001, "{magnitude}: block {b}: {v} vs {g} (d {d})");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "not a multiple")]
    fn rows_must_be_whole_blocks() {
        quantize_row_q8_0(&[0.0; 33], &mut [BlockQ8_0::ZERO; 1]);
    }

    #[test]
    fn dot_products_match_dequantized_values_exactly() {
        // The integer dot product must equal the f32 dot of the dequantized rows (up to
        // f32 summation order), on whichever path (AVX2 or not) this machine takes.
        let a = normal(1024, 1.0, 2);
        let b = normal(1024, 0.02, 3);
        let n = blocks_for(a.len());
        let (mut qa, mut qb, mut qw) = (vec![BlockQ8_0::ZERO; n], vec![BlockQ8_0::ZERO; n], vec![BlockQ4_0::ZERO; n]);
        quantize_row_q8_0(&a, &mut qa);
        quantize_row_q8_0(&b, &mut qb);
        quantize_row_q4_0(&b, &mut qw);
        let (mut da, mut db, mut dw) = (vec![0.0; a.len()], vec![0.0; a.len()], vec![0.0; a.len()]);
        dequantize_row_q8_0(&qa, &mut da);
        dequantize_row_q8_0(&qb, &mut db);
        dequantize_row_q4_0(&qw, &mut dw);
        let f = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| (p * q) as f64).sum::<f64>() as f32;
        let (want8, want4) = (f(&da, &db), f(&da, &dw));
        let (got8, got4) = (vec_dot_q8_0_q8_0(&qa, &qb), vec_dot_q4_0_q8_0(&qw, &qa));
        assert!((got8 - want8).abs() < 1e-4 * want8.abs().max(1.0), "{got8} vs {want8}");
        assert!((got4 - want4).abs() < 1e-4 * want4.abs().max(1.0), "{got4} vs {want4}");
        // The portable loops agree with the AVX2 kernels (summed in another order).
        let (p8, p4) = (dot_q8_q8(&qa, &qb), dot_q4_q8(&qw, &qa));
        assert!((p8 - got8).abs() < 1e-5 * got8.abs().max(1.0), "{p8} vs {got8}");
        assert!((p4 - got4).abs() < 1e-5 * got4.abs().max(1.0), "{p4} vs {got4}");
    }
}

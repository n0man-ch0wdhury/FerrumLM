//! Storage formats for weight matrices read by the inference kernels.
//!
//! A weight matrix is row-major `[k, n]` (`k` inputs, `n` outputs) and is stored in a buffer
//! of 32-bit words in one of the [`WeightFormat`]s. [`WeightFormat::encode`] appends a
//! matrix to such a buffer and returns its offset; every kernel that reads weights has one
//! variant per format, generated from the same WGSL source with [`loaders`].
//!
//! ## Quantized layouts (`Q8`, `Q4`, `Q4G16`)
//!
//! Rows are padded to `n_pad = ⌈n / 8⌉ · 8` columns and packed `EPW` values per word (4 for
//! `Q8`, 8 for `Q4`), lowest bits first, so column `c` of row `r` is field `c % EPW` of word
//! `r · n_pad / EPW + c / EPW`. The `k · n_pad / EPW` data words are followed by the scales:
//! one f16 per group of `G` consecutive rows and per column, `[⌈k / G⌉, n_pad]`, packed two
//! per word. Element `(r, c)` is `scale[r / G, c] · q`, with `q` a signed integer in
//! `-127..=127` (`Q8`) or `-8..=7` (`Q4`, `Q4G16`). `G` is [`WeightFormat::group`]:
//! [`QUANT_GROUP`] (32), or 16 for `Q4G16`.
//!
//! Groups run along `k`, the dimension the kernels reduce over, so a column's scale changes
//! only every `G` rows. A matrix's offset is the word index where it starts, and the scales
//! are found from that offset and the matrix's shape.

use half::f16;
use rayon::prelude::*;

/// Rows (inputs) that share one quantization scale per column, in every quantized format but
/// [`WeightFormat::Q4G16`].
pub const QUANT_GROUP: usize = 32;

/// The largest group of any format (sizes the encoder's scratch arrays).
const MAX_GROUP: usize = QUANT_GROUP;

/// How a weight matrix is stored on the device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WeightFormat {
    /// 32-bit floats: exact.
    #[default]
    F32,
    /// IEEE half precision, two per word.
    F16,
    /// 8-bit integers with an f16 scale per [`QUANT_GROUP`] rows and column (8.5 bits per
    /// weight).
    Q8,
    /// 4-bit integers with an f16 scale per [`QUANT_GROUP`] rows and column (4.5 bits per
    /// weight).
    Q4,
    /// 4-bit integers with an f16 scale per 16 rows and column (5 bits per weight): twice
    /// the scales of `Q4`, for 11% more memory and a smaller error.
    Q4G16,
}

impl WeightFormat {
    /// Every format, in [`WeightFormat::index`] order.
    pub const ALL: [WeightFormat; 5] =
        [WeightFormat::F32, WeightFormat::F16, WeightFormat::Q8, WeightFormat::Q4, WeightFormat::Q4G16];

    /// Position in [`WeightFormat::ALL`].
    pub fn index(self) -> usize {
        self as usize
    }

    /// Short lower-case name (`f32`, `f16`, `q8`, `q4`, `q4g16`).
    pub fn name(self) -> &'static str {
        match self {
            WeightFormat::F32 => "f32",
            WeightFormat::F16 => "f16",
            WeightFormat::Q8 => "q8",
            WeightFormat::Q4 => "q4",
            WeightFormat::Q4G16 => "q4g16",
        }
    }

    /// Whether the format stores integers and scales.
    pub fn is_quantized(self) -> bool {
        !matches!(self, WeightFormat::F32 | WeightFormat::F16)
    }

    /// Rows (inputs) that share one scale per column in a quantized format.
    pub fn group(self) -> usize {
        match self {
            WeightFormat::Q8 | WeightFormat::Q4 => QUANT_GROUP,
            WeightFormat::Q4G16 => 16,
            _ => unreachable!("only quantized formats have scale groups"),
        }
    }

    /// Values per word in a quantized format.
    fn per_word(self) -> usize {
        match self {
            WeightFormat::Q8 => 4,
            WeightFormat::Q4 | WeightFormat::Q4G16 => 8,
            _ => unreachable!("only quantized formats pack integers"),
        }
    }

    /// Words a `[k, n]` matrix occupies.
    pub fn words(self, k: usize, n: usize) -> usize {
        match self {
            WeightFormat::F32 => k * n,
            WeightFormat::F16 => (k * n).div_ceil(2),
            _ => {
                let n_pad = n.next_multiple_of(8);
                k * n_pad / self.per_word() + k.div_ceil(self.group()) * n_pad / 2
            }
        }
    }

    /// Appends the row-major `[k, n]` matrix `data` to `out` and returns its offset as the
    /// kernels expect it: in elements for `F32` and `F16` (halves), in words for the
    /// quantized formats. `F16` matrices start on a word boundary, so their offsets are even.
    pub fn encode(self, data: &[f32], k: usize, n: usize, out: &mut Vec<u32>) -> usize {
        assert_eq!(data.len(), k * n, "matrix data does not match its shape");
        let start = out.len();
        match self {
            WeightFormat::F32 => out.extend(data.iter().map(|v| v.to_bits())),
            WeightFormat::F16 => out.extend(data.chunks(2).map(|pair| {
                let lo = f16::from_f32(pair[0]).to_bits() as u32;
                let hi = pair.get(1).map_or(0, |&v| f16::from_f32(v).to_bits() as u32);
                lo | (hi << 16)
            })),
            _ => encode_quantized(self, data, k, n, out),
        }
        debug_assert_eq!(out.len() - start, self.words(k, n));
        if self == WeightFormat::F16 {
            2 * start
        } else {
            start
        }
    }

    /// The `[k, n]` matrix stored at `offset` (as returned by [`WeightFormat::encode`]), as
    /// the kernels see it.
    pub fn decode(self, words: &[u32], offset: usize, k: usize, n: usize) -> Vec<f32> {
        match self {
            WeightFormat::F32 => words[offset..offset + k * n].iter().map(|&w| f32::from_bits(w)).collect(),
            WeightFormat::F16 => (offset..offset + k * n)
                .map(|i| f16::from_bits((words[i / 2] >> (16 * (i % 2))) as u16).to_f32())
                .collect(),
            _ => {
                let (epw, bits, group) = (self.per_word(), 32 / self.per_word(), self.group());
                let n_pad = n.next_multiple_of(8);
                let scales = offset + k * n_pad / epw;
                let mut v = Vec::with_capacity(k * n);
                for r in 0..k {
                    for c in 0..n {
                        let word = words[offset + r * n_pad / epw + c / epw];
                        let shift = (c % epw) * bits;
                        // Sign-extend the field, as WGSL's extractBits does on i32.
                        let q = ((word << (32 - bits - shift)) as i32) >> (32 - bits);
                        let s = words[scales + (r / group) * n_pad / 2 + c / 2] >> (16 * (c % 2));
                        v.push(f16::from_bits(s as u16).to_f32() * q as f32);
                    }
                }
                v
            }
        }
    }
}

/// Quantizes one matrix (see the module docs for the layout).
fn encode_quantized(format: WeightFormat, data: &[f32], k: usize, n: usize, out: &mut Vec<u32>) {
    let (epw, bits, group) = (format.per_word(), 32 / format.per_word(), format.group());
    let mask = (1u32 << bits) - 1;
    let n_pad = n.next_multiple_of(8);
    let row_words = n_pad / epw;
    let groups = k.div_ceil(group);
    let data_start = out.len();
    out.resize(data_start + k * row_words, 0);
    let mut scales = vec![0u16; groups * n_pad];
    // Groups of rows are independent: each owns its rows' words and its row of scales.
    let blocks = out[data_start..].par_chunks_mut(group * row_words.max(1));
    blocks.zip(scales.par_chunks_mut(n_pad.max(1))).enumerate().for_each(|(g, (words, scales))| {
        let rows = g * group..((g + 1) * group).min(k);
        // Columns are gathered a block at a time, reading the rows contiguously.
        const BLOCK: usize = 64;
        let mut block = [[0.0f32; MAX_GROUP]; BLOCK];
        let mut q = [0i32; MAX_GROUP];
        for c in 0..n {
            if c % BLOCK == 0 {
                for (i, r) in rows.clone().enumerate() {
                    for (cb, &v) in data[r * n + c..r * n + n.min(c + BLOCK)].iter().enumerate() {
                        block[cb][i] = v;
                    }
                }
            }
            let col = &block[c % BLOCK][..rows.len()];
            let scale = match format {
                WeightFormat::Q8 => quantize_q8(col, &mut q),
                _ => quantize_q4(col, &mut q),
            };
            scales[c] = scale.to_bits();
            for (i, &qi) in q[..rows.len()].iter().enumerate() {
                words[i * row_words + c / epw] |= ((qi as u32) & mask) << ((c % epw) * bits);
            }
        }
    });
    out.extend(scales.chunks(2).map(|p| p[0] as u32 | (p[1] as u32) << 16));
}

/// `x` clamped to `[lo, hi]` and rounded to the nearest integer (ties to even). Adding and
/// subtracting 1.5 · 2²³ rounds in two instructions; `f32::round` is a library call on
/// baseline x86-64 and made 4-bit encoding several times slower.
fn round_clamped(x: f32, lo: f32, hi: f32) -> i32 {
    const MAGIC: f32 = 12_582_912.0;
    let y = x.clamp(lo, hi);
    ((y + MAGIC) - MAGIC) as i32
}

/// Symmetric 8-bit: `scale = max |x| / 127`.
fn quantize_q8(x: &[f32], q: &mut [i32]) -> f16 {
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = f16::from_f32(amax / 127.0);
    let s = scale.to_f32();
    for (qi, &v) in q.iter_mut().zip(x) {
        *qi = if s > 0.0 { round_clamped(v / s, -127.0, 127.0) } else { 0 };
    }
    scale
}

/// 4-bit over `-8..=7`. The value of largest magnitude maps to -8 (using the extra negative
/// level), then a few nearby scales are refined by least squares and the one with the
/// smallest squared error is kept, as llama.cpp's `make_qx_quants` does.
fn quantize_q4(x: &[f32], q: &mut [i32]) -> f16 {
    let max = x.iter().fold(0.0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
    if max == 0.0 {
        q[..x.len()].fill(0);
        return f16::ZERO;
    }
    let assign = |inv: f32, q: &mut [i32]| {
        for (qi, &v) in q.iter_mut().zip(x) {
            *qi = round_clamped(v * inv, -8.0, 7.0);
        }
    };
    let mut best = (f32::INFINITY, f16::ZERO);
    let mut trial = [0i32; MAX_GROUP];
    for step in -4..=4 {
        // Scales around max / -8 (step 0 is the plain rounding scheme).
        let inv = (-8.0 + 0.25 * step as f32) / max;
        assign(inv, &mut trial);
        let (sxq, sqq) =
            x.iter().zip(&trial).fold((0.0f32, 0.0f32), |(a, b), (&v, &qi)| (a + v * qi as f32, b + (qi * qi) as f32));
        if sqq == 0.0 {
            continue;
        }
        // Least-squares scale for these integers, as stored (f16). The squared error is
        // Σx² − 2sΣxq + s²Σq²; Σx² is the same for every candidate, so it is left out.
        let scale = f16::from_f32(sxq / sqq);
        let s = scale.to_f32();
        let e = s * (s * sqq - 2.0 * sxq);
        if s != 0.0 && e < best.0 {
            best = (e, scale);
        }
    }
    // Requantizing with the chosen scale can only lower the error further.
    let s = best.1.to_f32();
    if s == 0.0 {
        q[..x.len()].fill(0);
    } else {
        assign(1.0 / s, q);
    }
    best.1
}

/// WGSL for `load_w(base, r, c, n, k) -> f32` (element `(r, c)` of the `[k, n]` matrix at
/// `base`) and `load_w2(base, r, c, n, k) -> vec2<f32>` (elements `c` and `c + 1`, `c` even)
/// reading the `u32` (or `f32` for [`WeightFormat::F32`]) array `array`.
///
/// For `F32` and `F16` the element index is `index`, an expression over `base`, `r`, `c`
/// and `n` (the tiled matmul passes its strides here); quantized formats need the plain
/// row-major layout of [`WeightFormat::encode`].
pub(crate) fn loaders(format: WeightFormat, array: &str, index: &str) -> String {
    match format {
        WeightFormat::F32 => format!(
            "fn load_w(base: u32, r: u32, c: u32, n: u32, k: u32) -> f32 {{ return {array}[{index}]; }}\n\
             fn load_w2(base: u32, r: u32, c: u32, n: u32, k: u32) -> vec2<f32> {{\n\
             \x20   return vec2<f32>(load_w(base, r, c, n, k), load_w(base, r, c + 1u, n, k));\n}}\n"
        ),
        WeightFormat::F16 => format!(
            "fn load_w(base: u32, r: u32, c: u32, n: u32, k: u32) -> f32 {{\n\
             \x20   let i = {index};\n    return unpack2x16float({array}[i >> 1u])[i & 1u];\n}}\n\
             fn load_w2(base: u32, r: u32, c: u32, n: u32, k: u32) -> vec2<f32> {{\n\
             \x20   let i = {index};\n    return unpack2x16float({array}[i >> 1u]);\n}}\n"
        ),
        _ => {
            let (epw, bits, group) = (format.per_word(), 32 / format.per_word(), format.group());
            format!(
                "fn q_word(base: u32, r: u32, c: u32, n: u32) -> i32 {{\n\
                 \x20   let n_pad = (n + 7u) & ~7u;\n\
                 \x20   return bitcast<i32>({array}[base + r * (n_pad / {epw}u) + c / {epw}u]);\n}}\n\
                 fn q_scales(base: u32, r: u32, c: u32, n: u32, k: u32) -> vec2<f32> {{\n\
                 \x20   let n_pad = (n + 7u) & ~7u;\n\
                 \x20   let s = base + k * (n_pad / {epw}u) + (r / {group}u) * (n_pad / 2u) + c / 2u;\n\
                 \x20   return unpack2x16float({array}[s]);\n}}\n\
                 fn load_w(base: u32, r: u32, c: u32, n: u32, k: u32) -> f32 {{\n\
                 \x20   let q = extractBits(q_word(base, r, c, n), (c % {epw}u) * {bits}u, {bits}u);\n\
                 \x20   return f32(q) * q_scales(base, r, c, n, k)[c & 1u];\n}}\n\
                 fn load_w2(base: u32, r: u32, c: u32, n: u32, k: u32) -> vec2<f32> {{\n\
                 \x20   let w = q_word(base, r, c, n);\n\
                 \x20   let sh = (c % {epw}u) * {bits}u;\n\
                 \x20   let q = vec2<f32>(f32(extractBits(w, sh, {bits}u)), f32(extractBits(w, sh + {bits}u, {bits}u)));\n\
                 \x20   return q * q_scales(base, r, c, n, k);\n}}\n"
            )
        }
    }
}

/// WGSL for reading 8 adjacent columns of one row at once, for kernels where each thread
/// owns 8 output columns (one 4-bit word, two 8-bit words): `W8` holds the 8 values,
/// `w8_raw(base, r, c0, n)` the stored values of row `r`, columns `c0..c0 + 8` (`c0` a
/// multiple of 8), and `w8_scale(base, g, c0, n, k)` their scales in group `g` (rows
/// `g · W_GROUP..`; all ones for float formats). `w8_fast(c0, n)` says whether the packed
/// read is valid at `c0`; otherwise the kernel falls back to `load_w` per column. Quantized
/// rows are padded to a multiple of 8, so their reads are always valid.
fn loaders8(format: WeightFormat, array: &str) -> String {
    // Float formats have no groups; any constant works, as their scales are all ones.
    let group = if format.is_quantized() { format.group() } else { QUANT_GROUP };
    let common = format!("struct W8 {{ lo: vec4<f32>, hi: vec4<f32> }}\nconst W_GROUP: u32 = {group}u;\n");
    let ones = "fn w8_scale(base: u32, g: u32, c0: u32, n: u32, k: u32) -> W8 { return W8(vec4<f32>(1.0), vec4<f32>(1.0)); }\n";
    let specific = match format {
        WeightFormat::F32 => format!(
            "fn w8_fast(c0: u32, n: u32) -> bool {{ return c0 + 8u <= n; }}\n\
             fn w8_raw(base: u32, r: u32, c0: u32, n: u32) -> W8 {{\n\
             \x20   let i = base + r * n + c0;\n\
             \x20   return W8(vec4<f32>({array}[i], {array}[i + 1u], {array}[i + 2u], {array}[i + 3u]),\n\
             \x20             vec4<f32>({array}[i + 4u], {array}[i + 5u], {array}[i + 6u], {array}[i + 7u]));\n}}\n{ones}"
        ),
        WeightFormat::F16 => format!(
            "fn w8_fast(c0: u32, n: u32) -> bool {{ return c0 + 8u <= n && (n & 1u) == 0u; }}\n\
             fn w8_raw(base: u32, r: u32, c0: u32, n: u32) -> W8 {{\n\
             \x20   let w = (base + r * n + c0) >> 1u;\n\
             \x20   return W8(vec4<f32>(unpack2x16float({array}[w]), unpack2x16float({array}[w + 1u])),\n\
             \x20             vec4<f32>(unpack2x16float({array}[w + 2u]), unpack2x16float({array}[w + 3u])));\n}}\n{ones}"
        ),
        _ => {
            let raw = if format == WeightFormat::Q8 {
                "    let w0 = vec4<i32>(bitcast<i32>(ARR[i]));\n\
                 \x20   let w1 = vec4<i32>(bitcast<i32>(ARR[i + 1u]));\n\
                 \x20   let up = vec4<u32>(24u, 16u, 8u, 0u);\n\
                 \x20   return W8(vec4<f32>((w0 << up) >> vec4<u32>(24u)), vec4<f32>((w1 << up) >> vec4<u32>(24u)));\n"
            } else {
                "    let w = vec4<i32>(bitcast<i32>(ARR[i]));\n\
                 \x20   return W8(vec4<f32>((w << vec4<u32>(28u, 24u, 20u, 16u)) >> vec4<u32>(28u)),\n\
                 \x20             vec4<f32>((w << vec4<u32>(12u, 8u, 4u, 0u)) >> vec4<u32>(28u)));\n"
            }
            .replace("ARR", array);
            let epw = format.per_word();
            format!(
                "fn w8_fast(c0: u32, n: u32) -> bool {{ return true; }}\n\
                 fn w8_raw(base: u32, r: u32, c0: u32, n: u32) -> W8 {{\n\
                 \x20   let i = base + r * (((n + 7u) & ~7u) / {epw}u) + c0 / {epw}u;\n{raw}}}\n\
                 fn w8_scale(base: u32, g: u32, c0: u32, n: u32, k: u32) -> W8 {{\n\
                 \x20   let n_pad = (n + 7u) & ~7u;\n\
                 \x20   let s = base + k * (n_pad / {epw}u) + g * (n_pad / 2u) + c0 / 2u;\n\
                 \x20   return W8(vec4<f32>(unpack2x16float({array}[s]), unpack2x16float({array}[s + 1u])),\n\
                 \x20             vec4<f32>(unpack2x16float({array}[s + 2u]), unpack2x16float({array}[s + 3u])));\n}}\n"
            )
        }
    };
    common + &specific
}

/// `source` with the weight array's element type switched to `u32` for packed formats (on
/// the line marked `// FERRUM_W_BINDING`) and the loaders inserted at `// FERRUM_W_LOADERS`.
pub(crate) fn specialize(source: &str, format: WeightFormat, array: &str, index: &str) -> String {
    let binding = source
        .lines()
        .find(|l| l.contains("// FERRUM_W_BINDING"))
        .expect("weight shader without a FERRUM_W_BINDING line");
    let packed = binding.replace("array<f32>", "array<u32>");
    assert!(format == WeightFormat::F32 || packed != binding, "FERRUM_W_BINDING line has no array<f32>");
    let code = loaders(format, array, index) + &loaders8(format, array);
    let out = source.replace("// FERRUM_W_LOADERS", &code);
    if format == WeightFormat::F32 {
        out
    } else {
        out.replace(binding, &packed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn rms(v: &[f32]) -> f32 {
        (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt()
    }

    #[test]
    fn formats_round_trip_within_their_precision() {
        // Ragged shapes: a partial last group and columns that are not a multiple of 8.
        for &(k, n) in &[(1, 1), (37, 13), (64, 96), (70, 33)] {
            let data = pseudo(k * n, (k * 31 + n) as u32);
            for (format, tol) in [
                (WeightFormat::F32, 0.0),
                (WeightFormat::F16, 1e-3),
                (WeightFormat::Q8, 0.01),
                (WeightFormat::Q4, 0.15),
                (WeightFormat::Q4G16, 0.14),
            ] {
                let mut words = vec![7u32; 3]; // a non-zero prefix: offsets must be honoured
                let off = format.encode(&data, k, n, &mut words);
                assert_eq!(words.len() - 3, format.words(k, n), "{format:?} {k}x{n}");
                let got = format.decode(&words, off, k, n);
                let diff: Vec<f32> = got.iter().zip(&data).map(|(a, b)| a - b).collect();
                let err = rms(&diff) / rms(&data);
                assert!(err <= tol, "{format:?} {k}x{n}: relative RMS error {err}");
            }
        }
    }

    #[test]
    fn quantizers_use_the_full_integer_range() {
        let x: Vec<f32> = (0..QUANT_GROUP).map(|i| i as f32 - 12.0).collect();
        let mut q = [0i32; QUANT_GROUP];
        let s = quantize_q8(&x, &mut q).to_f32();
        assert_eq!(q.iter().map(|v| v.abs()).max(), Some(127));
        assert!(x.iter().zip(&q).all(|(&v, &qi)| (v - s * qi as f32).abs() <= 0.5 * s + 1e-3));
        quantize_q4(&x, &mut q);
        assert!(q.iter().all(|v| (-8..=7).contains(v)));
        assert!(q.contains(&7) || q.contains(&-8));
        // All-zero groups stay exactly zero.
        assert_eq!(quantize_q4(&[0.0; 5], &mut q), f16::ZERO);
        assert_eq!(quantize_q8(&[0.0; 5], &mut q), f16::ZERO);
    }

    /// Relative RMS error of `format` on `data` as a `[k, n]` matrix.
    fn round_trip_error(format: WeightFormat, data: &[f32], k: usize, n: usize) -> f32 {
        let mut words = Vec::new();
        let off = format.encode(data, k, n, &mut words);
        let diff: Vec<f32> = format.decode(&words, off, k, n).iter().zip(data).map(|(a, b)| a - b).collect();
        rms(&diff) / rms(data)
    }

    #[test]
    fn smaller_groups_cost_memory_and_lower_the_error() {
        let (k, n) = (256, 64);
        // Rows of very different magnitudes, as in real weights: a scale shared by fewer rows
        // fits them better.
        let data: Vec<f32> =
            pseudo(k * n, 5).iter().enumerate().map(|(i, v)| v * (1.0 + ((i / n) % 7) as f32 * 0.5)).collect();
        let (q4, q4g16) =
            (round_trip_error(WeightFormat::Q4, &data, k, n), round_trip_error(WeightFormat::Q4G16, &data, k, n));
        assert!(q4g16 < q4 * 0.95, "q4g16 {q4g16} vs q4 {q4}");
        // 4 + 1 bits per weight against 4 + 0.5.
        assert_eq!(WeightFormat::Q4G16.words(k, n) * 9, WeightFormat::Q4.words(k, n) * 10);
    }

    #[test]
    fn q4_least_squares_beats_plain_rounding() {
        let data = pseudo(QUANT_GROUP * 400, 9);
        let mut q = [0i32; QUANT_GROUP];
        let (mut searched, mut plain) = (0.0f32, 0.0f32);
        for x in data.chunks(QUANT_GROUP) {
            let s = quantize_q4(x, &mut q).to_f32();
            searched += x.iter().zip(&q).map(|(&v, &qi)| (v - s * qi as f32).powi(2)).sum::<f32>();
            let max = x.iter().fold(0.0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
            let s = f16::from_f32(max / -8.0).to_f32();
            plain += x.iter().map(|&v| (v - s * (v / s).round().clamp(-8.0, 7.0)).powi(2)).sum::<f32>();
        }
        assert!(searched < plain * 0.95, "search {searched} vs plain {plain}");
    }
}

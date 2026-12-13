//! KV-cache formats on the GPU: the row layout of each, and the WGSL that reads and writes
//! it, spliced into the attention shaders.

/// How the GPU's KV-cache stores keys and values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum KvFormat {
    /// 32-bit floats: exact.
    #[default]
    F32,
    /// Half precision, two values per word: half the memory.
    F16,
    /// GGML's `Q8_0`: 8-bit integers, 32 sharing an f16 scale (1.06 bytes per value).
    Q8,
}

impl KvFormat {
    /// Every format, in [`KvFormat::index`] order.
    pub const ALL: [KvFormat; 3] = [KvFormat::F32, KvFormat::F16, KvFormat::Q8];

    /// Position in [`KvFormat::ALL`].
    pub fn index(self) -> usize {
        self as usize
    }

    /// Short lower-case name (`f32`, `f16`, `q8`).
    pub fn name(self) -> &'static str {
        match self {
            KvFormat::F32 => "f32",
            KvFormat::F16 => "f16",
            KvFormat::Q8 => "q8",
        }
    }

    /// Whether rows of `kv_dim` values can be stored: f16 pairs values and q8 blocks them.
    pub fn supports(self, kv_dim: usize) -> bool {
        match self {
            KvFormat::F32 => true,
            KvFormat::F16 => kv_dim.is_multiple_of(2),
            KvFormat::Q8 => kv_dim.is_multiple_of(32),
        }
    }

    /// 32-bit words per cached row of `kv_dim` values.
    pub fn row_words(self, kv_dim: usize) -> usize {
        match self {
            KvFormat::F32 => kv_dim,
            KvFormat::F16 => kv_dim / 2,
            KvFormat::Q8 => kv_dim / 4 + kv_dim.div_ceil(64),
        }
    }

    /// Values [`kv_store`](crate::KernelSink::kv_store) writes per invocation.
    pub(crate) fn units(self, kv_dim: usize) -> usize {
        match self {
            KvFormat::F32 => kv_dim,
            KvFormat::F16 => kv_dim / 2,
            KvFormat::Q8 => kv_dim.div_ceil(64),
        }
    }

    /// Decodes one cached row (`row_words` words) back to `kv_dim` floats, as the kernels
    /// read it.
    pub fn decode_row(self, words: &[u32], kv_dim: usize) -> Vec<f32> {
        let half = |w: u32, hi: bool| half::f16::from_bits(if hi { (w >> 16) as u16 } else { w as u16 }).to_f32();
        match self {
            KvFormat::F32 => words[..kv_dim].iter().map(|&w| f32::from_bits(w)).collect(),
            KvFormat::F16 => (0..kv_dim).map(|e| half(words[e / 2], e % 2 == 1)).collect(),
            KvFormat::Q8 => (0..kv_dim)
                .map(|e| {
                    let q = (words[e / 4] >> ((e % 4) * 8)) as u8 as i8;
                    q as f32 * half(words[kv_dim / 4 + e / 64], (e / 32) % 2 == 1)
                })
                .collect(),
        }
    }
}

/// `load_k`/`load_v` for `format`: value `e` of the row starting at word `row`.
fn loaders(format: KvFormat) -> String {
    let body = match format {
        KvFormat::F32 => "return bitcast<f32>(BUF[row + e]);",
        KvFormat::F16 => "return unpack2x16float(BUF[row + (e >> 1u)])[e & 1u];",
        KvFormat::Q8 => {
            "let q = extractBits(bitcast<i32>(BUF[row + (e >> 2u)]), (e & 3u) * 8u, 8u);
    let d = unpack2x16float(BUF[row + kvd / 4u + (e >> 6u)])[(e >> 5u) & 1u];
    return f32(q) * d;"
        }
    };
    let f = format!("fn load_NAME(row: u32, e: u32, kvd: u32) -> f32 {{\n    {body}\n}}\n");
    f.replace("NAME", "k").replace("BUF", "at_k") + &f.replace("NAME", "v").replace("BUF", "at_v")
}

/// `load4_k`/`load4_v` for `format`: values `e..e + 4` of the row starting at word `row`, for
/// `e` a multiple of 4 (one q8 word, two f16 words).
fn loaders4(format: KvFormat) -> String {
    let body = match format {
        KvFormat::F32 => {
            "let i = row + e;
    return bitcast<vec4<f32>>(vec4<u32>(BUF[i], BUF[i + 1u], BUF[i + 2u], BUF[i + 3u]));"
        }
        KvFormat::F16 => {
            "let i = row + (e >> 1u);
    return vec4<f32>(unpack2x16float(BUF[i]), unpack2x16float(BUF[i + 1u]));"
        }
        KvFormat::Q8 => {
            "let w = vec4<i32>(bitcast<i32>(BUF[row + (e >> 2u)]));
    let q = (w << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u);
    let d = unpack2x16float(BUF[row + kvd / 4u + (e >> 6u)])[(e >> 5u) & 1u];
    return vec4<f32>(q) * d;"
        }
    };
    let f = format!("fn load4_NAME(row: u32, e: u32, kvd: u32) -> vec4<f32> {{\n    {body}\n}}\n");
    f.replace("NAME", "k").replace("BUF", "at_k") + &f.replace("NAME", "v").replace("BUF", "at_v")
}

/// `store_k`/`store_v` for `format`: writes unit `u` of the f32 row at `src` into the cache
/// row at word `dst`.
fn storers(format: KvFormat) -> String {
    let body = match format {
        KvFormat::F32 => "DST[dst + u] = bitcast<u32>(SRC[src + u]);",
        KvFormat::F16 => "DST[dst + u] = pack2x16float(vec2<f32>(SRC[src + 2u * u], SRC[src + 2u * u + 1u]));",
        // Two blocks share a scale word, so one invocation writes both: d = max|x| / 127 as
        // the f16 the reader will see, bumped up one f16 step if rounding (whose mode WGSL
        // leaves to the device, and which is coarse for subnormal scales) took it below
        // max/127, which would clamp the largest value.
        KvFormat::Q8 => {
            "var scales = vec2<f32>(0.0, 0.0);
    for (var j = 0u; j < 2u; j++) {
        let b = 2u * u + j;
        if (b * 32u < kvd) {
            var m = 0.0;
            for (var i = 0u; i < 32u; i++) {
                m = max(m, abs(SRC[src + b * 32u + i]));
            }
            var bits = pack2x16float(vec2<f32>(m / 127.0, 0.0)) & 0xffffu;
            if (unpack2x16float(bits).x * 127.0 < m) {
                bits += 1u;
            }
            let d = unpack2x16float(bits).x;
            let inv = select(0.0, 1.0 / d, d > 0.0);
            for (var w = 0u; w < 8u; w++) {
                var word = 0u;
                for (var k = 0u; k < 4u; k++) {
                    let q = i32(clamp(round(SRC[src + b * 32u + w * 4u + k] * inv), -127.0, 127.0));
                    word |= (bitcast<u32>(q) & 0xffu) << (k * 8u);
                }
                DST[dst + b * 8u + w] = word;
            }
            scales[j] = d;
        }
    }
    DST[dst + kvd / 4u + u] = pack2x16float(scales);"
        }
    };
    let f = format!("fn store_NAME(src: u32, dst: u32, u: u32, kvd: u32) {{\n    {body}\n}}\n");
    f.replace("NAME", "k").replace("SRC", "ks_k").replace("DST", "ks_kc")
        + &f.replace("NAME", "v").replace("SRC", "ks_v").replace("DST", "ks_vc")
}

/// The attention and `kv_store` shader for `format`, after the reduction prelude.
pub(crate) fn shader_source(format: KvFormat, prelude: &str) -> String {
    let src = include_str!("shaders/attention.wgsl")
        .replace("//{{LOADERS}}", &loaders(format))
        .replace("//{{STORERS}}", &storers(format));
    format!("{prelude}{src}")
}

/// The shader of attention for passes of several tokens, for `format`.
pub(crate) fn tile_shader_source(format: KvFormat) -> String {
    include_str!("shaders/attention_tile.wgsl").replace("//{{LOADERS}}", &loaders4(format))
}

/// The shader of attention for single tokens with narrow heads, for `format`.
pub(crate) fn decode_shader_source(format: KvFormat) -> String {
    include_str!("shaders/attention_decode.wgsl").replace("//{{LOADERS}}", &loaders4(format))
}

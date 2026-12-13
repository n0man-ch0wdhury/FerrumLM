//! # ferrum-infer
//!
//! KV-cached inference for `FerrumForCausalLM`:
//! * [`KvCache`]: static per-layer K/V buffers `[max_seq_len, n_kv_heads, d_head]`.
//! * [`Sampler`]: temperature → top-k → top-p → multinomial, allocation-free per call.
//! * [`InferenceEngine`]: prefill / decode split, on the GPU when one can be used
//!   (device-resident weights and KV-cache) and on the CPU otherwise.
//! * [`chat`]: chat templates (ChatML, Llama 3) for instruction-tuned models.
//!
//! See `docs/06-inference-kv-cache.md`.

pub mod chat;
mod cpu_quant;
pub mod speculative;

use ferrum_model::{
    attend_contiguous, AttnShape, FerrumForCausalLM, InferenceScratch, KvCacheStorage, ModelConfig, WeightSource,
};
use std::time::Instant;

use ferrum_gpu::{
    DecodeKernels, GpuBuffer, GpuContext, GpuError, GpuPlan, KernelSink, Kernels, MatmulDims, NormQkvRope, NormSwiglu,
    FUSED_DECODE_COLUMNS, MAX_ATTENTION_HEAD_DIM,
};
use ferrum_tensor::device::{self, with_device, Device};
use ferrum_tokenizer::ByteLevelBpeTokenizer;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

// ---------------------------------------------------------------------------------------------
// KV-cache
// ---------------------------------------------------------------------------------------------

enum KvStore {
    /// `[layer][T_max · H_kv·d_head]` floats, plus one row of attention scores.
    F32 { k: Vec<Vec<f32>>, v: Vec<Vec<f32>>, scores: Vec<f32> },
    /// A page pool sized for one sequence of `max_seq_len`, and that sequence.
    Q8 { pool: Box<ferrum_kv::PagedKvCache>, seq: ferrum_kv::SequenceCache },
}

/// The CPU engine's key/value cache. All memory is allocated once at construction.
pub struct KvCache {
    store: KvStore,
    /// Number of valid positions (the next write position).
    pos: usize,
    max_seq_len: usize,
    n_layers: usize,
    kv_dim: usize,
}

impl KvCache {
    /// An f32 cache: `2 · n_layers` buffers of `max_seq_len · n_kv_heads · d_head` floats.
    pub fn new(cfg: &ModelConfig) -> Self {
        Self::with_format(cfg, KvFormat::F32)
    }

    /// A cache in `format` (`F16` is kept as f32 on the CPU). `Q8` needs `H_kv·d_head` to be
    /// a multiple of 32.
    pub fn with_format(cfg: &ModelConfig, format: KvFormat) -> Self {
        let size = cfg.max_seq_len * cfg.kv_dim();
        let store = match format {
            KvFormat::F32 | KvFormat::F16 => KvStore::F32 {
                k: (0..cfg.n_layers).map(|_| vec![0.0; size]).collect(),
                v: (0..cfg.n_layers).map(|_| vec![0.0; size]).collect(),
                scores: vec![0.0; cfg.max_seq_len],
            },
            KvFormat::Q8 => KvStore::Q8 {
                pool: Box::new(ferrum_kv::PagedKvCache::new(
                    cfg.n_layers,
                    cfg.kv_dim(),
                    ferrum_kv::pages_for(cfg.max_seq_len),
                )),
                seq: ferrum_kv::SequenceCache::new(0, cfg.max_seq_len),
            },
        };
        Self { store, pos: 0, max_seq_len: cfg.max_seq_len, n_layers: cfg.n_layers, kv_dim: cfg.kv_dim() }
    }

    pub fn format(&self) -> KvFormat {
        match self.store {
            KvStore::F32 { .. } => KvFormat::F32,
            KvStore::Q8 { .. } => KvFormat::Q8,
        }
    }

    /// Number of cached positions.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Records that `n` more positions were written.
    pub fn advance(&mut self, n: usize) {
        assert!(self.pos + n <= self.max_seq_len, "KV-cache overflow");
        self.pos += n;
    }

    /// Forgets all cached positions (buffers are reused, not freed).
    pub fn reset(&mut self) {
        self.truncate(0);
    }

    /// Forgets positions `len..` (a rewind).
    pub fn truncate(&mut self, len: usize) {
        self.pos = self.pos.min(len);
        if let KvStore::Q8 { pool, seq } = &mut self.store {
            seq.truncate(len, pool.allocator());
        }
    }

    /// Maximum number of positions.
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Positions still available.
    pub fn remaining(&self) -> usize {
        self.max_seq_len - self.pos
    }

    /// Bytes of one position across every layer, keys and values.
    fn position_bytes(&self) -> usize {
        match self.format() {
            KvFormat::Q8 => ferrum_kv::PagedKvCache::page_bytes(self.n_layers, self.kv_dim) / ferrum_kv::PAGE_TOKENS,
            _ => 2 * self.n_layers * self.kv_dim * std::mem::size_of::<f32>(),
        }
    }

    /// Total bytes allocated: `2 · L · H_kv · d_head · T_max` values.
    pub fn memory_bytes(&self) -> usize {
        match &self.store {
            KvStore::F32 { k, v, .. } => k.iter().chain(v).map(|b| b.len() * std::mem::size_of::<f32>()).sum(),
            KvStore::Q8 { pool, .. } => pool.bytes(),
        }
    }

    /// Bytes holding valid positions.
    pub fn used_bytes(&self) -> usize {
        self.pos * self.position_bytes()
    }

    /// Cached key and value rows of `layer` at position `p` (`[n_kv_heads · d_head]` each,
    /// dequantized for `Q8`).
    pub fn read(&self, layer: usize, p: usize, k: &mut [f32], v: &mut [f32]) {
        let w = self.kv_dim;
        match &self.store {
            KvStore::F32 { k: kc, v: vc, .. } => {
                k.copy_from_slice(&kc[layer][p * w..(p + 1) * w]);
                v.copy_from_slice(&vc[layer][p * w..(p + 1) * w]);
            }
            KvStore::Q8 { pool, seq } => pool.read(seq, layer, p, k, v),
        }
    }
}

impl KvCacheStorage for KvCache {
    fn capacity(&self) -> usize {
        self.max_seq_len
    }

    fn store(&mut self, layer: usize, start_pos: usize, k: &[f32], v: &[f32]) {
        let w = self.kv_dim;
        let n = k.len() / w;
        match &mut self.store {
            KvStore::F32 { k: kc, v: vc, .. } => {
                kc[layer][start_pos * w..(start_pos + n) * w].copy_from_slice(k);
                vc[layer][start_pos * w..(start_pos + n) * w].copy_from_slice(v);
            }
            KvStore::Q8 { pool, seq } => {
                if layer == 0 {
                    // Overwriting from start_pos: drop anything after it, then take pages.
                    seq.truncate(start_pos, pool.allocator());
                    seq.reserve(start_pos + n, pool.allocator()).expect("the pool holds max_seq_len positions");
                }
                pool.sequence(seq).store(layer, start_pos, k, v);
            }
        }
    }

    fn attend(&mut self, layer: usize, q: &[f32], start_pos: usize, shape: AttnShape, out: &mut [f32]) {
        match &mut self.store {
            KvStore::F32 { k, v, scores } => attend_contiguous(&k[layer], &v[layer], q, start_pos, shape, scores, out),
            KvStore::Q8 { pool, seq } => pool.sequence(seq).attend(layer, q, start_pos, shape, out),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------------------------

/// Token sampler with seeded randomness and reusable buffers.
pub struct Sampler {
    /// Softmax temperature; `<= 1e-6` means greedy argmax.
    pub temperature: f32,
    /// Keep only the `top_k` most likely tokens (`0` disables).
    pub top_k: usize,
    /// Keep the smallest set with cumulative probability `>= top_p` (`>= 1` disables).
    pub top_p: f32,
    rng: StdRng,
    indices: Vec<u32>,
    probs: Vec<f32>,
}

impl Sampler {
    /// A uniform random number in `[0, 1)` from the sampler's generator.
    fn uniform(&mut self) -> f32 {
        self.rng.random()
    }

    /// Creates a sampler.
    pub fn new(temperature: f32, top_k: usize, top_p: f32, seed: u64) -> Self {
        Self { temperature, top_k, top_p, rng: StdRng::seed_from_u64(seed), indices: Vec::new(), probs: Vec::new() }
    }

    /// Greedy decoding.
    pub fn greedy() -> Self {
        Self::new(0.0, 0, 1.0, 0)
    }

    /// Sizes the internal buffers for a vocabulary (called once; sampling then never allocates).
    pub fn reserve(&mut self, vocab: usize) {
        if self.indices.len() < vocab {
            self.indices.resize(vocab, 0);
            self.probs.resize(vocab, 0.0);
        }
    }

    /// Draws one token id from `logits`.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        let n = logits.len();
        assert!(n > 0, "cannot sample from empty logits");
        if self.temperature <= 1e-6 {
            return argmax(logits);
        }
        let (kept, kept_mass) = self.candidates(logits);
        let (cand, probs) = (&self.indices[..kept], &self.probs[..kept]);
        let u = self.rng.random::<f32>() * kept_mass;
        let mut acc = 0.0;
        for j in 0..kept {
            acc += probs[j];
            if u < acc {
                return cand[j];
            }
        }
        cand[kept - 1]
    }

    /// The distribution that [`Self::sample`] draws from, as `(token, probability)` pairs of
    /// its candidates: everything on the most likely token if greedy.
    pub fn distribution(&mut self, logits: &[f32], out: &mut Vec<(u32, f32)>) {
        out.clear();
        if self.temperature <= 1e-6 {
            out.push((argmax(logits), 1.0));
            return;
        }
        let (kept, mass) = self.candidates(logits);
        out.extend(self.indices[..kept].iter().zip(&self.probs[..kept]).map(|(&i, &p)| (i, p / mass)));
    }

    /// Applies temperature, top-k and top-p. The first `.0` entries of `indices` and `probs`
    /// are then the candidates and their weights, which sum to `.1`.
    fn candidates(&mut self, logits: &[f32]) -> (usize, f32) {
        let n = logits.len();
        self.reserve(n);
        let idx = &mut self.indices[..n];
        for (i, slot) in idx.iter_mut().enumerate() {
            *slot = i as u32;
        }
        let by_logit_desc = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]);

        // Top-k: partition so the k largest come first (O(n) average, in place).
        let k = if self.top_k == 0 || self.top_k >= n { n } else { self.top_k };
        if k < n {
            idx.select_nth_unstable_by(k - 1, by_logit_desc);
        }
        let cand = &mut idx[..k];

        // Top-p needs candidates in descending order; sorting by logit == sorting by prob.
        let nucleus = self.top_p < 1.0;
        if nucleus {
            cand.sort_unstable_by(by_logit_desc);
        }

        // Temperature-scaled, max-shifted softmax over the candidates.
        let inv_t = 1.0 / self.temperature;
        let max = cand.iter().map(|&i| logits[i as usize]).fold(f32::NEG_INFINITY, f32::max);
        let probs = &mut self.probs[..k];
        let mut total = 0.0;
        for (p, &i) in probs.iter_mut().zip(cand.iter()) {
            *p = ((logits[i as usize] - max) * inv_t).exp();
            total += *p;
        }

        let mut kept = k;
        let mut kept_mass = total;
        if nucleus {
            let threshold = self.top_p.max(0.0) * total;
            let mut cum = 0.0;
            for (j, &p) in probs.iter().enumerate() {
                cum += p;
                if cum >= threshold {
                    kept = j + 1;
                    kept_mass = cum;
                    break;
                }
            }
        }
        (kept, kept_mass)
    }
}

// ---------------------------------------------------------------------------------------------
// GPU backend
// ---------------------------------------------------------------------------------------------

/// Format of the weight matrices the GPU backend keeps in device memory: the projections,
/// the output head and the embedding table, except that with 4-bit projections (`Q4`,
/// `Q4G16`) the head and table stay `Q8` (norms and RoPE tables stay f32, and arithmetic is
/// f32 throughout):
///
/// * `F32`: exact copies of the model's weights; logits match the CPU to ~1e-5.
/// * `F16`: half the memory and half the weight traffic per token, which bounds decode speed.
/// * `Q8`: 8-bit integers with a scale per 32 inputs (8.5 bits per weight).
/// * `Q4`: 4-bit integers with a scale per 32 inputs (4.5 bits per weight); the smallest and
///   fastest, at a measurable cost in accuracy.
/// * `Q4G16`: 4-bit integers with a scale per 16 inputs (5 bits per weight); about as fast
///   as `Q4`, with part of its accuracy loss recovered.
///
/// See `docs/07-gpu-backend.md` for measurements.
pub use ferrum_gpu::KvFormat;
pub use ferrum_gpu::WeightFormat as GpuWeights;
pub use ferrum_quant::QFormat as CpuWeights;

/// Format of the output head and the embedding table for projections in `format`. With
/// 4-bit projections (`Q4`, `Q4G16`) they stay 8-bit: it is one large matrix whose errors land directly on every logit, and
/// keeping it at 8 bits recovers much of the accuracy 4 bits lose (see `docs/07`).
fn head_format(format: GpuWeights) -> GpuWeights {
    if matches!(format, GpuWeights::Q4 | GpuWeights::Q4G16) {
        GpuWeights::Q8
    } else {
        format
    }
}

/// Element offsets of one layer's weights: norms in the f32 weight buffer, projections in
/// the projection buffer (in its [`GpuWeights`] format's units).
struct LayerOffsets {
    /// Which projection buffer holds this layer's matrices.
    proj: usize,
    attn_norm: usize,
    /// Concatenated Q, K and V biases (`[q_dim + 2 · kv_dim]`) in the f32 buffer, if any.
    qkv_bias: Option<usize>,
    wq: usize,
    wk: usize,
    wv: usize,
    wo: usize,
    ffn_norm: usize,
    w_gate: usize,
    w_up: usize,
    w_down: usize,
}

/// Device-resident activations sized for `cap` tokens per forward call.
struct GpuActivations {
    cap: usize,
    ids: GpuBuffer,
    x: GpuBuffer,
    xn: GpuBuffer,
    q: GpuBuffer,
    att: GpuBuffer,
    gate: GpuBuffer,
    up: GpuBuffer,
    /// New keys and values `[cap, H_kv·d_head]` in f32, before `kv_store` converts them
    /// into an f16 or q8 cache (an f32 cache takes them directly).
    k_new: GpuBuffer,
    v_new: GpuBuffer,
}

impl GpuActivations {
    fn new(ctx: &GpuContext, cfg: &ModelConfig, cap: usize) -> Result<Self, GpuError> {
        let (d, q, f, kv) = (cfg.d_model, cfg.q_dim(), cfg.ffn_dim, cfg.kv_dim());
        Ok(Self {
            cap,
            ids: ctx.zeros(cap, "ids")?,
            x: ctx.zeros(cap * d, "x")?,
            xn: ctx.zeros(cap * d, "xn")?,
            q: ctx.zeros(cap * q, "q")?,
            att: ctx.zeros(cap * q, "att")?,
            gate: ctx.zeros(cap * f, "gate")?,
            up: ctx.zeros(cap * f, "up")?,
            k_new: ctx.zeros(cap * kv, "k_new")?,
            v_new: ctx.zeros(cap * kv, "v_new")?,
        })
    }
}

/// The projection buffer's words, split into chunks of at most `max_words` (the largest
/// buffer the device can bind) at group boundaries: a group (one layer's matrices, the
/// embedding table, the output head) never straddles two chunks.
struct ProjChunks {
    done: Vec<Vec<u32>>,
    current: Vec<u32>,
    max_words: usize,
}

impl ProjChunks {
    fn new(max_words: usize) -> Self {
        Self { done: Vec::new(), current: Vec::new(), max_words }
    }

    /// Starts a group of `words` words, in a new chunk if the current one cannot take it,
    /// and returns the chunk's index. Offsets from encoding into [`Self::current`] are then
    /// relative to that chunk.
    fn start_group(&mut self, words: usize) -> usize {
        if !self.current.is_empty() && self.current.len() + words > self.max_words {
            self.done.push(std::mem::take(&mut self.current));
        }
        self.done.len()
    }

    fn current(&mut self) -> &mut Vec<u32> {
        &mut self.current
    }

    fn finish(mut self) -> Vec<Vec<u32>> {
        self.done.push(self.current);
        self.done
    }
}

/// Most tokens the GPU runs in one pass. A longer prompt runs as several passes over the
/// KV-cache, which bounds the activation buffers and keeps every dispatch below the device's
/// workgroup limit (65,535, or an FFN activation of 16.7M values) at any prompt length.
const GPU_PREFILL_CHUNK: usize = 512;

/// Passes of up to this many tokens keep their [`GpuPlan`] for the next pass of the same
/// shape: single-token decoding, and the short verification passes of speculative decoding.
const GPU_REPLAYED_TOKENS: usize = 17;

/// Runs the model's forward pass entirely on the GPU: weights, activations and the KV-cache
/// stay in device memory; only token ids go up and the last positions' logits come back.
struct GpuRunner {
    ctx: &'static GpuContext,
    cfg: ModelConfig,
    /// Norm weights and RoPE tables (always f32).
    weights: GpuBuffer,
    /// Projection matrices in `precision`; the output head and the transposed embedding
    /// table in [`head_format`]`(precision)`. Split at layer boundaries into buffers no
    /// larger than the device can bind (2 GiB on many GPUs), so a layer's matrices always
    /// share a buffer, as the fused decode kernels need.
    proj: Vec<GpuBuffer>,
    precision: GpuWeights,
    /// Whether single-token steps use the fused decode kernels (all widths even).
    fused_decode: bool,
    /// Buffer and offset of the `[d_model, V]` (transposed) embedding table in `proj`; the
    /// same as `lm_head` when the model's head is tied to its embeddings.
    embed: (usize, usize),
    norm: usize,
    lm_head: (usize, usize),
    cos: usize,
    sin: usize,
    layers: Vec<LayerOffsets>,
    /// `[L, T_max, row]` with rows of [`KvFormat::row_words`] words.
    k_cache: GpuBuffer,
    v_cache: GpuBuffer,
    kv_format: KvFormat,
    /// `[rows, V]`, grown to the most rows asked for so far.
    logits: GpuBuffer,
    act: GpuActivations,
    /// Plans by their token count and rows of logits.
    plans: Vec<((usize, usize), GpuPlan)>,
    /// Test hook: makes the next [`GpuRunner::forward`] fail as a device error would.
    #[cfg(test)]
    fail_next_forward: bool,
}

impl GpuRunner {
    /// Packs every weight (and the RoPE tables) into one buffer and allocates the cache,
    /// reading `source` one parameter at a time, so no f32 copy of the model is ever
    /// held on the host. The upload is a snapshot: later changes to the source are not seen.
    fn new(
        ctx: &'static GpuContext,
        source: &dyn WeightSource,
        precision: GpuWeights,
        kv: KvFormat,
    ) -> anyhow::Result<Self> {
        Self::with_buffer_limit(ctx, source, precision, kv, ctx.max_buffer_bytes() as usize)
    }

    /// [`Self::new`] with projection buffers of at most `max_bytes` (tests force splits).
    fn with_buffer_limit(
        ctx: &'static GpuContext,
        source: &dyn WeightSource,
        precision: GpuWeights,
        kv: KvFormat,
        max_bytes: usize,
    ) -> anyhow::Result<Self> {
        let cfg = source.config().clone();
        if cfg.d_head() > MAX_ATTENTION_HEAD_DIM {
            return Err(GpuError::TooLarge(format!("d_head {} > {MAX_ATTENTION_HEAD_DIM}", cfg.d_head())).into());
        }
        let (vocab, d) = (cfg.vocab_size, cfg.d_model);
        let mut packed: Vec<f32> = Vec::new();
        let mut proj = ProjChunks::new(max_bytes / 4);
        let push = |buf: &mut Vec<f32>, name: &str| -> anyhow::Result<usize> {
            let off = buf.len();
            buf.extend_from_slice(&source.read(name)?);
            Ok(off)
        };
        // Projections are `[in, out]` matrices, encoded straight into the device format.
        let push_proj = |buf: &mut Vec<u32>, name: &str, k: usize, n: usize| -> anyhow::Result<usize> {
            Ok(precision.encode(&source.read(name)?, k, n, buf))
        };
        let head_format = head_format(precision);
        // The embedding table is stored transposed, `[d, V]` like the output head, so each
        // token's embedding is a column whose quantization groups run along d.
        let embed = {
            let buf = proj.start_group(head_format.words(d, vocab));
            (buf, head_format.encode(&source.read_embedding_transposed()?, d, vocab, proj.current()))
        };
        let (qd, kvd, f) = (cfg.q_dim(), cfg.kv_dim(), cfg.ffn_dim);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let p = |n: &str| format!("model.layers.{l}.{n}");
            let attn_norm = push(&mut packed, &p("input_layernorm.weight"))?;
            let qkv_bias = if cfg.qkv_bias {
                let off = packed.len();
                for b in ["q_proj", "k_proj", "v_proj"] {
                    push(&mut packed, &p(&format!("self_attn.{b}.bias")))?;
                }
                Some(off)
            } else {
                None
            };
            let layer_words = [(d, qd), (d, kvd), (d, kvd), (qd, d), (d, f), (d, f), (f, d)]
                .iter()
                .map(|&(k, n)| precision.words(k, n))
                .sum();
            let buf = proj.start_group(layer_words);
            let proj = proj.current();
            layers.push(LayerOffsets {
                proj: buf,
                attn_norm,
                qkv_bias,
                wq: push_proj(proj, &p("self_attn.q_proj.weight"), d, qd)?,
                wk: push_proj(proj, &p("self_attn.k_proj.weight"), d, kvd)?,
                wv: push_proj(proj, &p("self_attn.v_proj.weight"), d, kvd)?,
                wo: push_proj(proj, &p("self_attn.o_proj.weight"), qd, d)?,
                ffn_norm: push(&mut packed, &p("post_attention_layernorm.weight"))?,
                w_gate: push_proj(proj, &p("mlp.gate_proj.weight"), d, f)?,
                w_up: push_proj(proj, &p("mlp.up_proj.weight"), d, f)?,
                w_down: push_proj(proj, &p("mlp.down_proj.weight"), f, d)?,
            });
        }
        let norm = push(&mut packed, "model.norm.weight")?;
        // A model with tied embeddings (most small pretrained ones) has an output head equal
        // to the transposed table: both then read the one copy already encoded.
        let lm_head = if source.tied_embeddings()? {
            embed
        } else {
            let buf = proj.start_group(head_format.words(d, vocab));
            (buf, head_format.encode(&source.read(ferrum_model::LM_HEAD)?, d, vocab, proj.current()))
        };
        let rope = ferrum_model::Rope::for_config(&cfg);
        let (cos_table, sin_table) = rope.tables();
        let cos = packed.len();
        packed.extend_from_slice(cos_table);
        let sin = packed.len();
        packed.extend_from_slice(sin_table);

        let proj = proj
            .finish()
            .iter()
            .enumerate()
            .map(|(i, words)| ctx.upload_u32(words, &format!("projections_{}_{i}", precision.name())))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            weights: ctx.upload(&packed, "weights")?,
            proj,
            precision,
            // The fused kernels read 8 columns at a time and rotate RoPE pairs. Every matrix has
            // an even size when d_model is even, so every f16 offset is even too.
            fused_decode: [cfg.q_dim(), cfg.kv_dim(), cfg.ffn_dim]
                .iter()
                .all(|v| v.is_multiple_of(FUSED_DECODE_COLUMNS))
                && cfg.d_head().is_multiple_of(2)
                && cfg.d_model.is_multiple_of(2),
            k_cache: ctx.zeros(0, "k_cache")?,
            v_cache: ctx.zeros(0, "v_cache")?,
            kv_format: kv,
            logits: ctx.zeros(cfg.vocab_size, "logits")?,
            act: GpuActivations::new(ctx, &cfg, 1)?,
            plans: Vec::new(),
            #[cfg(test)]
            fail_next_forward: false,
            ctx,
            embed,
            norm,
            lm_head,
            cos,
            sin,
            layers,
            cfg,
        }
        .with_kv_format(kv)?)
    }

    /// Allocates the KV-cache in `format`, dropping the old one first (its contents are lost).
    fn with_kv_format(mut self, format: KvFormat) -> Result<Self, GpuError> {
        let kvd = self.cfg.kv_dim();
        if !format.supports(kvd) {
            return Err(GpuError::TooLarge(format!("{} KV-cache rows of {kvd} values", format.name())));
        }
        let len = self.cfg.n_layers * self.cfg.max_seq_len * format.row_words(kvd);
        self.plans.clear(); // their bind groups would keep the old buffers alive
        self.k_cache = self.ctx.zeros(0, "k_cache")?;
        self.v_cache = self.ctx.zeros(0, "v_cache")?;
        self.k_cache = self.ctx.zeros(len, &format!("k_cache_{}", format.name()))?;
        self.v_cache = self.ctx.zeros(len, &format!("v_cache_{}", format.name()))?;
        self.kv_format = format;
        Ok(self)
    }

    fn kv_cache_bytes(&self) -> usize {
        (self.k_cache.bytes() + self.v_cache.bytes()) as usize
    }

    /// Records one forward pass over `n` tokens at `start_pos` into `sink`. With an f32
    /// cache, K and V are projected straight into their cache rows; otherwise into `k_new`
    /// and `v_new`, which `kv_store` then converts into the cache.
    /// Records the pass of `n` tokens at `start_pos..`, ending with the logits of the last
    /// `rows` of them.
    fn record<S: KernelSink + ?Sized>(
        &self,
        sink: &mut S,
        n: usize,
        rows: usize,
        start_pos: usize,
    ) -> Result<(), GpuError> {
        let c = &self.cfg;
        let (d, qd, kvd, f, t_max) = (c.d_model, c.q_dim(), c.kv_dim(), c.ffn_dim, c.max_seq_len);
        let kv = self.kv_format;
        let rw = kv.row_words(kvd);
        let (hq, hkv, dh, eps) = (c.n_q_heads, c.n_kv_heads, c.d_head(), c.norm_eps);
        let (w, a) = (&self.weights, &self.act);
        let mm = |m: usize, k: usize, n: usize| MatmulDims::single(m, k, n, false, false, false);
        let format = self.precision;
        // A single token (decode) takes the fused kernels: 4 dispatches per layer instead of 13.
        // They need even widths and offsets, which every preset has; see `GpuRunner::new`.
        let fused = n == 1 && self.fused_decode;
        // `out (+)= x[n, k] · W[k, m]` with W at element `w_off` of the projection buffer.
        let matmul =
            |sink: &mut S, k: usize, m: usize, x: &GpuBuffer, w: (&GpuBuffer, usize), out: (&GpuBuffer, usize), acc| {
                let dims = MatmulDims::single(n, k, m, false, false, acc);
                sink.matmul_weights(&dims, (x, 0), w, out, format)
            };
        let project = |sink: &mut S, k, m, x, w, out| matmul(sink, k, m, x, w, out, false);
        // Output projections add straight into the residual stream `x`.
        let residual = |sink: &mut S, k, m, x, w| matmul(sink, k, m, x, w, (&a.x, 0), true);

        let (eb, eo) = self.embed;
        sink.embed(&a.ids, (&self.proj[eb], eo), &a.x, n, d, c.vocab_size, head_format(format))?;
        for (l, o) in self.layers.iter().enumerate() {
            let pb = &self.proj[o.proj];
            let cache_off = l * t_max * rw;
            let row_off = cache_off + start_pos * rw;
            // Where this step's K and V rows go first.
            let (k_dst, v_dst, new_off) =
                if kv == KvFormat::F32 { (&self.k_cache, &self.v_cache, row_off) } else { (&a.k_new, &a.v_new, 0) };
            if fused {
                let shape = NormQkvRope {
                    d,
                    q_dim: qd,
                    kv_dim: kvd,
                    d_head: dh,
                    norm_off: o.attn_norm,
                    wq_off: o.wq,
                    wk_off: o.wk,
                    wv_off: o.wv,
                    eps,
                    k_row_off: new_off,
                    v_row_off: new_off,
                    cos_off: self.cos,
                    sin_off: self.sin,
                    pos: start_pos,
                    bias_off: o.qkv_bias,
                };
                sink.norm_qkv_rope(&a.x, w, pb, format, &a.q, k_dst, v_dst, &shape)?;
            } else {
                sink.rms_norm((&a.x, 0), (w, o.attn_norm), (&a.xn, 0), n, d, eps)?;
                project(sink, d, qd, &a.xn, (pb, o.wq), (&a.q, 0))?;
                project(sink, d, kvd, &a.xn, (pb, o.wk), (k_dst, new_off))?;
                project(sink, d, kvd, &a.xn, (pb, o.wv), (v_dst, new_off))?;
                if let Some(b) = o.qkv_bias {
                    sink.add_bias((&a.q, 0), (w, b), n, qd)?;
                    sink.add_bias((k_dst, new_off), (w, b + qd), n, kvd)?;
                    sink.add_bias((v_dst, new_off), (w, b + qd + kvd), n, kvd)?;
                }
                sink.rope((&a.q, 0), w, self.cos, self.sin, n, hq, dh, start_pos)?;
                sink.rope((k_dst, new_off), w, self.cos, self.sin, n, hkv, dh, start_pos)?;
            }
            if kv != KvFormat::F32 {
                sink.kv_store(&a.k_new, &a.v_new, &self.k_cache, &self.v_cache, row_off, n, kvd, kv)?;
            }
            sink.attention(
                &a.q,
                (&self.k_cache, cache_off),
                (&self.v_cache, cache_off),
                &a.att,
                n,
                start_pos,
                hq,
                hkv,
                dh,
                kv,
            )?;
            residual(sink, qd, d, &a.att, (pb, o.wo))?;
            if fused {
                let shape = NormSwiglu { d, ffn: f, norm_off: o.ffn_norm, w_gate_off: o.w_gate, w_up_off: o.w_up, eps };
                sink.norm_swiglu(&a.x, w, pb, format, &a.gate, &shape)?;
            } else {
                sink.rms_norm((&a.x, 0), (w, o.ffn_norm), (&a.xn, 0), n, d, eps)?;
                project(sink, d, f, &a.xn, (pb, o.w_gate), (&a.gate, 0))?;
                project(sink, d, f, &a.xn, (pb, o.w_up), (&a.up, 0))?;
                sink.silu_mul(&a.gate, &a.up, n * f)?;
            }
            residual(sink, f, d, &a.gate, (pb, o.w_down))?;
        }
        sink.rms_norm((&a.x, (n - rows) * d), (w, self.norm), (&a.xn, 0), rows, d, eps)?;
        sink.matmul_weights(
            &mm(rows, d, c.vocab_size),
            (&a.xn, 0),
            (&self.proj[self.lm_head.0], self.lm_head.1),
            (&self.logits, 0),
            head_format(format),
        )
    }

    /// Runs `tokens` at positions `start_pos..` and writes the logits of the last
    /// `logits_out.len() / V` of them. Short passes replay a cached [`GpuPlan`]; a prompt is
    /// recorded into one-off plans.
    fn forward(&mut self, tokens: &[u32], start_pos: usize, logits_out: &mut [f32]) -> Result<(), GpuError> {
        #[cfg(test)]
        if std::mem::take(&mut self.fail_next_forward) {
            return Err(GpuError::Device("injected test failure".into()));
        }
        let n = tokens.len();
        let rows = logits_out.len() / self.cfg.vocab_size;
        // The logits come from the last chunk alone.
        assert!(rows == 1 || n <= GPU_PREFILL_CHUNK, "{rows} rows of logits from a pass of {n} tokens");
        let pass = n.min(GPU_PREFILL_CHUNK);
        if pass > self.act.cap {
            self.act = GpuActivations::new(self.ctx, &self.cfg, pass)?;
            self.plans.clear(); // their bind groups reference the old buffers
        }
        if logits_out.len() > self.logits.len() {
            self.logits = self.ctx.zeros(logits_out.len(), "logits")?;
            self.plans.clear();
        }
        if n <= GPU_REPLAYED_TOKENS {
            self.ctx.write_u32(&self.act.ids, 0, tokens);
            let shape = (n, rows);
            let plan = match self.plans.iter().position(|(s, _)| *s == shape) {
                Some(i) => {
                    let mut plan = self.plans.swap_remove(i).1;
                    plan.update(self.ctx, |u| self.record(u, n, rows, start_pos))?;
                    plan
                }
                None => GpuPlan::build(self.ctx, |b| self.record(b, n, rows, start_pos))?,
            };
            plan.run(self.ctx);
            self.plans.push((shape, plan));
        } else {
            // One-off plans: a single compute pass and one parameter buffer per chunk. Each
            // chunk attends to the cache rows the earlier ones wrote.
            for (i, chunk) in tokens.chunks(GPU_PREFILL_CHUNK).enumerate() {
                self.ctx.write_u32(&self.act.ids, 0, chunk);
                let pos = start_pos + i * GPU_PREFILL_CHUNK;
                GpuPlan::build(self.ctx, |b| self.record(b, chunk.len(), rows, pos))?.run(self.ctx);
            }
        }
        self.ctx.read(&self.logits, 0, logits_out)
    }
}

// ---------------------------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------------------------

/// Where the engine's forward passes run.
enum Backend {
    /// Slice kernels with a host KV-cache (allocation-free decode).
    Cpu { cache: KvCache, scratch: Box<InferenceScratch> },
    /// Device-resident weights, activations and KV-cache.
    Gpu(Box<GpuRunner>),
    /// Block-quantized weights on the CPU, with no host f32 model.
    QuantCpu { runner: Box<cpu_quant::QuantCpuRunner>, cache: KvCache },
}

/// Owns the model, the backend state (KV-cache and buffers), a logits buffer and a sampler.
pub struct InferenceEngine {
    /// The host model, which the CPU backend runs and the GPU backend falls back to. `None`
    /// for an engine built with [`Self::on_gpu_from`], which keeps the weights only on the GPU.
    model: Option<FerrumForCausalLM>,
    config: ModelConfig,
    tokenizer: ByteLevelBpeTokenizer,
    sampler: Sampler,
    backend: Backend,
    logits: Vec<f32>,
    pos: usize,
    /// Tokens at positions `0..pos` (capacity `max_seq_len`, so pushing never allocates).
    /// Used to rebuild the KV-cache on the CPU if the GPU fails mid-sequence.
    history: Vec<u32>,
    /// Longest token in bytes, which bounds the UTF-8 stream's pending buffer.
    longest_token: usize,
}

impl InferenceEngine {
    /// Builds an engine on the current default device: the GPU when one can be used,
    /// otherwise the CPU.
    pub fn new(model: FerrumForCausalLM, tokenizer: ByteLevelBpeTokenizer, sampler: Sampler) -> Self {
        Self::on_device(model, tokenizer, sampler, device::current())
    }

    /// Builds an engine on `device`. A GPU request falls back to the CPU, with a warning on
    /// stderr, only if no GPU can be used or the model does not fit on it; check
    /// [`Self::device`] for where it actually runs. A CPU request never opens the GPU.
    pub fn on_device(
        model: FerrumForCausalLM,
        tokenizer: ByteLevelBpeTokenizer,
        sampler: Sampler,
        device: Device,
    ) -> Self {
        Self::on_device_with(model, tokenizer, sampler, device, GpuWeights::F32)
    }

    /// [`Self::on_device`] with the precision of the GPU backend's projection weights
    /// (ignored on the CPU, which always uses the model's f32 weights).
    pub fn on_device_with(
        model: FerrumForCausalLM,
        tokenizer: ByteLevelBpeTokenizer,
        mut sampler: Sampler,
        device: Device,
        gpu_weights: GpuWeights,
    ) -> Self {
        let cfg = model.config.clone();
        sampler.reserve(cfg.vocab_size);
        let gpu = match device {
            Device::Cpu => None,
            Device::Gpu => match device::gpu() {
                None => {
                    let reason = device::gpu_unavailable_reason().unwrap_or_else(|| "no GPU".into());
                    eprintln!("ferrum: GPU requested but unavailable ({reason}); running inference on the CPU");
                    None
                }
                Some(ctx) => match GpuRunner::new(ctx, &model as &dyn WeightSource, gpu_weights, KvFormat::F32) {
                    Ok(r) => Some(Box::new(r)),
                    Err(e) => {
                        eprintln!("ferrum: {e}; running inference on the CPU");
                        None
                    }
                },
            },
        };
        let backend = match gpu {
            Some(r) => Backend::Gpu(r),
            None => Backend::Cpu { cache: KvCache::new(&cfg), scratch: Box::new(InferenceScratch::new(&cfg, 1)) },
        };
        Self::assemble(Some(model), cfg, tokenizer, sampler, backend)
    }

    /// Builds a GPU engine straight from `source`, reading and encoding one parameter at a
    /// time, so the host never holds the model in f32: the way to run a model whose f32
    /// weights would not fit in host memory (a 1B-parameter model takes 4 GB in f32, 0.6 GB
    /// on the GPU in `q4`).
    ///
    /// Fails if no GPU can be used or the model does not fit on it. There is no CPU fallback
    /// later either: a GPU failure mid-sequence (device lost) panics, as no host copy of the
    /// weights exists to continue on.
    ///
    /// The KV-cache is allocated in `kv` from the start: at a long context an f32 cache may
    /// not fit where a q8 one does, so it must not be allocated first and replaced.
    pub fn on_gpu_from(
        source: &dyn WeightSource,
        tokenizer: ByteLevelBpeTokenizer,
        mut sampler: Sampler,
        gpu_weights: GpuWeights,
        kv: KvFormat,
    ) -> anyhow::Result<Self> {
        let cfg = source.config().clone();
        sampler.reserve(cfg.vocab_size);
        let ctx = device::gpu().ok_or_else(|| {
            let reason = device::gpu_unavailable_reason().unwrap_or_else(|| "no GPU".into());
            anyhow::anyhow!("GPU unavailable: {reason}")
        })?;
        let runner = GpuRunner::new(ctx, source, gpu_weights, kv)?;
        Ok(Self::assemble(None, cfg, tokenizer, sampler, Backend::Gpu(Box::new(runner))))
    }

    /// Builds a CPU engine whose projection weights are block-quantized ([`CpuWeights`]:
    /// `Q4_0` or `Q8_0`; embeddings and the output head in `Q8_0`), reading `source` one
    /// tensor at a time so the f32 model never exists in memory. Matmuls quantize their
    /// activations to `Q8_0` and multiply integers. Needs `d_model`, `H_q·d_head` and
    /// `ffn_dim` to be multiples of 32. Like [`Self::on_gpu_from`], the engine has no host
    /// model ([`Self::model`] is `None`).
    pub fn on_cpu_from(
        source: &dyn WeightSource,
        tokenizer: ByteLevelBpeTokenizer,
        mut sampler: Sampler,
        weights: CpuWeights,
    ) -> anyhow::Result<Self> {
        let cfg = source.config().clone();
        sampler.reserve(cfg.vocab_size);
        let runner = cpu_quant::QuantCpuRunner::new(source, weights)?;
        let cache = KvCache::new(&cfg);
        Ok(Self::assemble(None, cfg, tokenizer, sampler, Backend::QuantCpu { runner: Box::new(runner), cache }))
    }

    fn assemble(
        model: Option<FerrumForCausalLM>,
        config: ModelConfig,
        tokenizer: ByteLevelBpeTokenizer,
        sampler: Sampler,
        backend: Backend,
    ) -> Self {
        let longest_token =
            (0..tokenizer.vocab_size() as u32).map(|id| tokenizer.token_bytes(id).len()).max().unwrap_or(1);
        Self {
            logits: vec![0.0; config.vocab_size],
            history: Vec::with_capacity(config.max_seq_len),
            longest_token,
            model,
            config,
            tokenizer,
            sampler,
            backend,
            pos: 0,
        }
    }

    /// The device the forward passes actually run on.
    pub fn device(&self) -> Device {
        match self.backend {
            Backend::Cpu { .. } | Backend::QuantCpu { .. } => Device::Cpu,
            Backend::Gpu(_) => Device::Gpu,
        }
    }

    /// Human-readable description of the backend.
    pub fn device_description(&self) -> String {
        match &self.backend {
            Backend::Cpu { .. } => "CPU".to_string(),
            Backend::QuantCpu { runner, .. } => format!(
                "CPU, {} weights (q8_0 embeddings and head), {:.0} MiB",
                runner.format.name(),
                runner.weight_bytes() as f64 / (1 << 20) as f64
            ),
            Backend::Gpu(r) => {
                let (format, head) = (r.precision, head_format(r.precision));
                match format {
                    GpuWeights::F32 => format!("GPU: {}", r.ctx.description()),
                    _ if head != format => {
                        format!("GPU: {}, {} weights ({} output head)", r.ctx.description(), format.name(), head.name())
                    }
                    _ => format!("GPU: {}, {} weights", r.ctx.description(), format.name()),
                }
            }
        }
    }

    /// The host model, if the engine has one (not for [`Self::on_gpu_from`]).
    pub fn model(&self) -> Option<&FerrumForCausalLM> {
        self.model.as_ref()
    }

    /// The model's architecture.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// The tokenizer.
    pub fn tokenizer(&self) -> &ByteLevelBpeTokenizer {
        &self.tokenizer
    }

    /// Mutable access to the sampler (e.g. to change temperature between calls).
    pub fn sampler_mut(&mut self) -> &mut Sampler {
        &mut self.sampler
    }

    /// Number of cached positions (the next decode position).
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Context window (KV-cache capacity in positions).
    pub fn max_seq_len(&self) -> usize {
        self.config.max_seq_len
    }

    /// Stores the KV-cache in `format` instead (default [`KvFormat::F32`]). This reallocates
    /// it, so it forgets the sequence so far. The CPU keeps `F16` as f32; `Q8` there is a
    /// paged `ferrum_kv` cache. Fails if the GPU cannot hold the new cache or the format
    /// does not suit the model (q8 needs `H_kv·d_head` to be a multiple of 32).
    pub fn with_kv_format(mut self, format: KvFormat) -> anyhow::Result<Self> {
        self.backend = match self.backend {
            Backend::Cpu { scratch, .. } => {
                if format == KvFormat::Q8 && !format.supports(self.config.kv_dim()) {
                    anyhow::bail!("q8 KV-cache rows of {} values (needs a multiple of 32)", self.config.kv_dim());
                }
                Backend::Cpu { cache: KvCache::with_format(&self.config, format), scratch }
            }
            Backend::QuantCpu { runner, .. } => {
                if format == KvFormat::Q8 && !format.supports(self.config.kv_dim()) {
                    anyhow::bail!("q8 KV-cache rows of {} values (needs a multiple of 32)", self.config.kv_dim());
                }
                Backend::QuantCpu { runner, cache: KvCache::with_format(&self.config, format) }
            }
            Backend::Gpu(runner) => Backend::Gpu(Box::new(runner.with_kv_format(format)?)),
        };
        self.pos = 0;
        self.history.clear();
        Ok(self)
    }

    /// How the KV-cache stores keys and values.
    pub fn kv_format(&self) -> KvFormat {
        match &self.backend {
            Backend::Cpu { cache, .. } | Backend::QuantCpu { cache, .. } => cache.format(),
            Backend::Gpu(r) => r.kv_format,
        }
    }

    /// Bytes allocated for the KV-cache.
    pub fn kv_cache_bytes(&self) -> usize {
        match &self.backend {
            Backend::Cpu { cache, .. } | Backend::QuantCpu { cache, .. } => cache.memory_bytes(),
            Backend::Gpu(r) => r.kv_cache_bytes(),
        }
    }

    /// Bytes of the KV-cache holding valid positions.
    pub fn kv_used_bytes(&self) -> usize {
        match &self.backend {
            Backend::Cpu { cache, .. } | Backend::QuantCpu { cache, .. } => cache.used_bytes(),
            Backend::Gpu(r) => r.kv_cache_bytes() / self.config.max_seq_len * self.pos,
        }
    }

    /// Runs `tokens` at `start_pos` on the active backend into `self.logits`.
    ///
    /// If the GPU fails (out of memory, device lost, a limit exceeded), the engine switches
    /// to the CPU for good and rebuilds the KV-cache there from the token history, so the
    /// call still returns the right logits.
    fn run(&mut self, tokens: &[u32], start_pos: usize) {
        let mut logits = std::mem::take(&mut self.logits);
        self.run_into(tokens, start_pos, &mut logits);
        self.logits = logits;
    }

    /// Runs `tokens` at positions `start_pos..`, dropping any cached ones from there on, and
    /// writes the logits of the last `logits.len() / V` positions.
    fn run_into(&mut self, tokens: &[u32], start_pos: usize, logits: &mut [f32]) {
        let vocab = self.config.vocab_size;
        if let Some(&bad) = tokens.iter().find(|&&id| id as usize >= vocab) {
            // The GPU embed kernel does not range-check ids, so reject them on the host.
            panic!("token id {bad} out of range for vocabulary of {vocab}");
        }
        debug_assert!(self.history.len() >= start_pos);
        self.history.truncate(start_pos);
        self.history.extend_from_slice(tokens);

        let Self { model, backend, history, .. } = self;
        let gpu_error = match backend {
            Backend::Cpu { cache, scratch } => {
                let model = model.as_ref().expect("a CPU engine has a host model");
                Self::run_cpu(model, cache, scratch, logits, tokens, start_pos);
                None
            }
            Backend::QuantCpu { runner, cache } => {
                cache.truncate(start_pos);
                runner.forward(tokens, start_pos, cache, logits);
                cache.advance(tokens.len());
                None
            }
            Backend::Gpu(runner) => runner.forward(tokens, start_pos, logits).err(),
        };
        if let Some(e) = gpu_error {
            let Some(model) = model.as_ref() else {
                panic!("GPU forward pass failed ({e}), and this engine has no host copy of the weights to continue on");
            };
            eprintln!("ferrum: GPU forward pass failed ({e}); continuing inference on the CPU");
            let cfg = &model.config;
            let format = match backend {
                Backend::Gpu(r) => r.kv_format,
                Backend::Cpu { cache, .. } | Backend::QuantCpu { cache, .. } => cache.format(),
            };
            let mut cache = KvCache::with_format(cfg, format);
            let mut scratch = Box::new(InferenceScratch::new(cfg, history.len()));
            Self::run_cpu(model, &mut cache, &mut scratch, logits, history, 0);
            *backend = Backend::Cpu { cache, scratch };
        }
        self.pos = start_pos + tokens.len();
    }

    /// CPU forward over `tokens` at `start_pos` (the cache is reset when `start_pos == 0`).
    fn run_cpu(
        model: &FerrumForCausalLM,
        cache: &mut KvCache,
        scratch: &mut InferenceScratch,
        logits: &mut [f32],
        tokens: &[u32],
        start_pos: usize,
    ) {
        cache.truncate(start_pos);
        // The slice kernel path is the CPU backend: keep its matmuls on the CPU.
        with_device(Device::Cpu, || model.forward_cached(tokens, start_pos, cache, scratch, logits));
        cache.advance(tokens.len());
    }

    /// Resets the cache and runs the whole prompt in one batched pass, filling cache rows
    /// `0..P`. Returns the logits of the last prompt position.
    pub fn prefill(&mut self, prompt_tokens: &[u32]) -> Vec<f32> {
        self.prefill_into(prompt_tokens).to_vec()
    }

    /// [`Self::prefill`] without copying the logits out.
    pub fn prefill_into(&mut self, prompt_tokens: &[u32]) -> &[f32] {
        self.check_prompt(prompt_tokens);
        self.run(prompt_tokens, 0);
        &self.logits
    }

    /// [`Self::prefill_into`], keeping the KV-cache rows of the longest prefix that
    /// `prompt_tokens` shares with the tokens already in the cache, and running only the
    /// rest. The next turn of a conversation then costs its new tokens, not its whole
    /// history. Returns the number of tokens reused; the logits are in [`Self::logits`].
    pub fn prefill_reusing(&mut self, prompt_tokens: &[u32]) -> usize {
        self.check_prompt(prompt_tokens);
        let shared = prompt_tokens.iter().zip(&self.history).take_while(|(a, b)| a == b).count();
        // The last token always runs: its logits are the result.
        let reused = shared.min(prompt_tokens.len() - 1);
        self.run(&prompt_tokens[reused..], reused);
        reused
    }

    /// Runs `tokens` (at most 512) after the cached ones and writes the logits of every one
    /// of them to `logits`, `[tokens.len(), V]`.
    pub fn extend_into(&mut self, tokens: &[u32], logits: &mut [f32]) {
        let vocab = self.config.vocab_size;
        assert!(!tokens.is_empty() && logits.len() == tokens.len() * vocab, "one row of logits per token");
        assert!(self.pos + tokens.len() <= self.max_seq_len(), "context window ({}) is full", self.max_seq_len());
        self.run_into(tokens, self.pos, logits);
        self.logits.copy_from_slice(&logits[logits.len() - vocab..]);
    }

    /// Forgets every position from `len` on. [`Self::logits`] keeps its contents, which then
    /// belong to a position that may be gone.
    pub fn rewind(&mut self, len: usize) {
        assert!(len <= self.pos, "cannot rewind from {} to {len}", self.pos);
        self.history.truncate(len);
        self.pos = len;
    }

    /// The logits of the last position that ran.
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    fn check_prompt(&self, prompt_tokens: &[u32]) {
        assert!(!prompt_tokens.is_empty(), "prefill needs at least one token");
        assert!(
            prompt_tokens.len() <= self.max_seq_len(),
            "prompt of {} tokens exceeds context {}",
            prompt_tokens.len(),
            self.max_seq_len()
        );
    }

    /// Runs one token at `pos` (must equal the cache position), appends its K/V and returns
    /// an owned copy of the logits.
    pub fn decode_step(&mut self, token: u32, pos: usize) -> Vec<f32> {
        self.decode_step_into(token, pos).to_vec()
    }

    /// Decode step returning a borrow of the engine's logits buffer. On the CPU backend this
    /// performs no heap allocation.
    pub fn decode_step_into(&mut self, token: u32, pos: usize) -> &[f32] {
        assert_eq!(pos, self.pos, "decode_step position must equal the cache position");
        assert!(pos < self.max_seq_len(), "context window ({}) is full", self.max_seq_len());
        self.run(&[token], pos);
        &self.logits
    }

    /// Samples a token from the current logits buffer.
    pub fn sample_current(&mut self) -> u32 {
        self.sampler.sample(&self.logits)
    }

    /// Encodes `prompt` (with `<BOS>`), prefills, then samples up to `max_tokens` tokens,
    /// streaming decoded text to `callback`. Stops on `<EOS>`, `max_tokens` or a full context.
    ///
    /// On the CPU backend the loop performs no heap allocation after prefill: logits, cache,
    /// scratch, sampler buffers and the UTF-8 pending buffer are all sized up front.
    pub fn generate_stream(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        mut callback: impl FnMut(&str),
    ) -> GenerationStats {
        let mut tokens = self.tokenizer.encode(prompt, true, false);
        truncate_prompt(&mut tokens, self.max_seq_len().saturating_sub(1).max(1), self.tokenizer.bos_id());
        let mut stream = Utf8Stream::with_capacity(self.longest_token + 4);

        let t0 = Instant::now();
        self.prefill_into(&tokens);
        let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let mut generated = 0;
        let mut stopped_on_eos = false;
        while generated < max_tokens {
            let next = self.sample_current();
            if self.tokenizer.stop_ids().contains(&next) {
                stopped_on_eos = true;
                break;
            }
            generated += 1;
            stream.push(self.tokenizer.token_bytes(next), &mut callback);
            if generated == max_tokens || self.pos >= self.max_seq_len() {
                break;
            }
            let pos = self.pos;
            self.decode_step_into(next, pos);
        }
        stream.finish(&mut callback);
        GenerationStats {
            prompt_tokens: tokens.len(),
            generated_tokens: generated,
            prefill_ms,
            decode_ms: t1.elapsed().as_secs_f64() * 1e3,
            stopped_on_eos,
        }
    }
}

/// Shortens an encoded prompt to at most `max_len` tokens, keeping the leading `<BOS>` and
/// the most recent context (the model was trained on documents that start with `<BOS>`).
fn truncate_prompt(tokens: &mut Vec<u32>, max_len: usize, bos: Option<u32>) {
    if tokens.len() <= max_len {
        return;
    }
    let keep_bos = usize::from(bos.is_some() && tokens.first() == bos.as_ref() && max_len > 1);
    tokens.drain(keep_bos..tokens.len() - (max_len - keep_bos));
}

/// Timing and token counts of one [`InferenceEngine::generate_stream`] call.
#[derive(Debug, Clone, Copy)]
pub struct GenerationStats {
    /// Prompt length after tokenization (including `<BOS>`).
    pub prompt_tokens: usize,
    /// Number of tokens emitted (excluding `<EOS>`).
    pub generated_tokens: usize,
    /// Wall time of the prefill pass.
    pub prefill_ms: f64,
    /// Wall time of the sampling/decode loop.
    pub decode_ms: f64,
    /// Whether generation ended because `<EOS>` was sampled.
    pub stopped_on_eos: bool,
}

impl GenerationStats {
    /// Decode throughput in tokens per second.
    pub fn decode_tokens_per_sec(&self) -> f64 {
        if self.decode_ms > 0.0 {
            self.generated_tokens as f64 / (self.decode_ms / 1e3)
        } else {
            0.0
        }
    }
}

/// Incremental UTF-8 decoder: emits the longest valid prefix, holds back an incomplete
/// trailing sequence, and replaces invalid bytes with U+FFFD.
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    /// Creates a stream whose buffer never needs to grow for chunks up to `capacity` bytes.
    pub fn with_capacity(capacity: usize) -> Self {
        Self { pending: Vec::with_capacity(capacity) }
    }

    /// Appends `bytes` and emits every complete character.
    pub fn push(&mut self, bytes: &[u8], emit: &mut impl FnMut(&str)) {
        self.pending.extend_from_slice(bytes);
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    if !s.is_empty() {
                        emit(s);
                    }
                    self.pending.clear();
                    return;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        emit(std::str::from_utf8(&self.pending[..valid]).expect("prefix validated"));
                    }
                    match e.error_len() {
                        None => {
                            // Incomplete multi-byte sequence: wait for the next token.
                            self.pending.drain(..valid);
                            return;
                        }
                        Some(bad) => {
                            emit("\u{FFFD}");
                            self.pending.drain(..valid + bad);
                        }
                    }
                }
            }
        }
    }

    /// Flushes a dangling incomplete sequence as U+FFFD.
    pub fn finish(&mut self, emit: &mut impl FnMut(&str)) {
        if !self.pending.is_empty() {
            emit("\u{FFFD}");
            self.pending.clear();
        }
    }
}

/// Index of the largest logit (first on ties).
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_model::transpose;
    use ferrum_tokenizer::{BOS_ID, EOS_ID};
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    /// Global allocator that counts allocations made by the current thread while armed.
    struct CountingAlloc;

    thread_local! {
        static ARMED: Cell<bool> = const { Cell::new(false) };
        static ALLOCS: Cell<usize> = const { Cell::new(0) };
    }

    fn record() {
        if ARMED.try_with(Cell::get).unwrap_or(false) {
            let _ = ALLOCS.try_with(|n| n.set(n.get() + 1));
        }
    }

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            record();
            System.alloc(layout)
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            record();
            System.alloc_zeroed(layout)
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            record();
            System.realloc(ptr, layout, new_size)
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            System.dealloc(ptr, layout)
        }
    }

    #[global_allocator]
    static GLOBAL: CountingAlloc = CountingAlloc;

    #[test]
    fn decode_loop_performs_zero_heap_allocations() {
        let cfg = ModelConfig::tiny_test();
        let model = FerrumForCausalLM::new(cfg, 8).unwrap();
        let mut engine =
            InferenceEngine::on_device(model, ByteLevelBpeTokenizer::new(), Sampler::new(0.9, 20, 0.9, 1), Device::Cpu);
        engine.prefill_into(&[1, 2, 3, 4, 5]);
        ALLOCS.with(|n| n.set(0));
        ARMED.with(|a| a.set(true));
        for _ in 0..50 {
            let next = engine.sample_current();
            let pos = engine.pos();
            engine.decode_step_into(next, pos);
        }
        ARMED.with(|a| a.set(false));
        assert_eq!(ALLOCS.with(Cell::get), 0, "decode loop allocated on the heap");
        assert_eq!(engine.pos(), 55);
    }

    #[test]
    fn allocation_counter_detects_allocations() {
        ALLOCS.with(|n| n.set(0));
        ARMED.with(|a| a.set(true));
        let v: Vec<u64> = Vec::with_capacity(16);
        ARMED.with(|a| a.set(false));
        drop(v);
        assert_eq!(ALLOCS.with(Cell::get), 1);
    }

    #[test]
    fn greedy_picks_argmax() {
        let mut s = Sampler::greedy();
        assert_eq!(s.sample(&[0.1, 3.0, -1.0, 2.9]), 1);
        assert_eq!(argmax(&[1.0, 1.0]), 0);
    }

    #[test]
    fn top_k_restricts_support() {
        let logits = [5.0, 4.9, 4.8, 0.0, -1.0, 4.7];
        let mut s = Sampler::new(1.0, 2, 1.0, 1);
        for _ in 0..500 {
            assert!(matches!(s.sample(&logits), 0 | 1));
        }
        let mut s = Sampler::new(1.0, 1, 1.0, 2);
        assert!((0..50).all(|_| s.sample(&logits) == 0));
    }

    #[test]
    fn top_p_keeps_smallest_nucleus() {
        // Probabilities ≈ [0.64, 0.24, 0.09, 0.03].
        let logits = [3.0f32, 2.0, 1.0, 0.0];
        let mut s = Sampler::new(1.0, 0, 0.8, 3);
        let mut seen = [0usize; 4];
        for _ in 0..2000 {
            seen[s.sample(&logits) as usize] += 1;
        }
        assert!(seen[0] > 0 && seen[1] > 0);
        assert_eq!(seen[2] + seen[3], 0, "tokens outside the 0.8 nucleus were sampled: {seen:?}");
        // A tiny top_p always keeps at least the most likely token.
        let mut s = Sampler::new(1.0, 0, 1e-6, 4);
        assert!((0..50).all(|_| s.sample(&logits) == 0));
    }

    #[test]
    fn multinomial_frequencies_follow_softmax() {
        let logits = [0.0f32, 2f32.ln()]; // p = [1/3, 2/3]
        let mut s = Sampler::new(1.0, 0, 1.0, 5);
        let ones = (0..30_000).filter(|_| s.sample(&logits) == 1).count();
        let frac = ones as f32 / 30_000.0;
        assert!((frac - 2.0 / 3.0).abs() < 0.02, "observed {frac}");
    }

    #[test]
    fn temperature_sharpens_and_seed_reproduces() {
        let logits = [1.0f32, 0.0, 0.0, 0.0];
        let count = |t: f32| {
            let mut s = Sampler::new(t, 0, 1.0, 6);
            (0..5000).filter(|_| s.sample(&logits) == 0).count()
        };
        assert!(count(0.25) > count(1.0) && count(1.0) > count(4.0));
        let mut a = Sampler::new(0.9, 3, 0.9, 77);
        let mut b = Sampler::new(0.9, 3, 0.9, 77);
        let logits: Vec<f32> = (0..50).map(|i| ((i * 13) % 7) as f32 * 0.3).collect();
        for _ in 0..100 {
            assert_eq!(a.sample(&logits), b.sample(&logits));
        }
    }

    /// Prefill + decode on `device` must reproduce the uncached CPU graph-path logits.
    fn check_cached_matches_uncached(device: Device) {
        let cfg = ModelConfig::tiny_test();
        let model = FerrumForCausalLM::new(cfg.clone(), 2024).unwrap();
        let ids: Vec<u32> = (0..20).map(|i| ((i * 97 + 13) % cfg.vocab_size) as u32).collect();
        let reference = with_device(Device::Cpu, || {
            let _g = ferrum_tensor::no_grad();
            model.forward(&ids, 1, ids.len()).to_vec()
        });
        let row = |p: usize| &reference[p * cfg.vocab_size..(p + 1) * cfg.vocab_size];
        let assert_close = |got: &[f32], p: usize| {
            let max_err = got.iter().zip(row(p)).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "{device:?} position {p}: max |Δ| = {max_err}");
        };

        if device == Device::Gpu && !device::gpu_for_test("the GPU engine check") {
            return;
        }
        let mut engine = InferenceEngine::on_device(model, ByteLevelBpeTokenizer::new(), Sampler::greedy(), device);
        assert_eq!(engine.device(), device, "engine did not start on the requested device");
        let prompt_len = 7;
        let logits = engine.prefill(&ids[..prompt_len]);
        assert_close(&logits, prompt_len - 1);
        assert_eq!(engine.pos(), prompt_len);
        for (pos, &tok) in ids.iter().enumerate().skip(prompt_len) {
            let logits = engine.decode_step(tok, pos);
            assert_close(&logits, pos);
        }
        assert_eq!(engine.pos(), ids.len());

        // A second prefill resets the cache and reproduces the same logits.
        let again = engine.prefill(&ids[..prompt_len]);
        assert_close(&again, prompt_len - 1);
        assert_eq!(engine.pos(), prompt_len);
        assert_eq!(engine.kv_cache_bytes(), cfg.kv_cache_bytes());
    }

    #[test]
    fn prefill_and_decode_match_uncached_forward_on_cpu() {
        check_cached_matches_uncached(Device::Cpu);
    }

    #[test]
    fn prefill_and_decode_match_uncached_forward_on_gpu() {
        check_cached_matches_uncached(Device::Gpu);
    }

    #[test]
    fn gpu_failure_mid_sequence_falls_back_to_cpu_with_correct_logits() {
        let cfg = ModelConfig::tiny_test();
        let model = FerrumForCausalLM::new(cfg.clone(), 77).unwrap();
        let ids: Vec<u32> = (0..12).map(|i| ((i * 53 + 5) % cfg.vocab_size) as u32).collect();
        let reference = with_device(Device::Cpu, || {
            let _g = ferrum_tensor::no_grad();
            model.forward(&ids, 1, ids.len()).to_vec()
        });
        if !device::gpu_for_test("the GPU fallback check") {
            return;
        }
        let mut engine =
            InferenceEngine::on_device(model, ByteLevelBpeTokenizer::new(), Sampler::greedy(), Device::Gpu);
        assert_eq!(engine.device(), Device::Gpu);
        engine.prefill(&ids[..5]);
        for (pos, &tok) in ids.iter().enumerate().take(8).skip(5) {
            engine.decode_step(tok, pos);
        }
        let Backend::Gpu(runner) = &mut engine.backend else { unreachable!() };
        runner.fail_next_forward = true;
        // The failing step and every later one must still match the uncached forward pass.
        for (pos, &tok) in ids.iter().enumerate().skip(8) {
            let logits = engine.decode_step(tok, pos);
            let want = &reference[pos * cfg.vocab_size..(pos + 1) * cfg.vocab_size];
            let max_err = logits.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "position {pos}: max |Δ| = {max_err}");
        }
        assert_eq!(engine.device(), Device::Cpu);
        assert_eq!(engine.pos(), ids.len());
    }

    #[test]
    fn gpu_decode_then_longer_prefill_then_decode_matches_reference() {
        if !device::gpu_for_test("the GPU plan rebuild check") {
            return;
        }
        let cfg = ModelConfig::tiny_test();
        let model = FerrumForCausalLM::new(cfg.clone(), 91).unwrap();
        let ids: Vec<u32> = (0..40).map(|i| ((i * 29 + 3) % cfg.vocab_size) as u32).collect();
        let reference = with_device(Device::Cpu, || {
            let _g = ferrum_tensor::no_grad();
            model.forward(&ids, 1, ids.len()).to_vec()
        });
        let check = |got: &[f32], p: usize| {
            let want = &reference[p * cfg.vocab_size..(p + 1) * cfg.vocab_size];
            let max_err = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "position {p}: max |Δ| = {max_err}");
        };
        let mut engine =
            InferenceEngine::on_device(model, ByteLevelBpeTokenizer::new(), Sampler::greedy(), Device::Gpu);
        assert_eq!(engine.device(), Device::Gpu);
        // Short prompt, a few decode steps (records the decode plan) ...
        check(&engine.prefill(&ids[..3]), 2);
        for (pos, &tok) in ids.iter().enumerate().take(6).skip(3) {
            check(&engine.decode_step(tok, pos), pos);
        }
        // ... then a longer prompt grows the activation buffers and must drop the stale
        // plan, and decoding afterwards must still be correct.
        check(&engine.prefill(&ids[..30]), 29);
        for (pos, &tok) in ids.iter().enumerate().skip(30) {
            check(&engine.decode_step(tok, pos), pos);
        }
        assert_eq!(engine.device(), Device::Gpu, "no fallback should have happened");
    }

    /// `model` with its projection, output-head and embedding weights replaced by what the
    /// GPU sees in `format` (the head and embeddings in [`head_format`], the embeddings
    /// transposed); norms are unchanged, as on the GPU.
    fn as_gpu_sees(model: &FerrumForCausalLM, format: GpuWeights) -> FerrumForCausalLM {
        // A deep copy: `clone` shares the tensors' storage.
        let seen = FerrumForCausalLM::zeros(model.config.clone()).unwrap();
        for ((_, dst), (_, src)) in seen.named_parameters().iter().zip(model.named_parameters()) {
            dst.copy_from_slice(&src.to_vec());
        }
        let round = |t: &ferrum_tensor::Tensor, format: GpuWeights| {
            let shape = t.shape();
            let mut words = Vec::new();
            let off = format.encode(&t.to_vec(), shape[0], shape[1], &mut words);
            t.copy_from_slice(&format.decode(&words, off, shape[0], shape[1]));
        };
        for l in &seen.layers {
            for t in [&l.attn.wq, &l.attn.wk, &l.attn.wv, &l.attn.wo, &l.ffn.w_gate, &l.ffn.w_up, &l.ffn.w_down] {
                round(t, format);
            }
        }
        round(&seen.lm_head, head_format(format));
        let (vocab, d) = (seen.config.vocab_size, seen.config.d_model);
        let head = head_format(format);
        let mut words = Vec::new();
        let off = head.encode(&transpose(&seen.embed_tokens.to_vec(), vocab, d), d, vocab, &mut words);
        seen.embed_tokens.copy_from_slice(&transpose(&head.decode(&words, off, d, vocab), d, vocab));
        seen
    }

    #[test]
    fn gpu_only_engine_matches_the_engine_with_a_host_model() {
        if !device::gpu_for_test("the GPU-only engine check") {
            return;
        }
        let cfg = ModelConfig { qkv_bias: true, ..ModelConfig::tiny_test() };
        let model = FerrumForCausalLM::new(cfg.clone(), 95).unwrap();
        let ids: Vec<u32> = (0..10).map(|i| ((i * 13 + 5) % cfg.vocab_size) as u32).collect();
        let mut gpu_only = InferenceEngine::on_gpu_from(
            &model,
            ByteLevelBpeTokenizer::new(),
            Sampler::greedy(),
            GpuWeights::Q8,
            KvFormat::F32,
        )
        .unwrap();
        assert!(gpu_only.model().is_none());
        assert_eq!(gpu_only.config(), &cfg);
        let mut hosted = InferenceEngine::on_device_with(
            model,
            ByteLevelBpeTokenizer::new(),
            Sampler::greedy(),
            Device::Gpu,
            GpuWeights::Q8,
        );
        assert_eq!(gpu_only.device_description(), hosted.device_description());
        assert_eq!(gpu_only.prefill(&ids[..6]), hosted.prefill(&ids[..6]));
        for (pos, &t) in ids.iter().enumerate().skip(6) {
            assert_eq!(gpu_only.decode_step(t, pos), hosted.decode_step(t, pos));
        }
    }

    /// Prefill of `split` tokens, then one decode step per remaining token; every step's logits.
    fn run_steps(e: &mut InferenceEngine, ids: &[u32], split: usize) -> Vec<Vec<f32>> {
        let mut rows = vec![e.prefill(&ids[..split])];
        for (pos, &t) in ids.iter().enumerate().skip(split) {
            rows.push(e.decode_step(t, pos));
        }
        rows
    }

    fn max_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
        a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    #[test]
    fn every_kv_format_tracks_the_f32_cache() {
        let cfg = ModelConfig::tiny_test();
        let model = FerrumForCausalLM::new(cfg.clone(), 97).unwrap();
        let ids: Vec<u32> = (0..40).map(|i| ((i * 29 + 3) % cfg.vocab_size) as u32).collect();
        let engine = |device, kv| {
            InferenceEngine::on_device_with(
                model.clone(),
                ByteLevelBpeTokenizer::new(),
                Sampler::greedy(),
                device,
                GpuWeights::F32,
            )
            .with_kv_format(kv)
            .unwrap()
        };
        let want = run_steps(&mut engine(Device::Cpu, KvFormat::F32), &ids, 21);
        let scale = want.iter().flatten().fold(0.0f32, |m, x| m.max(x.abs()));
        let mut devices = vec![Device::Cpu];
        if device::gpu_for_test("the GPU KV-cache formats check") {
            devices.push(Device::Gpu);
        }
        let mut q8 = Vec::new();
        for &device in &devices {
            for kv in KvFormat::ALL {
                let mut e = engine(device, kv);
                assert_eq!(e.device(), device);
                let expect_kv = if device == Device::Cpu && kv == KvFormat::F16 { KvFormat::F32 } else { kv };
                assert_eq!(e.kv_format(), expect_kv);
                let got = run_steps(&mut e, &ids, 21);
                let diff = max_diff(&got, &want) / scale;
                // Relative to the largest logit: f32 is exact up to summation order, f16 and
                // q8 add their rounding of every cached key and value.
                let tol = match expect_kv {
                    KvFormat::F32 => 1e-4,
                    KvFormat::F16 => 2e-3,
                    KvFormat::Q8 => 2e-2,
                };
                assert!(diff < tol, "{device:?} {kv:?}: {diff}");
                // A second sequence in the same engine gives the same answers (pages freed
                // and reused on the CPU).
                assert_eq!(run_steps(&mut e, &ids, 21), got, "{device:?} {kv:?} rerun");
                if kv == KvFormat::Q8 {
                    q8.push(got);
                }
            }
        }
        // The CPU's paged Q8_0 and the GPU's q8 rows quantize the same way.
        if let [cpu, gpu] = &q8[..] {
            assert!(max_diff(cpu, gpu) / scale < 1e-3, "CPU vs GPU q8: {}", max_diff(cpu, gpu) / scale);
        }
        let narrow = ModelConfig { n_kv_heads: 1, n_q_heads: 2, d_model: 48, ..cfg };
        let m = FerrumForCausalLM::new(narrow, 1).unwrap();
        let e = InferenceEngine::on_device_with(
            m,
            ByteLevelBpeTokenizer::new(),
            Sampler::greedy(),
            Device::Cpu,
            GpuWeights::F32,
        );
        assert!(e.with_kv_format(KvFormat::Q8).is_err(), "24-value rows cannot be blocked");
    }

    #[test]
    fn quantized_cpu_weights_track_the_f32_engine() {
        for qkv_bias in [false, true] {
            let cfg = ModelConfig { qkv_bias, ..ModelConfig::tiny_test() };
            let model = FerrumForCausalLM::new(cfg.clone(), 99).unwrap();
            let ids: Vec<u32> = (0..30).map(|i| ((i * 37 + 11) % cfg.vocab_size) as u32).collect();
            let mut f32_engine = InferenceEngine::on_device_with(
                model.clone(),
                ByteLevelBpeTokenizer::new(),
                Sampler::greedy(),
                Device::Cpu,
                GpuWeights::F32,
            );
            let want = run_steps(&mut f32_engine, &ids, 12);
            let scale = want.iter().flatten().fold(0.0f32, |m, x| m.max(x.abs()));
            for (format, kv, tol) in [
                (CpuWeights::Q8_0, KvFormat::F32, 0.02),
                (CpuWeights::Q8_0, KvFormat::Q8, 0.02),
                (CpuWeights::Q4_0, KvFormat::F32, 0.08),
            ] {
                let mut e =
                    InferenceEngine::on_cpu_from(&model, ByteLevelBpeTokenizer::new(), Sampler::greedy(), format)
                        .unwrap()
                        .with_kv_format(kv)
                        .unwrap();
                assert!(e.model().is_none());
                assert_eq!(e.device(), Device::Cpu);
                let got = run_steps(&mut e, &ids, 12);
                let diff = max_diff(&got, &want) / scale;
                assert!(diff < tol, "bias={qkv_bias} {format:?} {kv:?}: {diff}");
                assert_eq!(run_steps(&mut e, &ids, 12), got, "a second sequence repeats the first");
            }
        }
        let odd = ModelConfig { d_model: 48, n_q_heads: 3, n_kv_heads: 1, ..ModelConfig::tiny_test() };
        let m = FerrumForCausalLM::new(odd, 1).unwrap();
        assert!(InferenceEngine::on_cpu_from(&m, ByteLevelBpeTokenizer::new(), Sampler::greedy(), CpuWeights::Q4_0)
            .is_err());
    }

    #[test]
    fn quantized_cpu_decode_performs_zero_heap_allocations() {
        let model = FerrumForCausalLM::new(ModelConfig::tiny_test(), 8).unwrap();
        for kv in [KvFormat::F32, KvFormat::Q8] {
            let mut engine = InferenceEngine::on_cpu_from(
                &model,
                ByteLevelBpeTokenizer::new(),
                Sampler::new(0.9, 20, 0.9, 1),
                CpuWeights::Q4_0,
            )
            .unwrap()
            .with_kv_format(kv)
            .unwrap();
            engine.prefill_into(&[1, 2, 3, 4, 5]);
            // One step first: the matmuls' quantized-activation buffer reaches its size.
            let next = engine.sample_current();
            engine.decode_step_into(next, 5);
            ALLOCS.with(|n| n.set(0));
            ARMED.with(|a| a.set(true));
            for _ in 0..50 {
                let next = engine.sample_current();
                let pos = engine.pos();
                engine.decode_step_into(next, pos);
            }
            ARMED.with(|a| a.set(false));
            assert_eq!(ALLOCS.with(Cell::get), 0, "{kv:?}: quantized decode allocated on the heap");
        }
    }

    /// A context past the old 2048-token limit of the GPU attention kernel, GPU against CPU.
    /// A second prompt sharing a prefix with the first (and diverging inside the cache) gives
    /// the logits of a fresh prefill, on every backend and cache format.
    #[test]
    fn prefill_reuses_a_shared_prefix() {
        let cfg = ModelConfig::tiny_test();
        let model = FerrumForCausalLM::new(cfg.clone(), 96).unwrap();
        let id = |i: usize| ((i * 31 + 7) % cfg.vocab_size) as u32;
        let first: Vec<u32> = (0..40).map(id).collect();
        let mut second: Vec<u32> = first[..25].to_vec();
        second.extend((0..10).map(|i| id(i + 100)));
        let devices =
            if device::gpu_for_test("prefix reuse") { vec![Device::Cpu, Device::Gpu] } else { vec![Device::Cpu] };
        for device in devices {
            for kv in KvFormat::ALL {
                let mut e =
                    InferenceEngine::on_device(model.clone(), ByteLevelBpeTokenizer::new(), Sampler::greedy(), device)
                        .with_kv_format(kv)
                        .unwrap();
                let want = e.prefill(&second);
                assert_eq!(e.prefill_reusing(&first), 25, "{device:?} {kv:?}");
                e.decode_step(3, 40);
                assert_eq!(e.prefill_reusing(&second), 25, "{device:?} {kv:?}");
                assert_eq!(e.pos(), second.len());
                let d = max_diff(&[e.logits().to_vec()], std::slice::from_ref(&want));
                assert!(d < 1e-3, "{device:?} {kv:?}: {d}");
                // The same prompt again: all but its last token is reused.
                assert_eq!(e.prefill_reusing(&second), second.len() - 1);
            }
        }
    }

    /// In one pass, this prompt's FFN activations (2,100 × 8,192) would need more workgroups
    /// than a dispatch may have, and the engine would leave the GPU.
    #[test]
    fn gpu_runs_long_prompts_in_chunks() {
        if !device::gpu_for_test("the chunked prefill check") {
            return;
        }
        let cfg = ModelConfig { max_seq_len: 2200, ffn_dim: 8192, n_layers: 1, ..ModelConfig::tiny_test() };
        let model = FerrumForCausalLM::new(cfg.clone(), 97).unwrap();
        let ids: Vec<u32> = (0..2102).map(|i| ((i * 31 + 7) % cfg.vocab_size) as u32).collect();
        let engine = |device| {
            InferenceEngine::on_device_with(
                model.clone(),
                ByteLevelBpeTokenizer::new(),
                Sampler::greedy(),
                device,
                GpuWeights::F32,
            )
        };
        let want = run_steps(&mut engine(Device::Cpu), &ids, 2100);
        let mut gpu = engine(Device::Gpu);
        let got = run_steps(&mut gpu, &ids, 2100);
        assert_eq!(gpu.device(), Device::Gpu, "the engine fell back to the CPU");
        let scale = want.iter().flatten().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(max_diff(&got, &want) / scale < 2e-3, "{}", max_diff(&got, &want) / scale);
    }

    #[test]
    fn gpu_attends_past_2048_tokens() {
        if !device::gpu_for_test("the long-context check") {
            return;
        }
        let cfg = ModelConfig { max_seq_len: 2600, ..ModelConfig::tiny_test() };
        let model = FerrumForCausalLM::new(cfg.clone(), 98).unwrap();
        let ids: Vec<u32> = (0..2560).map(|i| ((i * 31 + 7) % cfg.vocab_size) as u32).collect();
        let engine = |device, kv| {
            InferenceEngine::on_device_with(
                model.clone(),
                ByteLevelBpeTokenizer::new(),
                Sampler::greedy(),
                device,
                GpuWeights::F32,
            )
            .with_kv_format(kv)
            .unwrap()
        };
        let want = run_steps(&mut engine(Device::Cpu, KvFormat::F32), &ids, 2550);
        let scale = want.iter().flatten().fold(0.0f32, |m, x| m.max(x.abs()));
        for kv in KvFormat::ALL {
            let mut gpu = engine(Device::Gpu, kv);
            assert_eq!(gpu.device(), Device::Gpu);
            let got = run_steps(&mut gpu, &ids, 2550);
            let tol = if kv == KvFormat::Q8 { 2e-2 } else { 2e-3 };
            assert!(max_diff(&got, &want) / scale < tol, "{kv:?}: {}", max_diff(&got, &want) / scale);
        }
    }

    #[test]
    fn weights_split_across_buffers_give_the_same_logits() {
        if !device::gpu_for_test("the split projection buffers check") {
            return;
        }
        let Some(ctx) = device::gpu() else { return };
        let cfg = ModelConfig::tiny_test();
        let model = FerrumForCausalLM::new(cfg.clone(), 96).unwrap();
        let ids: Vec<u32> = (0..9).map(|i| ((i * 17 + 1) % cfg.vocab_size) as u32).collect();
        for format in [GpuWeights::F16, GpuWeights::Q4] {
            let mut logits = Vec::new();
            // One buffer for everything, then one per group (embeddings, each layer, head).
            for max_bytes in [ctx.max_buffer_bytes() as usize, 1] {
                let mut r = GpuRunner::with_buffer_limit(ctx, &model, format, KvFormat::F32, max_bytes).unwrap();
                assert_eq!(r.proj.len(), if max_bytes == 1 { cfg.n_layers + 2 } else { 1 });
                let mut out = vec![0.0; cfg.vocab_size];
                r.forward(&ids[..5], 0, &mut out).unwrap();
                let mut rows = vec![out.clone()];
                for (pos, &t) in ids.iter().enumerate().skip(5) {
                    r.forward(&[t], pos, &mut out).unwrap();
                    rows.push(out.clone());
                }
                logits.push(rows);
            }
            assert_eq!(logits[0], logits[1], "{format:?}");
        }
    }

    #[test]
    fn tied_embeddings_share_one_copy_on_the_gpu() {
        if !device::gpu_for_test("the tied embeddings check") {
            return;
        }
        let cfg = ModelConfig::tiny_test();
        let (vocab, d) = (cfg.vocab_size, cfg.d_model);
        let ids: Vec<u32> = (0..12).map(|i| ((i * 29 + 3) % vocab) as u32).collect();
        for format in [GpuWeights::F32, GpuWeights::Q8, GpuWeights::Q4] {
            let untied = FerrumForCausalLM::new(cfg.clone(), 94).unwrap();
            let tied = FerrumForCausalLM::new(cfg.clone(), 94).unwrap();
            tied.lm_head.copy_from_slice(&transpose(&tied.embed_tokens.to_vec(), vocab, d));
            let reference = with_device(Device::Cpu, || {
                let _g = ferrum_tensor::no_grad();
                as_gpu_sees(&tied, format).forward(&ids, 1, ids.len()).to_vec()
            });
            let engine = |m| {
                InferenceEngine::on_device_with(m, ByteLevelBpeTokenizer::new(), Sampler::greedy(), Device::Gpu, format)
            };
            let (untied, mut tied) = (engine(untied), engine(tied));
            let (Backend::Gpu(u), Backend::Gpu(t)) = (&untied.backend, &tied.backend) else {
                panic!("expected GPU engines")
            };
            assert_ne!(u.embed, u.lm_head);
            assert_eq!(t.embed, t.lm_head, "{format:?}");
            let head_bytes = 4 * head_format(format).words(d, vocab) as u64;
            let bytes = |r: &GpuRunner| r.proj.iter().map(GpuBuffer::bytes).sum::<u64>();
            assert_eq!(bytes(u) - bytes(t), head_bytes, "{format:?}");
            let got = tied.prefill(&ids);
            let want = &reference[(ids.len() - 1) * vocab..];
            let max_err = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "{format:?}: max |Δ| = {max_err}");
        }
    }

    #[test]
    fn every_gpu_weight_format_matches_the_cpu_on_the_weights_it_sees() {
        if !device::gpu_for_test("the GPU weight formats check") {
            return;
        }
        // Without and with Q/K/V biases (added inside the fused kernel).
        for (cfg, format) in [false, true]
            .into_iter()
            .flat_map(|qkv_bias| GpuWeights::ALL.map(|f| (ModelConfig { qkv_bias, ..ModelConfig::tiny_test() }, f)))
        {
            let ids: Vec<u32> = (0..24).map(|i| ((i * 31 + 7) % cfg.vocab_size) as u32).collect();
            let model = FerrumForCausalLM::new(cfg.clone(), 92).unwrap();
            let seen = as_gpu_sees(&model, format);
            if format != GpuWeights::F32 {
                assert_ne!(seen.lm_head.to_vec(), model.lm_head.to_vec(), "{format:?} should round");
                assert_ne!(seen.embed_tokens.to_vec(), model.embed_tokens.to_vec(), "{format:?} embeddings");
            }
            let reference = with_device(Device::Cpu, || {
                let _g = ferrum_tensor::no_grad();
                seen.forward(&ids, 1, ids.len()).to_vec()
            });
            let mut engine = InferenceEngine::on_device_with(
                model,
                ByteLevelBpeTokenizer::new(),
                Sampler::greedy(),
                Device::Gpu,
                format,
            );
            assert_eq!(engine.device(), Device::Gpu);
            assert_eq!(engine.device_description().contains(format.name()), format != GpuWeights::F32);
            let check = |got: &[f32], p: usize| {
                let want = &reference[p * cfg.vocab_size..(p + 1) * cfg.vocab_size];
                let max_err = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_err < 1e-4, "{format:?} position {p}: max |Δ| = {max_err}");
            };
            check(&engine.prefill(&ids[..10]), 9);
            for (pos, &tok) in ids.iter().enumerate().skip(10) {
                check(&engine.decode_step(tok, pos), pos);
            }
            assert_eq!(engine.device(), Device::Gpu);
        }
    }

    #[test]
    fn odd_widths_fall_back_to_unfused_decode_and_stay_correct() {
        if !device::gpu_for_test("the unfused GPU decode check") {
            return;
        }
        let mut cfg = ModelConfig::tiny_test();
        cfg.ffn_dim = 127; // odd: the fused kernels cannot read column pairs
        cfg.qkv_bias = true; // added by their own kernel on this path
        for precision in GpuWeights::ALL {
            let model = FerrumForCausalLM::new(cfg.clone(), 93).unwrap();
            let ids: Vec<u32> = (0..12).map(|i| ((i * 37 + 1) % cfg.vocab_size) as u32).collect();
            let mut cpu = InferenceEngine::on_device(
                as_gpu_sees(&model, precision),
                ByteLevelBpeTokenizer::new(),
                Sampler::greedy(),
                Device::Cpu,
            );
            let mut gpu = InferenceEngine::on_device_with(
                model,
                ByteLevelBpeTokenizer::new(),
                Sampler::greedy(),
                Device::Gpu,
                precision,
            );
            let Backend::Gpu(runner) = &gpu.backend else { panic!("expected a GPU engine") };
            assert!(!runner.fused_decode);
            let close =
                |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max) < 1e-4;
            assert!(close(&cpu.prefill(&ids[..4]), &gpu.prefill(&ids[..4])), "{precision:?} prefill");
            for (pos, &t) in ids.iter().enumerate().skip(4) {
                assert!(close(&cpu.decode_step(t, pos), &gpu.decode_step(t, pos)), "{precision:?} at {pos}");
            }
        }
    }

    #[test]
    fn generate_stream_is_identical_on_cpu_and_gpu() {
        if !device::gpu_for_test("the GPU generate_stream check") {
            return;
        }
        let run = |device: Device| {
            let corpus = "the cat sat on the mat. the dog ran to the cat.\n".repeat(30);
            let tok = ByteLevelBpeTokenizer::train(&corpus, 300);
            let mut cfg = ModelConfig::tiny_test();
            cfg.vocab_size = tok.vocab_size();
            cfg.max_seq_len = 48;
            let model = FerrumForCausalLM::new(cfg, 12).unwrap();
            let mut engine = InferenceEngine::on_device(model, tok, Sampler::greedy(), device);
            assert_eq!(engine.device(), device);
            let mut text = String::new();
            // A long prompt also exercises truncation to the context window.
            let stats = engine.generate_stream(&"the cat sat ".repeat(30), 100, |s| text.push_str(s));
            (text, stats.prompt_tokens, stats.generated_tokens, engine.pos())
        };
        let (cpu, gpu) = (run(Device::Cpu), run(Device::Gpu));
        assert_eq!(cpu, gpu);
        assert!(cpu.3 <= 48);
    }

    #[test]
    #[should_panic(expected = "out of range for vocabulary")]
    fn out_of_range_token_ids_are_rejected_on_every_backend() {
        let cfg = ModelConfig::tiny_test();
        let model = FerrumForCausalLM::new(cfg.clone(), 0).unwrap();
        let mut engine = InferenceEngine::new(model, ByteLevelBpeTokenizer::new(), Sampler::greedy());
        engine.prefill(&[1, cfg.vocab_size as u32]);
    }

    #[test]
    fn prompt_truncation_keeps_bos_and_recent_context() {
        let mut t = vec![BOS_ID, 1, 2, 3, 4, 5];
        truncate_prompt(&mut t, 4, Some(BOS_ID));
        assert_eq!(t, vec![BOS_ID, 3, 4, 5]);
        let mut t = vec![BOS_ID, 1, 2];
        truncate_prompt(&mut t, 1, Some(BOS_ID));
        assert_eq!(t, vec![2]);
        let mut t = vec![7, 8, 9];
        truncate_prompt(&mut t, 2, Some(BOS_ID));
        assert_eq!(t, vec![8, 9]);
        let mut t = vec![BOS_ID, 1];
        truncate_prompt(&mut t, 5, Some(BOS_ID));
        assert_eq!(t, vec![BOS_ID, 1]);
    }

    #[test]
    #[should_panic(expected = "must equal the cache position")]
    fn decode_rejects_out_of_order_positions() {
        let model = FerrumForCausalLM::new(ModelConfig::tiny_test(), 0).unwrap();
        let mut engine = InferenceEngine::new(model, ByteLevelBpeTokenizer::new(), Sampler::greedy());
        engine.prefill(&[1, 2, 3]);
        engine.decode_step(4, 5);
    }

    fn collect_stream(chunks: &[&[u8]]) -> Vec<String> {
        let mut out = Vec::new();
        let mut s = Utf8Stream::with_capacity(8);
        for c in chunks {
            s.push(c, &mut |t: &str| out.push(t.to_string()));
        }
        s.finish(&mut |t: &str| out.push(t.to_string()));
        out
    }

    #[test]
    fn utf8_stream_holds_back_split_characters() {
        let crab = "🦀".as_bytes(); // 4 bytes
        let out = collect_stream(&[b"hi ", &crab[..1], &crab[1..3], &crab[3..], b"!"]);
        assert_eq!(out, vec!["hi ", "🦀", "!"]);
        assert_eq!(collect_stream(&[b"a\xFFb"]).concat(), "a\u{FFFD}b");
        assert_eq!(collect_stream(&[b"x", &crab[..2]]).concat(), "x\u{FFFD}");
    }

    fn engine_with_trained_tokenizer(seed: u64) -> InferenceEngine {
        let corpus = "the cat sat on the mat. the dog ran to the cat. 日本語 テキスト 🦀🦀\n".repeat(30);
        let tok = ByteLevelBpeTokenizer::train(&corpus, 320);
        let mut cfg = ModelConfig::tiny_test();
        cfg.vocab_size = tok.vocab_size();
        cfg.max_seq_len = 64;
        let model = FerrumForCausalLM::new(cfg, seed).unwrap();
        InferenceEngine::new(model, tok, Sampler::new(1.0, 0, 1.0, seed))
    }

    #[test]
    fn generate_stream_text_equals_decoded_tokens() {
        let mut engine = engine_with_trained_tokenizer(3);
        engine.sampler_mut().temperature = 0.0;
        let mut streamed = String::new();
        let stats = engine.generate_stream("the cat", 30, |s| streamed.push_str(s));

        // Reproduce the same greedy run by hand and decode the ids in one go.
        let prompt = engine.tokenizer().encode("the cat", true, false);
        let mut logits = engine.prefill(&prompt);
        let mut ids = Vec::new();
        for _ in 0..30 {
            let next = argmax(&logits);
            if next == EOS_ID {
                break;
            }
            ids.push(next);
            if ids.len() == 30 {
                break;
            }
            let pos = engine.pos();
            logits = engine.decode_step(next, pos);
        }
        assert_eq!(stats.generated_tokens, ids.len());
        assert_eq!(streamed, engine.tokenizer().decode(&ids));
        assert!(stats.decode_tokens_per_sec() >= 0.0);
    }

    #[test]
    fn generate_stream_respects_context_window() {
        let mut engine = engine_with_trained_tokenizer(4);
        engine.sampler_mut().temperature = 0.0;
        let long_prompt = "the cat sat on the mat ".repeat(40);
        let stats = engine.generate_stream(&long_prompt, 1000, |_| {});
        assert!(stats.prompt_tokens <= 63);
        assert!(engine.pos() <= 64);
    }

    #[test]
    fn generate_stream_stops_on_eos() {
        let cfg = ModelConfig::tiny_test();
        let model = FerrumForCausalLM::new(cfg.clone(), 5).unwrap();
        // Identity blocks, all-ones embeddings, lm_head that only scores <EOS>.
        for layer in &model.layers {
            layer.attn.wo.copy_from_slice(&vec![0.0; layer.attn.wo.numel()]);
            layer.ffn.w_down.copy_from_slice(&vec![0.0; layer.ffn.w_down.numel()]);
        }
        model.embed_tokens.copy_from_slice(&vec![1.0; model.embed_tokens.numel()]);
        let mut head = vec![0.0; model.lm_head.numel()];
        for i in 0..cfg.d_model {
            head[i * cfg.vocab_size + EOS_ID as usize] = 1.0;
        }
        model.lm_head.copy_from_slice(&head);
        let mut engine = InferenceEngine::new(model, ByteLevelBpeTokenizer::new(), Sampler::greedy());
        let mut text = String::new();
        let stats = engine.generate_stream("hello", 50, |s| text.push_str(s));
        assert!(stats.stopped_on_eos);
        assert_eq!(stats.generated_tokens, 0);
        assert!(text.is_empty());
    }

    #[test]
    fn kv_cache_memory_matches_equation() {
        for cfg in [ModelConfig::tiny_test(), ModelConfig::nano_15m(), ModelConfig::small_45m()] {
            assert_eq!(KvCache::new(&cfg).memory_bytes(), cfg.kv_cache_bytes());
        }
        assert_eq!(KvCache::new(&ModelConfig::small_45m()).memory_bytes(), 8_388_608);
    }

    #[test]
    fn kv_cache_position_tracking() {
        let cfg = ModelConfig::tiny_test();
        let mut c = KvCache::new(&cfg);
        assert_eq!((c.pos(), c.remaining(), c.used_bytes()), (0, 128, 0));
        c.advance(10);
        assert_eq!(c.used_bytes(), 2 * 2 * 10 * cfg.kv_dim() * 4);
        let w = cfg.kv_dim();
        let (k, v): (Vec<f32>, Vec<f32>) = ((0..4 * w).map(|i| i as f32).collect(), vec![0.5; 4 * w]);
        c.store(1, 0, &k, &v);
        let (mut kr, mut vr) = (vec![0.0; w], vec![0.0; w]);
        c.read(1, 3, &mut kr, &mut vr);
        assert_eq!((kr[0], vr[0]), (3.0 * w as f32, 0.5));
        c.reset();
        assert_eq!(c.pos(), 0);
    }

    #[test]
    #[should_panic(expected = "overflow")]
    fn kv_cache_rejects_overflow() {
        let mut c = KvCache::new(&ModelConfig::tiny_test());
        c.advance(129);
    }
}

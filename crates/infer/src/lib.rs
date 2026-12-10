//! # ferrum-infer
//!
//! KV-cached inference for `FerrumForCausalLM`:
//! * [`KvCache`]: static per-layer K/V buffers `[max_seq_len, n_kv_heads, d_head]`.
//! * [`Sampler`]: temperature → top-k → top-p → multinomial, allocation-free per call.
//! * [`InferenceEngine`]: prefill / decode split over the model's kernel path.
//!
//! See `docs/06-inference-kv-cache.md`.

use ferrum_model::{FerrumForCausalLM, InferenceScratch, KvCacheStorage, ModelConfig};
use ferrum_tokenizer::ByteLevelBpeTokenizer;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

// ---------------------------------------------------------------------------------------------
// KV-cache
// ---------------------------------------------------------------------------------------------

/// Pre-allocated key/value cache. All memory is allocated once in [`KvCache::new`].
pub struct KvCache {
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    /// Number of valid positions (the next write position).
    pos: usize,
    max_seq_len: usize,
    n_kv_heads: usize,
    d_head: usize,
}

impl KvCache {
    /// Allocates `2 · n_layers` buffers of `max_seq_len · n_kv_heads · d_head` floats.
    pub fn new(cfg: &ModelConfig) -> Self {
        let size = cfg.max_seq_len * cfg.kv_dim();
        Self {
            k_cache: (0..cfg.n_layers).map(|_| vec![0.0; size]).collect(),
            v_cache: (0..cfg.n_layers).map(|_| vec![0.0; size]).collect(),
            pos: 0,
            max_seq_len: cfg.max_seq_len,
            n_kv_heads: cfg.n_kv_heads,
            d_head: cfg.d_head(),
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
        self.pos = 0;
    }

    /// Maximum number of positions.
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Positions still available.
    pub fn remaining(&self) -> usize {
        self.max_seq_len - self.pos
    }

    /// Total bytes allocated: `2 · L · H_kv · d_head · T_max · 4`.
    pub fn memory_bytes(&self) -> usize {
        self.k_cache.iter().chain(&self.v_cache).map(|b| b.len() * std::mem::size_of::<f32>()).sum()
    }

    /// Bytes holding valid positions.
    pub fn used_bytes(&self) -> usize {
        2 * self.k_cache.len() * self.pos * self.n_kv_heads * self.d_head * std::mem::size_of::<f32>()
    }

    /// Cached keys of `layer` for position `p` (`[n_kv_heads · d_head]`).
    pub fn key(&self, layer: usize, p: usize) -> &[f32] {
        let w = self.n_kv_heads * self.d_head;
        &self.k_cache[layer][p * w..(p + 1) * w]
    }

    /// Cached values of `layer` for position `p`.
    pub fn value(&self, layer: usize, p: usize) -> &[f32] {
        let w = self.n_kv_heads * self.d_head;
        &self.v_cache[layer][p * w..(p + 1) * w]
    }
}

impl KvCacheStorage for KvCache {
    fn capacity(&self) -> usize {
        self.max_seq_len
    }

    fn layer_mut(&mut self, layer: usize) -> (&mut [f32], &mut [f32]) {
        (&mut self.k_cache[layer], &mut self.v_cache[layer])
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

        let u = self.rng.gen::<f32>() * kept_mass;
        let mut acc = 0.0;
        for j in 0..kept {
            acc += probs[j];
            if u < acc {
                return cand[j];
            }
        }
        cand[kept - 1]
    }
}

// ---------------------------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------------------------

/// Owns the model, a static KV-cache, scratch buffers and a logits buffer.
pub struct InferenceEngine {
    model: FerrumForCausalLM,
    tokenizer: ByteLevelBpeTokenizer,
    sampler: Sampler,
    cache: KvCache,
    scratch: InferenceScratch,
    logits: Vec<f32>,
}

impl InferenceEngine {
    /// Allocates the cache (`max_seq_len` positions), single-token scratch and logits buffer.
    pub fn new(model: FerrumForCausalLM, tokenizer: ByteLevelBpeTokenizer, mut sampler: Sampler) -> Self {
        let cfg = model.config.clone();
        sampler.reserve(cfg.vocab_size);
        Self {
            cache: KvCache::new(&cfg),
            scratch: InferenceScratch::new(&cfg, 1),
            logits: vec![0.0; cfg.vocab_size],
            model,
            tokenizer,
            sampler,
        }
    }

    /// The wrapped model.
    pub fn model(&self) -> &FerrumForCausalLM {
        &self.model
    }

    /// The KV-cache.
    pub fn cache(&self) -> &KvCache {
        &self.cache
    }

    /// The tokenizer.
    pub fn tokenizer(&self) -> &ByteLevelBpeTokenizer {
        &self.tokenizer
    }

    /// Mutable access to the sampler (e.g. to change temperature between calls).
    pub fn sampler_mut(&mut self) -> &mut Sampler {
        &mut self.sampler
    }

    /// Resets the cache and runs the whole prompt in one batched pass, filling cache rows
    /// `0..P`. Returns the logits of the last prompt position.
    pub fn prefill(&mut self, prompt_tokens: &[u32]) -> Vec<f32> {
        self.prefill_into(prompt_tokens).to_vec()
    }

    /// [`Self::prefill`] without copying the logits out.
    pub fn prefill_into(&mut self, prompt_tokens: &[u32]) -> &[f32] {
        assert!(!prompt_tokens.is_empty(), "prefill needs at least one token");
        assert!(
            prompt_tokens.len() <= self.cache.max_seq_len(),
            "prompt of {} tokens exceeds context {}",
            prompt_tokens.len(),
            self.cache.max_seq_len()
        );
        self.cache.reset();
        self.model.forward_cached(prompt_tokens, 0, &mut self.cache, &mut self.scratch, &mut self.logits);
        self.cache.advance(prompt_tokens.len());
        &self.logits
    }

    /// Runs one token at `pos` (must equal the cache position), appends its K/V and returns
    /// an owned copy of the logits.
    pub fn decode_step(&mut self, token: u32, pos: usize) -> Vec<f32> {
        self.decode_step_into(token, pos).to_vec()
    }

    /// Zero-allocation decode step: returns a borrow of the engine's logits buffer.
    pub fn decode_step_into(&mut self, token: u32, pos: usize) -> &[f32] {
        assert_eq!(pos, self.cache.pos(), "decode_step position must equal the cache position");
        assert!(pos < self.cache.max_seq_len(), "context window ({}) is full", self.cache.max_seq_len());
        self.model.forward_cached(&[token], pos, &mut self.cache, &mut self.scratch, &mut self.logits);
        self.cache.advance(1);
        &self.logits
    }

    /// Samples a token from the current logits buffer.
    pub fn sample_current(&mut self) -> u32 {
        self.sampler.sample(&self.logits)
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

    #[test]
    fn prefill_and_decode_match_uncached_forward() {
        let cfg = ModelConfig::tiny_test();
        let model = FerrumForCausalLM::new(cfg.clone(), 2024).unwrap();
        let ids: Vec<u32> = (0..20).map(|i| ((i * 97 + 13) % cfg.vocab_size) as u32).collect();
        let reference = {
            let _g = ferrum_tensor::no_grad();
            model.forward(&ids, 1, ids.len()).to_vec()
        };
        let row = |p: usize| &reference[p * cfg.vocab_size..(p + 1) * cfg.vocab_size];
        let assert_close = |got: &[f32], p: usize| {
            let max_err = got.iter().zip(row(p)).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "position {p}: max |Δ| = {max_err}");
        };

        let mut engine = InferenceEngine::new(model, ByteLevelBpeTokenizer::new(), Sampler::greedy());
        let prompt_len = 7;
        let logits = engine.prefill(&ids[..prompt_len]);
        assert_close(&logits, prompt_len - 1);
        assert_eq!(engine.cache().pos(), prompt_len);
        for (pos, &tok) in ids.iter().enumerate().skip(prompt_len) {
            let logits = engine.decode_step(tok, pos);
            assert_close(&logits, pos);
        }
        assert_eq!(engine.cache().pos(), ids.len());

        // A second prefill resets the cache and reproduces the same logits.
        let again = engine.prefill(&ids[..prompt_len]);
        assert_close(&again, prompt_len - 1);
        assert_eq!(engine.cache().pos(), prompt_len);
    }

    #[test]
    #[should_panic(expected = "must equal the cache position")]
    fn decode_rejects_out_of_order_positions() {
        let model = FerrumForCausalLM::new(ModelConfig::tiny_test(), 0).unwrap();
        let mut engine = InferenceEngine::new(model, ByteLevelBpeTokenizer::new(), Sampler::greedy());
        engine.prefill(&[1, 2, 3]);
        engine.decode_step(4, 5);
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
        let (k, _) = c.layer_mut(1);
        k[3 * cfg.kv_dim()] = 7.0;
        assert_eq!(c.key(1, 3)[0], 7.0);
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

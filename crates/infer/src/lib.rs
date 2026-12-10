//! # ferrum-infer
//!
//! KV-cached inference for `FerrumForCausalLM`:
//! * [`KvCache`]: static per-layer K/V buffers `[max_seq_len, n_kv_heads, d_head]`.
//!
//! See `docs/06-inference-kv-cache.md`.

use ferrum_model::{KvCacheStorage, ModelConfig};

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

#[cfg(test)]
mod tests {
    use super::*;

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

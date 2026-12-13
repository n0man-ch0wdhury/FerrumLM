//! Host page storage in Q8_0, and attention over it.

use crate::{CacheError, PageAllocator, SequenceCache, PAGE_TOKENS};
use ferrum_model::{AttnShape, KvCacheStorage};
use ferrum_quant::{blocks_for, dequantize_row_q8_0, quantize_row_q8_0, BlockQ8_0};

/// A pool of pages, each holding [`PAGE_TOKENS`] positions of keys and values for every
/// layer as `Q8_0` rows, allocated once at construction.
///
/// Layout: `[page][layer][K, V][slot][H_kv·d_head / 32 blocks]`, so one page of one layer's
/// keys is a contiguous run of blocks, read and dequantized in one go by
/// [`SequenceKv::attend`].
pub struct PagedKvCache {
    alloc: PageAllocator,
    storage: Vec<BlockQ8_0>,
    layers: usize,
    kv_dim: usize,
    /// Blocks per stored row (`kv_dim / 32`).
    row_blocks: usize,
    /// Dequantized keys and values of one page of one layer, `[PAGE_TOKENS, kv_dim]` each.
    k_page: Vec<f32>,
    v_page: Vec<f32>,
    /// Online-softmax state per (query row, head): running max, running sum, and the
    /// unnormalised output (`d_head` values).
    state: Vec<f32>,
}

impl PagedKvCache {
    /// A pool of `pages` pages for `layers` layers of `kv_dim = H_kv·d_head` values per
    /// position (a multiple of 32).
    pub fn new(layers: usize, kv_dim: usize, pages: usize) -> Self {
        let row_blocks = blocks_for(kv_dim);
        let storage = vec![BlockQ8_0::ZERO; pages * layers * 2 * PAGE_TOKENS * row_blocks];
        Self {
            alloc: PageAllocator::new(pages),
            storage,
            layers,
            kv_dim,
            row_blocks,
            k_page: vec![0.0; PAGE_TOKENS * kv_dim],
            v_page: vec![0.0; PAGE_TOKENS * kv_dim],
            state: Vec::new(),
        }
    }

    /// As many pages as fit in `bytes`.
    pub fn with_budget(layers: usize, kv_dim: usize, bytes: usize) -> Self {
        Self::new(layers, kv_dim, bytes / Self::page_bytes(layers, kv_dim))
    }

    /// Bytes of one page (every layer, keys and values).
    pub fn page_bytes(layers: usize, kv_dim: usize) -> usize {
        layers * 2 * PAGE_TOKENS * blocks_for(kv_dim) * std::mem::size_of::<BlockQ8_0>()
    }

    /// Bytes of the whole pool.
    pub fn bytes(&self) -> usize {
        self.storage.len() * std::mem::size_of::<BlockQ8_0>()
    }

    pub fn allocator(&mut self) -> &mut PageAllocator {
        &mut self.alloc
    }

    pub fn free_pages(&self) -> usize {
        self.alloc.free()
    }

    /// First block of `(page, layer, K or V, slot)`.
    #[inline]
    fn row(&self, page: usize, layer: usize, value: bool, slot: usize) -> usize {
        (((page * self.layers + layer) * 2 + value as usize) * PAGE_TOKENS + slot) * self.row_blocks
    }

    /// Quantizes and stores one position's key and value rows.
    pub fn write(&mut self, seq: &SequenceCache, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        let (page, slot) = seq.locate(pos);
        let nb = self.row_blocks;
        let kr = self.row(page.0 as usize, layer, false, slot);
        quantize_row_q8_0(k, &mut self.storage[kr..kr + nb]);
        let vr = self.row(page.0 as usize, layer, true, slot);
        quantize_row_q8_0(v, &mut self.storage[vr..vr + nb]);
    }

    /// Dequantizes one position's key and value rows.
    pub fn read(&self, seq: &SequenceCache, layer: usize, pos: usize, k: &mut [f32], v: &mut [f32]) {
        let (page, slot) = seq.locate(pos);
        let nb = self.row_blocks;
        let kr = self.row(page.0 as usize, layer, false, slot);
        dequantize_row_q8_0(&self.storage[kr..kr + nb], k);
        let vr = self.row(page.0 as usize, layer, true, slot);
        dequantize_row_q8_0(&self.storage[vr..vr + nb], v);
    }

    /// Appends one position for every layer (`k`, `v`: `[layers, kv_dim]`), taking a page
    /// when the sequence crosses into a new one.
    pub fn append_kv(&mut self, seq: &mut SequenceCache, k: &[f32], v: &[f32]) -> Result<(), CacheError> {
        let pos = seq.append(1, &mut self.alloc)?;
        let w = self.kv_dim;
        for layer in 0..self.layers {
            self.write(seq, layer, pos, &k[layer * w..][..w], &v[layer * w..][..w]);
        }
        Ok(())
    }

    /// Makes `to` the first `len` positions of `from`, a sequence of `source`, by copying its
    /// rows.
    pub fn copy_prefix(
        &mut self,
        to: &mut SequenceCache,
        source: &PagedKvCache,
        from: &SequenceCache,
        len: usize,
    ) -> Result<(), CacheError> {
        assert!(len <= from.token_len && (self.layers, self.kv_dim) == (source.layers, source.kv_dim));
        to.release(&mut self.alloc);
        to.append(len, &mut self.alloc)?;
        let blocks = self.row(1, 0, false, 0);
        for (a, b) in to.page_table.iter().zip(&from.page_table) {
            let (a, b) = (a.0 as usize * blocks, b.0 as usize * blocks);
            self.storage[a..a + blocks].copy_from_slice(&source.storage[b..b + blocks]);
        }
        Ok(())
    }

    /// Lends `seq` to the model's kernel path. Positions it will store must be reserved
    /// first ([`SequenceCache::reserve`] through [`Self::allocator`]).
    pub fn sequence<'a>(&'a mut self, seq: &'a mut SequenceCache) -> SequenceKv<'a> {
        SequenceKv { pool: self, seq }
    }
}

/// One sequence of a [`PagedKvCache`], as the model's [`KvCacheStorage`].
pub struct SequenceKv<'a> {
    pool: &'a mut PagedKvCache,
    seq: &'a mut SequenceCache,
}

impl KvCacheStorage for SequenceKv<'_> {
    /// Positions this sequence can reach: its own pages plus every free one.
    fn capacity(&self) -> usize {
        (self.seq.page_table.len() + self.pool.alloc.free()) * PAGE_TOKENS
    }

    fn store(&mut self, layer: usize, start_pos: usize, k: &[f32], v: &[f32]) {
        let w = self.pool.kv_dim;
        let n = k.len() / w;
        assert!(
            (start_pos + n).div_ceil(PAGE_TOKENS) <= self.seq.page_table.len(),
            "positions {start_pos}..{} are not reserved",
            start_pos + n
        );
        for t in 0..n {
            self.pool.write(self.seq, layer, start_pos + t, &k[t * w..][..w], &v[t * w..][..w]);
        }
        self.seq.token_len = self.seq.token_len.max(start_pos + n);
    }

    /// Walks the sequence a page at a time: dequantizes the page's keys and values for this
    /// layer once, then advances every (query row, head)'s online softmax over its slots.
    fn attend(&mut self, layer: usize, q: &[f32], start_pos: usize, shape: AttnShape, out: &mut [f32]) {
        let AttnShape { n_q_heads: hq, n_kv_heads: hkv, d_head: dh } = shape;
        let (qd, n_rep) = (hq * dh, hq / hkv);
        let n = q.len() / qd;
        let kvd = self.pool.kv_dim;
        let scale = 1.0 / (dh as f32).sqrt();
        let stride = dh + 2; // m, l, acc[dh]
        let pool = &mut *self.pool;
        pool.state.clear();
        pool.state.resize(n * hq * stride, 0.0);
        for st in pool.state.chunks_mut(stride) {
            st[0] = f32::NEG_INFINITY;
        }
        let end = start_pos + n;
        let nb = pool.row_blocks;
        for (lp, page) in self.seq.page_table.iter().enumerate().take(end.div_ceil(PAGE_TOKENS)) {
            let first = lp * PAGE_TOKENS;
            let used = PAGE_TOKENS.min(end - first);
            let kr = pool.row(page.0 as usize, layer, false, 0);
            let vr = pool.row(page.0 as usize, layer, true, 0);
            dequantize_row_q8_0(&pool.storage[kr..kr + used * nb], &mut pool.k_page[..used * kvd]);
            dequantize_row_q8_0(&pool.storage[vr..vr + used * nb], &mut pool.v_page[..used * kvd]);
            for t in 0..n {
                // Causal: query row t sees positions 0..=start_pos + t.
                let visible = (start_pos + t + 1).saturating_sub(first).min(used);
                if visible == 0 {
                    continue;
                }
                for h in 0..hq {
                    let kh = h / n_rep;
                    let qv = &q[t * qd + h * dh..][..dh];
                    let st = &mut pool.state[(t * hq + h) * stride..][..stride];
                    let (ml, acc) = st.split_at_mut(2);
                    for slot in 0..visible {
                        let kv = &pool.k_page[slot * kvd + kh * dh..][..dh];
                        let s = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                        let m = ml[0].max(s);
                        let c = (ml[0] - m).exp();
                        let p = (s - m).exp();
                        ml[1] = ml[1] * c + p;
                        ml[0] = m;
                        let vv = &pool.v_page[slot * kvd + kh * dh..][..dh];
                        acc.iter_mut().zip(vv).for_each(|(a, &x)| *a = *a * c + p * x);
                    }
                }
            }
        }
        for (i, st) in pool.state.chunks(stride).enumerate() {
            let inv = 1.0 / st[1];
            out[i * dh..][..dh].iter_mut().zip(&st[2..]).for_each(|(o, &a)| *o = a * inv);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PageId;
    use ferrum_model::attend_contiguous;

    fn pseudo(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(7);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn q8_round_trip(x: &[f32]) -> Vec<f32> {
        let mut b = vec![BlockQ8_0::ZERO; blocks_for(x.len())];
        quantize_row_q8_0(x, &mut b);
        let mut out = vec![0.0; x.len()];
        dequantize_row_q8_0(&b, &mut out);
        out
    }

    /// The plan's wrap-around test: a pool of 4 pages (64 positions), two sequences filling
    /// it, the 65th position refused, then one sequence freed and 32 new positions accepted,
    /// with every stored row read back exactly as quantized.
    #[test]
    fn pages_run_out_cleanly_and_come_back() {
        let (layers, kvd) = (2, 64);
        let mut pool = PagedKvCache::new(layers, kvd, 4);
        let (mut a, mut b) = (SequenceCache::new(1, 64), SequenceCache::new(2, 64));
        let row = |seq: u64, pos: usize| pseudo(layers * kvd, (seq * 1000 + pos as u64) as u32);
        for pos in 0..32 {
            for (seq, s) in [(1, &mut a), (2, &mut b)] {
                let (k, v) = (row(seq, pos), row(seq + 10, pos));
                pool.append_kv(s, &k, &v).unwrap();
            }
        }
        assert_eq!((a.token_len, b.token_len, pool.free_pages()), (32, 32, 0));
        // Interleaved appends gave the sequences interleaved pages.
        assert_eq!(a.page_table, [PageId(0), PageId(2)]);
        assert_eq!(b.page_table, [PageId(1), PageId(3)]);
        let check = |pool: &PagedKvCache, s: &SequenceCache, seq: u64, n: usize| {
            let (mut k, mut v) = (vec![0.0; kvd], vec![0.0; kvd]);
            for pos in 0..n {
                for layer in 0..layers {
                    pool.read(s, layer, pos, &mut k, &mut v);
                    assert_eq!(k, q8_round_trip(&row(seq, pos)[layer * kvd..][..kvd]));
                    assert_eq!(v, q8_round_trip(&row(seq + 10, pos)[layer * kvd..][..kvd]));
                }
            }
        };
        check(&pool, &a, 1, 32);
        check(&pool, &b, 2, 32);

        let (k, v) = (row(1, 32), row(11, 32));
        assert_eq!(pool.append_kv(&mut a, &k, &v), Err(CacheError::OutOfPages { needed: 1, free: 0 }));
        assert_eq!(a.token_len, 32, "a refused append changes nothing");

        b.release(pool.allocator());
        assert_eq!((b.token_len, pool.free_pages()), (0, 2));
        for pos in 32..64 {
            pool.append_kv(&mut a, &row(1, pos), &row(11, pos)).unwrap();
        }
        assert_eq!((a.token_len, pool.free_pages()), (64, 0));
        check(&pool, &a, 1, 64);
    }

    #[test]
    fn truncate_frees_whole_pages_only() {
        let mut pool = PagedKvCache::new(1, 32, 8);
        let mut s = SequenceCache::new(0, 128);
        s.append(40, pool.allocator()).unwrap();
        assert_eq!((s.page_table.len(), pool.free_pages()), (3, 5));
        s.truncate(33, pool.allocator());
        assert_eq!((s.token_len, s.page_table.len(), pool.free_pages()), (33, 3, 5));
        s.truncate(32, pool.allocator());
        assert_eq!((s.token_len, s.page_table.len(), pool.free_pages()), (32, 2, 6));
        s.truncate(100, pool.allocator());
        assert_eq!(s.token_len, 32, "truncating past the end is a no-op");
        assert!(s.append(200, pool.allocator()).is_err());
        assert_eq!((s.token_len, s.page_table.len()), (32, 2), "a failed reserve takes nothing");
    }

    /// Paged attention equals attention over contiguous caches holding the same
    /// (quantized) rows, for prompts and single steps crossing page boundaries.
    #[test]
    fn paged_attention_matches_contiguous_attention() {
        let shape = AttnShape { n_q_heads: 6, n_kv_heads: 2, d_head: 32 };
        let kvd = shape.n_kv_heads * shape.d_head;
        let qd = shape.n_q_heads * shape.d_head;
        let total = 3 * PAGE_TOKENS + 5;
        let mut pool = PagedKvCache::new(2, kvd, 8);
        let mut seq = SequenceCache::new(0, total);
        // Hold a page so the sequence's pages are not 0, 1, 2, … .
        let mut other = SequenceCache::new(1, 16);
        other.append(1, pool.allocator()).unwrap();
        let (mut kc, mut vc) = (Vec::new(), Vec::new());
        let mut start = 0;
        for n in [21, 1, 1, 10, 16, 4] {
            let (k, v, q) = (pseudo(n * kvd, start as u32), pseudo(n * kvd, 99 + start as u32), pseudo(n * qd, 7));
            for t in 0..n {
                kc.extend(q8_round_trip(&k[t * kvd..][..kvd]));
                vc.extend(q8_round_trip(&v[t * kvd..][..kvd]));
            }
            seq.reserve(start + n, pool.allocator()).unwrap();
            let mut got = vec![0.0; n * qd];
            {
                let mut view = pool.sequence(&mut seq);
                view.store(1, start, &k, &v);
                view.attend(1, &q, start, shape, &mut got);
            }
            let mut want = vec![0.0; n * qd];
            let mut scores = vec![0.0; total];
            attend_contiguous(&kc, &vc, &q, start, shape, &mut scores, &mut want);
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-5, "after {start}+{n}: {g} vs {w}");
            }
            start += n;
            assert_eq!(seq.token_len, start);
        }
        assert_eq!(start, total);
    }
}

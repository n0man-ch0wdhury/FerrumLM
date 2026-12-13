//! A sequence's mapping from logical pages to physical ones.

use crate::{pages_for, CacheError, PageAllocator, PageId, PAGE_TOKENS};

/// One sequence's place in a paged cache: its length and the physical page behind each
/// logical page (positions `16·i..16·i + 16` live in `page_table[i]`).
#[derive(Clone, Debug, Default)]
pub struct SequenceCache {
    pub seq_id: u64,
    /// Positions written so far.
    pub token_len: usize,
    /// Logical page index → physical page.
    pub page_table: Vec<PageId>,
}

impl SequenceCache {
    /// An empty sequence; `max_tokens` only reserves the page table's capacity, so growing to
    /// that length never reallocates.
    pub fn new(seq_id: u64, max_tokens: usize) -> Self {
        Self { seq_id, token_len: 0, page_table: Vec::with_capacity(pages_for(max_tokens)) }
    }

    /// Physical page and slot of position `pos`.
    #[inline]
    pub fn locate(&self, pos: usize) -> (PageId, usize) {
        (self.page_table[pos / PAGE_TOKENS], pos % PAGE_TOKENS)
    }

    /// Makes positions `0..len` addressable, taking pages as needed (all or none). Does not
    /// change `token_len`; positions are written by whoever stores into them.
    pub fn reserve(&mut self, len: usize, pool: &mut PageAllocator) -> Result<(), CacheError> {
        let need = pages_for(len).saturating_sub(self.page_table.len());
        pool.alloc_n(need, &mut self.page_table)
    }

    /// Grows the sequence by `n` positions (reserving their pages) and returns the first new
    /// position: the append path.
    pub fn append(&mut self, n: usize, pool: &mut PageAllocator) -> Result<usize, CacheError> {
        self.reserve(self.token_len + n, pool)?;
        let start = self.token_len;
        self.token_len += n;
        Ok(start)
    }

    /// Forgets positions `len..` and frees the pages no longer needed, e.g. to rewind
    /// rejected speculative tokens or to restart a prompt.
    pub fn truncate(&mut self, len: usize, pool: &mut PageAllocator) {
        let keep = pages_for(len);
        for page in self.page_table.drain(keep.min(self.page_table.len())..) {
            pool.release(page);
        }
        self.token_len = self.token_len.min(len);
    }

    /// Frees every page (the sequence finished or was cancelled).
    pub fn release(&mut self, pool: &mut PageAllocator) {
        self.truncate(0, pool);
    }
}

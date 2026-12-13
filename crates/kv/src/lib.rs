//! A paged KV-cache.
//!
//! Instead of reserving `[layers, max_seq_len, H_kv·d_head]` per sequence up front, the
//! cache is a fixed pool of **pages** of [`PAGE_TOKENS`] (16) positions, allocated once.
//! Each sequence owns a **page table** mapping its logical pages (positions `16·i..16·i+16`)
//! to physical pages, and takes a page from the free list only when it crosses into a new
//! one. Sequences of any mix of lengths share the pool without fragmenting it, a finished
//! sequence returns its pages at once, and running out of pages is an error
//! ([`CacheError::OutOfPages`]) rather than a panic or a reallocation.
//!
//! * [`PageAllocator`] is the free list; [`SequenceCache`] a sequence's page table. Neither
//!   touches the cached values, so the GPU runner uses them for its own page storage.
//! * [`PagedKvCache`] stores pages on the host in [`ferrum_quant::BlockQ8_0`] (1.06 bytes
//!   per value instead of 4), and [`SequenceKv`] lends one sequence of it to the model's
//!   kernel path as a [`ferrum_model::KvCacheStorage`], attending page by page with an
//!   online softmax.

mod block_pool;
mod cache;
mod page_table;

pub use block_pool::{PageAllocator, PageId};
pub use cache::{PagedKvCache, SequenceKv};
pub use page_table::SequenceCache;

/// Positions per page.
pub const PAGE_TOKENS: usize = 16;

/// Pages needed for `tokens` positions.
pub fn pages_for(tokens: usize) -> usize {
    tokens.div_ceil(PAGE_TOKENS)
}

/// Why a cache operation failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheError {
    /// Every page of the pool is in use.
    OutOfPages { needed: usize, free: usize },
}

impl std::fmt::Display for CacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CacheError::OutOfPages { needed, free } => {
                write!(f, "KV-cache out of pages: {needed} more needed, {free} free")
            }
        }
    }
}

impl std::error::Error for CacheError {}

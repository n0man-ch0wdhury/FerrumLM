//! The free list of physical pages.

use crate::CacheError;

/// A physical page's index in the pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PageId(pub u32);

/// Hands out the pages `0..total` and takes them back. Allocation is a pop and freeing a
/// push on a stack reserved for every page, so neither touches the heap.
#[derive(Clone, Debug)]
pub struct PageAllocator {
    free: Vec<PageId>,
    total: usize,
}

impl PageAllocator {
    pub fn new(total: usize) -> Self {
        assert!(total <= u32::MAX as usize, "{total} pages do not fit a u32 page id");
        // Reversed, so pages are handed out in ascending order (0 first).
        Self { free: (0..total as u32).rev().map(PageId).collect(), total }
    }

    /// Total pages in the pool.
    pub fn total(&self) -> usize {
        self.total
    }

    /// Pages not in use.
    pub fn free(&self) -> usize {
        self.free.len()
    }

    /// Takes a free page.
    pub fn alloc(&mut self) -> Result<PageId, CacheError> {
        self.free.pop().ok_or(CacheError::OutOfPages { needed: 1, free: 0 })
    }

    /// Takes `n` pages, all or none.
    pub fn alloc_n(&mut self, n: usize, out: &mut Vec<PageId>) -> Result<(), CacheError> {
        if n > self.free.len() {
            return Err(CacheError::OutOfPages { needed: n, free: self.free.len() });
        }
        out.extend(self.free.drain(self.free.len() - n..).rev());
        Ok(())
    }

    /// Returns a page to the pool.
    pub fn release(&mut self, page: PageId) {
        debug_assert!((page.0 as usize) < self.total, "page {page:?} is not from this pool");
        debug_assert!(!self.free.contains(&page), "page {page:?} freed twice");
        self.free.push(page);
    }
}

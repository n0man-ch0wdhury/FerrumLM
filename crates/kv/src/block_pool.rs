//! The free list of physical pages.

use crate::CacheError;

/// A physical page's index in the pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PageId(pub u32);

/// Hands out the pages `0..total` and takes them back. Allocation is a pop and freeing a
/// push on a stack reserved for every page, so neither touches the heap.
///
/// A page can have several owners ([`Self::retain`]). It is free again once each has released
/// it.
#[derive(Clone, Debug)]
pub struct PageAllocator {
    free: Vec<PageId>,
    /// Owners of each page.
    owners: Vec<u32>,
}

impl PageAllocator {
    pub fn new(total: usize) -> Self {
        assert!(total <= u32::MAX as usize, "{total} pages do not fit a u32 page id");
        // Reversed, so pages are handed out in ascending order (0 first).
        Self { free: (0..total as u32).rev().map(PageId).collect(), owners: vec![0; total] }
    }

    /// Total pages in the pool.
    pub fn total(&self) -> usize {
        self.owners.len()
    }

    /// Pages not in use.
    pub fn free(&self) -> usize {
        self.free.len()
    }

    /// Takes a free page.
    pub fn alloc(&mut self) -> Result<PageId, CacheError> {
        let page = self.free.pop().ok_or(CacheError::OutOfPages { needed: 1, free: 0 })?;
        self.owners[page.0 as usize] = 1;
        Ok(page)
    }

    /// Takes `n` pages, all or none.
    pub fn alloc_n(&mut self, n: usize, out: &mut Vec<PageId>) -> Result<(), CacheError> {
        if n > self.free.len() {
            return Err(CacheError::OutOfPages { needed: n, free: self.free.len() });
        }
        for page in self.free.drain(self.free.len() - n..).rev() {
            self.owners[page.0 as usize] = 1;
            out.push(page);
        }
        Ok(())
    }

    /// Adds an owner to a page that is in use.
    pub fn retain(&mut self, page: PageId) {
        let owners = &mut self.owners[page.0 as usize];
        assert!(*owners > 0, "page {page:?} is free");
        *owners += 1;
    }

    /// Takes an owner from a page, and returns the page to the pool if that was the last one.
    pub fn release(&mut self, page: PageId) {
        let owners = &mut self.owners[page.0 as usize];
        assert!(*owners > 0, "page {page:?} freed twice");
        *owners -= 1;
        if *owners == 0 {
            self.free.push(page);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_is_free_once_every_owner_released_it() {
        let mut pool = PageAllocator::new(2);
        let page = pool.alloc().unwrap();
        pool.retain(page);
        pool.release(page);
        assert_eq!(pool.free(), 1);
        pool.release(page);
        assert_eq!((pool.free(), pool.total()), (2, 2));
        assert_eq!(pool.alloc(), Ok(page));
    }

    #[test]
    #[should_panic(expected = "freed twice")]
    fn freeing_twice_panics() {
        let mut pool = PageAllocator::new(1);
        let page = pool.alloc().unwrap();
        pool.release(page);
        pool.release(page);
    }
}

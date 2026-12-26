//! Work space for packed blocks, kept per thread so that repeated calls do not
//! pay for page faults.

use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::cell::RefCell;
use std::marker::PhantomData;

/// Cache line and AVX-512 vector size.
const ALIGN: usize = 64;
/// Buffers a thread keeps; the deepest nesting of kernels uses fewer.
const KEEP: usize = 6;
/// Larger buffers go back to the allocator.
const KEEP_BYTES: usize = 64 << 20;

struct Block {
    ptr: *mut u8,
    bytes: usize,
}

impl Block {
    fn new(bytes: usize) -> Block {
        let layout = Self::layout(bytes);
        // SAFETY: `bytes` is not zero, see `Scratch::new`.
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            handle_alloc_error(layout);
        }
        Block { ptr, bytes }
    }
    fn layout(bytes: usize) -> Layout {
        Layout::from_size_align(bytes, ALIGN).expect("matrix too large for its work space")
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with the same layout.
        unsafe { dealloc(self.ptr, Self::layout(self.bytes)) }
    }
}

thread_local! {
    static FREE: RefCell<Vec<Block>> = const { RefCell::new(Vec::new()) };
}

/// Uninitialised space for `len` numbers, aligned to a cache line.
pub struct Scratch<T> {
    block: Option<Block>,
    _type: PhantomData<T>,
}

impl<T: Copy> Scratch<T> {
    pub fn new(len: usize) -> Self {
        let bytes = len.checked_mul(size_of::<T>()).expect("matrix too large for its work space");
        let bytes = bytes.max(4096);
        let reused = FREE
            .try_with(|free| {
                let mut free = free.borrow_mut();
                // The smallest one that fits.
                let best = (0..free.len())
                    .filter(|&i| free[i].bytes >= bytes)
                    .min_by_key(|&i| free[i].bytes)?;
                Some(free.swap_remove(best))
            })
            .ok()
            .flatten();
        Scratch { block: Some(reused.unwrap_or_else(|| Block::new(bytes))), _type: PhantomData }
    }

    #[inline]
    pub fn ptr(&self) -> *mut T {
        self.block.as_ref().map_or(std::ptr::null_mut(), |b| b.ptr.cast())
    }
}

impl<T> Drop for Scratch<T> {
    fn drop(&mut self) {
        let Some(block) = self.block.take() else { return };
        if block.bytes > KEEP_BYTES {
            return;
        }
        // During thread shutdown the list is gone and the block is just freed.
        let _ = FREE.try_with(|free| {
            let mut free = free.borrow_mut();
            free.push(block);
            if free.len() > KEEP {
                let smallest = (0..free.len()).min_by_key(|&i| free[i].bytes);
                free.swap_remove(smallest.unwrap_or(0));
            }
        });
    }
}

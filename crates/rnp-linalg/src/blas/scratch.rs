//! Reusable aligned buffers for packed matrices.
//!
//! OpenBLAS keeps its packing buffers alive between calls; so does this module,
//! one per thread, because mapping fresh pages costs more than a medium sized
//! matrix product.

use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::cell::Cell;
use std::ptr::NonNull;

/// Cache line size, and the widest vector.
const ALIGN: usize = 64;
/// Larger buffers are freed right away instead of being kept.
const KEEP: usize = 64 << 20;

/// An uninitialised allocation aligned to [`ALIGN`] bytes.
struct Buffer {
    ptr: NonNull<u8>,
    size: usize,
}

impl Buffer {
    fn layout(size: usize) -> Layout {
        Layout::from_size_align(size, ALIGN).expect("packing buffer too large")
    }

    fn new(size: usize) -> Buffer {
        let layout = Buffer::layout(size.max(ALIGN));
        // SAFETY: the size is not zero.
        let ptr = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(ptr) else { handle_alloc_error(layout) };
        Buffer { ptr, size: layout.size() }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with the same layout.
        unsafe { dealloc(self.ptr.as_ptr(), Buffer::layout(self.size)) }
    }
}

thread_local! {
    static SPARE: Cell<Option<Buffer>> = const { Cell::new(None) };
}

/// Calls `f` with a pointer to at least `size` uninitialised bytes, aligned to a
/// cache line. The contents do not survive the call.
pub fn with_scratch<R>(size: usize, f: impl FnOnce(*mut u8) -> R) -> R {
    // The slot is gone while a thread shuts down; plain allocation still works.
    let spare = SPARE.try_with(Cell::take).ok().flatten();
    let buffer = match spare {
        Some(b) if b.size >= size => b,
        // Grow in powers of two so that slowly increasing sizes do not
        // reallocate every time.
        _ => Buffer::new(size.checked_next_power_of_two().unwrap_or(size)),
    };
    let out = f(buffer.ptr.as_ptr());
    if buffer.size <= KEEP {
        let _ = SPARE.try_with(|s| s.set(Some(buffer)));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_use_gets_distinct_buffers() {
        with_scratch(100, |p| {
            assert_eq!(p as usize % ALIGN, 0);
            // SAFETY: both buffers hold at least 100 bytes.
            unsafe {
                p.write_bytes(1, 100);
                with_scratch(100, |q| {
                    assert_ne!(p, q);
                    q.write_bytes(2, 100);
                });
                assert_eq!(*p.add(99), 1);
            }
        });
    }
}

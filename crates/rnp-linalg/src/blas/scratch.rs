//! Reusable aligned buffers for packed matrices.
//!
//! OpenBLAS keeps its packing buffers alive between calls; so does this module,
//! one per thread, because mapping fresh pages costs more than a medium sized
//! matrix product.

use crate::scalar::Scalar;
use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::cell::Cell;
use std::mem::MaybeUninit;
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
        let Some(ptr) = NonNull::new(ptr) else {
            handle_alloc_error(layout)
        };
        Buffer {
            ptr,
            size: layout.size(),
        }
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

/// Room for up to `N` elements on the stack, of which only those asked for are
/// initialised: clearing whole buffers would dominate the time small matrices
/// take.
pub struct Stack<T, const N: usize>([MaybeUninit<T>; N]);

impl<T: Copy, const N: usize> Stack<T, N> {
    pub const fn new() -> Self {
        Stack([MaybeUninit::uninit(); N])
    }

    /// The first `len` elements, all set to `value`.
    #[inline]
    #[track_caller]
    pub fn filled(&mut self, len: usize, value: T) -> &mut [T] {
        let part = &mut self.0[..len];
        part.fill(MaybeUninit::new(value));
        // SAFETY: these elements have just been initialised, and `MaybeUninit<T>`
        // has the layout of `T`.
        unsafe { &mut *(part as *mut [MaybeUninit<T>] as *mut [T]) }
    }

    /// A pointer to all `N` elements, which are not initialised.
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.0.as_mut_ptr() as *mut T
    }
}

/// Calls `f` with `n` zeros, which are on the stack unless there are many.
#[inline]
pub fn with_zeros<T: Scalar, R>(n: usize, f: impl FnOnce(&mut [T]) -> R) -> R {
    if n <= 64 {
        f(Stack::<T, 64>::new().filled(n, T::zero()))
    } else {
        f(&mut vec![T::zero(); n])
    }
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
    fn stack_buffers_initialise_what_is_used() {
        let mut buf = Stack::<f64, 8>::new();
        assert_eq!(buf.filled(3, 2.5), [2.5; 3]);
        assert_eq!(buf.filled(0, 1.0), []);
        assert_eq!(buf.filled(8, 0.0), [0.0; 8]);
    }

    #[test]
    #[should_panic]
    fn stack_buffers_are_bounded() {
        Stack::<f64, 8>::new().filled(9, 0.0);
    }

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

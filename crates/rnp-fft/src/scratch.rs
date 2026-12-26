//! Fallible allocation of tables and work space.
//!
//! Ported from `class arr` in `numpy/fft/pocketfft/pocketfft_hdronly.h`, which
//! hands out uninitialised memory aligned to 64 bytes and throws `bad_alloc`
//! (a Python `MemoryError`) when there is none.

use core::alloc::Layout;
use core::ptr::NonNull;

use crate::error::FftError;

const ALIGN: usize = 64;
/// What `malloc` guarantees, so that no aligned allocation routine is needed.
const MALLOC_ALIGN: usize = 16;

/// Uninitialised memory for `len` values of `T`, aligned to 64 bytes.
///
/// Only raw pointers to the contents are handed out. `T` is always a plain
/// number, so nothing needs dropping.
pub(crate) struct Scratch<T: Copy> {
    data: NonNull<T>,
    base: NonNull<u8>,
    layout: Layout,
}

impl<T: Copy> Scratch<T> {
    pub(crate) fn new(len: usize) -> Result<Scratch<T>, FftError> {
        const { assert!(align_of::<T>() <= ALIGN) };
        if len == 0 || size_of::<T>() == 0 {
            return Ok(Scratch {
                data: NonNull::dangling(),
                base: NonNull::dangling(),
                layout: Layout::new::<()>(),
            });
        }
        let layout = len
            .checked_mul(size_of::<T>())
            .and_then(|bytes| bytes.checked_add(ALIGN - MALLOC_ALIGN))
            .and_then(|bytes| Layout::from_size_align(bytes, MALLOC_ALIGN).ok())
            .ok_or(FftError::OutOfMemory)?;
        // SAFETY: the layout has a nonzero size.
        let base =
            NonNull::new(unsafe { std::alloc::alloc(layout) }).ok_or(FftError::OutOfMemory)?;
        let offset = base.as_ptr().align_offset(ALIGN);
        debug_assert!(offset <= ALIGN - MALLOC_ALIGN);
        // SAFETY: the allocation has room for the padding, which is at most
        // ALIGN - MALLOC_ALIGN because `base` is aligned to MALLOC_ALIGN.
        let data = unsafe { base.add(offset) }.cast();
        Ok(Scratch { data, base, layout })
    }

    #[inline]
    pub(crate) fn as_mut_ptr(&mut self) -> *mut T {
        self.data.as_ptr()
    }
}

impl<T: Copy> Drop for Scratch<T> {
    fn drop(&mut self) {
        if self.layout.size() != 0 {
            // SAFETY: allocated in `new` with this layout.
            unsafe { std::alloc::dealloc(self.base.as_ptr(), self.layout) };
        }
    }
}

/// An empty vector with room for `n` values, or `OutOfMemory`.
pub(crate) fn vec_with_capacity<T>(n: usize) -> Result<Vec<T>, FftError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| FftError::OutOfMemory)?;
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_and_usable() {
        for len in [0usize, 1, 3, 64, 1000] {
            let mut s = Scratch::<f64>::new(len).unwrap();
            let p = s.as_mut_ptr();
            if len > 0 {
                assert_eq!(p as usize % ALIGN, 0);
            }
            for i in 0..len {
                // SAFETY: `i` is in bounds.
                unsafe { p.add(i).write(i as f64) };
            }
        }
    }

    #[test]
    fn absurd_sizes_are_errors() {
        assert!(matches!(
            Scratch::<f64>::new(usize::MAX),
            Err(FftError::OutOfMemory)
        ));
        assert!(matches!(
            Scratch::<f64>::new(usize::MAX / 8),
            Err(FftError::OutOfMemory)
        ));
        assert!(matches!(
            vec_with_capacity::<f64>(usize::MAX),
            Err(FftError::OutOfMemory)
        ));
    }
}

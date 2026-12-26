//! Fallible allocation of tables and scratch space (`arr` of
//! `fft/pocketfft/pocketfft_hdronly.h`).

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

use rustynumpy_core::Result;
use rustynumpy_core::error::{Error, ErrorKind};

use super::num::{Cmplx, Real, Value};

/// What NumPy raises when pocketfft runs out of memory: a `MemoryError` without text.
pub(super) fn no_memory() -> Error {
    Error::new(ErrorKind::Memory, "")
}

/// Empty vector with room for `n` elements.
pub(super) fn table<T>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| no_memory())?;
    Ok(v)
}

/// Zeroed scratch memory that starts at a cache line.
///
/// Large blocks come from the operating system already zeroed, so nothing is written twice.
pub(super) struct Scratch<V> {
    block: *mut u8,
    layout: Layout,
    start: NonNull<V>,
    len: usize,
}

const LINE: usize = 64;

impl<V> Scratch<V> {
    /// `len` zeros.
    pub(super) fn new<T: Real>(len: usize) -> Result<Self>
    where
        V: Value<T>,
    {
        // SAFETY: zero bytes are valid for `Value` types.
        unsafe { Self::zeroed(len) }
    }

    /// # Safety
    /// `V` must be a `Copy` type for which zero bytes are valid.
    unsafe fn zeroed(len: usize) -> Result<Self> {
        const { assert!(align_of::<V>() <= LINE) };
        if len == 0 {
            let layout = Layout::new::<()>();
            return Ok(Scratch {
                block: std::ptr::null_mut(),
                layout,
                start: NonNull::dangling(),
                len,
            });
        }
        let size = len.checked_mul(size_of::<V>()).and_then(|s| s.checked_add(LINE));
        // An alignment above 16 would make the allocator clear the block by hand.
        let layout =
            size.and_then(|s| Layout::from_size_align(s, 16).ok()).ok_or_else(no_memory)?;
        // The layout has a nonzero size.
        let block = alloc_zeroed(layout);
        if block.is_null() {
            return Err(no_memory());
        }
        // The offset is below LINE, for which the block has room.
        let start = block.add(block.align_offset(LINE));
        Ok(Scratch { block, layout, start: NonNull::new(start).unwrap().cast(), len })
    }
}

impl<V> Scratch<Cmplx<V>> {
    /// `len` complex zeros.
    pub(super) fn complex<T: Real>(len: usize) -> Result<Self>
    where
        V: Value<T>,
    {
        // SAFETY: as in `new`.
        unsafe { Self::zeroed(len) }
    }
}

impl<V> Drop for Scratch<V> {
    fn drop(&mut self) {
        if !self.block.is_null() {
            // SAFETY: allocated in `zeroed` with this layout.
            unsafe { dealloc(self.block, self.layout) }
        }
    }
}

impl<V> Deref for Scratch<V> {
    type Target = [V];
    fn deref(&self) -> &[V] {
        // SAFETY: `start` is aligned and followed by `len` zeroed elements, and zero bytes
        // are a valid `Value`.
        unsafe { std::slice::from_raw_parts(self.start.as_ptr(), self.len) }
    }
}

impl<V> DerefMut for Scratch<V> {
    fn deref_mut(&mut self) -> &mut [V] {
        // SAFETY: as in `deref`; the block is not shared.
        unsafe { std::slice::from_raw_parts_mut(self.start.as_ptr(), self.len) }
    }
}

//! Memory for array data.
//!
//! Plain `malloc`/`calloc`, because the Python extension hands ownership of these
//! blocks to `ndarray` objects, which may resize or free them later.

use crate::error::{Error, Result};
use std::ptr::NonNull;

/// An owned block of memory for array elements. It frees the bytes but knows
/// nothing of references inside them; whoever owns `object` data must release
/// those first.
#[derive(Debug)]
pub struct Buffer {
    ptr: NonNull<u8>,
    size: usize,
}

// SAFETY: a Buffer is a uniquely owned allocation, like Box<[u8]>.
unsafe impl Send for Buffer {}
// SAFETY: shared access only exposes the address and size.
unsafe impl Sync for Buffer {}

#[cold]
fn out_of_memory(size: usize) -> Error {
    Error::memory(format!("Unable to allocate {}", human_size(size)))
}

/// Formats a byte count the way `_ArrayMemoryError` does.
pub fn human_size(bytes: usize) -> String {
    const UNITS: [&str; 7] = ["bytes", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB"];
    let mut unit = ((bytes.max(1).ilog2()) / 10) as usize;
    let mut value = bytes as f64 / (1u64 << (10 * unit)) as f64;
    // Rounding to three digits can reach 1024 of the smaller unit.
    if unit < UNITS.len() - 1 && format!("{value:.0}") == "1024" {
        unit += 1;
        value /= 1024.0;
    }
    if unit == 0 {
        return format!("{bytes} bytes");
    }
    let text = match value {
        v if v >= 100.0 => format!("{v:.0}."),
        v if v >= 10.0 => format!("{v:.1}"),
        v => format!("{v:.2}"),
    };
    format!("{text} {}", UNITS[unit])
}

impl Buffer {
    /// Allocates uninitialised memory. Zero bytes are rounded up to one so that
    /// the pointer is always unique and freeable.
    pub fn uninit(size: usize) -> Result<Buffer> {
        // SAFETY: malloc has no preconditions.
        let ptr = unsafe { libc::malloc(size.max(1)) } as *mut u8;
        Ok(Buffer { ptr: NonNull::new(ptr).ok_or_else(|| out_of_memory(size))?, size })
    }

    /// Allocates zeroed memory, lazily for large sizes.
    pub fn zeroed(size: usize) -> Result<Buffer> {
        // SAFETY: calloc has no preconditions.
        let ptr = unsafe { libc::calloc(size.max(1), 1) } as *mut u8;
        Ok(Buffer { ptr: NonNull::new(ptr).ok_or_else(|| out_of_memory(size))?, size })
    }

    /// Grows or shrinks the block, keeping its contents.
    pub fn resize(&mut self, size: usize) -> Result<()> {
        // SAFETY: ptr came from malloc/calloc/realloc and is still owned.
        let ptr = unsafe { libc::realloc(self.ptr.as_ptr().cast(), size.max(1)) } as *mut u8;
        self.ptr = NonNull::new(ptr).ok_or_else(|| out_of_memory(size))?;
        self.size = size;
        Ok(())
    }

    #[inline]
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.size
    }

    /// Gives up ownership; the caller must `free` the pointer.
    pub fn into_raw(self) -> *mut u8 {
        let ptr = self.ptr.as_ptr();
        std::mem::forget(self);
        ptr
    }

    /// Takes ownership of a block.
    ///
    /// # Safety
    /// `ptr` must come from the C allocator (`malloc`, `calloc`, `realloc`), be
    /// at least `size` bytes, and not be owned by anyone else.
    pub unsafe fn from_raw(ptr: NonNull<u8>, size: usize) -> Buffer {
        Buffer { ptr, size }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: ptr came from the C allocator and is uniquely owned.
        unsafe { libc::free(self.ptr.as_ptr().cast()) }
    }
}

#[cfg(test)]
mod tests {
    use super::human_size;

    #[test]
    fn sizes_read_like_numpys() {
        assert_eq!(human_size(1), "1 bytes");
        assert_eq!(human_size(1023), "1023 bytes");
        assert_eq!(human_size(1024), "1.00 KiB");
        assert_eq!(human_size(1024 * 1024 - 1), "1.00 MiB");
        assert_eq!(human_size((1024.0 * 1024.0 * 123.4) as usize), "123. MiB");
        assert_eq!(human_size(1 << 60), "1.00 EiB");
    }
}

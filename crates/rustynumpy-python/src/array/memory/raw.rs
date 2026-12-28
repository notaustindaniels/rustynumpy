//! CPython's raw memory domain backs both the public PyDataMem_* entry
//! points and the default ndarray allocator. Only the latter knows the
//! allocation size at release, so only that path can use the small cache.

use super::{PyTraceMalloc_Track, PyTraceMalloc_Untrack, TRACE_DOMAIN};
use pyo3::ffi;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::Mutex;

type Ptr = *mut c_void;
const RAW_DOMAIN: u32 = 0;
const NBUCKETS: usize = 1024;
const NBUCKETS_DIM: usize = 16;
const NCACHE: usize = 7;

// As in NumPy's alloc.c. A core operation can hand an owned block back
// from a detached thread. Never hold the lock when calling the allocator
// or the tracer. Contention simply bypasses the cache.
struct Bucket {
    blocks: [Ptr; NCACHE],
    count: usize,
}

// SAFETY: each entry owns one idle raw block. The CPython raw allocator
// permits releasing it on a different thread.
unsafe impl Send for Bucket {}

type Cache = [Mutex<Bucket>];
impl Bucket {
    const fn empty() -> Mutex<Self> {
        Mutex::new(Self {
            blocks: [null_mut(); NCACHE],
            count: 0,
        })
    }

    fn get(cache: &Cache, key: usize) -> Option<std::sync::MutexGuard<'_, Self>> {
        if cfg!(any(Py_GIL_DISABLED, rnp_memory_sanitizer)) || key == 0 {
            return None;
        }
        cache.get(key)?.try_lock().ok()
    }

    fn take(cache: &Cache, key: usize) -> Option<Ptr> {
        let mut bucket = Self::get(cache, key)?;
        let index = bucket.count.checked_sub(1)?;
        bucket.count = index;
        Some(std::mem::replace(&mut bucket.blocks[index], null_mut()))
    }

    /// # Safety
    /// Transfer one exclusively owned raw block of the indicated size.
    unsafe fn release(cache: &Cache, key: usize, block: Ptr) {
        if block.is_null() {
            return;
        }
        if let Some(mut bucket) = Self::get(cache, key)
            && bucket.count < NCACHE
        {
            let index = bucket.count;
            bucket.blocks[index] = block;
            bucket.count += 1;
            return;
        }
        // SAFETY: the caller owned the raw block and it was not cached.
        unsafe { ffi::PyMem_RawFree(block) };
    }
}

// Data buckets count bytes, dimension buckets count npy_intp values.
// The dimension blocks keep their CPython raw-domain trace.
static DATA: [Mutex<Bucket>; NBUCKETS] = [const { Bucket::empty() }; NBUCKETS];
static DIMENSIONS: [Mutex<Bucket>; NBUCKETS_DIM] = [const { Bucket::empty() }; NBUCKETS_DIM];

pub(crate) fn axes(ndim: usize) -> *mut isize {
    let count = 2 * ndim;
    if let Some(block) = Bucket::take(&DIMENSIONS, count) {
        return block.cast();
    }
    // SAFETY: ndim was validated against MAXDIMS before creating the layout.
    unsafe { ffi::PyMem_RawMalloc(count * size_of::<isize>()).cast() }
}

/// # Safety
/// Release a block created by axes(ndim), or null for a scalar.
pub(crate) unsafe fn free_axes(block: *mut isize, ndim: usize) {
    // SAFETY: guaranteed by the caller.
    unsafe { Bucket::release(&DIMENSIONS, 2 * ndim, block.cast()) };
}

/// A newly allocated block transfers from CPython's trace domain to
/// NumPy's. An ndarray adds its own trace when it takes ownership.
fn forget_raw(block: Ptr) -> bool {
    // SAFETY: the tracer takes an address as an integer and never reads it.
    !block.is_null() && unsafe { PyTraceMalloc_Untrack(RAW_DOMAIN, block.addr()) } != -2
}

unsafe fn public_block(block: Ptr, size: usize) -> Ptr {
    // SAFETY: the caller just acquired this block. On error no owner
    // has seen it yet.
    unsafe {
        if forget_raw(block) && PyTraceMalloc_Track(TRACE_DOMAIN, block.addr(), size) == -1 {
            ffi::PyMem_RawFree(block);
            return null_mut();
        }
    }
    block
}

pub(crate) extern "C" fn alloc(size: usize) -> Ptr {
    // SAFETY: raw allocation needs no attached interpreter.
    unsafe { public_block(ffi::PyMem_RawMalloc(size), size) }
}

pub(crate) extern "C" fn calloc(n: usize, width: usize) -> Ptr {
    let Some(size) = n.checked_mul(width) else {
        return null_mut();
    };
    // SAFETY: as for alloc, with the product checked above.
    unsafe { public_block(ffi::PyMem_RawCalloc(n, width), size) }
}

/// # Safety
/// The caller owns this PyDataMem block or passes null.
pub(crate) unsafe extern "C" fn realloc(block: Ptr, size: usize) -> Ptr {
    // SAFETY: a failure leaves the original block and its trace intact.
    unsafe {
        let old = block.addr();
        let new = ffi::PyMem_RawRealloc(block, size);
        if !new.is_null() && PyTraceMalloc_Untrack(TRACE_DOMAIN, old) != -2 && forget_raw(new) {
            // After realloc succeeds, the old address may be invalid.
            // A missing trace must not make the caller reuse that address.
            PyTraceMalloc_Track(TRACE_DOMAIN, new.addr(), size);
        }
        new
    }
}

/// # Safety
/// The caller transfers ownership of this PyDataMem block or passes null.
pub(crate) unsafe extern "C" fn free(block: Ptr) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        PyTraceMalloc_Untrack(TRACE_DOMAIN, block.addr());
        ffi::PyMem_RawFree(block);
    }
}

pub(super) extern "C" fn default_malloc(_ctx: Ptr, size: usize) -> Ptr {
    if let Some(block) = Bucket::take(&DATA, size) {
        return block;
    }
    // SAFETY: a fresh block, exclusively held here until returned.
    unsafe { fresh(ffi::PyMem_RawMalloc(size), size) }
}

pub(super) extern "C" fn default_calloc(ctx: Ptr, n: usize, width: usize) -> Ptr {
    let Some(size) = n.checked_mul(width) else {
        return null_mut();
    };
    if size < NBUCKETS {
        let block = default_malloc(ctx, size);
        if !block.is_null() {
            // SAFETY: clear even a previously used block in full.
            unsafe { block.cast::<u8>().write_bytes(0, size) };
        }
        return block;
    }
    // SAFETY: as for default_malloc, with the product checked above.
    unsafe { fresh(ffi::PyMem_RawCalloc(n, width), size) }
}

unsafe fn fresh(block: Ptr, _size: usize) -> Ptr {
    forget_raw(block);
    #[cfg(target_os = "linux")]
    if _size >= 1 << 22
        && !block.is_null()
        && crate::module::MADVISE_HUGEPAGE.load(std::sync::atomic::Ordering::Relaxed)
    {
        // As in NumPy, skip the first page and leave unsupported advice
        // to the kernel. MADV_HUGEPAGE never changes the contents.
        let offset = 4096 - block.addr() % 4096;
        // SAFETY: this range lies within the fresh allocation.
        unsafe { libc::madvise(block.byte_add(offset), _size - offset, libc::MADV_HUGEPAGE) };
    }
    block
}

pub(super) unsafe extern "C" fn default_realloc(_ctx: Ptr, block: Ptr, size: usize) -> Ptr {
    // SAFETY: guaranteed by the allocator contract.
    let new = unsafe { ffi::PyMem_RawRealloc(block, size) };
    forget_raw(new);
    new
}

pub(super) unsafe extern "C" fn default_free(_ctx: Ptr, block: Ptr, size: usize) {
    // SAFETY: guaranteed by the allocator contract.
    unsafe { Bucket::release(&DATA, size, block) };
}

//! Reference counted array memory.

use std::alloc::{Layout, alloc, alloc_zeroed, dealloc, handle_alloc_error};
use std::any::Any;
use std::ptr::NonNull;

use crate::dtype::DType;
use crate::object;

/// Alignment of every allocation made by the crate; enough for AVX-512.
pub const ALLOC_ALIGN: usize = 64;

/// A block of memory shared by an array and all views of it.
///
/// Dropping the last reference releases the elements (for dtypes that own
/// references) and then the memory or the foreign owner.
pub struct Storage {
    ptr: NonNull<u8>,
    nbytes: usize,
    owner: Owner,
    /// Contiguous elements to release on drop: `(dtype, count)`.
    items: Option<(DType, usize)>,
}

enum Owner {
    /// Allocated here with [`ALLOC_ALIGN`].
    Heap,
    /// Kept alive by a foreign object (mmap, Python buffer, `Vec`, ...).
    Foreign(#[allow(dead_code)] Box<dyn Any + Send + Sync>),
}

// The raw pointer is only ever dereferenced through `NdArray`, which is not
// `Send`; `Storage` itself just frees memory, which any thread may do.
unsafe impl Send for Storage {}
unsafe impl Sync for Storage {}

impl Storage {
    fn layout(nbytes: usize) -> Option<Layout> {
        Layout::from_size_align(nbytes.max(1), ALLOC_ALIGN).ok()
    }

    /// Allocate `nbytes` zeroed bytes (cheap for large blocks). Returns `None`
    /// if the size is not representable or the allocator refuses it.
    pub fn zeroed(nbytes: usize) -> Option<Storage> {
        let ptr = unsafe { alloc_zeroed(Self::layout(nbytes)?) };
        Some(Storage { ptr: NonNull::new(ptr)?, nbytes, owner: Owner::Heap, items: None })
    }

    /// Allocate `nbytes` uninitialised bytes.
    ///
    /// # Safety
    /// Every byte must be written before it is read.
    pub unsafe fn uninit(nbytes: usize) -> Option<Storage> {
        let ptr = unsafe { alloc(Self::layout(nbytes)?) };
        Some(Storage { ptr: NonNull::new(ptr)?, nbytes, owner: Owner::Heap, items: None })
    }

    /// Memory owned by something else, kept alive by `owner`.
    ///
    /// # Safety
    /// `ptr..ptr+nbytes` must stay valid, initialised and free of outstanding
    /// Rust references for as long as `owner` lives.
    pub unsafe fn foreign(
        ptr: *mut u8,
        nbytes: usize,
        owner: Box<dyn Any + Send + Sync>,
    ) -> Storage {
        Storage {
            ptr: NonNull::new(ptr).unwrap_or(NonNull::<u128>::dangling().cast()),
            nbytes,
            owner: Owner::Foreign(owner),
            items: None,
        }
    }

    /// Take ownership of a `Vec` without copying.
    pub fn from_vec<T: Copy + Send + Sync + 'static>(mut v: Vec<T>) -> Storage {
        let ptr = v.as_mut_ptr() as *mut u8;
        let nbytes = std::mem::size_of_val(v.as_slice());
        // Moving the `Vec` into the box does not move its heap buffer.
        unsafe { Storage::foreign(ptr, nbytes, Box::new(v)) }
    }

    /// Release `count` contiguous elements of `dtype` when dropped. The memory
    /// must be initialised (zero bytes count as empty references).
    pub(crate) fn set_items(&mut self, dtype: DType, count: usize) {
        debug_assert!(dtype.itemsize() * count <= self.nbytes);
        self.items = dtype.is_refcounted().then_some((dtype, count));
    }

    #[inline]
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }
    #[inline]
    pub fn nbytes(&self) -> usize {
        self.nbytes
    }
    /// Was the memory allocated by this crate (as opposed to borrowed)?
    pub fn is_heap(&self) -> bool {
        matches!(self.owner, Owner::Heap)
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        if let Some((dtype, count)) = self.items.take() {
            unsafe { object::release_elements(self.ptr.as_ptr(), &dtype, count) };
        }
        if let Owner::Heap = self.owner {
            match Self::layout(self.nbytes) {
                Some(layout) => unsafe { dealloc(self.ptr.as_ptr(), layout) },
                None => handle_alloc_error(Layout::new::<u8>()),
            }
        }
    }
}

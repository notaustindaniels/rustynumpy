//! Who owns the memory of an array.

use crate::Element;
use rustynumpy_core::alloc::Allocated;
use std::alloc::Layout;
use std::any::Any;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ptr::NonNull;
use std::sync::Arc;

/// Where an array has its memory from.
#[derive(Clone)]
pub(crate) enum Memory<'a> {
    Shared(Arc<Block>),
    /// From somebody who lends it for `'a`, and does not change it before that is over.
    Borrowed(PhantomData<&'a [u8]>),
}

impl Memory<'_> {
    /// Whether two arrays share their memory, so that neither can be changed while the other
    /// one exists.
    pub fn is_same_block(&self, other: &Memory<'_>) -> bool {
        match (self, other) {
            (Memory::Shared(a), Memory::Shared(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

/// Memory that arrays share. It is freed together with the last of them.
pub(crate) enum Block {
    /// From the engine, which got it from `malloc`. This also releases the memory that the
    /// elements own (`StringDType`), each exactly once, whatever part of it the arrays still
    /// show. The layout in here is the one it was allocated with, and never changes.
    Engine(Allocated),
    Vec(VecMemory),
    /// Memory of something else, which frees it when it is dropped.
    Owner(Owner),
}

impl Block {
    /// Whether the last array may write to it.
    pub fn is_writable(&self) -> bool {
        !matches!(self, Block::Owner(owner) if owner.is_read_only)
    }

    /// How large it is, if that is known.
    pub fn size(&self) -> Option<usize> {
        match self {
            Block::Engine(array) => Some(array.raw().nbytes()),
            Block::Vec(memory) => Some(memory.layout.size()),
            Block::Owner(_) => None,
        }
    }
}

/// Keeps memory alive that somebody else manages.
pub(crate) struct Owner {
    /// From a `Box`, but not one: to move a `Box` is to promise that nobody has pointers to
    /// what is inside, and there may be memory of the array.
    value: NonNull<dyn Any + Send + Sync>,
    is_read_only: bool,
}

// SAFETY: the value is `Send`, and only used to drop it.
unsafe impl Send for Owner {}
// SAFETY: as above.
unsafe impl Sync for Owner {}

impl Owner {
    pub fn new(value: Box<dyn Any + Send + Sync>, is_read_only: bool) -> Owner {
        Owner {
            value: NonNull::from(Box::leak(value)),
            is_read_only,
        }
    }

    /// Takes ownership of a value, and borrows a slice from where it stays from now on.
    pub fn lend<T: Element, O>(value: O) -> (Owner, *const [T])
    where
        O: AsRef<[T]> + Send + Sync + 'static,
    {
        let value = NonNull::from(Box::leak(Box::new(value)));
        let owner = Owner {
            value,
            is_read_only: true,
        };
        // SAFETY: the value is alive as long as the owner, and only borrowed until then.
        let slice: &[T] = unsafe { value.as_ref() }.as_ref();
        let slice: *const [T] = slice;
        (owner, slice)
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        // SAFETY: made from a `Box`, and not used after this.
        drop(unsafe { Box::from_raw(self.value.as_ptr()) });
    }
}

/// The memory of a `Vec`. Rust's allocator wants it back with the layout it was requested with,
/// so that it cannot become a [`Buffer`](rustynumpy_core::alloc::Buffer) of the engine.
pub(crate) struct VecMemory {
    start: NonNull<u8>,
    /// For the capacity of the vector, not its length.
    layout: Layout,
}

// SAFETY: plain memory that is owned by this. The elements are `Send` and `Sync`.
unsafe impl Send for VecMemory {}
// SAFETY: as above.
unsafe impl Sync for VecMemory {}

impl VecMemory {
    pub fn new<T: Element>(vec: Vec<T>) -> VecMemory {
        let mut vec = ManuallyDrop::new(vec);
        let layout = Layout::array::<T>(vec.capacity()).expect("the vector has this layout");
        // This pointer may be used for the whole capacity, unlike that of `as_mut_slice`.
        let start = NonNull::new(vec.as_mut_ptr().cast()).expect("vectors have a pointer");
        VecMemory { start, layout }
    }

    pub fn start(&self) -> *mut u8 {
        self.start.as_ptr()
    }

    /// Makes a vector again, if `data` is where the memory starts, and Rust allows it for this
    /// type: `u64` and `f64` can take each other's memory, `u8` and `f64` cannot.
    ///
    /// # Safety
    /// There must be `len` valid values of `T` in the memory.
    pub unsafe fn into_vec<T: Element>(
        self,
        data: *mut u8,
        len: usize,
    ) -> Result<Vec<T>, VecMemory> {
        let (layout, size) = (self.layout, size_of::<T>());
        if data != self.start()
            || layout.align() != align_of::<T>()
            || !layout.size().is_multiple_of(size)
        {
            return Err(self);
        }
        let start = ManuallyDrop::new(self).start;
        // SAFETY: the global allocator gave us this memory, with the alignment of `T` and room
        // for this many elements. (Without any there is no memory, and `start` is aligned.) The
        // caller says that `len` of them are valid.
        Ok(unsafe { Vec::from_raw_parts(start.as_ptr().cast(), len, layout.size() / size) })
    }
}

impl Drop for VecMemory {
    fn drop(&mut self) {
        if self.layout.size() != 0 {
            // SAFETY: allocated by a vector, which has this layout.
            unsafe { std::alloc::dealloc(self.start.as_ptr(), self.layout) }
        }
    }
}

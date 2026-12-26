//! Reference counted array memory.
//!
//! Small blocks are recycled through a per-thread cache, because arrays are
//! created and dropped all the time. Large blocks come straight from `calloc`,
//! which hands out zero pages that cost nothing until they are touched.

use std::alloc::{Layout, alloc, alloc_zeroed, dealloc, realloc};
use std::any::Any;
use std::cell::{Cell, UnsafeCell};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::dtype::DType;
use crate::object;

/// Alignment of the data of every block allocated by the crate; enough for AVX-512.
pub const ALLOC_ALIGN: usize = 64;

/// Handle to a block of memory shared by an array and all views of it. Cloning
/// shares the block.
///
/// Neither `Send` nor `Sync`: elements are written without synchronisation, and
/// dropping the last handle may release objects.
pub struct Storage(NonNull<Block>);

/// Block header. Memory allocated here is one allocation: this header, padding,
/// then the data.
#[repr(C)]
struct Block {
    refs: AtomicUsize,
    ptr: *mut u8,
    nbytes: usize,
    kind: Kind,
    /// May this memory be written at all?
    writeable: bool,
    /// Has the array that allocated the memory been made read-only?
    owner_read_only: Cell<bool>,
    /// Contiguous elements to release on drop.
    items: Option<Box<(DType, usize)>>,
}

enum Kind {
    /// Small block of a size class, recycled through the thread's free list.
    Small(u8),
    /// `malloc`/`calloc` block of this many bytes in total.
    Large(usize),
    /// Header only; the data was a `Vec` with this allocation layout.
    Vec(Layout),
    /// Header only; the data is kept alive by a foreign object.
    Foreign(#[allow(dead_code)] Box<dyn Any + Send + Sync>),
}

const HDR: usize = size_of::<Block>().next_multiple_of(ALLOC_ALIGN);
/// `malloc` guarantees 16 bytes, so this much padding always suffices.
const PAD: usize = ALLOC_ALIGN - 16;
const SMALL_MAX: usize = 1024;
const CLASSES: usize = SMALL_MAX / 64;
const DEPTH: usize = 8;

struct Cache {
    len: [u8; CLASSES],
    blocks: [[*mut u8; DEPTH]; CLASSES],
}
impl Drop for Cache {
    fn drop(&mut self) {
        for c in 0..CLASSES {
            for i in 0..std::mem::replace(&mut self.len[c], DEPTH as u8) as usize {
                unsafe { dealloc(self.blocks[c][i], small_layout(c)) }
            }
        }
    }
}
thread_local! {
    static CACHE: UnsafeCell<Cache> = const {
        UnsafeCell::new(Cache { len: [0; CLASSES], blocks: [[std::ptr::null_mut(); DEPTH]; CLASSES] })
    };
}

const fn small_layout(class: usize) -> Layout {
    unsafe { Layout::from_size_align_unchecked(HDR + (class + 1) * 64, ALLOC_ALIGN) }
}

/// Ask for huge pages for blocks of 4 MiB and more, as NumPy does.
#[inline]
fn advise_huge(p: *mut u8, len: usize) {
    #[cfg(all(target_os = "linux", not(miri)))]
    if len >= 1 << 22 {
        unsafe extern "C" {
            fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
        }
        let off = 4096 - p as usize % 4096;
        unsafe { madvise(p.add(off), len - off, 14) };
    }
    #[cfg(not(all(target_os = "linux", not(miri))))]
    let _ = (p, len);
}

impl Storage {
    #[inline]
    fn allocate(nbytes: usize, zero: bool) -> Option<Storage> {
        if nbytes <= SMALL_MAX {
            let class = nbytes.saturating_sub(1) / 64;
            let cached = CACHE.try_with(|c| unsafe {
                let c = &mut *c.get();
                let n = c.len[class] as usize;
                if n == 0 {
                    return std::ptr::null_mut();
                }
                c.len[class] = n as u8 - 1;
                c.blocks[class][n - 1]
            });
            let mut raw = cached.unwrap_or(std::ptr::null_mut());
            if raw.is_null() {
                raw = unsafe { alloc(small_layout(class)) };
            }
            let block = NonNull::new(raw as *mut Block)?;
            unsafe {
                let ptr = raw.add(HDR);
                if zero {
                    ptr.write_bytes(0, nbytes);
                }
                let (refs, kind) = (AtomicUsize::new(1), Kind::Small(class as u8));
                block.write(Block {
                    refs,
                    ptr,
                    nbytes,
                    kind,
                    writeable: true,
                    owner_read_only: Cell::new(false),
                    items: None,
                });
            }
            return Some(Storage(block));
        }
        let total = nbytes.checked_add(HDR + PAD)?;
        let layout = Layout::from_size_align(total, 16).ok()?;
        // Alignment 16 reaches plain `calloc`: untouched pages stay unmapped.
        let raw = unsafe { if zero { alloc_zeroed(layout) } else { alloc(layout) } };
        let block = NonNull::new(raw as *mut Block)?;
        advise_huge(raw, total);
        unsafe {
            let data = raw.add(HDR);
            let ptr = data.add(data.align_offset(ALLOC_ALIGN));
            let (refs, kind) = (AtomicUsize::new(1), Kind::Large(total));
            block.write(Block {
                refs,
                ptr,
                nbytes,
                kind,
                writeable: true,
                owner_read_only: Cell::new(false),
                items: None,
            });
        }
        Some(Storage(block))
    }

    fn header(ptr: *mut u8, nbytes: usize, kind: Kind, writeable: bool) -> Storage {
        let b = Block {
            refs: AtomicUsize::new(1),
            ptr,
            nbytes,
            kind,
            writeable,
            owner_read_only: Cell::new(false),
            items: None,
        };
        Storage(NonNull::from(Box::leak(Box::new(b))))
    }

    /// Allocate `nbytes` zeroed bytes. Large blocks are zeroed lazily by the
    /// operating system.
    pub fn zeroed(nbytes: usize) -> Option<Storage> {
        Self::allocate(nbytes, true)
    }

    /// Allocate `nbytes` uninitialised bytes.
    ///
    /// # Safety
    /// Every byte must be written before it is read.
    pub unsafe fn uninit(nbytes: usize) -> Option<Storage> {
        Self::allocate(nbytes, false)
    }

    /// Change the size of a large block of plain data that nobody else uses; new bytes are zero.
    /// The system often does so without copying. Returns false if this is no such block or
    /// there is no memory: then nothing happens.
    pub(crate) fn try_resize(&mut self, nbytes: usize) -> bool {
        let block = self.block();
        let Kind::Large(old_total) = block.kind else { return false };
        if nbytes <= SMALL_MAX || !self.is_unique() || block.items.is_some() {
            return false;
        }
        let (old_ptr, old_nbytes) = (block.ptr, block.nbytes);
        let raw = self.0.as_ptr() as *mut u8;
        let Some(total) = nbytes.checked_add(HDR + PAD) else { return false };
        if Layout::from_size_align(total, 16).is_err() {
            return false;
        }
        // SAFETY: `Kind::Large` blocks have this layout. The header moves with the data, and
        // this is the only handle, so no other pointer to the block is left behind. Data of
        // `nbytes` fits wherever it is aligned, as `total` has room for the padding.
        unsafe {
            let old_offset = old_ptr.offset_from(raw) as usize;
            let raw = realloc(raw, Layout::from_size_align_unchecked(old_total, 16), total);
            let Some(block) = NonNull::new(raw as *mut Block) else { return false };
            self.0 = block;
            let data = raw.add(HDR);
            let ptr = data.add(data.align_offset(ALLOC_ALIGN));
            let kept = old_nbytes.min(nbytes);
            // The new address can need other padding.
            if ptr != raw.add(old_offset) {
                ptr.copy_from(raw.add(old_offset), kept);
            }
            ptr.add(kept).write_bytes(0, nbytes - kept);
            let block = self.0.as_mut();
            block.ptr = ptr;
            block.nbytes = nbytes;
            block.kind = Kind::Large(total);
        }
        true
    }

    /// Memory owned by something else, kept alive by `owner`.
    ///
    /// `writeable` says whether the memory may be written at all; it must be
    /// `false` for `&'static [T]`, `Arc<[T]>`, Python `bytes`, read-only maps, ...
    ///
    /// # Safety
    /// `ptr..ptr+nbytes` must stay valid, initialised and free of outstanding
    /// Rust references for as long as `owner` lives. `owner` must not be a
    /// `Box<T>` whose contents are this memory: moving a `Box` invalidates
    /// pointers into it (a `Vec` is fine). Memory with references (objects,
    /// `StringDType`) needs [`Storage::with_references`], or safe views could see
    /// them as plain bytes.
    pub unsafe fn foreign(
        ptr: *mut u8,
        nbytes: usize,
        writeable: bool,
        owner: Box<dyn Any + Send + Sync>,
    ) -> Storage {
        let ptr = if ptr.is_null() { NonNull::<u128>::dangling().as_ptr().cast() } else { ptr };
        Self::header(ptr, nbytes, Kind::Foreign(owner), writeable)
    }

    /// Say that this foreign memory is a sequence of elements of `dtype`, which
    /// contains references. They stay the business of the owner.
    pub fn with_references(mut self, dtype: &DType) -> Storage {
        assert!(matches!(self.block().kind, Kind::Foreign(_)) && self.is_unique());
        self.set_items(dtype, 0);
        self
    }

    /// Take ownership of a `Vec` without copying.
    pub fn from_vec<T: Copy + Send + Sync + 'static>(v: Vec<T>) -> Storage {
        let mut v = std::mem::ManuallyDrop::new(v);
        let nbytes = std::mem::size_of_val(v.as_slice());
        let layout = Layout::array::<T>(v.capacity()).unwrap();
        Self::header(v.as_mut_ptr() as *mut u8, nbytes, Kind::Vec(layout), true)
    }

    /// Release `count` contiguous elements of `dtype` when dropped. The memory
    /// must be zeroed or hold initialised elements by then.
    pub(crate) fn set_items(&mut self, dtype: &DType, count: usize) {
        debug_assert!(self.is_unique() && dtype.itemsize() * count <= self.nbytes());
        let items = dtype.is_refcounted().then(|| Box::new((dtype.clone(), count)));
        unsafe { self.0.as_mut().items = items };
    }

    #[inline]
    fn block(&self) -> &Block {
        unsafe { self.0.as_ref() }
    }
    #[inline]
    pub fn as_ptr(&self) -> *mut u8 {
        self.block().ptr
    }
    #[inline]
    pub fn nbytes(&self) -> usize {
        self.block().nbytes
    }
    /// Is this the only handle to the block?
    #[inline]
    pub fn is_unique(&self) -> bool {
        self.block().refs.load(Ordering::Acquire) == 1
    }
    /// Do both handles refer to the same block?
    #[inline]
    pub fn ptr_eq(&self, other: &Storage) -> bool {
        self.0 == other.0
    }
    /// Can the memory only be reached through this block (as opposed to memory
    /// borrowed from someone else)?
    pub fn is_exclusive(&self) -> bool {
        !matches!(self.block().kind, Kind::Foreign(_))
    }
    /// May the memory be written at all?
    #[inline]
    pub fn is_writeable(&self) -> bool {
        self.block().writeable
    }
    /// Did the array that owns the memory become read-only? Then views cannot be
    /// made writeable, although writeable ones stay so.
    pub(crate) fn is_owner_read_only(&self) -> bool {
        self.block().owner_read_only.get()
    }
    pub(crate) fn set_owner_read_only(&self, value: bool) {
        self.block().owner_read_only.set(value);
    }
    /// Dtype of the elements of refcounted memory, `None` for plain data.
    pub(crate) fn items_dtype(&self) -> Option<&DType> {
        self.block().items.as_ref().map(|i| &i.0).filter(|d| d.itemsize() > 0)
    }

    #[cold]
    #[inline(never)]
    unsafe fn free_slow(&mut self) {
        unsafe {
            let raw = self.0.as_ptr();
            if let Some(items) = (*raw).items.take() {
                object::release_elements((*raw).ptr, &items.0, items.1);
            }
            match (*raw).kind {
                Kind::Small(c) => dealloc(raw as *mut u8, small_layout(c as usize)),
                Kind::Large(total) => {
                    dealloc(raw as *mut u8, Layout::from_size_align_unchecked(total, 16))
                }
                Kind::Vec(layout) => {
                    if layout.size() > 0 {
                        dealloc((*raw).ptr, layout);
                    }
                    drop(Box::from_raw(raw));
                }
                Kind::Foreign(_) => drop(Box::from_raw(raw)),
            }
        }
    }
}

impl Clone for Storage {
    #[inline]
    fn clone(&self) -> Storage {
        if self.block().refs.fetch_add(1, Ordering::Relaxed) > isize::MAX as usize {
            std::process::abort();
        }
        Storage(self.0)
    }
}

impl Drop for Storage {
    #[inline]
    fn drop(&mut self) {
        let b = self.block();
        // The only owner can skip the atomic read-modify-write.
        if b.refs.load(Ordering::Acquire) != 1 && b.refs.fetch_sub(1, Ordering::AcqRel) != 1 {
            return;
        }
        if let (Kind::Small(class), None) = (&b.kind, &b.items) {
            let (class, raw) = (*class as usize, self.0.as_ptr() as *mut u8);
            let kept = CACHE.try_with(|c| unsafe {
                let c = &mut *c.get();
                let n = c.len[class] as usize;
                if n == DEPTH {
                    return false;
                }
                c.blocks[class][n] = raw;
                c.len[class] = n as u8 + 1;
                true
            });
            if kept == Ok(true) {
                return;
            }
        }
        unsafe { self.free_slow() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_are_aligned_zeroed_shared_and_recycled() {
        let large: &[usize] = if cfg!(miri) { &[] } else { &[1 << 20, (4 << 20) + 3] };
        for &n in [0usize, 1, 63, 64, 65, 1023, 1024, 1025, 5000].iter().chain(large) {
            for _ in 0..3 {
                let s = Storage::zeroed(n).unwrap();
                assert_eq!(s.as_ptr() as usize % ALLOC_ALIGN, 0);
                assert_eq!(s.nbytes(), n);
                for i in 0..n {
                    assert_eq!(unsafe { *s.as_ptr().add(i) }, 0);
                    unsafe { *s.as_ptr().add(i) = 0xff };
                }
                let t = s.clone();
                assert!(!s.is_unique() && s.ptr_eq(&t));
                drop(s);
                assert!(t.is_unique());
            }
        }
        assert!(Storage::zeroed(usize::MAX - 10).is_none());
        std::thread::spawn(|| (0..100).for_each(|i| drop(Storage::zeroed(i * 11)))).join().unwrap();
        drop((0..40).map(|_| Storage::zeroed(100).unwrap()).collect::<Vec<_>>());
        let v = Storage::from_vec(vec![1u32, 2, 3]);
        assert!(!v.clone().try_resize(2000));
        assert_eq!(v.nbytes(), 12);
        Storage::from_vec(Vec::<u64>::new());
    }

    #[test]
    fn large_blocks_change_their_size() {
        let mut s = Storage::zeroed(1500).unwrap();
        // SAFETY: the block has this many bytes, all of them initialised.
        let bytes = |s: &Storage| unsafe { std::slice::from_raw_parts_mut(s.as_ptr(), s.nbytes()) };
        bytes(&s).fill(7);
        let sizes: &[usize] =
            if cfg!(miri) { &[3000, 1100] } else { &[3000, 9 << 20, 70_000, 1100] };
        for &n in sizes {
            let kept = s.nbytes().min(n);
            assert!(s.try_resize(n));
            assert_eq!((s.nbytes(), s.as_ptr() as usize % ALLOC_ALIGN), (n, 0));
            assert!(bytes(&s)[..kept].iter().all(|&b| b == 7));
            assert!(bytes(&s)[kept..].iter().all(|&b| b == 0));
            bytes(&s).fill(7);
        }
        let shared = s.clone();
        assert!(!s.try_resize(5000));
        drop(shared);
        assert!(!s.try_resize(10) && !s.try_resize(usize::MAX - 5));
        assert!(!Storage::zeroed(10).unwrap().try_resize(5000));
        assert_eq!(bytes(&s), [7; 1100]);
    }
}

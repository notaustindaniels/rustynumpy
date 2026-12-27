//! The views of memory that the comparison sorts permute.
//!
//! NumPy writes every algorithm four times: for typed values, for typed indices
//! and for both with a comparison function (`quicksort_`, `aquicksort_`,
//! `npy_quicksort_impl`, `npy_aquicksort_impl`, ...). Here each algorithm is
//! written once against the [`Seq`] trait, which has one implementation per
//! variant.

use crate::error::NoMemory;
use crate::key::{Kind, Rank, SortKey, before};
use core::cmp::Ordering;
use core::convert::Infallible;
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ptr;
use std::alloc::{Layout, alloc, dealloc};

/// A mutable sequence of elements that can be compared, moved and held aside.
///
/// # Safety
///
/// All methods take positions that the caller guarantees to be in bounds. An
/// implementation must keep the sequence a permutation of its original contents
/// as long as the caller puts back what it takes out.
pub(crate) trait Seq {
    /// Error of a failed comparison.
    type Err;
    /// An element that was copied out of the sequence. At most one is live at a
    /// time, so implementations may keep the bytes in a scratch buffer.
    type Held: Copy;
    /// Whether comparisons are so fast that it pays to make more of them in order to
    /// save branches. They must not fail or have side effects in this case.
    const CHEAP: bool;

    /// `cmp(seq[i], seq[j]) < 0`
    unsafe fn lt(&mut self, i: usize, j: usize) -> Result<bool, Self::Err>;
    /// `cmp(seq[i], seq[j]) <= 0`
    unsafe fn le(&mut self, i: usize, j: usize) -> Result<bool, Self::Err>;
    /// Copies element `i` out of the sequence.
    unsafe fn hold(&mut self, i: usize) -> Self::Held;
    /// Overwrites element `i` with a held one.
    unsafe fn put(&mut self, i: usize, held: Self::Held);
    /// `cmp(seq[i], held) < 0`
    unsafe fn lt_held(&mut self, i: usize, held: Self::Held) -> Result<bool, Self::Err>;
    /// `cmp(held, seq[i]) < 0`
    unsafe fn held_lt(&mut self, held: Self::Held, i: usize) -> Result<bool, Self::Err>;
    /// Exchanges two elements, which may be the same one.
    unsafe fn swap(&mut self, i: usize, j: usize);
    /// Overwrites element `dst` with element `src`.
    unsafe fn copy(&mut self, dst: usize, src: usize);
}

/// A [`Seq`] with a side buffer to merge from.
pub(crate) trait MergeSeq: Seq {
    /// Makes sure that the buffer has room for `n` elements.
    fn reserve(&mut self, n: usize) -> Result<(), NoMemory>;
    /// `buffer[..n] = seq[src..src + n]`
    unsafe fn save(&mut self, src: usize, n: usize);
    /// `seq[dst..dst + n] = buffer[k..k + n]`
    unsafe fn restore(&mut self, dst: usize, k: usize, n: usize);
    /// `cmp(seq[i], buffer[k]) < 0`
    unsafe fn lt_saved(&mut self, i: usize, k: usize) -> Result<bool, Self::Err>;
    /// `cmp(buffer[k], seq[i]) < 0`
    unsafe fn saved_lt(&mut self, k: usize, i: usize) -> Result<bool, Self::Err>;
}

/// Unwraps the result of an algorithm whose comparisons cannot fail.
#[inline(always)]
pub(crate) fn infallible<T>(r: Result<T, Infallible>) -> T {
    match r {
        Ok(x) => x,
        Err(e) => match e {},
    }
}

/// Uninitialised heap memory for `n` elements, reporting failure instead of
/// aborting.
pub(crate) struct Buffer<T> {
    data: Vec<MaybeUninit<T>>,
    /// Start of `data`. Kept separately so that reading it needs no mutable
    /// borrow.
    ptr: *mut T,
}

impl<T: Copy> Buffer<T> {
    pub(crate) const fn new() -> Buffer<T> {
        Buffer {
            data: Vec::new(),
            ptr: ptr::dangling_mut(),
        }
    }

    pub(crate) fn with_len(n: usize) -> Result<Buffer<T>, NoMemory> {
        let mut buffer = Buffer::new();
        buffer.reserve(n)?;
        Ok(buffer)
    }

    /// Makes room for `n` elements. The contents are lost.
    pub(crate) fn reserve(&mut self, n: usize) -> Result<(), NoMemory> {
        if n > self.data.capacity() {
            self.data = Vec::new();
            self.data.try_reserve_exact(n).map_err(|_| NoMemory)?;
            self.ptr = self.data.as_mut_ptr().cast();
        }
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn ptr(&self) -> *mut T {
        self.ptr
    }
}

/// Whether keys compare without branches. The order of complex numbers has too many
/// cases for that.
const fn cheap(kind: Kind) -> bool {
    !matches!(kind, Kind::C64 | Kind::C128 | Kind::ComplexExtended)
}

/// Typed values sorted in place.
pub(crate) struct Values<T, const DESC: bool> {
    base: *mut T,
    buffer: Buffer<T>,
}

impl<T: SortKey, const DESC: bool> Values<T, DESC> {
    pub(crate) fn new(base: *mut T) -> Self {
        Values {
            base,
            buffer: Buffer::new(),
        }
    }
}

impl<T: SortKey, const DESC: bool> Seq for Values<T, DESC> {
    type Err = Infallible;
    type Held = T;
    const CHEAP: bool = cheap(T::KIND);

    #[inline(always)]
    unsafe fn lt(&mut self, i: usize, j: usize) -> Result<bool, Infallible> {
        unsafe { Ok(before::<T, DESC>(&*self.base.add(i), &*self.base.add(j))) }
    }
    #[inline(always)]
    unsafe fn le(&mut self, i: usize, j: usize) -> Result<bool, Infallible> {
        unsafe { Ok(!before::<T, DESC>(&*self.base.add(j), &*self.base.add(i))) }
    }
    #[inline(always)]
    unsafe fn hold(&mut self, i: usize) -> T {
        unsafe { *self.base.add(i) }
    }
    #[inline(always)]
    unsafe fn put(&mut self, i: usize, held: T) {
        unsafe { *self.base.add(i) = held }
    }
    #[inline(always)]
    unsafe fn lt_held(&mut self, i: usize, held: T) -> Result<bool, Infallible> {
        unsafe { Ok(before::<T, DESC>(&*self.base.add(i), &held)) }
    }
    #[inline(always)]
    unsafe fn held_lt(&mut self, held: T, i: usize) -> Result<bool, Infallible> {
        unsafe { Ok(before::<T, DESC>(&held, &*self.base.add(i))) }
    }
    #[inline(always)]
    unsafe fn swap(&mut self, i: usize, j: usize) {
        unsafe { ptr::swap(self.base.add(i), self.base.add(j)) }
    }
    #[inline(always)]
    unsafe fn copy(&mut self, dst: usize, src: usize) {
        unsafe { *self.base.add(dst) = *self.base.add(src) }
    }
}

impl<T: SortKey, const DESC: bool> MergeSeq for Values<T, DESC> {
    fn reserve(&mut self, n: usize) -> Result<(), NoMemory> {
        self.buffer.reserve(n)
    }
    #[inline(always)]
    unsafe fn save(&mut self, src: usize, n: usize) {
        unsafe { ptr::copy_nonoverlapping(self.base.add(src), self.buffer.ptr(), n) }
    }
    #[inline(always)]
    unsafe fn restore(&mut self, dst: usize, k: usize, n: usize) {
        unsafe {
            ptr::copy_nonoverlapping(self.buffer.ptr().add(k), self.base.add(dst), n);
        }
    }
    #[inline(always)]
    unsafe fn lt_saved(&mut self, i: usize, k: usize) -> Result<bool, Infallible> {
        unsafe {
            Ok(before::<T, DESC>(
                &*self.base.add(i),
                &*self.buffer.ptr().add(k),
            ))
        }
    }
    #[inline(always)]
    unsafe fn saved_lt(&mut self, k: usize, i: usize) -> Result<bool, Infallible> {
        unsafe {
            Ok(before::<T, DESC>(
                &*self.buffer.ptr().add(k),
                &*self.base.add(i),
            ))
        }
    }
}

/// Indices along with the ranks of their keys, both in the same order. The result is
/// that of sorting [`Indices`]. It takes less time because ranks are easier to compare
/// than most keys, and because they do not have to be looked up at random.
pub(crate) struct RankedIndices<R> {
    ranks: *mut R,
    base: *mut isize,
}

impl<R: Rank> RankedIndices<R> {
    pub(crate) fn new(ranks: *mut R, base: *mut isize) -> Self {
        RankedIndices { ranks, base }
    }
}

impl<R: Rank> Seq for RankedIndices<R> {
    type Err = Infallible;
    type Held = (R, isize);
    const CHEAP: bool = true;

    #[inline(always)]
    unsafe fn lt(&mut self, i: usize, j: usize) -> Result<bool, Infallible> {
        unsafe { Ok(*self.ranks.add(i) < *self.ranks.add(j)) }
    }
    #[inline(always)]
    unsafe fn le(&mut self, i: usize, j: usize) -> Result<bool, Infallible> {
        unsafe { Ok(*self.ranks.add(i) <= *self.ranks.add(j)) }
    }
    #[inline(always)]
    unsafe fn hold(&mut self, i: usize) -> (R, isize) {
        unsafe { (*self.ranks.add(i), *self.base.add(i)) }
    }
    #[inline(always)]
    unsafe fn put(&mut self, i: usize, held: (R, isize)) {
        unsafe {
            *self.ranks.add(i) = held.0;
            *self.base.add(i) = held.1;
        }
    }
    #[inline(always)]
    unsafe fn lt_held(&mut self, i: usize, held: (R, isize)) -> Result<bool, Infallible> {
        unsafe { Ok(*self.ranks.add(i) < held.0) }
    }
    #[inline(always)]
    unsafe fn held_lt(&mut self, held: (R, isize), i: usize) -> Result<bool, Infallible> {
        unsafe { Ok(held.0 < *self.ranks.add(i)) }
    }
    #[inline(always)]
    unsafe fn swap(&mut self, i: usize, j: usize) {
        unsafe {
            ptr::swap(self.ranks.add(i), self.ranks.add(j));
            ptr::swap(self.base.add(i), self.base.add(j));
        }
    }
    #[inline(always)]
    unsafe fn copy(&mut self, dst: usize, src: usize) {
        unsafe {
            *self.ranks.add(dst) = *self.ranks.add(src);
            *self.base.add(dst) = *self.base.add(src);
        }
    }
}

/// Indices sorted by the typed keys they refer to.
pub(crate) struct Indices<T, const DESC: bool> {
    base: *mut isize,
    keys: *const T,
    buffer: Buffer<isize>,
}

impl<T: SortKey, const DESC: bool> Indices<T, DESC> {
    pub(crate) fn new(base: *mut isize, keys: *const T) -> Self {
        Indices {
            base,
            keys,
            buffer: Buffer::new(),
        }
    }

    #[inline(always)]
    unsafe fn key(&self, i: usize) -> T {
        unsafe { *self.keys.offset(*self.base.add(i)) }
    }
}

impl<T: SortKey, const DESC: bool> Seq for Indices<T, DESC> {
    type Err = Infallible;
    /// The key travels with its index so that it is loaded only once.
    type Held = (T, isize);
    const CHEAP: bool = cheap(T::KIND);

    #[inline(always)]
    unsafe fn lt(&mut self, i: usize, j: usize) -> Result<bool, Infallible> {
        unsafe { Ok(before::<T, DESC>(&self.key(i), &self.key(j))) }
    }
    #[inline(always)]
    unsafe fn le(&mut self, i: usize, j: usize) -> Result<bool, Infallible> {
        unsafe { Ok(!before::<T, DESC>(&self.key(j), &self.key(i))) }
    }
    #[inline(always)]
    unsafe fn hold(&mut self, i: usize) -> (T, isize) {
        unsafe { (self.key(i), *self.base.add(i)) }
    }
    #[inline(always)]
    unsafe fn put(&mut self, i: usize, held: (T, isize)) {
        unsafe { *self.base.add(i) = held.1 }
    }
    #[inline(always)]
    unsafe fn lt_held(&mut self, i: usize, held: (T, isize)) -> Result<bool, Infallible> {
        unsafe { Ok(before::<T, DESC>(&self.key(i), &held.0)) }
    }
    #[inline(always)]
    unsafe fn held_lt(&mut self, held: (T, isize), i: usize) -> Result<bool, Infallible> {
        unsafe { Ok(before::<T, DESC>(&held.0, &self.key(i))) }
    }
    #[inline(always)]
    unsafe fn swap(&mut self, i: usize, j: usize) {
        unsafe { ptr::swap(self.base.add(i), self.base.add(j)) }
    }
    #[inline(always)]
    unsafe fn copy(&mut self, dst: usize, src: usize) {
        unsafe { *self.base.add(dst) = *self.base.add(src) }
    }
}

impl<T: SortKey, const DESC: bool> MergeSeq for Indices<T, DESC> {
    fn reserve(&mut self, n: usize) -> Result<(), NoMemory> {
        self.buffer.reserve(n)
    }
    #[inline(always)]
    unsafe fn save(&mut self, src: usize, n: usize) {
        unsafe { ptr::copy_nonoverlapping(self.base.add(src), self.buffer.ptr(), n) }
    }
    #[inline(always)]
    unsafe fn restore(&mut self, dst: usize, k: usize, n: usize) {
        unsafe {
            ptr::copy_nonoverlapping(self.buffer.ptr().add(k), self.base.add(dst), n);
        }
    }
    #[inline(always)]
    unsafe fn lt_saved(&mut self, i: usize, k: usize) -> Result<bool, Infallible> {
        unsafe {
            let saved = *self.keys.offset(*self.buffer.ptr().add(k));
            Ok(before::<T, DESC>(&self.key(i), &saved))
        }
    }
    #[inline(always)]
    unsafe fn saved_lt(&mut self, k: usize, i: usize) -> Result<bool, Infallible> {
        unsafe {
            let saved = *self.keys.offset(*self.buffer.ptr().add(k));
            Ok(before::<T, DESC>(&saved, &self.key(i)))
        }
    }
}

/// Alignment of the scratch memory that comparison functions may be handed
/// pointers into. Matches what `malloc` guarantees to NumPy.
const SCRATCH_ALIGN: usize = 16;

/// Raw heap memory with [`SCRATCH_ALIGN`].
struct Bytes {
    ptr: *mut u8,
    size: usize,
}

impl Bytes {
    const fn empty() -> Bytes {
        Bytes {
            ptr: ptr::null_mut(),
            size: 0,
        }
    }

    fn alloc(size: usize) -> Result<Bytes, NoMemory> {
        if size == 0 {
            return Ok(Bytes::empty());
        }
        let layout = Layout::from_size_align(size, SCRATCH_ALIGN).map_err(|_| NoMemory)?;
        // SAFETY: the layout has a nonzero size.
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            Err(NoMemory)
        } else {
            Ok(Bytes { ptr, size })
        }
    }
}

impl Drop for Bytes {
    fn drop(&mut self) {
        if self.size != 0 {
            // SAFETY: allocated in `alloc` with this very layout.
            unsafe {
                dealloc(
                    self.ptr,
                    Layout::from_size_align_unchecked(self.size, SCRATCH_ALIGN),
                );
            }
        }
    }
}

/// Elements of `size` bytes sorted in place by a comparison function.
pub(crate) struct Items<E, F> {
    base: *mut u8,
    size: usize,
    cmp: F,
    /// Holds the one element taken out of the sequence.
    scratch: Bytes,
    buffer: Bytes,
    _err: PhantomData<E>,
}

impl<E, F> Items<E, F>
where
    F: FnMut(*const u8, *const u8) -> Result<Ordering, E>,
{
    /// `size` must not be zero.
    pub(crate) fn new(base: *mut u8, size: usize, cmp: F) -> Result<Self, NoMemory> {
        let scratch = Bytes::alloc(size)?;
        Ok(Items {
            base,
            size,
            cmp,
            scratch,
            buffer: Bytes::empty(),
            _err: PhantomData,
        })
    }

    #[inline(always)]
    unsafe fn at(&self, i: usize) -> *mut u8 {
        unsafe { self.base.add(i * self.size) }
    }

    #[inline(always)]
    unsafe fn saved(&self, k: usize) -> *mut u8 {
        unsafe { self.buffer.ptr.add(k * self.size) }
    }
}

impl<E, F> Seq for Items<E, F>
where
    F: FnMut(*const u8, *const u8) -> Result<Ordering, E>,
{
    type Err = E;
    type Held = ();
    const CHEAP: bool = false;

    #[inline(always)]
    unsafe fn lt(&mut self, i: usize, j: usize) -> Result<bool, E> {
        unsafe {
            let (a, b) = (self.at(i), self.at(j));
            Ok((self.cmp)(a, b)?.is_lt())
        }
    }
    #[inline(always)]
    unsafe fn le(&mut self, i: usize, j: usize) -> Result<bool, E> {
        unsafe {
            let (a, b) = (self.at(i), self.at(j));
            Ok((self.cmp)(a, b)?.is_le())
        }
    }
    #[inline(always)]
    unsafe fn hold(&mut self, i: usize) {
        unsafe { ptr::copy_nonoverlapping(self.at(i), self.scratch.ptr, self.size) }
    }
    #[inline(always)]
    unsafe fn put(&mut self, i: usize, _: ()) {
        unsafe { ptr::copy_nonoverlapping(self.scratch.ptr, self.at(i), self.size) }
    }
    #[inline(always)]
    unsafe fn lt_held(&mut self, i: usize, _: ()) -> Result<bool, E> {
        unsafe {
            let a = self.at(i);
            Ok((self.cmp)(a, self.scratch.ptr)?.is_lt())
        }
    }
    #[inline(always)]
    unsafe fn held_lt(&mut self, _: (), i: usize) -> Result<bool, E> {
        unsafe {
            let b = self.at(i);
            Ok((self.cmp)(self.scratch.ptr, b)?.is_lt())
        }
    }
    #[inline(always)]
    unsafe fn swap(&mut self, i: usize, j: usize) {
        if i != j {
            unsafe { ptr::swap_nonoverlapping(self.at(i), self.at(j), self.size) }
        }
    }
    #[inline(always)]
    unsafe fn copy(&mut self, dst: usize, src: usize) {
        if dst != src {
            unsafe { ptr::copy_nonoverlapping(self.at(src), self.at(dst), self.size) }
        }
    }
}

impl<E, F> MergeSeq for Items<E, F>
where
    F: FnMut(*const u8, *const u8) -> Result<Ordering, E>,
{
    fn reserve(&mut self, n: usize) -> Result<(), NoMemory> {
        let bytes = n.checked_mul(self.size).ok_or(NoMemory)?;
        if bytes > self.buffer.size {
            // Free the old buffer first; its contents are never needed again.
            self.buffer = Bytes::empty();
            self.buffer = Bytes::alloc(bytes)?;
        }
        Ok(())
    }
    #[inline(always)]
    unsafe fn save(&mut self, src: usize, n: usize) {
        unsafe { ptr::copy_nonoverlapping(self.at(src), self.buffer.ptr, n * self.size) }
    }
    #[inline(always)]
    unsafe fn restore(&mut self, dst: usize, k: usize, n: usize) {
        unsafe { ptr::copy_nonoverlapping(self.saved(k), self.at(dst), n * self.size) }
    }
    #[inline(always)]
    unsafe fn lt_saved(&mut self, i: usize, k: usize) -> Result<bool, E> {
        unsafe {
            let (a, b) = (self.at(i), self.saved(k));
            Ok((self.cmp)(a, b)?.is_lt())
        }
    }
    #[inline(always)]
    unsafe fn saved_lt(&mut self, k: usize, i: usize) -> Result<bool, E> {
        unsafe {
            let (a, b) = (self.saved(k), self.at(i));
            Ok((self.cmp)(a, b)?.is_lt())
        }
    }
}

/// Indices of elements `stride` bytes apart sorted by a comparison function.
pub(crate) struct ItemIndices<E, F> {
    base: *mut isize,
    keys: *const u8,
    stride: isize,
    cmp: F,
    buffer: Buffer<isize>,
    _err: PhantomData<E>,
}

impl<E, F> ItemIndices<E, F>
where
    F: FnMut(*const u8, *const u8) -> Result<Ordering, E>,
{
    pub(crate) fn new(base: *mut isize, keys: *const u8, stride: isize, cmp: F) -> Self {
        ItemIndices {
            base,
            keys,
            stride,
            cmp,
            buffer: Buffer::new(),
            _err: PhantomData,
        }
    }

    #[inline(always)]
    unsafe fn item(&self, index: isize) -> *const u8 {
        unsafe { self.keys.offset(index * self.stride) }
    }

    #[inline(always)]
    unsafe fn at(&self, i: usize) -> *const u8 {
        unsafe { self.item(*self.base.add(i)) }
    }
}

impl<E, F> Seq for ItemIndices<E, F>
where
    F: FnMut(*const u8, *const u8) -> Result<Ordering, E>,
{
    type Err = E;
    type Held = isize;
    const CHEAP: bool = false;

    #[inline(always)]
    unsafe fn lt(&mut self, i: usize, j: usize) -> Result<bool, E> {
        unsafe {
            let (a, b) = (self.at(i), self.at(j));
            Ok((self.cmp)(a, b)?.is_lt())
        }
    }
    #[inline(always)]
    unsafe fn le(&mut self, i: usize, j: usize) -> Result<bool, E> {
        unsafe {
            let (a, b) = (self.at(i), self.at(j));
            Ok((self.cmp)(a, b)?.is_le())
        }
    }
    #[inline(always)]
    unsafe fn hold(&mut self, i: usize) -> isize {
        unsafe { *self.base.add(i) }
    }
    #[inline(always)]
    unsafe fn put(&mut self, i: usize, held: isize) {
        unsafe { *self.base.add(i) = held }
    }
    #[inline(always)]
    unsafe fn lt_held(&mut self, i: usize, held: isize) -> Result<bool, E> {
        unsafe {
            let (a, b) = (self.at(i), self.item(held));
            Ok((self.cmp)(a, b)?.is_lt())
        }
    }
    #[inline(always)]
    unsafe fn held_lt(&mut self, held: isize, i: usize) -> Result<bool, E> {
        unsafe {
            let (a, b) = (self.item(held), self.at(i));
            Ok((self.cmp)(a, b)?.is_lt())
        }
    }
    #[inline(always)]
    unsafe fn swap(&mut self, i: usize, j: usize) {
        unsafe { ptr::swap(self.base.add(i), self.base.add(j)) }
    }
    #[inline(always)]
    unsafe fn copy(&mut self, dst: usize, src: usize) {
        unsafe { *self.base.add(dst) = *self.base.add(src) }
    }
}

impl<E, F> MergeSeq for ItemIndices<E, F>
where
    F: FnMut(*const u8, *const u8) -> Result<Ordering, E>,
{
    fn reserve(&mut self, n: usize) -> Result<(), NoMemory> {
        self.buffer.reserve(n)
    }
    #[inline(always)]
    unsafe fn save(&mut self, src: usize, n: usize) {
        unsafe { ptr::copy_nonoverlapping(self.base.add(src), self.buffer.ptr(), n) }
    }
    #[inline(always)]
    unsafe fn restore(&mut self, dst: usize, k: usize, n: usize) {
        unsafe {
            ptr::copy_nonoverlapping(self.buffer.ptr().add(k), self.base.add(dst), n);
        }
    }
    #[inline(always)]
    unsafe fn lt_saved(&mut self, i: usize, k: usize) -> Result<bool, E> {
        unsafe {
            let (a, b) = (self.at(i), self.item(*self.buffer.ptr().add(k)));
            Ok((self.cmp)(a, b)?.is_lt())
        }
    }
    #[inline(always)]
    unsafe fn saved_lt(&mut self, k: usize, i: usize) -> Result<bool, E> {
        unsafe {
            let (a, b) = (self.item(*self.buffer.ptr().add(k)), self.at(i));
            Ok((self.cmp)(a, b)?.is_lt())
        }
    }
}

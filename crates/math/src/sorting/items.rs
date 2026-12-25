//! What the algorithms sort and how they compare: the traits that let one
//! implementation serve numbers, fixed-width strings and opaque items, each
//! directly or through an array of indices.

use std::alloc::Layout;
use std::cmp::Ordering;
use std::convert::Infallible;
use std::marker::PhantomData;

use super::OutOfMemory;
use super::key::SortKey;

/// A range of items in memory, addressed by index. A `Copy` handle over raw
/// pointers: comparisons may run foreign code that changes the memory, so no
/// references to it are ever formed.
///
/// All indices passed to the methods must be inside the range.
pub(super) trait Items: Copy {
    /// What a comparison gets to see of an item.
    type Key: Copy;
    /// An item taken out of the range. Only one item is held at a time.
    type Held: Copy;

    /// The range starting `n` items later.
    unsafe fn skip(self, n: usize) -> Self;
    unsafe fn key(self, i: usize) -> Self::Key;
    /// Copy item `i` out of the range.
    unsafe fn hold(self, i: usize) -> Self::Held;
    fn held_key(self, held: Self::Held) -> Self::Key;
    /// Overwrite item `i` with a held one.
    unsafe fn put(self, i: usize, held: Self::Held);
    /// Overwrite item `to` with item `from`.
    unsafe fn copy(self, to: usize, from: usize);
    /// Exchange two items, which may be the same one.
    unsafe fn swap(self, i: usize, j: usize);
    /// Bytes one item takes.
    fn item_size(self) -> usize;
    /// The same kind of range over `memory`, which is aligned to 16 bytes.
    fn over(self, memory: *mut u8) -> Self;
    fn base(self) -> *mut u8;

    /// Overwrite `n` items from `to` on with those of `source`, another range.
    unsafe fn copy_from(self, to: usize, source: Self, from: usize, n: usize) {
        let size = self.item_size();
        std::ptr::copy_nonoverlapping(
            source.base().add(from * size),
            self.base().add(to * size),
            n * size,
        );
    }
}

/// Numbers sorted in place.
pub(super) struct Numbers<T>(pub *mut T);
impl<T> Clone for Numbers<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Numbers<T> {}

impl<T: Copy> Items for Numbers<T> {
    type Key = T;
    type Held = T;

    #[inline(always)]
    unsafe fn skip(self, n: usize) -> Self {
        Numbers(self.0.add(n))
    }
    #[inline(always)]
    unsafe fn key(self, i: usize) -> T {
        *self.0.add(i)
    }
    #[inline(always)]
    unsafe fn hold(self, i: usize) -> T {
        *self.0.add(i)
    }
    #[inline(always)]
    fn held_key(self, held: T) -> T {
        held
    }
    #[inline(always)]
    unsafe fn put(self, i: usize, held: T) {
        *self.0.add(i) = held;
    }
    #[inline(always)]
    unsafe fn copy(self, to: usize, from: usize) {
        *self.0.add(to) = *self.0.add(from);
    }
    #[inline(always)]
    unsafe fn swap(self, i: usize, j: usize) {
        std::ptr::swap(self.0.add(i), self.0.add(j));
    }
    #[inline(always)]
    fn item_size(self) -> usize {
        size_of::<T>()
    }
    #[inline(always)]
    fn over(self, memory: *mut u8) -> Self {
        const { assert!(align_of::<T>() <= Buffer::ALIGN) };
        Numbers(memory.cast())
    }
    #[inline(always)]
    fn base(self) -> *mut u8 {
        self.0.cast()
    }
}

/// Indices sorted by the numbers they point to.
pub(super) struct NumberArgs<T> {
    pub idx: *mut i64,
    pub values: *const T,
}
impl<T> Clone for NumberArgs<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for NumberArgs<T> {}

impl<T: Copy> Items for NumberArgs<T> {
    type Key = T;
    type Held = (i64, T);

    #[inline(always)]
    unsafe fn skip(self, n: usize) -> Self {
        NumberArgs { idx: self.idx.add(n), ..self }
    }
    #[inline(always)]
    unsafe fn key(self, i: usize) -> T {
        *self.values.offset(*self.idx.add(i) as isize)
    }
    #[inline(always)]
    unsafe fn hold(self, i: usize) -> (i64, T) {
        (*self.idx.add(i), self.key(i))
    }
    #[inline(always)]
    fn held_key(self, held: (i64, T)) -> T {
        held.1
    }
    #[inline(always)]
    unsafe fn put(self, i: usize, held: (i64, T)) {
        *self.idx.add(i) = held.0;
    }
    #[inline(always)]
    unsafe fn copy(self, to: usize, from: usize) {
        *self.idx.add(to) = *self.idx.add(from);
    }
    #[inline(always)]
    unsafe fn swap(self, i: usize, j: usize) {
        std::ptr::swap(self.idx.add(i), self.idx.add(j));
    }
    #[inline(always)]
    fn item_size(self) -> usize {
        size_of::<i64>()
    }
    #[inline(always)]
    fn over(self, memory: *mut u8) -> Self {
        NumberArgs { idx: memory.cast(), ..self }
    }
    #[inline(always)]
    fn base(self) -> *mut u8 {
        self.idx.cast()
    }
}

/// Items of any size sorted in place. `scratch` has room for the held item.
#[derive(Clone, Copy)]
pub(super) struct Blocks {
    pub data: *mut u8,
    pub size: usize,
    pub scratch: *mut u8,
}

impl Items for Blocks {
    type Key = *const u8;
    /// The scratch memory.
    type Held = *const u8;

    #[inline(always)]
    unsafe fn skip(self, n: usize) -> Self {
        Blocks { data: self.data.add(n * self.size), ..self }
    }
    #[inline(always)]
    unsafe fn key(self, i: usize) -> *const u8 {
        self.data.add(i * self.size)
    }
    #[inline(always)]
    unsafe fn hold(self, i: usize) -> *const u8 {
        std::ptr::copy_nonoverlapping(self.key(i), self.scratch, self.size);
        self.scratch
    }
    #[inline(always)]
    fn held_key(self, held: *const u8) -> *const u8 {
        held
    }
    #[inline(always)]
    unsafe fn put(self, i: usize, held: *const u8) {
        std::ptr::copy_nonoverlapping(held, self.data.add(i * self.size), self.size);
    }
    #[inline(always)]
    unsafe fn copy(self, to: usize, from: usize) {
        std::ptr::copy(self.key(from), self.data.add(to * self.size), self.size);
    }
    #[inline(always)]
    unsafe fn swap(self, i: usize, j: usize) {
        if i != j {
            std::ptr::swap_nonoverlapping(
                self.data.add(i * self.size),
                self.data.add(j * self.size),
                self.size,
            );
        }
    }
    #[inline(always)]
    fn item_size(self) -> usize {
        self.size
    }
    #[inline(always)]
    fn over(self, memory: *mut u8) -> Self {
        Blocks { data: memory, ..self }
    }
    #[inline(always)]
    fn base(self) -> *mut u8 {
        self.data
    }
}

/// Indices sorted by the items of any size they point to.
#[derive(Clone, Copy)]
pub(super) struct BlockArgs {
    pub idx: *mut i64,
    pub data: *const u8,
    pub size: usize,
}

impl Items for BlockArgs {
    type Key = *const u8;
    type Held = i64;

    #[inline(always)]
    unsafe fn skip(self, n: usize) -> Self {
        BlockArgs { idx: self.idx.add(n), ..self }
    }
    #[inline(always)]
    unsafe fn key(self, i: usize) -> *const u8 {
        self.held_key(*self.idx.add(i))
    }
    #[inline(always)]
    unsafe fn hold(self, i: usize) -> i64 {
        *self.idx.add(i)
    }
    #[inline(always)]
    fn held_key(self, held: i64) -> *const u8 {
        // In bounds for valid indices; a wrapping method because this one is safe.
        self.data.wrapping_offset((held as isize).wrapping_mul(self.size as isize))
    }
    #[inline(always)]
    unsafe fn put(self, i: usize, held: i64) {
        *self.idx.add(i) = held;
    }
    #[inline(always)]
    unsafe fn copy(self, to: usize, from: usize) {
        *self.idx.add(to) = *self.idx.add(from);
    }
    #[inline(always)]
    unsafe fn swap(self, i: usize, j: usize) {
        std::ptr::swap(self.idx.add(i), self.idx.add(j));
    }
    #[inline(always)]
    fn item_size(self) -> usize {
        size_of::<i64>()
    }
    #[inline(always)]
    fn over(self, memory: *mut u8) -> Self {
        BlockArgs { idx: memory.cast(), ..self }
    }
    #[inline(always)]
    fn base(self) -> *mut u8 {
        self.idx.cast()
    }
}

/// A comparison of keys.
pub(super) trait Less<K> {
    type Error;
    /// The order is consistent and never fails, so scans need no bounds checks.
    const TRUSTED: bool;
    /// Comparing is cheap and free of branches: scan in blocks.
    const BLOCKS: bool = false;

    /// `a` sorts before `b`.
    unsafe fn lt(&mut self, a: K, b: K) -> Result<bool, Self::Error>;
    /// `a` may stay in front of `b`.
    #[inline(always)]
    unsafe fn in_order(&mut self, a: K, b: K) -> Result<bool, Self::Error> {
        Ok(!self.lt(b, a)?)
    }
}

/// NumPy's order of numbers, ascending or descending. `E` is the error of the
/// algorithm it is used with: comparing numbers never fails.
pub(super) struct NumberOrder<const DESCENDING: bool, E = Infallible>(PhantomData<E>);
impl<const DESCENDING: bool, E> NumberOrder<DESCENDING, E> {
    pub fn new() -> Self {
        NumberOrder(PhantomData)
    }
}

impl<T: SortKey, const DESCENDING: bool, E> Less<T> for NumberOrder<DESCENDING, E> {
    type Error = E;
    const TRUSTED: bool = true;
    const BLOCKS: bool = true;

    #[inline(always)]
    unsafe fn lt(&mut self, a: T, b: T) -> Result<bool, E> {
        Ok(if DESCENDING { T::gt(a, b) } else { T::lt(a, b) })
    }
}

/// A comparison supplied by the caller, which may fail and need not be consistent.
pub(super) struct Foreign<'a, F: ?Sized>(pub &'a mut F);

impl<F, E> Less<*const u8> for Foreign<'_, F>
where
    F: FnMut(*const u8, *const u8) -> Result<Ordering, E> + ?Sized,
{
    type Error = E;
    const TRUSTED: bool = false;

    #[inline(always)]
    unsafe fn lt(&mut self, a: *const u8, b: *const u8) -> Result<bool, E> {
        Ok((self.0)(a, b)? == Ordering::Less)
    }
    #[inline(always)]
    unsafe fn in_order(&mut self, a: *const u8, b: *const u8) -> Result<bool, E> {
        Ok((self.0)(a, b)? != Ordering::Greater)
    }
}

/// A gap in a range whose item is held elsewhere. Dropping it fills the gap, so
/// the range is a permutation of its items again however a sort ends: normally,
/// with an error or by unwinding out of a comparison.
pub(super) struct Hole<I: Items> {
    items: I,
    held: I::Held,
    /// Where the gap is now.
    pub at: usize,
}

impl<I: Items> Hole<I> {
    /// Take item `at` out.
    #[inline(always)]
    pub unsafe fn new(items: I, at: usize) -> Self {
        Hole { items, held: items.hold(at), at }
    }
    #[inline(always)]
    pub fn key(&self) -> I::Key {
        self.items.held_key(self.held)
    }
    /// Fill the gap with item `from`, which leaves the gap there.
    #[inline(always)]
    pub unsafe fn fill_from(&mut self, from: usize) {
        self.items.copy(self.at, from);
        self.at = from;
    }
}

impl<I: Items> Drop for Hole<I> {
    #[inline(always)]
    fn drop(&mut self) {
        // SAFETY: `at` is always an index the algorithm has visited.
        unsafe { self.items.put(self.at, self.held) }
    }
}

/// Memory for items outside the range, aligned to 16 bytes.
pub(super) struct Buffer {
    memory: *mut u8,
    bytes: usize,
}

impl Buffer {
    const ALIGN: usize = 16;

    pub fn new() -> Self {
        Buffer { memory: std::ptr::without_provenance_mut(Self::ALIGN), bytes: 0 }
    }
    pub fn with_room(items: usize, item_size: usize) -> Result<Self, OutOfMemory> {
        let mut buffer = Buffer::new();
        buffer.reserve(items, item_size)?;
        Ok(buffer)
    }
    /// Make room for `items` items. What the buffer held is lost.
    pub fn reserve(&mut self, items: usize, item_size: usize) -> Result<(), OutOfMemory> {
        let bytes = items.checked_mul(item_size).ok_or(OutOfMemory)?;
        if bytes <= self.bytes {
            return Ok(());
        }
        let layout = Layout::from_size_align(bytes, Self::ALIGN).map_err(|_| OutOfMemory)?;
        *self = Buffer::new();
        // SAFETY: the size is not zero.
        let memory = unsafe { std::alloc::alloc(layout) };
        if memory.is_null() {
            return Err(OutOfMemory);
        }
        *self = Buffer { memory, bytes };
        Ok(())
    }
    pub fn memory(&self) -> *mut u8 {
        self.memory
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if self.bytes != 0 {
            // SAFETY: allocated in `reserve` with this layout.
            unsafe {
                let layout = Layout::from_size_align_unchecked(self.bytes, Self::ALIGN);
                std::alloc::dealloc(self.memory, layout);
            }
        }
    }
}

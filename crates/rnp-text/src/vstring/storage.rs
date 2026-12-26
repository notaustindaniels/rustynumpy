//! Storage of variable-width strings, ported from
//! `_core/src/multiarray/stringdtype/static_string.{c,h}`.
//!
//! An array element is a [`PackedString`], 16 bytes with the same bit layout
//! as `npy_packed_static_string`:
//!
//! * Strings of up to 15 bytes are stored in the element itself.
//! * Longer strings that initialise an element go to the arena of the
//!   [`Allocator`] that belongs to the dtype instance.
//! * An element that is overwritten keeps its place in the arena if the new
//!   string fits there, and moves to the heap otherwise.  Storing a short
//!   string or moving to the heap forgets the place in the arena for good.
//! * A null string is a flag.  The information about the previous place stays,
//!   so the element can return to it.
//! * Zeroed memory is the empty string.
//!
//! The size of every arena allocation is stored in front of it, in one byte up
//! to 255 bytes and in a `usize` above.
//!
//! [`AllocatorGuard`] has the safe interface to all of this.  The loops use the
//! [`Storage`] trait instead, so that they also work for elements that are
//! stored in a different way.

use std::alloc::{Layout, alloc, alloc_zeroed, dealloc};
use std::cell::UnsafeCell;
use std::fmt;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};

use crate::error::Error;

const WORD: usize = size_of::<usize>();

/// Longest string that fits into the element, `NPY_SHORT_STRING_MAX_SIZE`.
pub const MAX_SHORT_SIZE: usize = size_of::<PackedString>() - 1;
/// Longest string whose size takes a single byte in the arena,
/// `NPY_MEDIUM_STRING_MAX_SIZE`.
pub const MAX_MEDIUM_SIZE: usize = 0xFF;
/// Longest string, `NPY_MAX_STRING_SIZE`: one byte of the size holds flags.
pub const MAX_SIZE: usize = usize::MAX >> 8;

/// The high bits of the flag byte; for short strings the low bits are the
/// size.
pub mod flags {
    /// The element is null.
    pub const MISSING: u8 = 0x80;
    /// The element was written at least once.
    pub const INITIALIZED: u8 = 0x40;
    /// The string is in the element itself or on the heap.
    pub const OUTSIDE_ARENA: u8 = 0x20;
    /// The string is in the arena with a size header of a whole `usize`, or on
    /// the heap.
    pub const LONG: u8 = 0x10;
    /// All flags.
    pub const MASK: u8 = 0xF0;
}
use flags::{INITIALIZED, LONG, MISSING, OUTSIDE_ARENA};

const SHORT_SIZE_MASK: u8 = 0x0F;
const FLAG_SHIFT: u32 = usize::BITS - 8;
const SIZE_MASK: usize = MAX_SIZE;

// The flags are the most significant byte of the size, which is the last byte
// of the element on little-endian and the first one on big-endian machines.
const OFFSET_WORD: usize = if cfg!(target_endian = "little") { 0 } else { 1 };
const SIZE_WORD: usize = 1 - OFFSET_WORD;
const FLAG_BYTE: usize = if cfg!(target_endian = "little") {
    MAX_SHORT_SIZE
} else {
    0
};
const TEXT_START: usize = if FLAG_BYTE == 0 { 1 } else { 0 };

/// Why an element could not be read or written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageError {
    /// The element does not belong to the storage, or the storage is damaged.
    Load,
    /// The same, noticed when freeing the old value of an element.
    Free,
    /// Out of memory, or the string is longer than [`MAX_SIZE`].
    Allocate,
}

impl StorageError {
    /// The exception NumPy raises if this happens in the ufunc `name`.
    #[cold]
    pub fn in_ufunc(self, name: &str) -> Error {
        let what = match self {
            StorageError::Load => "load",
            StorageError::Free => "deallocate",
            StorageError::Allocate => "allocate",
        };
        Error::memory(format!("Failed to {what} string in {name}"))
    }
}

impl fmt::Display for StorageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            StorageError::Load => "string is not in this storage",
            StorageError::Free => "string to free is not in this storage",
            StorageError::Allocate => "failed to allocate string",
        })
    }
}

impl std::error::Error for StorageError {}

/// One element of a StringDType array, `npy_packed_static_string`.
///
/// The default value, all zeros, is the empty string.  Elements own their
/// string if it is on the heap, so they can be moved but not copied; use
/// [`AllocatorGuard::dup`].  Dropping an element leaks such a string; call
/// [`AllocatorGuard::free`] first.
#[derive(Default)]
#[repr(C)]
pub struct PackedString {
    words: [usize; 2],
}

/// The value of an element, as far as the element itself knows it.
enum Value<'a> {
    Null,
    /// Text in the element or on the heap.
    Text(&'a [u8]),
    /// Offset and size of a string in the arena.
    Arena(usize, usize),
}

impl PackedString {
    /// An element that has never been written to.
    pub const EMPTY: PackedString = PackedString { words: [0; 2] };

    /// The element at `ptr`.
    ///
    /// # Safety
    /// `ptr` must be aligned for `usize` and valid for reads for the lifetime
    /// `'a`, during which nobody may write to it.  The 16 bytes must be zero or
    /// have been written by this module.
    #[inline]
    pub unsafe fn from_ptr<'a>(ptr: *const u8) -> &'a PackedString {
        // SAFETY: guaranteed by the caller.
        unsafe { &*ptr.cast() }
    }

    /// The element at `ptr`, for writing.
    ///
    /// # Safety
    /// As for [`from_ptr`](Self::from_ptr), and nobody else may access the
    /// element during `'a`.
    #[inline]
    pub unsafe fn from_mut_ptr<'a>(ptr: *mut u8) -> &'a mut PackedString {
        // SAFETY: guaranteed by the caller.
        unsafe { &mut *ptr.cast() }
    }

    /// The flag byte, including the size of a short string.
    #[inline]
    pub fn flag_byte(&self) -> u8 {
        (self.words[SIZE_WORD] >> FLAG_SHIFT) as u8
    }

    #[inline]
    fn set_flag_byte(&mut self, flags: u8) {
        let size = self.words[SIZE_WORD] & SIZE_MASK;
        self.words[SIZE_WORD] = size | (usize::from(flags) << FLAG_SHIFT);
    }

    /// `VSTRING_SIZE`: the size if this is not a short string.
    #[inline]
    fn long_size(&self) -> usize {
        self.words[SIZE_WORD] & SIZE_MASK
    }

    #[inline]
    fn set_long_size(&mut self, size: usize) {
        debug_assert!(size <= MAX_SIZE);
        self.words[SIZE_WORD] = (self.words[SIZE_WORD] & !SIZE_MASK) | size;
    }

    #[inline]
    fn is_short(&self) -> bool {
        // Initialised and outside the arena, but neither missing nor long.
        self.flag_byte() & flags::MASK == INITIALIZED | OUTSIDE_ARENA
    }

    /// Whether this is the null string.
    #[inline]
    pub fn is_null(&self) -> bool {
        self.flag_byte() & MISSING != 0
    }

    /// Size of the string in bytes, 0 for null.
    #[inline]
    pub fn len(&self) -> usize {
        if self.is_null() {
            0
        } else if self.is_short() {
            usize::from(self.flag_byte() & SHORT_SIZE_MASK)
        } else {
            self.long_size()
        }
    }

    /// Whether the size is 0.  Null strings are empty in this sense.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn value(&self) -> Value<'_> {
        let flags = self.flag_byte();
        if flags & MISSING != 0 {
            return Value::Null;
        }
        if self.is_short() {
            return Value::Text(&self.short_text()[..usize::from(flags & SHORT_SIZE_MASK)]);
        }
        let size = self.long_size();
        if size == 0 {
            Value::Text(&[])
        } else if flags & OUTSIDE_ARENA != 0 {
            let ptr = self.words[OFFSET_WORD] as *const u8;
            // SAFETY: only `allocate_heap` creates such elements.  They cannot
            // be copied, so the string exists as long as the element does not
            // change.
            Value::Text(unsafe { std::slice::from_raw_parts(ptr, size) })
        } else {
            Value::Arena(self.words[OFFSET_WORD], size)
        }
    }

    /// The bytes for short strings.
    #[inline]
    fn short_text(&self) -> &[u8; MAX_SHORT_SIZE] {
        // SAFETY: all bytes of the element except the flag byte.
        unsafe { &*self.words.as_ptr().cast::<u8>().add(TEXT_START).cast() }
    }

    #[inline]
    fn short_text_mut(&mut self) -> &mut [u8; MAX_SHORT_SIZE] {
        // SAFETY: as above.
        unsafe { &mut *self.words.as_mut_ptr().cast::<u8>().add(TEXT_START).cast() }
    }
}

impl fmt::Debug for PackedString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackedString")
            .field("flags", &format_args!("{:#04x}", self.flag_byte()))
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

/// Memory shared by the elements of an array.
#[derive(Default)]
struct Arena {
    /// All of the memory; the unused part is zero.
    buffer: Vec<u8>,
    /// Start of the unused part.
    cursor: usize,
}

impl Arena {
    /// Reserves `size` bytes and returns their offset (`arena_malloc`).
    fn allocate(&mut self, size: usize) -> Option<usize> {
        let header = Self::header_size(size);
        let end = self.cursor.checked_add(header.checked_add(size)?)?;
        if end > self.buffer.len() {
            self.grow(end)?;
        }
        let start = self.cursor + header;
        let place = &mut self.buffer[self.cursor..start];
        if size <= MAX_MEDIUM_SIZE {
            place[0] = size as u8;
        } else {
            place.copy_from_slice(&size.to_ne_bytes());
        }
        self.cursor = end;
        Some(start)
    }

    #[inline]
    fn header_size(size: usize) -> usize {
        if size <= MAX_MEDIUM_SIZE { 1 } else { WORD }
    }

    #[cold]
    fn grow(&mut self, needed: usize) -> Option<()> {
        // 25% more than needed for this string.
        let new_size = needed.checked_add(needed / 4)?;
        let extra = new_size - self.buffer.len();
        self.buffer.try_reserve_exact(extra).ok()?;
        self.buffer.resize(new_size, 0);
        Some(())
    }

    /// Size of the allocation at `offset` according to its header.
    #[inline]
    fn allocated_size(&self, offset: usize, long: bool) -> Option<usize> {
        if long {
            let header = self.buffer.get(offset.checked_sub(WORD)?..offset)?;
            Some(usize::from_ne_bytes(header.try_into().ok()?))
        } else {
            let header = self.buffer.get(offset.checked_sub(1)?)?;
            Some(usize::from(*header))
        }
    }

    #[inline]
    fn get(&self, offset: usize, size: usize) -> Option<&[u8]> {
        self.buffer.get(offset..offset.checked_add(size)?)
    }

    /// The text of an element, or `None` for null (`NpyString_load`).
    #[inline]
    fn load<'s>(&'s self, s: &'s PackedString) -> Result<Option<&'s [u8]>, StorageError> {
        match s.value() {
            Value::Null => Ok(None),
            Value::Text(text) => Ok(Some(text)),
            Value::Arena(offset, size) => match self.get(offset, size) {
                Some(text) => Ok(Some(text)),
                None => Err(StorageError::Load),
            },
        }
    }

    /// Makes an element null (`NpyString_pack_null`).
    #[inline]
    fn write_null(&mut self, s: &mut PackedString) -> Result<(), StorageError> {
        self.free(s)?;
        // The other flags stay: they are needed to find out later whether
        // there is a place in the arena.
        s.set_flag_byte(s.flag_byte() | MISSING);
        Ok(())
    }

    #[inline]
    fn get_mut(&mut self, offset: usize, size: usize) -> Option<&mut [u8]> {
        self.buffer.get_mut(offset..offset.checked_add(size)?)
    }

    /// Frees the string of an element.  Afterwards the element is empty, but
    /// remembers its place in the arena (`NpyString_free`).
    #[inline]
    fn free(&mut self, s: &mut PackedString) -> Result<(), StorageError> {
        // The string of a null element was freed when it became null, but the
        // flag may also be set on top of a string.
        s.set_flag_byte(s.flag_byte() & !MISSING);
        if s.is_short() {
            if s.flag_byte() & SHORT_SIZE_MASK != 0 {
                *s = PackedString::EMPTY;
                s.set_flag_byte(INITIALIZED | OUTSIDE_ARENA);
            }
            return Ok(());
        }
        let size = s.long_size();
        if size > 0 {
            let offset = s.words[OFFSET_WORD];
            if s.flag_byte() & OUTSIDE_ARENA != 0 {
                // SAFETY: only `allocate_heap` creates such elements.  They
                // cannot be copied, and this one forgets the pointer.
                unsafe { dealloc(offset as *mut u8, heap_layout(size)) };
                s.words[OFFSET_WORD] = 0;
            } else {
                self.get_mut(offset, size)
                    .ok_or(StorageError::Free)?
                    .fill(0);
            }
            s.set_long_size(0);
        }
        Ok(())
    }

    /// Finds a place for a string of `size` bytes that is not short.  The
    /// element must be empty (`heap_or_arena_allocate`).
    #[inline]
    fn allocate_long(&mut self, s: &mut PackedString, size: usize) -> Option<Target> {
        let flags = s.flag_byte();
        if flags == 0 {
            // The first string of this element.
            let offset = self.allocate(size)?;
            s.words[OFFSET_WORD] = offset;
            s.set_flag_byte(if size <= MAX_MEDIUM_SIZE {
                INITIALIZED
            } else {
                INITIALIZED | LONG
            });
            s.set_long_size(size);
            return Some(Target::Arena(offset));
        }
        if flags & OUTSIDE_ARENA == 0 {
            // Return to the old place if the string fits.
            let offset = s.words[OFFSET_WORD];
            let room = self.allocated_size(offset, flags & LONG != 0)?;
            if size <= room && self.get(offset, size).is_some() {
                s.set_long_size(size);
                return Some(Target::Arena(offset));
            }
        }
        Some(Target::Heap)
    }

    /// Stores `text` in the empty element `s` (`NpyString_newsize`).
    #[inline]
    fn write(&mut self, s: &mut PackedString, text: &[u8]) -> Result<(), StorageError> {
        let size = text.len();
        if size == 0 {
            make_empty(s);
            return Ok(());
        }
        if size <= MAX_SHORT_SIZE {
            write_short(s, size)[..size].copy_from_slice(text);
            return Ok(());
        }
        if size > MAX_SIZE {
            return Err(StorageError::Allocate);
        }
        match self.allocate_long(s, size).ok_or(StorageError::Allocate)? {
            Target::Arena(offset) => {
                let place = self.get_mut(offset, size).ok_or(StorageError::Load)?;
                place.copy_from_slice(text);
            }
            Target::Heap => {
                let ptr = allocate_heap(s, size, false)?;
                // SAFETY: a new allocation of that size.
                unsafe { ptr.copy_from_nonoverlapping(text.as_ptr(), size) };
            }
        }
        Ok(())
    }

    /// Makes room for `size` bytes in the empty element `s`, all of them zero
    /// (`NpyString_newemptysize`).
    fn write_zeros<'a>(
        &'a mut self,
        s: &'a mut PackedString,
        size: usize,
    ) -> Result<&'a mut [u8], StorageError> {
        if size == 0 {
            make_empty(s);
            return Ok(&mut []);
        }
        if size <= MAX_SHORT_SIZE {
            let text = &mut write_short(s, size)[..size];
            text.fill(0);
            return Ok(text);
        }
        if size > MAX_SIZE {
            return Err(StorageError::Allocate);
        }
        match self.allocate_long(s, size).ok_or(StorageError::Allocate)? {
            Target::Arena(offset) => {
                let place = self.get_mut(offset, size).ok_or(StorageError::Load)?;
                place.fill(0);
                Ok(place)
            }
            Target::Heap => {
                let ptr = allocate_heap(s, size, true)?;
                // SAFETY: a new, zeroed allocation of that size that belongs to
                // `s`, which is borrowed as long as the result.
                Ok(unsafe { std::slice::from_raw_parts_mut(ptr, size) })
            }
        }
    }
}

/// Where `Arena::allocate_long` wants a string to be.
enum Target {
    Arena(usize),
    Heap,
}

/// Makes an element empty that owns no string any more
/// (`NpyString_pack_empty`).
///
/// Usually this is a short string of size 0.  But an element with a place in
/// the arena keeps it.
#[inline]
fn make_empty(s: &mut PackedString) {
    if s.flag_byte() & OUTSIDE_ARENA != 0 {
        s.set_flag_byte(INITIALIZED | OUTSIDE_ARENA);
    } else {
        s.set_long_size(0);
    }
}

/// Turns an element into a short string whose text has yet to be written.
///
/// The rest of the previous contents is not cleared; NumPy does not do that
/// either.
#[inline]
fn write_short(s: &mut PackedString, size: usize) -> &mut [u8; MAX_SHORT_SIZE] {
    s.set_flag_byte(INITIALIZED | OUTSIDE_ARENA | size as u8);
    s.short_text_mut()
}

#[inline]
fn heap_layout(size: usize) -> Layout {
    // SAFETY: the size was at most MAX_SIZE when the string was allocated, and
    // the alignment is 1.
    unsafe { Layout::from_size_align_unchecked(size, 1) }
}

/// Moves an element to the heap.  The memory is initialised only if `zeroed`.
fn allocate_heap(s: &mut PackedString, size: usize, zeroed: bool) -> Result<*mut u8, StorageError> {
    debug_assert!(0 < size && size <= MAX_SIZE);
    let layout = heap_layout(size);
    // SAFETY: the size is not zero.
    let ptr = unsafe {
        if zeroed {
            alloc_zeroed(layout)
        } else {
            alloc(layout)
        }
    };
    if ptr.is_null() {
        return Err(StorageError::Allocate);
    }
    s.words[OFFSET_WORD] = ptr as usize;
    s.set_flag_byte(INITIALIZED | OUTSIDE_ARENA | LONG);
    s.set_long_size(size);
    Ok(ptr)
}

const UNLOCKED: u8 = 0;
const LOCKED: u8 = 1;
/// Locked, and there may be waiting threads.
const CONTENDED: u8 = 2;

/// A mutex that can be released without a guard, as the C API requires.
struct RawLock {
    state: AtomicU8,
    waiting: Mutex<()>,
    released: Condvar,
}

impl RawLock {
    const fn new() -> Self {
        RawLock {
            state: AtomicU8::new(UNLOCKED),
            waiting: Mutex::new(()),
            released: Condvar::new(),
        }
    }

    #[inline]
    fn try_lock(&self) -> bool {
        self.state
            .compare_exchange(UNLOCKED, LOCKED, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
    }

    #[cold]
    fn lock_contended(&self) {
        let mut waiting = self.waiting.lock().unwrap_or_else(PoisonError::into_inner);
        // `CONTENDED` makes the owner notify after releasing the lock.  It
        // cannot do so before this thread waits, because it needs `waiting`.
        while self.state.swap(CONTENDED, Ordering::Acquire) != UNLOCKED {
            waiting = self
                .released
                .wait(waiting)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    #[inline]
    fn lock(&self) {
        if !self.try_lock() {
            self.lock_contended();
        }
    }

    #[inline]
    fn unlock(&self) {
        if self.state.swap(UNLOCKED, Ordering::Release) == CONTENDED {
            drop(self.waiting.lock().unwrap_or_else(PoisonError::into_inner));
            self.released.notify_one();
        }
    }
}

/// Owner of the strings of a StringDType instance, `npy_string_allocator`.
///
/// Elements are read and written through the guard returned by
/// [`lock`](Self::lock).
///
/// Everything here is safe to use even if an element is passed to an allocator
/// it does not belong to: that gives an error or the wrong text, but no
/// undefined behaviour.
pub struct Allocator {
    lock: RawLock,
    arena: UnsafeCell<Arena>,
}

// SAFETY: the arena is only accessed while the lock is held.
unsafe impl Sync for Allocator {}

impl Default for Allocator {
    fn default() -> Self {
        Self::new()
    }
}

impl Allocator {
    /// Creates an allocator with an empty arena (`NpyString_new_allocator`).
    pub const fn new() -> Self {
        Allocator {
            lock: RawLock::new(),
            arena: UnsafeCell::new(Arena {
                buffer: Vec::new(),
                cursor: 0,
            }),
        }
    }

    /// Locks the allocator, waiting if necessary
    /// (`NpyString_acquire_allocator`).
    ///
    /// NumPy releases the GIL while it waits, because the owner may need it to
    /// proceed.  Code that holds the GIL should use [`try_lock`](Self::try_lock)
    /// first and call this without the GIL.  Locking twice in the same thread is
    /// a deadlock.
    #[inline]
    pub fn lock(&self) -> AllocatorGuard<'_> {
        self.lock.lock();
        AllocatorGuard { allocator: self }
    }

    /// Locks the allocator if that is possible without waiting.
    #[inline]
    pub fn try_lock(&self) -> Option<AllocatorGuard<'_>> {
        // Not `then_some`: a guard must not be dropped without the lock.
        self.lock
            .try_lock()
            .then(|| AllocatorGuard { allocator: self })
    }

    /// Access without locking; the borrow checker ensures that there is no
    /// other guard.
    pub fn get_mut(&mut self) -> AllocatorGuard<'_> {
        *self.lock.state.get_mut() = LOCKED;
        AllocatorGuard { allocator: self }
    }

    /// The guard of a lock that is already held, for the implementation of the
    /// C API, where `NpyString_acquire_allocator` and
    /// `NpyString_release_allocator` are separate calls.
    ///
    /// Use [`std::mem::forget`] on the result of [`lock`](Self::lock) to keep
    /// the lock; dropping the guard returned here releases it.
    ///
    /// # Safety
    /// The lock must be held on behalf of the caller, and no other guard may be
    /// in use.
    #[inline]
    pub unsafe fn assume_locked(&self) -> AllocatorGuard<'_> {
        AllocatorGuard { allocator: self }
    }

    /// Size of the arena and the part that is in use, in bytes.
    pub fn arena_usage(&self) -> (usize, usize) {
        let guard = self.lock();
        let arena = guard.arena();
        (arena.buffer.len(), arena.cursor)
    }
}

impl fmt::Debug for Allocator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Allocator").finish_non_exhaustive()
    }
}

/// A locked [`Allocator`]; dropping it releases the lock.
///
/// The methods operate on elements that belong to the allocator.
pub struct AllocatorGuard<'a> {
    allocator: &'a Allocator,
}

impl Drop for AllocatorGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.allocator.lock.unlock();
    }
}

impl<'a> AllocatorGuard<'a> {
    /// The locked allocator.
    #[inline]
    pub fn allocator(&self) -> &'a Allocator {
        self.allocator
    }

    #[inline]
    fn arena(&self) -> &Arena {
        // SAFETY: the guard holds the lock, and `arena_mut` borrows it
        // exclusively.
        unsafe { &*self.allocator.arena.get() }
    }

    #[inline]
    fn arena_mut(&mut self) -> &mut Arena {
        // SAFETY: as above.
        unsafe { &mut *self.allocator.arena.get() }
    }

    /// The text of an element, or `None` for null (`NpyString_load`).
    #[inline]
    pub fn load<'s>(&'s self, s: &'s PackedString) -> Result<Option<&'s [u8]>, StorageError> {
        self.arena().load(s)
    }

    /// Replaces the value of an element (`NpyString_pack`).
    ///
    /// `text` should be valid UTF-8.  The element is empty after an error.
    #[inline]
    pub fn pack(&mut self, s: &mut PackedString, text: &[u8]) -> Result<(), StorageError> {
        let arena = self.arena_mut();
        arena.free(s)?;
        arena.write(s, text)
    }

    /// Makes an element null (`NpyString_pack_null`).
    #[inline]
    pub fn pack_null(&mut self, s: &mut PackedString) -> Result<(), StorageError> {
        self.arena_mut().write_null(s)
    }

    /// Replaces the value of an element by `size` zero bytes and returns them,
    /// so that they can be overwritten (`load_new_string`).
    #[inline]
    pub fn new_empty<'s>(
        &'s mut self,
        s: &'s mut PackedString,
        size: usize,
    ) -> Result<&'s mut [u8], StorageError> {
        let arena = self.arena_mut();
        arena.free(s)?;
        arena.write_zeros(s, size)
    }

    /// Frees the string of an element and makes it empty (`NpyString_free`).
    #[inline]
    pub fn free(&mut self, s: &mut PackedString) -> Result<(), StorageError> {
        self.arena_mut().free(s)
    }

    /// Copies an element of this allocator, freeing the old value of `out`
    /// (`free_and_copy`).
    pub fn dup(&mut self, s: &PackedString, out: &mut PackedString) -> Result<(), StorageError> {
        let (offset, size) = match s.value() {
            Value::Null => return self.pack_null(out),
            Value::Text(text) => return self.dup_text(s, text, out),
            Value::Arena(offset, size) => (offset, size),
        };
        // The arena may move, so copy by offset.
        let arena = self.arena_mut();
        arena.get(offset, size).ok_or(StorageError::Load)?;
        arena.free(out)?;
        if size <= MAX_SHORT_SIZE {
            write_short(out, size)[..size].copy_from_slice(&arena.buffer[offset..offset + size]);
            return Ok(());
        }
        match arena
            .allocate_long(out, size)
            .ok_or(StorageError::Allocate)?
        {
            Target::Arena(target) => {
                arena.get(target, size).ok_or(StorageError::Load)?;
                arena.buffer.copy_within(offset..offset + size, target);
            }
            Target::Heap => {
                let ptr = allocate_heap(out, size, false)?;
                let text = &arena.buffer[offset..offset + size];
                // SAFETY: a new allocation of that size.
                unsafe { ptr.copy_from_nonoverlapping(text.as_ptr(), size) };
            }
        }
        Ok(())
    }

    /// Copies an element of another allocator, freeing the old value of `out`.
    pub fn dup_from(
        &mut self,
        other: &AllocatorGuard<'_>,
        s: &PackedString,
        out: &mut PackedString,
    ) -> Result<(), StorageError> {
        match other.load(s)? {
            None => self.pack_null(out),
            Some(text) => self.dup_text(s, text, out),
        }
    }

    /// Copies the element `s` with the given text, which is not in this arena.
    #[inline]
    fn dup_text(
        &mut self,
        s: &PackedString,
        text: &[u8],
        out: &mut PackedString,
    ) -> Result<(), StorageError> {
        if s.is_short() && !text.is_empty() {
            self.free(out)?;
            out.words = s.words;
            return Ok(());
        }
        self.pack(out, text)
    }

    /// Whether two elements that belong to this allocator have the same place
    /// in the arena or on the heap (`NpyString_share_memory`), as is the case
    /// for bitwise copies of elements.
    pub fn share_memory(&self, a: &PackedString, b: &PackedString) -> bool {
        if a.is_short() || b.is_short() {
            return false;
        }
        match (a.value(), b.value()) {
            (Value::Arena(a, _), Value::Arena(b, _)) => a == b,
            (Value::Text(a), Value::Text(b)) => !a.is_empty() && std::ptr::eq(a, b),
            _ => false,
        }
    }
}

/// The different allocators among `allocators` in the order in which they have
/// to be locked.  A fixed order prevents deadlocks between threads that lock
/// the same allocators (`NpyString_acquire_allocators`).
pub fn lock_order<'a>(allocators: &[Option<&'a Allocator>]) -> Vec<&'a Allocator> {
    let mut order: Vec<&Allocator> = allocators.iter().flatten().copied().collect();
    order.sort_unstable_by_key(|a| std::ptr::from_ref(*a));
    order.dedup_by_key(|a| std::ptr::from_ref(*a));
    order
}

/// The locked allocators of several operands, some of which may be the same.
pub struct OperandGuards<'a> {
    guards: Vec<AllocatorGuard<'a>>,
    /// For every operand its index in `guards`.
    operands: Vec<Option<usize>>,
}

/// Locks the allocators of several operands, `None` for operands that are not
/// strings (`NpyString_acquire_allocators`).
pub fn lock_all<'a>(allocators: &[Option<&'a Allocator>]) -> OperandGuards<'a> {
    lock_all_with(allocators, Allocator::lock)
}

/// Like [`lock_all`], but uses `lock` to lock an allocator, which allows to
/// release the GIL while waiting.
pub fn lock_all_with<'a>(
    allocators: &[Option<&'a Allocator>],
    lock: impl FnMut(&'a Allocator) -> AllocatorGuard<'a>,
) -> OperandGuards<'a> {
    let order = lock_order(allocators);
    let operands = allocators
        .iter()
        .map(|a| a.and_then(|a| order.iter().position(|&other| std::ptr::eq(a, other))))
        .collect();
    OperandGuards {
        guards: order.into_iter().map(lock).collect(),
        operands,
    }
}

impl<'a> OperandGuards<'a> {
    /// The guard of an operand, `None` if it is not a string.
    pub fn get(&self, operand: usize) -> Option<&AllocatorGuard<'a>> {
        self.operands
            .get(operand)
            .copied()
            .flatten()
            .map(|i| &self.guards[i])
    }

    /// The locked allocators of all operands, as the loops expect them.
    pub fn storage(&self) -> Vec<Option<&Allocator>> {
        (0..self.operands.len())
            .map(|i| Some(self.get(i)?.allocator()))
            .collect()
    }
}

/// A way to store the elements of a StringDType array.
///
/// [`Allocator`] implements NumPy's; the loops accept any other.
///
/// # Safety
/// `load` must return text that stays valid and unchanged until one of the
/// other methods is called for the same element or for an element of a storage
/// that shares memory with this one, or until the storage is dropped.
pub unsafe trait Storage {
    /// Reads the element at `element`, `None` for null.
    ///
    /// # Safety
    /// `element` must point to a valid element of this storage that nobody
    /// writes to at the same time.  The text must not be used any more after an
    /// element of this storage, or of one that shares memory with it, has been
    /// written.
    unsafe fn load(&self, element: *const u8) -> Result<Option<&[u8]>, StorageError>;

    /// Whether the element at `element` is null.
    ///
    /// # Safety
    /// As for [`load`](Self::load).
    #[inline]
    unsafe fn is_null(&self, element: *const u8) -> bool {
        // SAFETY: guaranteed by the caller.
        matches!(unsafe { self.load(element) }, Ok(None))
    }

    /// Replaces the element at `element`.
    ///
    /// # Safety
    /// `element` must point to a valid element of this storage.  Nobody else may
    /// access the element, this storage or one that shares memory with it at
    /// the same time.  Text that any of them returned from `load` must no longer
    /// be in use; in particular, `text` must not be such text.
    unsafe fn store(&self, element: *mut u8, text: &[u8]) -> Result<(), StorageError>;

    /// Replaces the element at `element` by null.
    ///
    /// # Safety
    /// As for [`store`](Self::store).
    unsafe fn store_null(&self, element: *mut u8) -> Result<(), StorageError>;
}

/// The allocator has to be locked, which is one way to make sure that nobody
/// else accesses it: see [`OperandGuards::storage`].
// SAFETY: strings are only moved or freed by the other methods.
unsafe impl Storage for Allocator {
    #[inline]
    unsafe fn load(&self, element: *const u8) -> Result<Option<&[u8]>, StorageError> {
        // SAFETY: the caller guarantees that nobody writes to the element or
        // the arena as long as the result is in use.
        unsafe { (*self.arena.get()).load(PackedString::from_ptr(element)) }
    }

    #[inline]
    unsafe fn is_null(&self, element: *const u8) -> bool {
        // SAFETY: guaranteed by the caller.
        unsafe { PackedString::from_ptr(element) }.is_null()
    }

    #[inline]
    unsafe fn store(&self, element: *mut u8, text: &[u8]) -> Result<(), StorageError> {
        // SAFETY: the caller guarantees that nobody else uses the element, the
        // arena, or references into it.
        let (arena, s) = unsafe { (&mut *self.arena.get(), PackedString::from_mut_ptr(element)) };
        arena.free(s)?;
        arena.write(s, text)
    }

    #[inline]
    unsafe fn store_null(&self, element: *mut u8) -> Result<(), StorageError> {
        // SAFETY: as above.
        unsafe { (*self.arena.get()).write_null(PackedString::from_mut_ptr(element)) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    /// Elements of one array, which free their strings at the end.
    struct Array {
        allocator: Allocator,
        elements: Vec<PackedString>,
    }

    impl Array {
        fn new(len: usize) -> Self {
            Array {
                allocator: Allocator::new(),
                elements: (0..len).map(|_| PackedString::EMPTY).collect(),
            }
        }

        fn pack(&mut self, i: usize, text: &[u8]) {
            let mut guard = self.allocator.lock();
            guard.pack(&mut self.elements[i], text).unwrap();
            assert_eq!(guard.load(&self.elements[i]), Ok(Some(text)));
            assert_eq!(self.elements[i].len(), text.len());
        }

        fn load(&self, i: usize) -> Option<Vec<u8>> {
            let guard = self.allocator.lock();
            guard.load(&self.elements[i]).unwrap().map(<[u8]>::to_vec)
        }

        fn flags(&self, i: usize) -> u8 {
            self.elements[i].flag_byte()
        }
    }

    impl Drop for Array {
        fn drop(&mut self) {
            let mut guard = self.allocator.lock();
            for s in &mut self.elements {
                guard.free(s).unwrap();
            }
        }
    }

    const SHORT: u8 = INITIALIZED | OUTSIDE_ARENA;
    const HEAP: u8 = INITIALIZED | OUTSIDE_ARENA | LONG;

    #[test]
    fn layout_is_that_of_numpy() {
        assert_eq!(size_of::<PackedString>(), 2 * size_of::<usize>());
        assert_eq!(align_of::<PackedString>(), align_of::<usize>());
        let mut array = Array::new(1);
        assert_eq!(array.elements[0].words, [0, 0]);
        assert_eq!(array.load(0).unwrap(), b"");
        assert!(array.elements[0].is_empty() && !array.elements[0].is_null());

        array.pack(0, b"abc");
        // SAFETY: all bytes are initialised.
        let bytes: [u8; size_of::<PackedString>()] =
            unsafe { std::mem::transmute(array.elements[0].words) };
        if cfg!(target_endian = "little") {
            assert_eq!(bytes[..3], *b"abc");
            assert_eq!(bytes[MAX_SHORT_SIZE], SHORT | 3);
        } else {
            assert_eq!(bytes[1..4], *b"abc");
            assert_eq!(bytes[0], SHORT | 3);
        }
    }

    #[test]
    fn new_elements_fill_the_arena() {
        let sizes = [0, 1, 15, 16, 17, 254, 255, 256, 257, 5000, 16];
        let mut array = Array::new(sizes.len());
        let mut cursor = 0;
        for (i, &size) in sizes.iter().enumerate() {
            let text = vec![b'a' + i as u8; size];
            array.pack(i, &text);
            let (flags, header) = match size {
                // The element stays as it was.
                0 => (0, None),
                1..=15 => (SHORT | size as u8, None),
                16..=255 => (INITIALIZED, Some(1)),
                _ => (INITIALIZED | LONG, Some(WORD)),
            };
            assert_eq!(array.flags(i), flags, "size {size}");
            if let Some(header) = header {
                assert_eq!(array.elements[i].words[OFFSET_WORD], cursor + header);
                cursor += header + size;
            }
            let (arena_size, used) = array.allocator.arena_usage();
            assert_eq!(used, cursor);
            assert!(arena_size >= used);
        }
        for (i, &size) in sizes.iter().enumerate() {
            assert_eq!(array.load(i).unwrap(), vec![b'a' + i as u8; size]);
        }
    }

    #[test]
    fn arena_grows_by_a_quarter() {
        let mut array = Array::new(3);
        array.pack(0, &[b'x'; 99]);
        assert_eq!(array.allocator.arena_usage(), (125, 100));
        array.pack(1, &[b'x'; 24]);
        assert_eq!(array.allocator.arena_usage(), (125, 125));
        array.pack(2, &[b'x'; 300]);
        assert_eq!(array.allocator.arena_usage(), (541, 433));
    }

    #[test]
    fn overwritten_strings_stay_in_the_arena_if_they_fit() {
        for size in [100, 1000] {
            let mut array = Array::new(1);
            array.pack(0, &vec![b'a'; size]);
            let in_arena = array.flags(0);
            assert_eq!(in_arena & OUTSIDE_ARENA, 0);
            let usage = array.allocator.arena_usage();

            // Neither a shorter string nor null or the empty string gives up
            // the place.
            array.pack(0, &vec![b'b'; size - 80]);
            assert_eq!(array.flags(0), in_arena);
            array.pack(0, b"");
            assert_eq!(array.flags(0), in_arena);
            array
                .allocator
                .lock()
                .pack_null(&mut array.elements[0])
                .unwrap();
            assert_eq!(array.flags(0), in_arena | MISSING);
            assert_eq!(array.load(0), None);
            array.pack(0, &vec![b'c'; size]);
            assert_eq!(array.flags(0), in_arena);
            assert_eq!(array.allocator.arena_usage(), usage);

            // A longer string moves to the heap and stays there.
            array.pack(0, &vec![b'd'; size + 1]);
            assert_eq!(array.flags(0), HEAP);
            array.pack(0, &vec![b'e'; size]);
            assert_eq!(array.flags(0), HEAP);
            assert_eq!(array.allocator.arena_usage(), usage);
        }
    }

    #[test]
    fn short_strings_forget_the_arena() {
        let mut array = Array::new(1);
        array.pack(0, &[b'a'; 100]);
        array.pack(0, b"short");
        assert_eq!(array.flags(0), SHORT | 5);
        array.pack(0, &[b'b'; 16]);
        assert_eq!(array.flags(0), HEAP);
        array.pack(0, b"");
        assert_eq!(array.flags(0), SHORT);
        array
            .allocator
            .lock()
            .pack_null(&mut array.elements[0])
            .unwrap();
        assert_eq!(array.flags(0), SHORT | MISSING);
        assert!(array.elements[0].is_null() && array.elements[0].is_empty());
        array.pack(0, b"0123456789abcde");
        assert_eq!(array.flags(0), SHORT | 15);
    }

    #[test]
    fn freed_text_is_overwritten_with_zeros() {
        let mut array = Array::new(2);
        array.pack(0, &[b'a'; 20]);
        array.pack(1, &[b'b'; 20]);
        let mut guard = array.allocator.lock();
        for _ in 0..2 {
            guard.free(&mut array.elements[0]).unwrap();
            assert_eq!(guard.load(&array.elements[0]), Ok(Some(&b""[..])));
            assert_eq!(
                guard.arena().buffer[..22],
                *b"\x14\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\x14"
            );
        }
        assert_eq!(guard.load(&array.elements[1]), Ok(Some(&[b'b'; 20][..])));
    }

    #[test]
    fn new_strings_are_zero() {
        let mut array = Array::new(1);
        for size in [0, 5, 15, 300, 299, 301, 16, 0, 40] {
            let mut guard = array.allocator.lock();
            let text = guard.new_empty(&mut array.elements[0], size).unwrap();
            assert_eq!(text, vec![0; size]);
            text.fill(b'x');
            let expected = vec![b'x'; size];
            assert_eq!(guard.load(&array.elements[0]), Ok(Some(&expected[..])));
        }
    }

    #[test]
    fn copies() {
        let texts: [&[u8]; 5] = [b"", b"short", &[b'm'; 100], &[b'l'; 1000], &[b'h'; 200]];
        let mut source = Array::new(texts.len() + 1);
        for (i, text) in texts.iter().enumerate() {
            source.pack(i, text);
        }
        // Move the last one to the heap.
        source.pack(4, &[b'h'; 201]);
        source.pack(4, texts[4]);
        let null = texts.len();
        let mut guard = source.allocator.lock();
        guard.pack_null(&mut source.elements[null]).unwrap();

        // Targets that are new, in the arena, or on the heap.
        for state in 0..3 {
            let mut other = Allocator::new();
            for i in 0..=texts.len() {
                let expected = texts.get(i).copied();

                let mut copy = PackedString::EMPTY;
                let prepare = |guard: &mut AllocatorGuard<'_>, copy: &mut PackedString| {
                    for size in [150, 151].iter().take(state) {
                        guard.pack(copy, &vec![b'?'; *size]).unwrap();
                    }
                };
                prepare(&mut guard, &mut copy);
                guard.dup(&source.elements[i], &mut copy).unwrap();
                assert_eq!(guard.load(&copy), Ok(expected));
                assert!(!guard.share_memory(&copy, &source.elements[i]));
                assert!(
                    expected.is_none_or(|text| text.len() < 16) || guard.share_memory(&copy, &copy)
                );
                guard.free(&mut copy).unwrap();

                let mut copy = PackedString::EMPTY;
                let mut other = other.get_mut();
                prepare(&mut other, &mut copy);
                other
                    .dup_from(&guard, &source.elements[i], &mut copy)
                    .unwrap();
                assert_eq!(other.load(&copy), Ok(expected));
                other.free(&mut copy).unwrap();
            }
        }
        for (s, text) in source.elements.iter().zip(texts) {
            assert_eq!(guard.load(s), Ok(Some(text)));
        }
    }

    #[test]
    fn elements_of_another_allocator_are_harmless() {
        let mut array = Array::new(3);
        array.pack(0, &[b'a'; 1000]);
        array.pack(1, &[b'b'; 100]);
        let other = Allocator::new();
        let mut guard = other.lock();
        for s in &mut array.elements[..2] {
            assert_eq!(guard.load(s), Err(StorageError::Load));
            let mut copy = PackedString::EMPTY;
            assert_eq!(guard.dup(s, &mut copy), Err(StorageError::Load));
            assert_eq!(guard.pack(s, b"new"), Err(StorageError::Free));
            assert_eq!(guard.pack_null(s), Err(StorageError::Free));
            assert_eq!(guard.free(s), Err(StorageError::Free));
        }
        // Still there.
        drop(guard);
        assert_eq!(array.load(0).unwrap(), [b'a'; 1000]);
        assert_eq!(
            StorageError::Free.in_ufunc("add").to_string(),
            "MemoryError: Failed to deallocate string in add"
        );
    }

    #[test]
    fn locks() {
        let mut allocator = Allocator::new();
        let guard = allocator.lock();
        assert!(allocator.try_lock().is_none());
        drop(guard);
        let guard = allocator.try_lock().unwrap();
        assert!(allocator.try_lock().is_none());
        assert!(std::ptr::eq(guard.allocator(), &allocator));

        // Separate calls to lock and unlock.
        std::mem::forget(guard);
        assert!(allocator.try_lock().is_none());
        // SAFETY: the lock is still held.
        drop(unsafe { allocator.assume_locked() });
        assert!(allocator.try_lock().is_some());
        let mut s = PackedString::EMPTY;
        allocator.get_mut().pack(&mut s, &[b'x'; 50]).unwrap();
        assert_eq!(allocator.arena_usage().1, 51);
    }

    #[test]
    fn several_allocators() {
        let allocators = [Allocator::new(), Allocator::new()];
        let [a, b] = &allocators;
        for operands in [
            [Some(a), None, Some(b), Some(a)],
            [Some(b), None, Some(a), Some(b)],
        ] {
            assert!(
                lock_order(&operands)
                    .iter()
                    .map(|&x| std::ptr::from_ref(x))
                    .is_sorted()
            );
            let guards = lock_all(&operands);
            assert!(a.try_lock().is_none() && b.try_lock().is_none());
            let storage = guards.storage();
            assert_eq!(storage.len(), 4);
            for (storage, operand) in storage.iter().zip(operands) {
                assert_eq!(
                    storage.map(std::ptr::from_ref),
                    operand.map(std::ptr::from_ref)
                );
            }
            assert!(guards.get(1).is_none() && guards.get(4).is_none());
        }
        assert!(a.try_lock().is_some() && b.try_lock().is_some());
        assert!(
            lock_all(&[None, None])
                .storage()
                .iter()
                .all(Option::is_none)
        );
    }

    #[test]
    fn threads_do_not_deadlock_or_interfere() {
        const THREADS: usize = 4;
        const ROUNDS: usize = 500;
        let allocators = Arc::new([Allocator::new(), Allocator::new()]);
        let threads: Vec<_> = (0..THREADS)
            .map(|t| {
                let allocators = Arc::clone(&allocators);
                thread::spawn(move || {
                    let [a, b] = &*allocators;
                    let text = [b'a' + t as u8; 20];
                    for _ in 0..ROUNDS {
                        let operands = if t % 2 == 0 { [a, b] } else { [b, a] };
                        let guards = lock_all(&operands.map(Some));
                        for storage in guards.storage().into_iter().flatten() {
                            let mut element = PackedString::EMPTY;
                            let ptr = std::ptr::from_mut(&mut element).cast::<u8>();
                            // SAFETY: the element is new, and the storage is
                            // locked.
                            unsafe {
                                Storage::store(storage, ptr, &text).unwrap();
                                assert_eq!(Storage::load(storage, ptr), Ok(Some(&text[..])));
                                assert!(!Storage::is_null(storage, ptr));
                                Storage::store_null(storage, ptr).unwrap();
                                assert!(Storage::is_null(storage, ptr));
                            }
                        }
                    }
                })
            })
            .collect();
        for thread in threads {
            thread.join().unwrap();
        }
        for allocator in &*allocators {
            assert_eq!(allocator.arena_usage().1, THREADS * ROUNDS * 21);
        }
    }
}

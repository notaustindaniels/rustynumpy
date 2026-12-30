//! Storage behind StringDType offsets.
//!
//! The two words in array memory are the NumPy ABI. Unlike a stand-alone
//! string they do not identify the allocator. The owner of an allocation
//! keeps a Binding for its lifetime, including through resize and transfer
//! to a host. This also lets raw loops find the right storage for two inputs
//! with identical offsets and different dtypes. Comparison loops sometimes
//! hold a bytewise copy in scratch space and supply the original arena.
//!
//! Offsets count bytes from the start of a logical arena. Chunks never move
//! their contents, so growing one element cannot invalidate a slice borrowed
//! from another one. No range or arena lock is held across a host call.

use rnp_text::vstring::storage::MAX_MEDIUM_SIZE;
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, PoisonError, RwLock};

const WORD: usize = size_of::<usize>();

#[derive(Default)]
pub(crate) struct Arena(Mutex<Chunks>);

#[derive(Default)]
struct Chunks {
    data: Vec<Chunk>,
    end: usize,
}

struct Chunk {
    start: usize,
    // Fixed after creation. Use raw pointers to access just one allocation
    // within the chunk, without borrowing all the other strings in it.
    bytes: Vec<u8>,
}

#[derive(Clone, Copy)]
pub(super) struct Slot {
    pub offset: usize,
    pub wide: bool,
}

impl Chunks {
    fn reserve(&mut self, len: usize) -> Option<Slot> {
        let wide = len > MAX_MEDIUM_SIZE;
        let header = if wide { WORD } else { 1 };
        let offset = self.end.checked_add(header)?;
        let end = offset.checked_add(len)?;
        if self
            .data
            .last()
            .is_none_or(|c| end - c.start > c.bytes.len())
        {
            let size = (end - self.end).max((self.end / 4).clamp(256, 1 << 20));
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(size).ok()?;
            bytes.resize(size, 0);
            self.data.try_reserve(1).ok()?;
            self.data.push(Chunk {
                start: self.end,
                bytes,
            });
        }
        let c = self.data.last_mut()?;
        let start = self.end - c.start;
        // SAFETY: the header and its payload fit in the fresh, disjoint
        // part of this chunk. The word need not have natural alignment.
        unsafe {
            let ptr = c.bytes.as_mut_ptr().add(start);
            if wide {
                ptr.cast::<usize>().write_unaligned(len);
            } else {
                ptr.write(len as u8);
            }
        }
        self.end = end;
        Some(Slot { offset, wide })
    }

    fn address(&mut self, slot: Slot, len: usize) -> Option<*mut u8> {
        let Slot { offset, wide } = slot;
        let count = self.data.partition_point(|c| c.start < offset);
        let limit = self.data.get(count).map_or(self.end, |c| c.start);
        let c = self.data.get_mut(count.checked_sub(1)?)?;
        if offset.checked_add(len)? > limit || offset - c.start < if wide { WORD } else { 1 } {
            return None;
        }
        // SAFETY: both the header and the requested bytes are within
        // the initialized part of this chunk. A header never changes.
        unsafe {
            let data = c.bytes.as_mut_ptr().add(offset - c.start);
            let capacity = if wide {
                data.sub(WORD).cast::<usize>().read_unaligned()
            } else {
                usize::from(*data.sub(1))
            };
            (len <= capacity).then_some(data)
        }
    }
}

impl Arena {
    pub(super) fn address(&self, slot: Slot, len: usize) -> Option<*mut u8> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .address(slot, len)
    }

    /// Write a first allocation, or reuse a reserved slot if it fits.
    ///
    /// # Safety
    /// The caller exclusively owns the slot, if any. The input is a
    /// separate allocation.
    pub(super) unsafe fn write(&self, slot: Option<Slot>, bytes: &[u8]) -> Option<Slot> {
        let mut chunks = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let slot = match slot {
            Some(slot) => slot,
            None => chunks.reserve(bytes.len())?,
        };
        let dest = chunks.address(slot, bytes.len())?;
        // SAFETY: address checked the capacity and the caller owns this slot.
        unsafe { dest.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
        Some(slot)
    }
}

struct Range {
    size: usize,
    arena: Arc<Arena>,
}

static RANGES: RwLock<BTreeMap<usize, Range>> = RwLock::new(BTreeMap::new());

/// Lifetime of the mapping from array memory to the dtype's string arena.
/// The host transfers this along with the allocation. Views borrow it.
#[derive(Debug)]
pub struct Binding(NonZeroUsize);

impl Binding {
    pub(crate) fn new(ptr: *mut u8, size: usize, arena: Arc<Arena>) -> Self {
        let start = NonZeroUsize::new(ptr.addr()).expect("array allocation");
        let mut ranges = RANGES.write().unwrap_or_else(PoisonError::into_inner);
        let previous = ranges.insert(start.get(), Range { size, arena });
        debug_assert!(previous.is_none());
        Self(start)
    }

    /// Remove the old address before realloc can make it available on
    /// another thread. On failure, restore the binding at that address.
    pub(crate) fn resizing(&mut self) -> impl FnOnce(*mut u8, usize) + '_ {
        let mut range = RANGES
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&self.0.get())
            .expect("live string allocation");
        move |ptr, size| {
            if let Some(new) = NonZeroUsize::new(ptr.addr()) {
                self.0 = new;
                range.size = size;
            }
            RANGES
                .write()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(self.0.get(), range);
        }
    }

    /// The new block of a resized array inherits the source descriptor.
    ///
    /// # Safety
    /// The block must be fresh, zeroed and not yet visible to other callers.
    pub unsafe fn use_arena_of(&mut self, info: &super::VStringInfo) {
        let mut ranges = RANGES.write().unwrap_or_else(PoisonError::into_inner);
        ranges
            .get_mut(&self.0.get())
            .expect("live string allocation")
            .arena = info.arena.clone();
    }
}

impl Drop for Binding {
    fn drop(&mut self) {
        RANGES
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&self.0.get());
    }
}

pub(super) fn lookup(item: *const u8) -> Option<Arc<Arena>> {
    let ranges = RANGES.read().unwrap_or_else(PoisonError::into_inner);
    let addr = item.addr();
    let (&base, range) = ranges.range(..=addr).next_back()?;
    (addr - base < range.size).then(|| range.arena.clone())
}

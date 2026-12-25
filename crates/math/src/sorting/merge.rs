//! Merge sort (`npysort/mergesort.cpp`) and the merges it shares with timsort.

use super::OutOfMemory;
use super::items::{Buffer, Items, Less};
use super::quick::insertion_sort;

/// Ranges of up to this many items are sorted by insertion.
const SMALL: usize = 20;

/// Sort `n` items stably.
pub(super) unsafe fn mergesort<I: Items, L: Less<I::Key>>(
    a: I,
    n: usize,
    less: &mut L,
) -> Result<(), L::Error>
where
    L::Error: From<OutOfMemory>,
{
    let buffer = Buffer::with_room(n / 2, a.item_size())?;
    sort_range(a, n, a.over(buffer.memory()), less)
}

unsafe fn sort_range<I: Items, L: Less<I::Key>>(
    a: I,
    n: usize,
    buffer: I,
    less: &mut L,
) -> Result<(), L::Error> {
    if n <= SMALL {
        return insertion_sort(a, 1, n, less);
    }
    let mid = n / 2;
    sort_range(a, mid, buffer, less)?;
    sort_range(a.skip(mid), n - mid, buffer, less)?;
    buffer.copy_from(0, a, 0, mid);
    merge_up(a, Gap { items: a, at: 0, buffer, from: 0, len: mid }, n, less)
}

/// A gap of `len` items starting at `at` whose items are at `from` in a buffer.
/// Dropping it moves them back, so an error leaves a permutation behind.
pub(super) struct Gap<I: Items> {
    pub items: I,
    pub at: usize,
    pub buffer: I,
    pub from: usize,
    pub len: usize,
}

impl<I: Items> Drop for Gap<I> {
    #[inline(always)]
    fn drop(&mut self) {
        // SAFETY: the gap is inside the range and the buffer holds `len` items.
        unsafe { self.items.copy_from(self.at, self.buffer, self.from, self.len) }
    }
}

/// Merge the buffered items with those between the gap and `end`, filling the gap
/// from its start.
#[inline(always)]
pub(super) unsafe fn merge_up<I: Items, L: Less<I::Key>>(
    a: I,
    mut gap: Gap<I>,
    end: usize,
    less: &mut L,
) -> Result<(), L::Error> {
    while gap.len > 0 && gap.at + gap.len < end {
        let next = gap.at + gap.len;
        if less.lt(a.key(next), gap.buffer.key(gap.from))? {
            a.copy(gap.at, next);
        } else {
            a.copy_from(gap.at, gap.buffer, gap.from, 1);
            gap.from += 1;
            gap.len -= 1;
        }
        gap.at += 1;
    }
    Ok(())
}

/// Merge the buffered items with those before the gap, filling it from its end.
#[inline(always)]
pub(super) unsafe fn merge_down<I: Items, L: Less<I::Key>>(
    a: I,
    mut gap: Gap<I>,
    less: &mut L,
) -> Result<(), L::Error> {
    while gap.len > 0 && gap.at > 0 {
        let to = gap.at + gap.len - 1;
        if less.lt(gap.buffer.key(gap.len - 1), a.key(gap.at - 1))? {
            a.copy(to, gap.at - 1);
            gap.at -= 1;
        } else {
            a.copy_from(to, gap.buffer, gap.len - 1, 1);
            gap.len -= 1;
        }
    }
    Ok(())
}

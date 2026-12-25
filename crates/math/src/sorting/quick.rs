//! Introsort (`npysort/quicksort.hpp`, `npysort/quicksort_generic.cpp`).

use super::heap::heapsort;
use super::items::{Hole, Items, Less};

/// Ranges of up to this many items plus one are sorted by insertion.
const SMALL: usize = 15;

/// Ranges longer than this are partitioned in blocks.
const LONG: usize = 4 * BLOCK;
const BLOCK: usize = 64;

/// Sort `n` items: quicksort with a median of three pivot, insertion sort for
/// short ranges and heapsort once the recursion gets suspiciously deep.
pub(super) unsafe fn quicksort<I: Items, L: Less<I::Key>>(
    a: I,
    n: usize,
    less: &mut L,
) -> Result<(), L::Error> {
    if n < 2 {
        return Ok(());
    }
    // The larger part is put aside each time, so there are at most log2(n) of them.
    let mut stack = [(0usize, 0usize, 0i32); usize::BITS as usize];
    let mut top = 0;
    let (mut lo, mut hi) = (0, n - 1);
    let mut depth = 2 * n.ilog2() as i32;
    loop {
        if depth < 0 {
            heapsort(a.skip(lo), hi - lo + 1, less)?;
        } else {
            while hi - lo > SMALL {
                let mid = partition(a, lo, hi, less)?;
                depth -= 1;
                if mid - lo < hi - mid {
                    stack[top] = (mid + 1, hi, depth);
                    hi = mid - 1;
                } else {
                    stack[top] = (lo, mid - 1, depth);
                    lo = mid + 1;
                }
                top += 1;
            }
            insertion_sort(a.skip(lo), 1, hi - lo + 1, less)?;
        }
        if top == 0 {
            return Ok(());
        }
        top -= 1;
        (lo, hi, depth) = stack[top];
    }
}

/// Sort `n` items of which the first `sorted` are in order already.
#[inline(always)]
pub(super) unsafe fn insertion_sort<I: Items, L: Less<I::Key>>(
    a: I,
    sorted: usize,
    n: usize,
    less: &mut L,
) -> Result<(), L::Error> {
    for i in sorted..n {
        let mut hole = Hole::new(a, i);
        while hole.at > 0 && less.lt(hole.key(), a.key(hole.at - 1))? {
            hole.fill_from(hole.at - 1);
        }
    }
    Ok(())
}

/// Split `lo..=hi`, at least four items, around the median of three of them and
/// return where the pivot went.
#[inline(always)]
unsafe fn partition<I: Items, L: Less<I::Key>>(
    a: I,
    lo: usize,
    hi: usize,
    less: &mut L,
) -> Result<usize, L::Error> {
    let mid = lo + ((hi - lo) >> 1);
    if less.lt(a.key(mid), a.key(lo))? {
        a.swap(mid, lo);
    }
    if less.lt(a.key(hi), a.key(mid))? {
        a.swap(hi, mid);
    }
    if less.lt(a.key(mid), a.key(lo))? {
        a.swap(mid, lo);
    }
    let held = a.hold(mid);
    let pivot = a.held_key(held);
    let (mut i, mut j) = (lo, hi - 1);
    a.swap(mid, j);
    if L::BLOCKS && hi - lo > LONG {
        (i, j) = swap_blocks(a, i, j, pivot, less)?;
    }
    loop {
        // The pivot at the end and the smallest of the three at the start stop
        // the scans, but only if the comparison can be trusted.
        loop {
            i += 1;
            if !less.lt(a.key(i), pivot)? || (!L::TRUSTED && i >= j) {
                break;
            }
        }
        loop {
            j -= 1;
            if !less.lt(pivot, a.key(j))? || (!L::TRUSTED && i >= j) {
                break;
            }
        }
        if i >= j {
            break;
        }
        a.swap(i, j);
    }
    a.swap(i, hi - 1);
    Ok(i)
}

/// The bulk of a partition without branches that are hard to predict.
///
/// A partition walks from both ends towards the middle and exchanges the k-th
/// misplaced item from the left with the k-th one from the right. This function
/// collects the places of misplaced items for a block at a time, so it makes
/// exactly the same exchanges. Items up to `left` and from `right` on are done;
/// returns new limits from which the plain loop can go on.
pub(super) unsafe fn swap_blocks<I: Items, L: Less<I::Key>>(
    a: I,
    left: usize,
    right: usize,
    pivot: I::Key,
    less: &mut L,
) -> Result<(usize, usize), L::Error> {
    // Misplaced items of a block: offsets `next..end` are still to be exchanged.
    struct Misplaced {
        offsets: [u8; BLOCK],
        next: usize,
        end: usize,
    }
    let mut l = Misplaced { offsets: [0; BLOCK], next: 0, end: 0 };
    let mut r = Misplaced { offsets: [0; BLOCK], next: 0, end: 0 };
    // Items in `from..to` have not been looked at. The current blocks start at
    // `l_block` going up and at `r_block` going down.
    let (mut from, mut to) = (left + 1, right);
    let (mut l_block, mut r_block) = (from, to);
    loop {
        if l.next == l.end {
            if to - from < BLOCK {
                break;
            }
            (l.next, l.end, l_block) = (0, 0, from);
            for k in 0..BLOCK {
                *l.offsets.get_unchecked_mut(l.end) = k as u8;
                l.end += !less.lt(a.key(l_block + k), pivot)? as usize;
            }
            from += BLOCK;
        }
        if r.next == r.end {
            if to - from < BLOCK {
                break;
            }
            (r.next, r.end, r_block) = (0, 0, to);
            for k in 0..BLOCK {
                *r.offsets.get_unchecked_mut(r.end) = k as u8;
                r.end += !less.lt(pivot, a.key(r_block - 1 - k))? as usize;
            }
            to -= BLOCK;
        }
        let pairs = (l.end - l.next).min(r.end - r.next);
        for k in 0..pairs {
            a.swap(
                l_block + l.offsets[l.next + k] as usize,
                r_block - 1 - r.offsets[r.next + k] as usize,
            );
        }
        l.next += pairs;
        r.next += pairs;
    }
    let left = if l.next < l.end { l_block + l.offsets[l.next] as usize } else { from };
    let right = if r.next < r.end { r_block - r.offsets[r.next] as usize } else { to };
    Ok((left - 1, right))
}

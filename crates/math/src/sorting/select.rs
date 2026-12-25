//! Partitioning around the k-th item (`npysort/selection.cpp`).
//!
//! Quickselect with a median of three pivot is usually the fastest, but takes
//! quadratic time for some inputs, such as `np.roll(np.arange(x), x / 2)`. After
//! too many rounds the pivot becomes the median of medians of five, which
//! guarantees linear time.

use super::items::{Items, Less};
use super::quick::swap_blocks;

/// Partitions longer than this are done in blocks.
const LONG: isize = 256;

/// Final places of items found while selecting, to be reused when the next `kth`
/// of the same range is selected. The last one is the smallest.
#[derive(Clone, Copy, Debug)]
pub struct Pivots {
    places: [usize; Pivots::MAX],
    len: usize,
}

impl Default for Pivots {
    fn default() -> Self {
        Pivots::new()
    }
}

impl Pivots {
    /// Capacity (`NPY_MAX_PIVOT_STACK`); further pivots are not remembered.
    pub const MAX: usize = 50;

    /// No pivots, for a range that has not been partitioned yet.
    pub const fn new() -> Self {
        Pivots { places: [0; Self::MAX], len: 0 }
    }

    /// Pivots before `kth` are not remembered, as the search for a smaller `kth`
    /// would move them.
    fn store(&mut self, pivot: usize, kth: usize) {
        if pivot == kth && self.len == Self::MAX {
            // Must be known for the next `kth` to start after it.
            self.places[self.len - 1] = pivot;
        } else if pivot >= kth && self.len < Self::MAX {
            self.places[self.len] = pivot;
            self.len += 1;
        }
    }
}

/// Move the item that belongs at `kth` there, with smaller ones before and larger
/// ones after it. `pivots` comes from selections in the same range, or is empty.
///
/// `find_max` selects the last item with a single pass.
pub(super) unsafe fn introselect<I: Items, L: Less<I::Key>>(
    a: I,
    n: usize,
    kth: usize,
    mut pivots: Option<&mut Pivots>,
    find_max: bool,
    less: &mut L,
) -> Result<(), L::Error> {
    let mut low = 0isize;
    let mut high = n as isize - 1;
    if let Some(pivots) = pivots.as_deref_mut() {
        while pivots.len > 0 {
            let pivot = pivots.places[pivots.len - 1];
            assert!(pivot < n, "pivots of another range");
            if pivot > kth {
                high = pivot as isize - 1;
                break;
            }
            if pivot == kth {
                return Ok(());
            }
            low = pivot as isize + 1;
            pivots.len -= 1;
        }
    }
    let mut store = |pivot: isize| {
        if let Some(pivots) = pivots.as_deref_mut() {
            pivots.store(pivot as usize, kth);
        }
    };
    let target = kth as isize;

    if target - low < 3 {
        select_smallest(
            a.skip(low as usize),
            (high - low + 1) as usize,
            (target - low) as usize,
            less,
        )?;
        store(target);
        return Ok(());
    }
    if find_max && kth == n - 1 {
        let mut max = low as usize;
        let mut key = a.key(max);
        for i in max + 1..n {
            if !less.lt(a.key(i), key)? {
                (max, key) = (i, a.key(i));
            }
        }
        a.swap(kth, max);
        return Ok(());
    }

    let mut depth = 2 * n.ilog2() as i32;
    while low + 1 < high {
        let mut left = low + 1;
        let mut right = high;
        // Median of three also for short ranges: it provides the items that stop
        // the scans.
        if depth > 0 || right - left < 5 {
            median3_to_front(a, low as usize, high as usize, less)?;
        } else {
            let rest = a.skip(left as usize);
            let mid = left as usize + median_of_medians(rest, (right - left) as usize, less)?;
            a.swap(mid, low as usize);
            // Unlike above, no item has been compared with the pivot yet.
            left -= 1;
            right += 1;
        }
        depth -= 1;

        let held = a.hold(low as usize);
        let pivot = a.held_key(held);
        if L::BLOCKS && right - left > LONG {
            let limits = swap_blocks(a, left as usize, right as usize, pivot, less)?;
            (left, right) = (limits.0 as isize, limits.1 as isize);
        }
        loop {
            loop {
                left += 1;
                if !L::TRUSTED && left > high {
                    break;
                }
                if !less.lt(a.key(left as usize), pivot)? || (!L::TRUSTED && left >= right) {
                    break;
                }
            }
            loop {
                right -= 1;
                if (!L::TRUSTED && right <= low) || !less.lt(pivot, a.key(right as usize))? {
                    break;
                }
            }
            if right < left {
                break;
            }
            a.swap(left as usize, right as usize);
        }
        a.swap(low as usize, right as usize);

        // The place of the k-th item itself is stored at the end.
        if right != target {
            store(right);
        }
        if right >= target {
            high = right - 1;
        }
        if right <= target {
            low = left;
        }
    }
    if high == low + 1 && less.lt(a.key(high as usize), a.key(low as usize))? {
        a.swap(high as usize, low as usize);
    }
    store(target);
    Ok(())
}

/// Bring the `kth + 1` smallest items to the front, in order: the fastest way for
/// very small `kth`, such as the second item an interpolated percentile needs.
unsafe fn select_smallest<I: Items, L: Less<I::Key>>(
    a: I,
    n: usize,
    kth: usize,
    less: &mut L,
) -> Result<(), L::Error> {
    for i in 0..=kth {
        let mut min = i;
        let mut key = a.key(i);
        for k in i + 1..n {
            if less.lt(a.key(k), key)? {
                (min, key) = (k, a.key(k));
            }
        }
        a.swap(i, min);
    }
    Ok(())
}

/// Of the first, middle and last item of `low..=high`, move the median to `low`,
/// the smallest to `low + 1` and the largest to `high`.
#[inline(always)]
unsafe fn median3_to_front<I: Items, L: Less<I::Key>>(
    a: I,
    low: usize,
    high: usize,
    less: &mut L,
) -> Result<(), L::Error> {
    let mid = low + (high - low) / 2;
    if less.lt(a.key(high), a.key(mid))? {
        a.swap(high, mid);
    }
    if less.lt(a.key(high), a.key(low))? {
        a.swap(high, low);
    }
    if less.lt(a.key(low), a.key(mid))? {
        a.swap(low, mid);
    }
    a.swap(mid, low + 1);
    Ok(())
}

/// Reorder five items and return the index of their median.
unsafe fn median5<I: Items, L: Less<I::Key>>(a: I, less: &mut L) -> Result<usize, L::Error> {
    for (i, j) in [(0, 1), (3, 4), (0, 3), (1, 4), (1, 2)] {
        if less.lt(a.key(j), a.key(i))? {
            a.swap(j, i);
        }
    }
    if less.lt(a.key(3), a.key(2))? {
        return Ok(if less.lt(a.key(3), a.key(1))? { 1 } else { 3 });
    }
    Ok(2)
}

/// Index of the median of the medians of blocks of five items. As a pivot it
/// splits the range at worst 30 % to 70 %. Needs at least five items.
unsafe fn median_of_medians<I: Items, L: Less<I::Key>>(
    a: I,
    n: usize,
    less: &mut L,
) -> Result<usize, L::Error> {
    let blocks = n / 5;
    for i in 0..blocks {
        let median = median5(a.skip(5 * i), less)?;
        a.swap(5 * i + median, i);
    }
    if blocks > 2 {
        introselect(a, blocks, blocks / 2, None, false, less)?;
    }
    Ok(blocks / 2)
}

//! Partial sorting: introselect with reuse of earlier pivots.
//!
//! Ported from `npysort/selection.cpp`, `common/npy_partition.h` and the
//! drivers in `multiarray/item_selection.c`.
//!
//! The median of 3 quickselect is loosely based on Nicolas Devillard's public
//! domain version. If it does not make sufficient progress it falls back to the
//! median of medians of 5, which is linear in the worst case.

use crate::error::KthOutOfBounds;
use crate::introsort::{msb, swap_misplaced};
use crate::key::Kind;
use crate::seq::{Seq, infallible};
use core::convert::Infallible;

/// `NPY_MAX_PIVOT_STACK`
const MAX_PIVOTS: usize = 50;

/// Positions that earlier selections on the same array have already put in
/// place, smallest on top.
///
/// Selecting several `kth` in ascending order with one stack narrows the range
/// each selection has to look at.
#[derive(Clone, Debug)]
pub struct PivotStack {
    pivots: [isize; MAX_PIVOTS],
    len: usize,
}

impl Default for PivotStack {
    fn default() -> Self {
        PivotStack::new()
    }
}

impl PivotStack {
    /// An empty stack, to be used for exactly one array.
    pub const fn new() -> PivotStack {
        PivotStack {
            pivots: [0; MAX_PIVOTS],
            len: 0,
        }
    }

    /// Forgets all pivots, so that the stack can be used for another array.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// The recorded positions, largest first.
    pub fn as_slice(&self) -> &[isize] {
        &self.pivots[..self.len]
    }

    #[inline(always)]
    fn top(&self) -> Option<isize> {
        self.as_slice().last().copied()
    }

    /// `store_pivot`
    #[inline]
    fn store(&mut self, pivot: isize, kth: isize) {
        // The requested kth is always recorded, overwriting another pivot if
        // necessary. Iterative partitioning relies on that to skip the lower
        // data.
        if pivot == kth && self.len == MAX_PIVOTS {
            self.pivots[MAX_PIVOTS - 1] = pivot;
        }
        // Pivots below kth are of no use, as later selections look above it.
        else if pivot >= kth && self.len < MAX_PIVOTS {
            self.pivots[self.len] = pivot;
            self.len += 1;
        }
    }
}

/// Records a pivot unless the caller is not interested in them.
#[inline(always)]
fn store_pivot(pivots: &mut Option<&mut PivotStack>, pivot: isize, kth: isize) {
    if let Some(stack) = pivots {
        stack.store(pivot, kth);
    }
}

/// Checks and normalises the `kth` argument of a partition like NumPy's
/// `partition_prep_kth_array`: negative values count from the end. The result is
/// sorted, the order in which [`introselect`](crate::introselect) has to be called.
/// [`partition`](crate::partition) accepts any order.
///
/// NumPy skips the bounds check for arrays without any elements, so there is no
/// need to call this for them.
pub fn prepare_kth(kth: &[isize], len: usize) -> Result<Vec<usize>, KthOutOfBounds> {
    let mut out = Vec::with_capacity(kth.len());
    for &k in kth {
        let k = if k < 0 {
            k.wrapping_add(len as isize)
        } else {
            k
        };
        if k < 0 || k as usize >= len {
            return Err(KthOutOfBounds { kth: k, len });
        }
        out.push(k as usize);
    }
    out.sort_unstable();
    Ok(out)
}

/// `inexact<type>()`: whether selecting the last element takes the shortcut that
/// looks for the maximum. `npy_half` is an integer type in C and does not.
pub(crate) const fn inexact(kind: Kind) -> bool {
    matches!(
        kind,
        Kind::F32 | Kind::F64 | Kind::C64 | Kind::C128 | Kind::Extended | Kind::ComplexExtended
    )
}

/// Sequences whose comparison cannot fail, addressed with signed positions as in
/// the original.
trait Infallibly: Seq<Err = Infallible> {
    #[inline(always)]
    unsafe fn less(&mut self, i: isize, j: isize) -> bool {
        unsafe { infallible(self.lt(i as usize, j as usize)) }
    }
    #[inline(always)]
    unsafe fn less_held(&mut self, i: isize, held: Self::Held) -> bool {
        unsafe { infallible(self.lt_held(i as usize, held)) }
    }
    #[inline(always)]
    unsafe fn held_less(&mut self, held: Self::Held, i: isize) -> bool {
        unsafe { infallible(self.held_lt(held, i as usize)) }
    }
    #[inline(always)]
    unsafe fn exchange(&mut self, i: isize, j: isize) {
        unsafe { self.swap(i as usize, j as usize) }
    }
    #[inline(always)]
    unsafe fn take(&mut self, i: isize) -> Self::Held {
        unsafe { self.hold(i as usize) }
    }
}

impl<S: Seq<Err = Infallible>> Infallibly for S {}

/// Median of 3 pivot strategy. Moves the median to `low` and the minimum to
/// `low + 1` for efficient partitioning, see [`unguarded_partition`].
#[inline(always)]
unsafe fn median3_swap<S: Seq<Err = Infallible>>(seq: &mut S, low: isize, mid: isize, high: isize) {
    unsafe {
        if seq.less(high, mid) {
            seq.exchange(high, mid);
        }
        if seq.less(high, low) {
            seq.exchange(high, low);
        }
        // Move the pivot to low.
        if seq.less(low, mid) {
            seq.exchange(low, mid);
        }
        // Move the lowest element to low + 1.
        seq.exchange(mid, low + 1);
    }
}

/// Offset of the median of the five elements starting at `at`.
unsafe fn median5<S: Seq<Err = Infallible>>(seq: &mut S, at: isize) -> isize {
    unsafe {
        if seq.less(at + 1, at) {
            seq.exchange(at + 1, at);
        }
        if seq.less(at + 4, at + 3) {
            seq.exchange(at + 4, at + 3);
        }
        if seq.less(at + 3, at) {
            seq.exchange(at + 3, at);
        }
        if seq.less(at + 4, at + 1) {
            seq.exchange(at + 4, at + 1);
        }
        if seq.less(at + 2, at + 1) {
            seq.exchange(at + 2, at + 1);
        }
        if seq.less(at + 3, at + 2) {
            if seq.less(at + 3, at + 1) { 1 } else { 3 }
        } else {
            // Elements 1 and 2 were swapped into order above.
            2
        }
    }
}

/// Partitions around `pivot` and returns the final `(ll, hh)`.
///
/// There should be an element not less than the pivot after `ll` and one not greater
/// than it before `hh`:
///
/// ```text
///                  ll ... hh
/// lower-than-pivot [x x x x] larger-than-pivot
/// ```
///
/// The bounds checks only matter if another thread changes the keys.
#[inline(always)]
unsafe fn partition_around<S: Seq<Err = Infallible>>(
    seq: &mut S,
    pivot: S::Held,
    mut ll: isize,
    mut hh: isize,
) -> (isize, isize) {
    if const { S::CHEAP } {
        // SAFETY: the range is in bounds.
        let done = unsafe { swap_misplaced(seq, pivot, ll as usize, hh as usize) };
        let (i, j) = infallible(done);
        (ll, hh) = (i as isize, j as isize);
    }
    loop {
        unsafe {
            loop {
                ll += 1;
                if ll >= hh || !seq.less_held(ll, pivot) {
                    break;
                }
            }
            loop {
                hh -= 1;
                if hh < ll || !seq.held_less(pivot, hh) {
                    break;
                }
            }
            if hh < ll {
                return (ll, hh);
            }
            seq.exchange(ll, hh);
        }
    }
}

/// Moves the median of the medians of blocks of 5 to `at + nmed / 2` and returns
/// that offset. As a pivot it splits the range at least 30% to 70%.
unsafe fn median_of_median5<S: Seq<Err = Infallible>>(seq: &mut S, at: isize, num: isize) -> isize {
    let nmed = num / 5;
    for i in 0..nmed {
        unsafe {
            let subleft = at + 5 * i;
            let m = median5(seq, subleft);
            seq.exchange(subleft + m, at + i);
        }
    }
    if nmed > 2 {
        unsafe { select(seq, at, nmed, nmed / 2, None, false) };
    }
    nmed / 2
}

/// Selection sort that stops after `kth + 1` elements. Quadratic, but the
/// fastest choice for a very small `kth`.
unsafe fn dumb_select<S: Seq<Err = Infallible>>(seq: &mut S, at: isize, num: isize, kth: isize) {
    for i in 0..=kth {
        unsafe {
            let mut minidx = i;
            let mut minval = seq.take(at + i);
            for k in i + 1..num {
                if seq.less_held(at + k, minval) {
                    minidx = k;
                    minval = seq.take(at + k);
                }
            }
            seq.exchange(at + i, at + minidx);
        }
    }
}

/// `introselect_`: moves the `kth` smallest of the `num` elements starting at
/// `at` into place, with nothing smaller after it and nothing larger before it.
///
/// `pivots` must be `None` unless `at` is 0. `inexact` is the property of the key
/// type described at [`inexact`].
///
/// # Safety
/// `at..at + num` must be in bounds, `0 <= kth < num`, all pivots must be less
/// than `num`.
pub(crate) unsafe fn select<S: Seq<Err = Infallible>>(
    seq: &mut S,
    at: isize,
    num: isize,
    kth: isize,
    mut pivots: Option<&mut PivotStack>,
    inexact: bool,
) {
    let mut low = 0;
    let mut high = num - 1;

    if let Some(stack) = &mut pivots {
        while let Some(pivot) = stack.top() {
            if pivot > kth {
                // A pivot larger than kth is an upper bound.
                high = pivot - 1;
                break;
            }
            if pivot == kth {
                // kth was already found in a previous iteration.
                return;
            }
            low = pivot + 1;
            stack.len -= 1;
        }
    }

    // A faster O(n * kth) algorithm for very small kth, e.g. for interpolating
    // percentiles.
    if kth - low < 3 {
        unsafe { dumb_select(seq, at + low, high - low + 1, kth - low) };
        store_pivot(&mut pivots, kth, kth);
        return;
    }
    if inexact && kth == num - 1 {
        // Useful to check whether NaN is present via partition(d, (x, -1)).
        unsafe {
            let mut maxidx = low;
            let mut maxval = seq.take(at + low);
            for k in low + 1..num {
                if !seq.less_held(at + k, maxval) {
                    maxidx = k;
                    maxval = seq.take(at + k);
                }
            }
            seq.exchange(at + kth, at + maxidx);
        }
        return;
    }

    let mut depth_limit = msb(num as usize) * 2;

    // Guarantees three elements.
    while low + 1 < high {
        let mut ll = low + 1;
        let mut hh = high;
        unsafe {
            // Fall back to the median of medians when the median of 3 does not
            // make sufficient progress. The median of 3 is required for small
            // sizes, because it leaves elements that stop the partition.
            if depth_limit > 0 || hh - ll < 5 {
                let mid = low + (high - low) / 2;
                median3_swap(seq, at + low, at + mid, at + high);
            } else {
                let mid = ll + median_of_median5(seq, at + ll, hh - ll);
                seq.exchange(at + mid, at + low);
                // Adapt for the larger partition than with a med3 pivot.
                ll -= 1;
                hh += 1;
            }
            depth_limit -= 1;

            // Find the place for the pivot, which is in low. After the swaps above
            // there are elements at both ends that stop the partition:
            // pivot 3-lowest [x x x] 3-highest
            let pivot = seq.take(at + low);
            (ll, hh) = partition_around(seq, pivot, at + ll, at + hh);
            ll -= at;
            hh -= at;

            // Move the pivot into position.
            seq.exchange(at + low, at + hh);
        }
        // The kth pivot is stored later.
        if hh != kth {
            store_pivot(&mut pivots, hh, kth);
        }
        if hh >= kth {
            high = hh - 1;
        }
        if hh <= kth {
            low = ll;
        }
    }

    // Two elements.
    if high == low + 1 {
        unsafe {
            if seq.less(at + high, at + low) {
                seq.exchange(at + high, at + low);
            }
        }
    }
    store_pivot(&mut pivots, kth, kth);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seq::{Indices, Values};

    fn check(v: &[u32], kth: usize) {
        let mut a = v.to_vec();
        unsafe {
            let mut s = Values::<u32, false>::new(a.as_mut_ptr());
            select(&mut s, 0, a.len() as isize, kth as isize, None, false);
        }
        assert!(a[..kth].iter().all(|x| *x <= a[kth]));
        assert!(a[kth..].iter().all(|x| *x >= a[kth]));
        let mut sorted = v.to_vec();
        sorted.sort();
        assert_eq!(a[kth], sorted[kth]);
        a.sort();
        assert_eq!(a, sorted);
    }

    #[test]
    fn selects_every_position() {
        let mut x = 1u32;
        for n in 1..70usize {
            for modulus in [3, 17, u32::MAX] {
                let v: Vec<u32> = (0..n)
                    .map(|_| {
                        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                        (x >> 7) % modulus
                    })
                    .collect();
                for kth in 0..n {
                    check(&v, kth);
                }
            }
        }
    }

    /// Input that defeats the median of 3 (see `test_partition` in
    /// `test_multiarray.py`), so that the median of medians has to step in.
    #[test]
    fn worst_case_input() {
        for n in [100usize, 1000, 20_000] {
            // The shape np.roll(np.arange(x), x // 2).
            let v: Vec<u32> = (0..n as u32)
                .map(|i| (i + n as u32 / 2) % n as u32)
                .collect();
            for kth in [3, n / 3, n / 2, n - 2, n - 1] {
                check(&v, kth);
            }
            // Killer sequence for a median of 3 of first, middle and last.
            let mut v = vec![0u32; n];
            let k = n / 2;
            for i in 1..=k {
                if i % 2 == 1 {
                    v[i - 1] = i as u32;
                    v[i] = (k + i) as u32;
                }
                v[k + i - 1] = (2 * i) as u32;
            }
            for kth in [3, n / 3, n / 2, n - 2] {
                check(&v, kth);
            }
        }
    }

    #[test]
    fn pivots_are_reused() {
        let n = 5000usize;
        let v: Vec<u32> = (0..n as u32)
            .map(|i| i.wrapping_mul(2654435761) >> 12)
            .collect();
        let mut sorted = v.clone();
        sorted.sort();
        let kths = [0usize, 7, 8, 100, 100, 101, 2500, 2501, 4000, 4998, 4999];
        for by_index in [false, true] {
            let mut stack = PivotStack::new();
            let mut a = v.clone();
            let mut order: Vec<isize> = (0..n as isize).collect();
            for &kth in &kths {
                unsafe {
                    if by_index {
                        let mut s = Indices::<u32, false>::new(order.as_mut_ptr(), v.as_ptr());
                        select(&mut s, 0, n as isize, kth as isize, Some(&mut stack), false);
                    } else {
                        let mut s = Values::<u32, false>::new(a.as_mut_ptr());
                        select(&mut s, 0, n as isize, kth as isize, Some(&mut stack), false);
                    }
                }
                assert!(stack.as_slice().windows(2).all(|w| w[0] > w[1]));
                assert_eq!(stack.top(), Some(kth as isize));
            }
            if by_index {
                a = order.iter().map(|&i| v[i as usize]).collect();
            }
            for kth in kths {
                assert_eq!(a[kth], sorted[kth]);
                assert!(a[..kth].iter().all(|x| *x <= a[kth]));
                assert!(a[kth..].iter().all(|x| *x >= a[kth]));
            }
        }
    }

    #[test]
    fn kth_is_checked_and_sorted() {
        assert_eq!(prepare_kth(&[3, -1, 0], 5), Ok(vec![0, 3, 4]));
        let e = prepare_kth(&[5], 5).unwrap_err();
        assert_eq!(e.to_string(), "kth(=5) out of bounds (5)");
        // As in NumPy, the length has already been added to the reported value.
        let e = prepare_kth(&[-7], 5).unwrap_err();
        assert_eq!(e.to_string(), "kth(=-2) out of bounds (5)");
    }
}

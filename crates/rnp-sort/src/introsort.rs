//! Introsort and heapsort.
//!
//! Ported from `npysort/quicksort.hpp`, `npysort/quicksort_generic.cpp`,
//! `npysort/npysort_heapsort.h` and `npysort/heapsort.cpp`.
//!
//! Neither sort is stable, but the order in which equal elements end up is part
//! of the observable result of `argsort`, so the sequence of swaps is kept
//! exactly as in the original.

use crate::seq::Seq;
use core::mem::MaybeUninit;

/// Partitions of at most `SMALL_QUICKSORT + 1` elements are insertion sorted.
const SMALL_QUICKSORT: usize = 15;

/// Index of the highest set bit (`npy_get_msb`), 0 for 0.
#[inline(always)]
pub(crate) fn msb(n: usize) -> i32 {
    (n | 1).ilog2() as i32
}

/// A gap in a sequence whose element is held aside. Dropping it, whether after a
/// successful pass, a failed comparison or a panic, fills the gap again, so that
/// the sequence always remains a permutation of its input.
struct Hole<'a, S: Seq> {
    seq: &'a mut S,
    pos: usize,
    held: S::Held,
}

impl<'a, S: Seq> Hole<'a, S> {
    /// # Safety
    /// `pos` must be in bounds.
    #[inline(always)]
    unsafe fn new(seq: &'a mut S, pos: usize) -> Self {
        let held = unsafe { seq.hold(pos) };
        Hole { seq, pos, held }
    }

    /// Fills the gap with element `from`, which becomes the new gap.
    ///
    /// # Safety
    /// `from` must be in bounds.
    #[inline(always)]
    unsafe fn move_to(&mut self, from: usize) {
        unsafe { self.seq.copy(self.pos, from) };
        self.pos = from;
    }
}

impl<S: Seq> Drop for Hole<'_, S> {
    #[inline(always)]
    fn drop(&mut self) {
        // SAFETY: `pos` was in bounds when it was set.
        unsafe { self.seq.put(self.pos, self.held) }
    }
}

/// Inserts elements `mid..end` into the sorted run `start..mid`.
///
/// # Safety
/// `start <= mid <= end` and `end` must not exceed the length of the sequence.
#[inline(always)]
pub(crate) unsafe fn insertion_sort<S: Seq>(
    seq: &mut S,
    start: usize,
    mid: usize,
    end: usize,
) -> Result<(), S::Err> {
    for i in mid..end {
        unsafe {
            let mut hole = Hole::new(seq, i);
            while hole.pos > start && hole.seq.held_lt(hole.held, hole.pos - 1)? {
                hole.move_to(hole.pos - 1);
            }
        }
    }
    Ok(())
}

/// Moves the element at 1-based heap position `root` down to where it belongs in
/// the max-heap of `n` elements starting at `start`.
#[inline(always)]
unsafe fn sift_down<S: Seq>(
    hole: &mut Hole<'_, S>,
    start: usize,
    root: usize,
    n: usize,
) -> Result<(), S::Err> {
    // Heap positions count from 1.
    let at = |k: usize| start + k - 1;
    let mut j = root << 1;
    while j <= n {
        unsafe {
            if j < n && hole.seq.lt(at(j), at(j + 1))? {
                j += 1;
            }
            if !hole.seq.held_lt(hole.held, at(j))? {
                break;
            }
            hole.move_to(at(j));
        }
        j += j;
    }
    Ok(())
}

/// Heapsort of `n` elements beginning at `start` (`heapsort_`).
///
/// # Safety
/// `start + n` must not exceed the length of the sequence.
pub(crate) unsafe fn heapsort<S: Seq>(seq: &mut S, start: usize, n: usize) -> Result<(), S::Err> {
    let at = |k: usize| start + k - 1;
    for l in (1..=n >> 1).rev() {
        unsafe {
            let mut hole = Hole::new(seq, at(l));
            sift_down(&mut hole, start, l, n)?;
        }
    }
    let mut n = n;
    while n > 1 {
        unsafe {
            // Take out the last element, move the maximum there and let the held
            // element sink from the root.
            let mut hole = Hole::new(seq, at(n));
            hole.move_to(at(1));
            n -= 1;
            sift_down(&mut hole, start, 1, n)?;
        }
    }
    Ok(())
}

/// How many elements [`swap_misplaced`] compares at a time.
const BLOCK: usize = 64;

/// Positions of elements that are on the wrong side of a pivot, relative to the end of
/// a range.
struct Misplaced {
    offsets: [MaybeUninit<u8>; 3 * BLOCK],
    /// The offsets that have not been used yet are `offsets[next..end]`.
    next: usize,
    end: usize,
}

impl Misplaced {
    const fn new() -> Misplaced {
        Misplaced {
            offsets: [MaybeUninit::uninit(); 3 * BLOCK],
            next: 0,
            end: 0,
        }
    }

    /// Finds all `k < n` for which the condition holds, without branching on it.
    ///
    /// # Safety
    /// `n` must not exceed `3 * BLOCK`.
    #[inline(always)]
    unsafe fn find<E>(
        &mut self,
        n: usize,
        mut misplaced: impl FnMut(usize) -> Result<bool, E>,
    ) -> Result<(), E> {
        let mut end = 0;
        for k in 0..n {
            // SAFETY: `end <= k`
            unsafe { self.offsets.get_unchecked_mut(end) }.write(k as u8);
            end += misplaced(k)? as usize;
        }
        (self.next, self.end) = (0, end);
        Ok(())
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.end - self.next
    }

    /// The first unused offset.
    ///
    /// # Safety
    /// There must be one.
    #[inline(always)]
    unsafe fn first(&self) -> usize {
        // SAFETY: initialised by `find`
        unsafe { self.offsets.get_unchecked(self.next).assume_init() as usize }
    }
}

/// Does the swaps of a Hoare partition without branches that depend on the data.
///
/// The original loops stop at the elements after `low` that are not less than the pivot
/// and at those before `high` that are not greater. They swap the first of one kind with
/// the first of the other, then the second ones and so on until the positions cross.
/// Every stop costs a mispredicted branch. This function makes lists of the elements to
/// stop at and then swaps the same pairs, as "BlockQuicksort" by Edelkamp and Weiss does.
///
/// Returns the positions from which the original loops find that they are done.
///
/// # Safety
/// The positions between `low` and `high` must be in bounds.
#[inline(always)]
pub(crate) unsafe fn swap_misplaced<S: Seq>(
    seq: &mut S,
    pivot: S::Held,
    low: usize,
    high: usize,
) -> Result<(usize, usize), S::Err> {
    let (mut left, mut right) = (Misplaced::new(), Misplaced::new());
    // Nothing has been compared in `start..end`. The offsets count from `left_base`
    // to the right and from `right_base` to the left.
    let (mut start, mut end) = (low + 1, high);
    let (mut left_base, mut right_base) = (start, end);
    // The last two elements swapped.
    let (mut i, mut j) = (low, high);

    // SAFETY: all offsets are of elements between `low` and `high`.
    unsafe {
        while end - start >= 2 * BLOCK {
            if left.len() == 0 {
                left_base = start;
                left.find(BLOCK, |k| Ok(!seq.lt_held(left_base + k, pivot)?))?;
                start += BLOCK;
            }
            if right.len() == 0 {
                right_base = end;
                right.find(BLOCK, |k| Ok(!seq.held_lt(pivot, right_base - 1 - k)?))?;
                end -= BLOCK;
            }
            for _ in 0..left.len().min(right.len()) {
                (i, j) = (left_base + left.first(), right_base - 1 - right.first());
                seq.swap(i, j);
                left.next += 1;
                right.next += 1;
            }
        }

        // The rest includes the elements of one side that are left over. No list knows
        // about all elements in the range now, so make new ones.
        if left.len() != 0 {
            start = left_base + left.first();
        }
        if right.len() != 0 {
            end = right_base - right.first();
        }
        left.find(end - start, |k| Ok(!seq.lt_held(start + k, pivot)?))?;
        right.find(end - start, |k| Ok(!seq.held_lt(pivot, end - 1 - k)?))?;
        // If there is none left then the loops stop at the next element after the range.
        // It has been compared or swapped, or is the one at `low` or `high`.
        loop {
            let next_i = if left.len() != 0 {
                start + left.first()
            } else {
                end
            };
            let next_j = if right.len() != 0 {
                end - 1 - right.first()
            } else {
                start - 1
            };
            if next_i >= next_j {
                // They stop at swapped elements as well.
                return Ok((next_i.min(j) - 1, next_j.max(i) + 1));
            }
            (i, j) = (next_i, next_j);
            seq.swap(i, j);
            left.next += 1;
            right.next += 1;
        }
    }
}

/// Introsort of the first `num` elements (`quicksort_`, `npy_quicksort_impl` and
/// their argsort counterparts).
///
/// `GUARDED` adds the bounds checks that keep the partition loops inside the
/// array when comparisons are inconsistent. They never change the result of a
/// consistent comparison.
///
/// # Safety
/// `num` must not exceed the length of the sequence. Without `GUARDED` the
/// comparison must be a strict weak order.
pub(crate) unsafe fn introsort<S: Seq, const GUARDED: bool>(
    seq: &mut S,
    num: usize,
) -> Result<(), S::Err> {
    if num <= SMALL_QUICKSORT + 1 {
        // The loop below comes to the same result, but has to clear the stack first.
        return unsafe { insertion_sort(seq, 0, 1.min(num), num) };
    }
    // The larger partition is pushed and the smaller one processed first, so
    // there are never more than log2(num) pending entries.
    let mut stack = [(0usize, 0usize, 0i32); usize::BITS as usize];
    let mut sp = 0;
    let (mut pl, mut pr) = (0, num - 1);
    let mut depth = msb(num) * 2;

    loop {
        if depth < 0 {
            unsafe { heapsort(seq, pl, pr - pl + 1)? };
        } else {
            while pr - pl > SMALL_QUICKSORT {
                unsafe {
                    let pm = pl + ((pr - pl) >> 1);
                    if seq.lt(pm, pl)? {
                        seq.swap(pm, pl);
                    }
                    if seq.lt(pr, pm)? {
                        seq.swap(pr, pm);
                    }
                    if seq.lt(pm, pl)? {
                        seq.swap(pm, pl);
                    }
                    let pivot = seq.hold(pm);
                    let mut pi = pl;
                    let mut pj = pr - 1;
                    seq.swap(pm, pj);
                    if const { S::CHEAP } {
                        (pi, pj) = swap_misplaced(seq, pivot, pi, pj)?;
                    }
                    loop {
                        loop {
                            pi += 1;
                            if !(seq.lt_held(pi, pivot)? && (!GUARDED || pi < pj)) {
                                break;
                            }
                        }
                        loop {
                            pj -= 1;
                            if !(seq.held_lt(pivot, pj)? && (!GUARDED || pi < pj)) {
                                break;
                            }
                        }
                        if pi >= pj {
                            break;
                        }
                        seq.swap(pi, pj);
                    }
                    seq.swap(pi, pr - 1);
                    depth -= 1;
                    if pi - pl < pr - pi {
                        stack[sp] = (pi + 1, pr, depth);
                        pr = pi - 1;
                    } else {
                        stack[sp] = (pl, pi - 1, depth);
                        pl = pi + 1;
                    }
                    sp += 1;
                }
            }
            unsafe { insertion_sort(seq, pl, pl + 1, pr + 1)? };
        }
        if sp == 0 {
            return Ok(());
        }
        sp -= 1;
        (pl, pr, depth) = stack[sp];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seq::{Indices, Items, RankedIndices, Values, infallible};
    use core::cmp::Ordering;

    fn random(seed: &mut u64) -> u64 {
        // xorshift64*
        *seed ^= *seed >> 12;
        *seed ^= *seed << 25;
        *seed ^= *seed >> 27;
        seed.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    #[test]
    fn msb_matches_npy_get_msb() {
        for n in 0..1000usize {
            let mut expected = 0;
            let mut m = n >> 1;
            while m != 0 {
                expected += 1;
                m >>= 1;
            }
            assert_eq!(msb(n), expected);
        }
        assert_eq!(msb(usize::MAX), usize::BITS as i32 - 1);
    }

    #[test]
    fn sorts_values_both_ways() {
        let mut seed = 1;
        for n in (0..200).chain([1000, 5000]) {
            for modulus in [2, 10, u64::MAX] {
                let v: Vec<i64> = (0..n)
                    .map(|_| (random(&mut seed) % modulus) as i64)
                    .collect();
                let mut expected = v.clone();
                expected.sort();
                let mut a = v.clone();
                unsafe {
                    infallible(introsort::<_, false>(
                        &mut Values::<_, false>::new(a.as_mut_ptr()),
                        n,
                    ));
                }
                assert_eq!(a, expected);
                let mut a = v.clone();
                unsafe { infallible(heapsort(&mut Values::<_, false>::new(a.as_mut_ptr()), 0, n)) };
                assert_eq!(a, expected);
                expected.reverse();
                let mut a = v.clone();
                unsafe {
                    infallible(introsort::<_, false>(
                        &mut Values::<_, true>::new(a.as_mut_ptr()),
                        n,
                    ));
                }
                assert_eq!(a, expected);
                let mut a = v.clone();
                unsafe { infallible(heapsort(&mut Values::<_, true>::new(a.as_mut_ptr()), 0, n)) };
                assert_eq!(a, expected);
            }
        }
    }

    /// The order in which `ItemIndices` leaves equal keys, whose comparisons the
    /// partitions do one at a time as in the original.
    fn reference_order(v: &[u32], heap: bool) -> Vec<isize> {
        let cmp = |x: *const u8, y: *const u8| -> Result<Ordering, core::convert::Infallible> {
            unsafe { Ok((*x.cast::<u32>()).cmp(&*y.cast::<u32>())) }
        };
        let mut perm: Vec<isize> = (0..v.len() as isize).collect();
        unsafe {
            let mut s = crate::seq::ItemIndices::new(perm.as_mut_ptr(), v.as_ptr().cast(), 4, cmp);
            if heap {
                infallible(heapsort(&mut s, 0, v.len()));
            } else {
                infallible(introsort::<_, true>(&mut s, v.len()));
            }
        }
        perm
    }

    /// Checks that finding misplaced elements in blocks does not change the order.
    fn check_ties(v: &[u32]) {
        let expected = reference_order(v, false);
        let mut perm: Vec<isize> = (0..v.len() as isize).collect();
        let mut ranks = v.to_vec();
        unsafe {
            let mut s = Indices::<u32, false>::new(perm.as_mut_ptr(), v.as_ptr());
            infallible(introsort::<_, false>(&mut s, v.len()));
            assert_eq!(perm, expected);
            perm.sort();
            let mut s = RankedIndices::new(ranks.as_mut_ptr(), perm.as_mut_ptr());
            infallible(introsort::<_, false>(&mut s, v.len()));
            assert_eq!(perm, expected);
        }
        assert!(ranks.iter().zip(&perm).all(|(&x, &i)| x == v[i as usize]));
    }

    #[test]
    fn blocks_do_not_change_the_order_of_ties() {
        let mut seed = 7;
        for n in (2..300).chain([383, 384, 385, 500, 1000, 5000]) {
            for modulus in [1, 2, 7, 100, u64::MAX] {
                let mut v: Vec<u32> = (0..n)
                    .map(|_| (random(&mut seed) % modulus) as u32)
                    .collect();
                check_ties(&v);
                if n % 5 == 0 || n > 300 {
                    v.sort();
                    check_ties(&v);
                    v.reverse();
                    check_ties(&v);
                    v.rotate_left(n / 3);
                    check_ties(&v);
                }
            }
        }
    }

    /// The input from M. D. McIlroy, "A Killer Adversary for Quicksort", which has not
    /// decided on the order of the keys before the algorithm asks for it.
    #[test]
    fn heapsort_takes_over_in_the_worst_case() {
        for n in [100usize, 1000, 20_000] {
            let undecided = n as u32;
            let keys: Vec<u32> = (0..undecided).collect();
            let mut v = vec![undecided; n];
            let (mut decided, mut candidate, mut comparisons) = (0, 0, 0u64);
            let mut perm: Vec<isize> = (0..n as isize).collect();
            let cmp = |a: *const u8, b: *const u8| -> Result<Ordering, core::convert::Infallible> {
                comparisons += 1;
                let (x, y) = unsafe { (*a.cast::<u32>() as usize, *b.cast::<u32>() as usize) };
                if v[x] == undecided && v[y] == undecided {
                    v[if x == candidate { x } else { y }] = decided;
                    decided += 1;
                }
                if v[x] == undecided {
                    candidate = x;
                } else if v[y] == undecided {
                    candidate = y;
                }
                Ok(v[x].cmp(&v[y]))
            };
            unsafe {
                let keys = keys.as_ptr().cast();
                let mut s = crate::seq::ItemIndices::new(perm.as_mut_ptr(), keys, 4, cmp);
                infallible(introsort::<_, true>(&mut s, n));
            }
            let log = n.ilog2() as u64 + 1;
            assert!(
                comparisons < 6 * n as u64 * log,
                "{comparisons} comparisons for {n} keys"
            );
            // Every partition only made progress by about two elements until the limit on
            // the depth was reached.
            assert!(comparisons > n as u64 * log, "the input was too easy");
            check_ties(&v);
        }
    }

    #[test]
    fn failed_comparison_keeps_a_permutation() {
        let mut seed = 3;
        let n = 300usize;
        let v: Vec<u32> = (0..n).map(|_| random(&mut seed) as u32).collect();
        for limit in (0..4000).step_by(7) {
            for heap in [false, true] {
                let mut a = v.clone();
                let mut calls = 0;
                let cmp = |x: *const u8, y: *const u8| {
                    calls += 1;
                    if calls > limit {
                        return Err(calls);
                    }
                    let (x, y) = unsafe { (*x.cast::<u32>(), *y.cast::<u32>()) };
                    Ok(x.cmp(&y))
                };
                let r = unsafe {
                    let mut s = Items::new(a.as_mut_ptr().cast(), 4, cmp).unwrap();
                    if heap {
                        heapsort(&mut s, 0, n)
                    } else {
                        introsort::<_, true>(&mut s, n)
                    }
                };
                if let Err(at) = r {
                    assert_eq!(at, limit + 1, "comparison was called after an error");
                }
                a.sort();
                let mut expected = v.clone();
                expected.sort();
                assert_eq!(a, expected);
            }
        }
    }
}

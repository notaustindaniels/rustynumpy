//! Introsort and heapsort.
//!
//! Ported from `npysort/quicksort.hpp`, `npysort/quicksort_generic.cpp`,
//! `npysort/npysort_heapsort.h` and `npysort/heapsort.cpp`.
//!
//! Neither sort is stable, but the order in which equal elements end up is part
//! of the observable result of `argsort`, so the sequence of swaps is kept
//! exactly as in the original.

use crate::seq::Seq;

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
unsafe fn sift_down<S: Seq>(hole: &mut Hole<'_, S>, start: usize, root: usize, n: usize) -> Result<(), S::Err> {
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
    if num < 2 {
        return Ok(());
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
    use crate::seq::{Indices, Items, Values, infallible};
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
                let v: Vec<i64> = (0..n).map(|_| (random(&mut seed) % modulus) as i64).collect();
                let mut expected = v.clone();
                expected.sort();
                let mut a = v.clone();
                unsafe {
                    infallible(introsort::<_, false>(&mut Values::<_, false>::new(a.as_mut_ptr()), n));
                }
                assert_eq!(a, expected);
                let mut a = v.clone();
                unsafe { infallible(heapsort(&mut Values::<_, false>::new(a.as_mut_ptr()), 0, n)) };
                assert_eq!(a, expected);
                expected.reverse();
                let mut a = v.clone();
                unsafe {
                    infallible(introsort::<_, false>(&mut Values::<_, true>::new(a.as_mut_ptr()), n));
                }
                assert_eq!(a, expected);
                let mut a = v.clone();
                unsafe { infallible(heapsort(&mut Values::<_, true>::new(a.as_mut_ptr()), 0, n)) };
                assert_eq!(a, expected);
            }
        }
    }

    #[test]
    fn guarded_and_unguarded_agree_on_ties() {
        let mut seed = 7;
        for n in [17, 40, 333, 2000] {
            let v: Vec<u8> = (0..n).map(|_| (random(&mut seed) % 7) as u8).collect();
            let mut a: Vec<isize> = (0..n as isize).collect();
            let mut b = a.clone();
            let cmp = |x: *const u8, y: *const u8| -> Result<Ordering, core::convert::Infallible> {
                unsafe { Ok((*x).cmp(&*y)) }
            };
            unsafe {
                let mut s = Indices::<u8, false>::new(a.as_mut_ptr(), v.as_ptr());
                infallible(introsort::<_, false>(&mut s, n));
                let mut s = crate::seq::ItemIndices::new(b.as_mut_ptr(), v.as_ptr(), 1, cmp);
                infallible(introsort::<_, true>(&mut s, n));
            }
            assert_eq!(a, b);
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
                    if heap { heapsort(&mut s, 0, n) } else { introsort::<_, true>(&mut s, n) }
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

//! Merge sorts.
//!
//! Ported from `npysort/timsort.hpp` (typed keys, powersort merge policy),
//! `npysort/timsort_generic.cpp` (comparison functions and strings, classic
//! timsort merge policy) and `npysort/mergesort.cpp`.

use crate::error::SortError;
use crate::introsort::insertion_sort;
use crate::seq::MergeSeq;

/// Enough for `32 * 1.618 ** 128` elements.
const RUN_STACK_SIZE: usize = 128;

/// Ranges up to this length are insertion sorted by [`mergesort`].
const SMALL_MERGESORT: usize = 20;

/// A sorted stretch of the sequence.
#[derive(Clone, Copy, Default)]
struct Run {
    start: usize,
    len: usize,
    /// Node level in the merge tree of the powersort strategy.
    power: u32,
}

/// Which rule decides the order of the merges.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MergePolicy {
    /// Minimum runs of up to 64 elements and Munro and Wild's powersort, used by
    /// NumPy for typed keys.
    Power,
    /// Minimum runs of up to 16 elements, because insertion sort needs many
    /// comparisons and these are expensive, and timsort's stack invariants.
    Classic,
}

/// `compute_min_run` and `compute_min_run_short`.
fn min_run(mut num: usize, limit: usize) -> usize {
    let mut r = 0;
    while limit < num {
        r |= num & 1;
        num >>= 1;
    }
    num + r
}

/// Finds the run that starts at `l`, reversing it if it is strictly descending,
/// and extends it to `minrun` elements (`count_run_`).
unsafe fn count_run<S: MergeSeq>(
    seq: &mut S,
    l: usize,
    num: usize,
    minrun: usize,
) -> Result<usize, S::Err> {
    if num - l == 1 {
        return Ok(1);
    }
    unsafe {
        let mut i = l + 1;
        if seq.le(l, l + 1)? {
            while i < num - 1 && seq.le(i, i + 1)? {
                i += 1;
            }
        } else {
            while i < num - 1 && seq.lt(i + 1, i)? {
                i += 1;
            }
            let (mut a, mut b) = (l, i);
            while a < b {
                seq.swap(a, b);
                a += 1;
                b -= 1;
            }
        }
        i += 1;
        let mut size = i - l;
        if size < minrun {
            size = minrun.min(num - l);
            insertion_sort(seq, l, i, l + size)?;
        }
        Ok(size)
    }
}

/// Number of elements in the run `start..start + size` that belong before the
/// held key when equal elements stay in front of it (`gallop_right_`).
unsafe fn gallop_right<S: MergeSeq>(
    seq: &mut S,
    start: usize,
    size: usize,
    key: S::Held,
) -> Result<usize, S::Err> {
    unsafe {
        if seq.held_lt(key, start)? {
            return Ok(0);
        }
        let mut last = 0;
        let mut ofs = 1;
        loop {
            if size <= ofs {
                ofs = size;
                break;
            }
            if seq.held_lt(key, start + ofs)? {
                break;
            }
            last = ofs;
            // 1, 3, 7, 15, ...
            ofs = (ofs << 1) + 1;
        }
        // seq[last] <= key < seq[ofs]
        while last + 1 < ofs {
            let m = last + ((ofs - last) >> 1);
            if seq.held_lt(key, start + m)? {
                ofs = m;
            } else {
                last = m;
            }
        }
        Ok(ofs)
    }
}

/// Number of elements in the run that belong before the held key when equal
/// elements go behind it, searching from the right (`gallop_left_`).
unsafe fn gallop_left<S: MergeSeq>(
    seq: &mut S,
    start: usize,
    size: usize,
    key: S::Held,
) -> Result<usize, S::Err> {
    unsafe {
        if seq.lt_held(start + size - 1, key)? {
            return Ok(size);
        }
        let mut last = 0;
        let mut ofs = 1;
        loop {
            if size <= ofs {
                ofs = size;
                break;
            }
            if seq.lt_held(start + size - ofs - 1, key)? {
                break;
            }
            last = ofs;
            ofs = (ofs << 1) + 1;
        }
        // seq[size - ofs - 1] < key <= seq[size - last - 1]. The original's lower
        // bound can be one before the start, so `l` is kept one higher here.
        let mut l = size - ofs;
        let mut r = size - last - 1;
        while l < r {
            let m = l + ((r - l + 1) >> 1) - 1;
            if seq.lt_held(start + m, key)? {
                l = m + 1;
            } else {
                r = m;
            }
        }
        Ok(r)
    }
}

/// A partially finished merge. Dropping it moves whatever is still in the buffer
/// into the gap, which completes the merge or, after a failed comparison, at
/// least restores a permutation.
struct Merge<'a, S: MergeSeq> {
    seq: &'a mut S,
    /// Where the remaining buffer elements belong.
    gap: usize,
    /// The remaining buffer elements.
    saved: usize,
    left: usize,
}

impl<S: MergeSeq> Drop for Merge<'_, S> {
    #[inline(always)]
    fn drop(&mut self) {
        if self.left != 0 {
            // SAFETY: the gap always has as many elements as are left.
            unsafe { self.seq.restore(self.gap, self.saved, self.left) }
        }
    }
}

/// Merges `p1..p1 + l1` with the directly following `l2` elements, buffering the
/// left run. The first element of the result must come from the right run.
unsafe fn merge_left<S: MergeSeq>(
    seq: &mut S,
    p1: usize,
    l1: usize,
    l2: usize,
) -> Result<(), S::Err> {
    let mut right = p1 + l1;
    let end = right + l2;
    unsafe {
        seq.save(p1, l1);
        seq.copy(p1, right);
        right += 1;
        let mut merge = Merge {
            seq,
            gap: p1 + 1,
            saved: 0,
            left: l1,
        };
        while merge.left != 0 && right < end {
            if merge.seq.lt_saved(right, merge.saved)? {
                merge.seq.copy(merge.gap, right);
                right += 1;
            } else {
                merge.seq.restore(merge.gap, merge.saved, 1);
                merge.saved += 1;
                merge.left -= 1;
            }
            merge.gap += 1;
        }
    }
    Ok(())
}

/// Like [`merge_left`], but buffers the right run and fills from the end. The
/// last element of the result must come from the left run.
unsafe fn merge_right<S: MergeSeq>(
    seq: &mut S,
    p1: usize,
    l1: usize,
    l2: usize,
) -> Result<(), S::Err> {
    let p2 = p1 + l1;
    unsafe {
        seq.save(p2, l2);
        // One past the last unmerged element on the left.
        let mut lend = p2 - 1;
        seq.copy(p2 + l2 - 1, lend);
        // The gap is always `lend..lend + left`.
        let mut merge = Merge {
            seq,
            gap: lend,
            saved: 0,
            left: l2,
        };
        while merge.left != 0 && lend > p1 {
            if merge.seq.saved_lt(merge.left - 1, lend - 1)? {
                merge.seq.copy(lend + merge.left - 1, lend - 1);
                lend -= 1;
                merge.gap = lend;
            } else {
                merge.seq.restore(lend + merge.left - 1, merge.left - 1, 1);
                merge.left -= 1;
            }
        }
    }
    Ok(())
}

/// Merges two adjacent runs (`merge_at_`).
unsafe fn merge_at<S: MergeSeq>(seq: &mut S, a: Run, b: Run) -> Result<(), SortError<S::Err>> {
    unsafe {
        // Elements of the left run that are not greater than the first element
        // of the right one are already in place.
        let key = seq.hold(b.start);
        let k = gallop_right(seq, a.start, a.len, key).map_err(SortError::Compare)?;
        let l1 = a.len - k;
        if l1 == 0 {
            return Ok(());
        }
        // So are elements of the right run not less than the last one on the left.
        let key = seq.hold(b.start - 1);
        let l2 = gallop_left(seq, b.start, b.len, key).map_err(SortError::Compare)?;
        if l2 == 0 {
            // Only possible with an inconsistent comparison.
            return Ok(());
        }
        if l2 < l1 {
            seq.reserve(l2)?;
            merge_right(seq, a.start + k, l1, l2)
        } else {
            seq.reserve(l1)?;
            merge_left(seq, a.start + k, l1, l2)
        }
        .map_err(SortError::Compare)
    }
}

/// The level at which powersort merges a run of length `n1` starting at `s1` with
/// the following run of length `n2`. See
/// <https://github.com/python/cpython/blob/ea23c897cd25702e72a04e06664f6864f07a7c5d/Objects/listsort.txt>.
fn powerloop(s1: usize, n1: usize, n2: usize, num: usize) -> u32 {
    let mut result = 0;
    let mut a = 2 * s1 + n1;
    let mut b = a + n1 + n2;
    loop {
        result += 1;
        if a >= num {
            a -= num;
            b -= num;
        } else if b >= num {
            return result;
        }
        a <<= 1;
        b <<= 1;
    }
}

/// The stack of runs waiting to be merged.
struct Runs {
    stack: [Run; RUN_STACK_SIZE],
    top: usize,
}

impl Runs {
    /// Merges the run at `at` with the one above it.
    unsafe fn merge<S: MergeSeq>(
        &mut self,
        seq: &mut S,
        at: usize,
    ) -> Result<(), SortError<S::Err>> {
        unsafe { merge_at(seq, self.stack[at], self.stack[at + 1])? };
        self.stack[at].len += self.stack[at + 1].len;
        // At most one more run lies above the merged pair.
        if at + 2 < self.top {
            self.stack[at + 1] = self.stack[at + 2];
        }
        self.top -= 1;
        Ok(())
    }

    /// `found_new_run_`: performs all merges that powersort schedules before a
    /// run of length `n2` is pushed.
    unsafe fn found_new_run<S: MergeSeq>(
        &mut self,
        seq: &mut S,
        n2: usize,
        num: usize,
    ) -> Result<(), SortError<S::Err>> {
        if self.top > 0 {
            let last = self.stack[self.top - 1];
            let power = powerloop(last.start, last.len, n2, num);
            while self.top > 1 && self.stack[self.top - 2].power > power {
                unsafe { self.merge(seq, self.top - 2)? };
            }
            self.stack[self.top - 1].power = power;
        }
        Ok(())
    }

    /// `try_collapse_`: restores timsort's invariants on the run lengths.
    unsafe fn try_collapse<S: MergeSeq>(&mut self, seq: &mut S) -> Result<(), SortError<S::Err>> {
        while self.top > 1 {
            let top = self.top;
            let len = |back: usize| self.stack[top - back].len;
            let (b, c) = (len(2), len(1));
            if (top > 2 && len(3) <= b + c) || (top > 3 && len(4) <= len(3) + b) {
                let at = if len(3) <= c { top - 3 } else { top - 2 };
                unsafe { self.merge(seq, at)? };
            } else if b <= c {
                unsafe { self.merge(seq, top - 2)? };
            } else {
                break;
            }
        }
        Ok(())
    }

    /// `force_collapse_`: merges everything that is left.
    unsafe fn force_collapse<S: MergeSeq>(&mut self, seq: &mut S) -> Result<(), SortError<S::Err>> {
        while self.top > 1 {
            let top = self.top;
            let at = if top > 2 && self.stack[top - 3].len <= self.stack[top - 1].len {
                top - 3
            } else {
                top - 2
            };
            unsafe { self.merge(seq, at)? };
        }
        Ok(())
    }
}

/// Stable natural merge sort of the first `num` elements (`timsort_`,
/// `npy_timsort` and their argsort counterparts).
///
/// # Safety
/// `num` must not exceed the length of the sequence.
pub(crate) unsafe fn timsort<S: MergeSeq>(
    seq: &mut S,
    num: usize,
    policy: MergePolicy,
) -> Result<(), SortError<S::Err>> {
    if num < 2 {
        return Ok(());
    }
    let minrun = min_run(num, if policy == MergePolicy::Power { 64 } else { 16 });
    let mut n = unsafe { count_run(seq, 0, num, minrun) }.map_err(SortError::Compare)?;
    if n == num {
        // Small arrays should not have to wait for the stack to be cleared.
        return Ok(());
    }
    let mut runs = Runs {
        stack: [Run::default(); RUN_STACK_SIZE],
        top: 0,
    };
    let mut l = 0;
    loop {
        unsafe {
            if policy == MergePolicy::Power {
                runs.found_new_run(seq, n, num)?;
            }
            runs.stack[runs.top] = Run {
                start: l,
                len: n,
                power: 0,
            };
            runs.top += 1;
            if policy == MergePolicy::Classic {
                runs.try_collapse(seq)?;
            }
            l += n;
            if l >= num {
                return runs.force_collapse(seq);
            }
            n = count_run(seq, l, num, minrun).map_err(SortError::Compare)?;
        }
    }
}

/// `npy_mergesort0`
unsafe fn mergesort_range<S: MergeSeq>(seq: &mut S, l: usize, r: usize) -> Result<(), S::Err> {
    unsafe {
        if r - l <= SMALL_MERGESORT {
            return insertion_sort(seq, l, (l + 1).min(r), r);
        }
        let m = l + ((r - l) >> 1);
        mergesort_range(seq, l, m)?;
        mergesort_range(seq, m, r)?;
        seq.save(l, m - l);
        let mut right = m;
        let mut merge = Merge {
            seq,
            gap: l,
            saved: 0,
            left: m - l,
        };
        while merge.left != 0 && right < r {
            if merge.seq.lt_saved(right, merge.saved)? {
                merge.seq.copy(merge.gap, right);
                right += 1;
            } else {
                merge.seq.restore(merge.gap, merge.saved, 1);
                merge.saved += 1;
                merge.left -= 1;
            }
            merge.gap += 1;
        }
    }
    Ok(())
}

/// Stable top-down merge sort of the first `num` elements (`npy_mergesort_impl`,
/// `npy_amergesort_impl`). NumPy uses it for `StringDType`.
///
/// # Safety
/// `num` must not exceed the length of the sequence.
pub(crate) unsafe fn mergesort<S: MergeSeq>(
    seq: &mut S,
    num: usize,
) -> Result<(), SortError<S::Err>> {
    seq.reserve(num >> 1)?;
    unsafe { mergesort_range(seq, 0, num) }.map_err(SortError::Compare)
}

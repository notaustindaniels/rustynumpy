//! Timsort (`npysort/timsort.hpp`, `npysort/timsort_generic.cpp`).

use super::OutOfMemory;
use super::items::{Buffer, Items, Less};
use super::merge::{Gap, merge_down, merge_up};
use super::quick::insertion_sort;

/// When to merge the runs found so far. Any choice gives the same order if the
/// comparison is consistent; if not, or if it fails, the choice shows.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Merging {
    /// By the depth in a nearly optimal merge tree ("powersort"), with runs of at
    /// least 33 items: for numbers.
    Power,
    /// By the lengths of the last runs, with runs of at least 9 items: for items
    /// that are expensive to compare.
    Lengths,
}

#[derive(Clone, Copy, Default)]
struct Run {
    start: usize,
    len: usize,
    power: u32,
}

/// Enough for more items than fit in memory with either way of merging.
const MAX_RUNS: usize = 128;

struct Timsort<'l, I, L> {
    a: I,
    less: &'l mut L,
    buffer: Buffer,
    runs: [Run; MAX_RUNS],
    /// Number of runs waiting to be merged.
    top: usize,
}

/// Sort `n` items stably, making use of ascending and descending runs.
pub(super) unsafe fn timsort<I: Items, L: Less<I::Key>>(
    a: I,
    n: usize,
    merging: Merging,
    less: &mut L,
) -> Result<(), L::Error>
where
    L::Error: From<OutOfMemory>,
{
    let mut sort =
        Timsort { a, less, buffer: Buffer::new(), runs: [Run::default(); MAX_RUNS], top: 0 };
    let min_run = min_run(n, if merging == Merging::Power { 64 } else { 16 });
    let mut start = 0;
    while start < n {
        let len = count_run(a.skip(start), n - start, min_run, sort.less)?;
        if merging == Merging::Power {
            sort.merge_by_power(len, n)?;
        }
        sort.runs[sort.top] = Run { start, len, power: 0 };
        sort.top += 1;
        if merging == Merging::Lengths {
            sort.merge_by_lengths()?;
        }
        start += len;
    }
    sort.merge_all()
}

/// The shortest run to create: `n / 2^k`, rounded up, for the smallest `k` that
/// makes it at most `limit`.
fn min_run(mut n: usize, limit: usize) -> usize {
    let mut rest = 0;
    while n > limit {
        rest |= n & 1;
        n >>= 1;
    }
    n + rest
}

/// Find the run at the start of `n` items, turn it around if it is descending and
/// extend it to `min_run` items. Returns its length.
unsafe fn count_run<I: Items, L: Less<I::Key>>(
    a: I,
    n: usize,
    min_run: usize,
    less: &mut L,
) -> Result<usize, L::Error> {
    if n == 1 {
        return Ok(1);
    }
    let mut len = 2;
    if less.in_order(a.key(0), a.key(1))? {
        while len < n && less.in_order(a.key(len - 1), a.key(len))? {
            len += 1;
        }
    } else {
        while len < n && less.lt(a.key(len), a.key(len - 1))? {
            len += 1;
        }
        for i in 0..len / 2 {
            a.swap(i, len - 1 - i);
        }
    }
    if len < min_run {
        let sorted = len;
        len = min_run.min(n);
        insertion_sort(a, sorted, len, less)?;
    }
    Ok(len)
}

/// Depth of the border between two adjacent runs in the merge tree of `n` items.
fn power(start: usize, len1: usize, len2: usize, n: usize) -> u32 {
    // Twice the centres of both runs; the sums fit as ranges of memory do not
    // exceed isize::MAX bytes, and doubling follows a subtraction or a test.
    let mut a = 2 * start + len1;
    let mut b = a + len1 + len2;
    let mut result = 0;
    loop {
        result += 1;
        if a >= n {
            a -= n;
            b -= n;
        } else if b >= n {
            return result;
        }
        a <<= 1;
        b <<= 1;
    }
}

impl<I: Items, L: Less<I::Key>> Timsort<'_, I, L>
where
    L::Error: From<OutOfMemory>,
{
    /// Merge what is deeper in the tree than the border to the next run, of `len` items.
    unsafe fn merge_by_power(&mut self, len: usize, n: usize) -> Result<(), L::Error> {
        if self.top == 0 {
            return Ok(());
        }
        let last = self.runs[self.top - 1];
        let power = power(last.start, last.len, len, n);
        while self.top > 1 && self.runs[self.top - 2].power > power {
            self.merge_at(self.top - 2)?;
        }
        self.runs[self.top - 1].power = power;
        Ok(())
    }

    /// Merge until the lengths of the waiting runs decrease faster than the
    /// Fibonacci numbers.
    unsafe fn merge_by_lengths(&mut self) -> Result<(), L::Error> {
        while self.top > 1 {
            let top = self.top;
            // Lengths of the last four runs, the last one first.
            let len = |back: usize| if back < top { self.runs[top - 1 - back].len } else { 0 };
            let [l0, l1, l2, l3] = [len(0), len(1), len(2), len(3)];
            if (top > 2 && l2 <= l1 + l0) || (top > 3 && l3 <= l2 + l1) {
                self.merge_at(if l2 <= l0 { top - 3 } else { top - 2 })?;
            } else if l1 <= l0 {
                self.merge_at(top - 2)?;
            } else {
                break;
            }
        }
        Ok(())
    }

    unsafe fn merge_all(&mut self) -> Result<(), L::Error> {
        while self.top > 2 {
            let top = self.top;
            let first = self.runs[top - 3].len <= self.runs[top - 1].len;
            self.merge_at(if first { top - 3 } else { top - 2 })?;
        }
        if self.top == 2 {
            self.merge_at(0)?;
        }
        Ok(())
    }

    /// Merge run `at` with the next one.
    unsafe fn merge_at(&mut self, at: usize) -> Result<(), L::Error> {
        let (first, second) = (self.runs[at], self.runs[at + 1]);
        self.merge(first, second)?;
        self.runs[at].len += second.len;
        self.runs.copy_within(at + 2..self.top, at + 1);
        self.top -= 1;
        Ok(())
    }

    unsafe fn merge(&mut self, first: Run, second: Run) -> Result<(), L::Error> {
        let (a, right) = (self.a.skip(first.start), self.a.skip(second.start));
        // Items at the start of the first run that are in place already.
        let key = right.held_key(right.hold(0));
        let done = gallop_up(a, first.len, key, self.less)?;
        if done == first.len {
            return Ok(());
        }
        // Items at the end of the second run that are in place already.
        let last = self.a.skip(second.start - 1);
        let key = last.held_key(last.hold(0));
        let len2 = gallop_down(right, second.len, key, self.less)?;
        if len2 == 0 {
            // Only an inconsistent comparison gets here.
            return Ok(());
        }
        let len1 = first.len - done;
        let a = a.skip(done);
        self.buffer.reserve(len1.min(len2), a.item_size())?;
        let buffer = a.over(self.buffer.memory());
        // The searches have shown which item comes first, or last, so the merges
        // start with one item moved.
        if len2 < len1 {
            buffer.copy_from(0, a, len1, len2);
            a.copy(len1 + len2 - 1, len1 - 1);
            let gap = Gap { items: a, at: len1 - 1, buffer, from: 0, len: len2 };
            merge_down(a, gap, self.less)
        } else {
            buffer.copy_from(0, a, 0, len1);
            a.copy(0, len1);
            let gap = Gap { items: a, at: 1, buffer, from: 0, len: len1 };
            merge_up(a, gap, len1 + len2, self.less)
        }
    }
}

/// Next step of a gallop: 1, 3, 7, 15, ...
fn next_step(step: usize) -> usize {
    step.saturating_mul(2).saturating_add(1)
}

/// Number of items at the start of a run that are not after `key`, searched from
/// the start.
unsafe fn gallop_up<I: Items, L: Less<I::Key>>(
    a: I,
    n: usize,
    key: I::Key,
    less: &mut L,
) -> Result<usize, L::Error> {
    if less.lt(key, a.key(0))? {
        return Ok(0);
    }
    let (mut before, mut after) = (0, 1);
    while after < n && !less.lt(key, a.key(after))? {
        before = after;
        after = next_step(after);
    }
    after = after.min(n);
    // Now a[before] <= key < a[after].
    while before + 1 < after {
        let mid = before + ((after - before) >> 1);
        if less.lt(key, a.key(mid))? {
            after = mid;
        } else {
            before = mid;
        }
    }
    Ok(after)
}

/// Number of items at the start of a run that are before `key`, searched from the
/// end.
unsafe fn gallop_down<I: Items, L: Less<I::Key>>(
    a: I,
    n: usize,
    key: I::Key,
    less: &mut L,
) -> Result<usize, L::Error> {
    if less.lt(a.key(n - 1), key)? {
        return Ok(n);
    }
    let (mut last, mut step) = (0, 1);
    while step < n && !less.lt(a.key(n - 1 - step), key)? {
        last = step;
        step = next_step(step);
    }
    // Now a[before - 1] < key <= a[after], where `before` may be 0.
    let mut before = n - step.min(n);
    let mut after = n - 1 - last;
    while before < after {
        let mid = before + ((after - before - 1) >> 1);
        if less.lt(a.key(mid), key)? {
            before = mid + 1;
        } else {
            after = mid;
        }
    }
    Ok(after)
}

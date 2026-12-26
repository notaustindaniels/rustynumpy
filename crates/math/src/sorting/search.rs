//! Binary search for insertion points (`npysort/binsearch.cpp`).

use std::cmp::Ordering;
use std::hint::select_unpredictable;

use super::key::SortKey;

/// Which of the possible insertion points to return.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Side {
    /// Before items equal to the key.
    #[default]
    Left,
    /// After items equal to the key.
    Right,
}

/// An index of the `sorter` lies outside the array. NumPy raises a `ValueError`
/// with the message "Sorter index out of range.".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SorterOutOfRange;

/// Why a search with a sorter and a fallible comparison stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArgSearchError<E> {
    /// See [`SorterOutOfRange`].
    SorterOutOfRange,
    /// The comparison failed.
    Compare(E),
}

/// Find where to insert `m` keys into `n` sorted numbers. Writes `m` `i64`.
///
/// If the numbers are not sorted, the results are the same as NumPy's.
///
/// # Safety
/// `arr`, `keys` and `out` must point to `n` and `m` numbers and `m` `i64` with the
/// given steps in bytes. They need not be aligned. `out` must not overlap the others.
pub unsafe fn searchsorted<T: SortKey>(
    side: Side,
    arr: *const u8,
    arr_step: isize,
    n: usize,
    keys: *const u8,
    key_step: isize,
    m: usize,
    out: *mut u8,
    out_step: isize,
) {
    let item = |i: usize| Ok::<T, SorterOutOfRange>(read(arr, i, arr_step));
    let found = search(side, item, n, keys, key_step, m, out, out_step);
    debug_assert!(found.is_ok());
}

/// Like [`searchsorted`] for numbers that `sorter`, `n` `i64` with a step of
/// `sorter_step` bytes, brings into order. On an error `out` holds garbage.
///
/// # Safety
/// As for [`searchsorted`]. The values in `sorter` are checked.
pub unsafe fn argsearchsorted<T: SortKey>(
    side: Side,
    arr: *const u8,
    arr_step: isize,
    n: usize,
    keys: *const u8,
    key_step: isize,
    m: usize,
    sorter: *const u8,
    sorter_step: isize,
    out: *mut u8,
    out_step: isize,
) -> Result<(), SorterOutOfRange> {
    let item = |i: usize| {
        let at = usize::try_from(read::<i64>(sorter, i, sorter_step)).unwrap_or(usize::MAX);
        if at < n { Ok(read::<T>(arr, at, arr_step)) } else { Err(SorterOutOfRange) }
    };
    search(side, item, n, keys, key_step, m, out, out_step)
}

#[inline(always)]
unsafe fn read<T: Copy>(base: *const u8, i: usize, step: isize) -> T {
    base.offset(i as isize * step).cast::<T>().read_unaligned()
}

#[inline(always)]
unsafe fn search<T: SortKey>(
    side: Side,
    item: impl Fn(usize) -> Result<T, SorterOutOfRange>,
    n: usize,
    keys: *const u8,
    key_step: isize,
    m: usize,
    out: *mut u8,
    out_step: isize,
) -> Result<(), SorterOutOfRange> {
    match side {
        Side::Left => search_all(T::lt, item, n, keys, key_step, m, out, out_step),
        Side::Right => search_all(|a, b| !T::lt(b, a), item, n, keys, key_step, m, out, out_step),
    }
}

/// Search all keys together, one halving step of all of them after the other: the
/// first steps look at the same few items and all comparisons of a step are
/// independent. `out` holds the insertion points found so far; the final one is at
/// most the current interval length further on.
#[inline(always)]
unsafe fn search_all<T: SortKey>(
    before: impl Fn(T, T) -> bool,
    item: impl Fn(usize) -> Result<T, SorterOutOfRange>,
    n: usize,
    keys: *const u8,
    key_step: isize,
    m: usize,
    out: *mut u8,
    out_step: isize,
) -> Result<(), SorterOutOfRange> {
    let key = |j: usize| read::<T>(keys, j, key_step);
    let place = |j: usize| out.offset(j as isize * out_step).cast::<i64>();
    if n == 0 {
        for j in 0..m {
            place(j).write_unaligned(0);
        }
        return Ok(());
    }
    let mut half = n >> 1;
    let mut len = n - half;
    // All keys start with the same item.
    let middle = item(half)?;
    for j in 0..m {
        place(j).write_unaligned((before(middle, key(j)) as usize * half) as i64);
    }
    while len > 1 {
        half = len >> 1;
        len -= half;
        for j in 0..m {
            let base = place(j).read_unaligned() as usize;
            // Half of the branches would be mispredicted, so there must not be any.
            let next = select_unpredictable(before(item(base + half)?, key(j)), base + half, base);
            place(j).write_unaligned(next as i64);
        }
    }
    for j in 0..m {
        let base = place(j).read_unaligned() as usize;
        place(j).write_unaligned((base + before(item(base)?, key(j)) as usize) as i64);
    }
    Ok(())
}

/// [`searchsorted`] with a comparison supplied by the caller.
///
/// `compare` gets an item of `arr` and a key; `compare_keys` gets two keys. It is
/// used to continue from the previous result, which speeds up searches for sorted
/// keys. Stops at the first error. The comparisons may change the memory and may be
/// inconsistent, but then the results mean nothing.
///
/// # Safety
/// As for [`searchsorted`], except that the items may have any type.
pub(super) unsafe fn binsearch<E, C, K>(
    side: Side,
    arr: *const u8,
    arr_step: isize,
    n: usize,
    keys: *const u8,
    key_step: isize,
    m: usize,
    out: *mut u8,
    out_step: isize,
    compare: &mut C,
    compare_keys: &mut K,
) -> Result<(), E>
where
    C: FnMut(*const u8, *const u8) -> Result<Ordering, E> + ?Sized,
    K: FnMut(*const u8, *const u8) -> Result<Ordering, E> + ?Sized,
{
    let item = |i: usize| Ok(arr.offset(i as isize * arr_step));
    search_each(side, item, n, keys, key_step, m, out, out_step, compare, compare_keys).map_err(
        |e| match e {
            ArgSearchError::Compare(e) => e,
            ArgSearchError::SorterOutOfRange => unreachable!("there is no sorter"),
        },
    )
}

/// [`argsearchsorted`] with a comparison supplied by the caller; see [`binsearch`].
///
/// # Safety
/// As for [`binsearch`]. The values in `sorter` are checked.
pub(super) unsafe fn argbinsearch<E, C, K>(
    side: Side,
    arr: *const u8,
    arr_step: isize,
    n: usize,
    keys: *const u8,
    key_step: isize,
    m: usize,
    sorter: *const u8,
    sorter_step: isize,
    out: *mut u8,
    out_step: isize,
    compare: &mut C,
    compare_keys: &mut K,
) -> Result<(), ArgSearchError<E>>
where
    C: FnMut(*const u8, *const u8) -> Result<Ordering, E> + ?Sized,
    K: FnMut(*const u8, *const u8) -> Result<Ordering, E> + ?Sized,
{
    let item = |i: usize| {
        let at = usize::try_from(read::<i64>(sorter, i, sorter_step)).unwrap_or(usize::MAX);
        if at < n { Ok(arr.offset(at as isize * arr_step)) } else { Err(SorterOutOfRange) }
    };
    search_each(side, item, n, keys, key_step, m, out, out_step, compare, compare_keys)
}

/// Search one key after the other: for items that are expensive to compare.
#[inline(always)]
unsafe fn search_each<E, C, K>(
    side: Side,
    item: impl Fn(usize) -> Result<*const u8, SorterOutOfRange>,
    n: usize,
    keys: *const u8,
    key_step: isize,
    m: usize,
    out: *mut u8,
    out_step: isize,
    compare: &mut C,
    compare_keys: &mut K,
) -> Result<(), ArgSearchError<E>>
where
    C: FnMut(*const u8, *const u8) -> Result<Ordering, E> + ?Sized,
    K: FnMut(*const u8, *const u8) -> Result<Ordering, E> + ?Sized,
{
    let before = |order: Ordering| match side {
        Side::Left => order == Ordering::Less,
        Side::Right => order != Ordering::Greater,
    };
    let (mut min, mut max) = (0, n);
    let mut last_key = keys;
    for j in 0..m {
        let key = keys.offset(j as isize * key_step);
        // Not before the previous key: the previous result is a lower bound, else
        // an upper one.
        if before(compare_keys(last_key, key).map_err(ArgSearchError::Compare)?) {
            max = n;
        } else {
            min = 0;
            max = if max < n { max + 1 } else { n };
        }
        last_key = key;
        while min < max {
            let mid = min + ((max - min) >> 1);
            let item = item(mid).map_err(|_| ArgSearchError::SorterOutOfRange)?;
            if before(compare(item, key).map_err(ArgSearchError::Compare)?) {
                min = mid + 1;
            } else {
                max = mid;
            }
        }
        out.offset(j as isize * out_step).cast::<i64>().write_unaligned(min as i64);
    }
    Ok(())
}

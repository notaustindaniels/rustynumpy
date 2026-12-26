//! Binary search for many keys at once.
//!
//! Ported from `npysort/binsearch.cpp`. The functions take the arguments of
//! NumPy's `PyArray_BinSearchFunc` and `PyArray_ArgBinSearchFunc` in the same
//! order: pointers, lengths, then strides in bytes.

use crate::error::{IndexOutOfRange, Side};
use crate::key::SortKey;
use core::cmp::Ordering;
use core::hint::select_unpredictable;

/// Number of keys that are searched together.
///
/// NumPy takes all keys through each level of the search before going on to the
/// next one. That lets the CPU work on many independent searches in parallel,
/// but makes one pass over the keys and the results per level. In blocks that fit
/// the first-level cache those passes are free.
const BLOCK: isize = 1024;

/// `cmp(a, b)` of the searches: `less` for the left side, `less_equal` for the
/// right one.
#[inline(always)]
fn goes_right<T: SortKey, const RIGHT: bool>(element: &T, key: &T) -> bool {
    if RIGHT {
        !key.less_branchless(element)
    } else {
        element.less_branchless(key)
    }
}

/// Finds where to insert each of `key_len` keys into the sorted array `arr`
/// (`binsearch<Tag, side>`).
///
/// An array that is not actually sorted yields some index in `0..=arr_len`, the
/// same one that NumPy finds.
///
/// # Safety
///
/// `arr` and `key` must be valid for reads of `arr_len` and `key_len` elements
/// of type `T` at the given strides, and `ret` for writes of `key_len` values of
/// type `isize`. The strides are in bytes and may be zero (except `ret_str`) or
/// negative. `ret` must not overlap the inputs. No alignment is required.
pub unsafe fn searchsorted<T: SortKey>(
    arr: *const u8,
    key: *const u8,
    ret: *mut u8,
    arr_len: isize,
    key_len: isize,
    arr_str: isize,
    key_str: isize,
    ret_str: isize,
    side: Side,
) {
    let element = |i: isize| unsafe { arr.offset(i * arr_str).cast::<T>().read_unaligned() };
    // SAFETY: forwarded from the caller. Searches only look at `0..arr_len`.
    let found = unsafe {
        match side {
            Side::Left => search::<T, false>(
                |i| Some(element(i)),
                key,
                ret,
                arr_len,
                key_len,
                key_str,
                ret_str,
            ),
            Side::Right => search::<T, true>(
                |i| Some(element(i)),
                key,
                ret,
                arr_len,
                key_len,
                key_str,
                ret_str,
            ),
        }
    };
    debug_assert!(found.is_ok());
}

/// Like [`searchsorted`] for an array that is sorted by the indices in `sort`
/// (`argbinsearch<Tag, side>`).
///
/// Indices are checked as they are used, so an invalid one goes unnoticed unless
/// a search comes across it. Like in NumPy the middle one is always used, even if
/// there are no keys. `ret` has unspecified contents after an error.
///
/// # Safety
///
/// As for [`searchsorted`]. In addition `sort` must be valid for reads of
/// `arr_len` values of type `isize` at stride `sort_str`. The values themselves
/// may be anything.
pub unsafe fn argsearchsorted<T: SortKey>(
    arr: *const u8,
    key: *const u8,
    sort: *const u8,
    ret: *mut u8,
    arr_len: isize,
    key_len: isize,
    arr_str: isize,
    key_str: isize,
    sort_str: isize,
    ret_str: isize,
    side: Side,
) -> Result<(), IndexOutOfRange> {
    let element = |i: isize| unsafe {
        let index = sort.offset(i * sort_str).cast::<isize>().read_unaligned();
        if index < 0 || index >= arr_len {
            return None;
        }
        Some(arr.offset(index * arr_str).cast::<T>().read_unaligned())
    };
    // SAFETY: forwarded from the caller; `element` checks the indices.
    unsafe {
        match side {
            Side::Left => search::<T, false>(element, key, ret, arr_len, key_len, key_str, ret_str),
            Side::Right => search::<T, true>(element, key, ret, arr_len, key_len, key_str, ret_str),
        }
    }
}

/// The common part of both searches. `element` loads the `i`-th smallest
/// element, or fails if its index is invalid.
#[inline(always)]
unsafe fn search<T: SortKey, const RIGHT: bool>(
    element: impl Fn(isize) -> Option<T>,
    key: *const u8,
    ret: *mut u8,
    arr_len: isize,
    key_len: isize,
    key_str: isize,
    ret_str: isize,
) -> Result<(), IndexOutOfRange> {
    let key_at = |i: isize| unsafe { key.offset(i * key_str).cast::<T>().read_unaligned() };
    let ret_at = |i: isize| unsafe { ret.offset(i * ret_str).cast::<isize>() };

    if arr_len <= 0 {
        for i in 0..key_len {
            unsafe { ret_at(i).write_unaligned(0) };
        }
        return Ok(());
    }

    // The candidates for the insertion index of key j are the range
    // [base_j, base_j + length]. Each level compares the element in the middle
    // of that range and keeps one half. The length is the same for all keys, so
    // the only state per key is its base, which is stored in the result array.
    //
    // Invariant, for every j:
    // - goes_right(arr[i], key_j) for all i < base_j
    // - !goes_right(arr[i], key_j) for all i >= base_j + length
    //
    // The first level is special in that all bases are 0 and all keys are
    // compared with the same element.
    let first_half = arr_len >> 1;
    let Some(middle) = element(first_half) else {
        return Err(IndexOutOfRange);
    };

    let mut start = 0;
    while start < key_len {
        let end = key_len.min(start + BLOCK);
        for i in start..end {
            let right = goes_right::<T, RIGHT>(&middle, &key_at(i));
            unsafe { ret_at(i).write_unaligned(right as isize * first_half) };
        }
        let mut length = arr_len - first_half;
        while length > 1 {
            let half = length >> 1;
            length -= half;
            for i in start..end {
                unsafe {
                    let base = ret_at(i).read_unaligned();
                    let Some(middle) = element(base + half) else {
                        return Err(IndexOutOfRange);
                    };
                    let right = goes_right::<T, RIGHT>(&middle, &key_at(i));
                    ret_at(i).write_unaligned(select_unpredictable(right, base + half, base));
                }
            }
        }
        // One candidate element is left: insert before or after it.
        for i in start..end {
            unsafe {
                let base = ret_at(i).read_unaligned();
                let Some(last) = element(base) else {
                    return Err(IndexOutOfRange);
                };
                let right = goes_right::<T, RIGHT>(&last, &key_at(i));
                ret_at(i).write_unaligned(base + right as isize);
            }
        }
        start = end;
    }
    Ok(())
}

/// What the first operand of a comparison in a binary search is. The second one
/// is always the key being looked up.
///
/// Matters to element types whose data is meaningless without the array it
/// belongs to, such as NumPy's `StringDType`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Operand {
    /// An element of the sorted array.
    Element,
    /// The key that was looked up before the current one.
    PreviousKey,
}

/// Why a search with a caller-supplied comparison stopped early.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SearchError<E> {
    /// An index of the sorter is out of range.
    IndexOutOfRange,
    /// The comparison failed with this error.
    Compare(E),
}

impl<E: core::fmt::Display> core::fmt::Display for SearchError<E> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            SearchError::IndexOutOfRange => IndexOutOfRange.fmt(f),
            SearchError::Compare(e) => e.fmt(f),
        }
    }
}

impl<E: core::fmt::Debug + core::fmt::Display> std::error::Error for SearchError<E> {}

/// Tells the CPU to load what is at `p` in the background.
#[inline(always)]
pub(crate) fn prefetch(p: *const u8) {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        // SAFETY: this is a hint, which has no effect if the address is invalid.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(p.cast()) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = p;
}

/// `npy_binsearch` and `npy_argbinsearch`: one key after the other, with a
/// comparison function. `element` returns a pointer to the `i`-th smallest
/// element, or fails if its index is invalid. `expect` announces a call of it.
#[inline(always)]
pub(crate) unsafe fn generic_search<E>(
    element: impl Fn(isize) -> Option<*const u8>,
    expect: impl Fn(isize),
    key: *const u8,
    ret: *mut u8,
    arr_len: isize,
    key_len: isize,
    key_str: isize,
    ret_str: isize,
    side: Side,
    mut cmp: impl FnMut(Operand, *const u8, *const u8) -> Result<Ordering, E>,
) -> Result<(), SearchError<E>> {
    let mut goes_right = |operand, a, b| -> Result<bool, SearchError<E>> {
        let order = cmp(operand, a, b).map_err(SearchError::Compare)?;
        Ok(match side {
            Side::Left => order.is_lt(),
            Side::Right => order.is_le(),
        })
    };
    let mut min = 0;
    let mut max = arr_len;
    let mut last_key = key;
    for i in 0..key_len {
        unsafe {
            let key = key.offset(i * key_str);
            // Keeping one of the bounds of the previous key makes the search much
            // faster when the keys are sorted, but slightly slower when they are
            // random.
            if goes_right(Operand::PreviousKey, last_key, key)? {
                max = arr_len;
            } else {
                min = 0;
                max = if max < arr_len { max + 1 } else { arr_len };
            }
            last_key = key;

            while min < max {
                let middle = min + ((max - min) >> 1);
                // In a large array each step waits for the memory. Load both elements
                // that can be next while comparing this one.
                expect(min + ((middle - min) >> 1));
                expect(middle + 1 + ((max - middle - 1) >> 1));
                let Some(item) = element(middle) else {
                    return Err(SearchError::IndexOutOfRange);
                };
                if goes_right(Operand::Element, item, key)? {
                    min = middle + 1;
                } else {
                    max = middle;
                }
            }
            ret.offset(i * ret_str).cast::<isize>().write_unaligned(min);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::key::Datetime64;

    fn left<T: SortKey>(arr: &[T], keys: &[T]) -> Vec<isize> {
        run(arr, keys, Side::Left)
    }

    fn right<T: SortKey>(arr: &[T], keys: &[T]) -> Vec<isize> {
        run(arr, keys, Side::Right)
    }

    fn run<T: SortKey>(arr: &[T], keys: &[T], side: Side) -> Vec<isize> {
        let size = size_of::<T>() as isize;
        let mut ret = vec![-1isize; keys.len()];
        unsafe {
            searchsorted::<T>(
                arr.as_ptr().cast(),
                keys.as_ptr().cast(),
                ret.as_mut_ptr().cast(),
                arr.len() as isize,
                keys.len() as isize,
                size,
                size,
                size_of::<isize>() as isize,
                side,
            );
        }
        // The same search through a shuffled copy of the array.
        let n = arr.len();
        let position = |i: usize| (i * 7 + 3) % n.max(1);
        if !n.is_multiple_of(7) {
            let mut shuffled = arr.to_vec();
            let mut sorter = vec![0isize; n];
            for i in 0..n {
                shuffled[position(i)] = arr[i];
                sorter[i] = position(i) as isize;
            }
            let mut ret2 = vec![-1isize; keys.len()];
            unsafe {
                argsearchsorted::<T>(
                    shuffled.as_ptr().cast(),
                    keys.as_ptr().cast(),
                    sorter.as_ptr().cast(),
                    ret2.as_mut_ptr().cast(),
                    n as isize,
                    keys.len() as isize,
                    size,
                    size,
                    size_of::<isize>() as isize,
                    size_of::<isize>() as isize,
                    side,
                )
                .unwrap();
            }
            assert_eq!(ret, ret2);
        }
        ret
    }

    #[test]
    fn matches_partition_point() {
        let keys: Vec<i32> = (-3..45).collect();
        for n in 0..40usize {
            let arr: Vec<i32> = (0..n as i32).map(|i| i / 3 * 2).collect();
            let l = left(&arr, &keys);
            let r = right(&arr, &keys);
            for (i, k) in keys.iter().enumerate() {
                assert_eq!(l[i] as usize, arr.partition_point(|x| x < k));
                assert_eq!(r[i] as usize, arr.partition_point(|x| x <= k));
            }
        }
    }

    #[test]
    fn many_keys() {
        // More than one block.
        let arr: Vec<u16> = (0..1000).map(|i| i * 5).collect();
        let keys: Vec<u16> = (0..5000).map(|i| (i * 37 % 5003) as u16).collect();
        let l = left(&arr, &keys);
        for (i, k) in keys.iter().enumerate() {
            assert_eq!(l[i] as usize, arr.partition_point(|x| x < k));
        }
    }

    #[test]
    fn nan_and_nat_are_largest() {
        let nan = f64::NAN;
        let arr = [-1.0, 0.0, 0.0, 5.0, nan, nan];
        let keys = [nan, 5.0, -0.0, f64::INFINITY, f64::NEG_INFINITY];
        assert_eq!(left(&arr, &keys), [4, 3, 1, 4, 0]);
        assert_eq!(right(&arr, &keys), [6, 4, 3, 4, 0]);
        let arr = [-7, 3, i64::MIN].map(Datetime64);
        assert_eq!(left(&arr, &[i64::MIN, 4].map(Datetime64)), [2, 2]);
        assert_eq!(right(&arr, &[i64::MIN, 4].map(Datetime64)), [3, 2]);
    }

    #[test]
    fn strided_and_reversed() {
        let arr = [9i64, 0, 7, 0, 5, 0, 3, 0, 1, 0];
        let keys = [4i64, 0, 0, 9];
        let mut ret = [-1isize; 4];
        unsafe {
            searchsorted::<i64>(
                arr.as_ptr().add(8).cast(),
                keys.as_ptr().cast(),
                ret.as_mut_ptr().cast(),
                5,
                2,
                -16,
                24,
                2 * size_of::<isize>() as isize,
                Side::Right,
            );
        }
        assert_eq!(ret, [2, -1, 5, -1]);
    }

    #[test]
    fn sorter_is_checked() {
        const INDEX: isize = size_of::<isize>() as isize;
        let arr = [1i32, 2, 3, 4, 5];
        let search = |sorter: [isize; 5], keys: &[i32]| {
            let mut ret = vec![0isize; keys.len()];
            unsafe {
                argsearchsorted::<i32>(
                    arr.as_ptr().cast(),
                    keys.as_ptr().cast(),
                    sorter.as_ptr().cast(),
                    ret.as_mut_ptr().cast(),
                    5,
                    keys.len() as isize,
                    4,
                    4,
                    INDEX,
                    INDEX,
                    Side::Left,
                )
            }
            .map(|()| ret)
        };
        assert_eq!(search([0, 1, 2, 3, 4], &[3]), Ok(vec![2]));
        // The bad entry is not visited when looking for 5.
        assert_eq!(search([5, 1, 2, 3, 4], &[5]), Ok(vec![4]));
        assert_eq!(search([5, 1, 2, 3, 4], &[1]), Err(IndexOutOfRange));
        assert_eq!(search([-1, 1, 2, 3, 4], &[1]), Err(IndexOutOfRange));
        // The middle is looked at even without keys.
        assert_eq!(search([0, 1, 7, 3, 4], &[]), Err(IndexOutOfRange));
        assert_eq!(IndexOutOfRange.to_string(), "Sorter index out of range.");
    }
}

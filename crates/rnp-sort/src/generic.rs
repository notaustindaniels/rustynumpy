//! Sorting and searching elements of any size with a comparison function.
//!
//! Ported from `npysort/quicksort_generic.cpp`, `npysort/heapsort.cpp`,
//! `npysort/timsort_generic.cpp`, the generic parts of `npysort/mergesort.cpp`
//! and `npysort/binsearch.cpp`. NumPy uses these for object, void and
//! structured arrays, for `StringDType` and for user-defined types.
//!
//! # Comparison functions
//!
//! A comparison takes pointers to two elements, like `PyArray_CompareFunc`, and
//! returns their order or an error. The pointers may refer to elements of the
//! array or to copies in a scratch buffer, which is aligned to 16 bytes with
//! elements at multiples of the element size.
//!
//! The first error ends the operation at once and is returned. NumPy instead has
//! to remember that a Python exception is set and pretend that the remaining
//! elements are equal, because its sorts cannot be interrupted; a comparison can
//! still do the same here by storing the error itself.
//!
//! Comparisons need not be consistent. If they contradict each other the final
//! order is unspecified, but nothing worse happens: every operation terminates
//! and stays within bounds. In all cases, including errors and panics, the
//! elements end up as a permutation of the input, so that owned references in
//! them remain valid.
//!
//! # Descending order
//!
//! Reverse the comparison: `|a, b| cmp(b, a)`. Ties of a stable sort then still
//! keep their order, as in NumPy's descending string sorts.

use crate::error::{Side, SortError, SortKind};
use crate::introsort::{heapsort, introsort};
use crate::search::{SearchError, generic_search, prefetch};
use crate::seq::{ItemIndices, Items, MergeSeq, Seq};
use crate::timsort::{MergePolicy, timsort};
use core::cmp::Ordering;

pub use crate::search::Operand;
pub use crate::sort::try_argquicksort;

unsafe fn sort_seq<S: MergeSeq>(
    seq: &mut S,
    num: usize,
    kind: SortKind,
) -> Result<(), SortError<<S as Seq>::Err>> {
    unsafe {
        match kind {
            SortKind::Quick => introsort(seq, num).map_err(SortError::Compare),
            SortKind::Heap => heapsort(seq, 0, num).map_err(SortError::Compare),
            SortKind::Stable => timsort(seq, num, MergePolicy::Classic),
        }
    }
}

/// Sorts `num` contiguous elements of `elsize` bytes (`npy_quicksort`,
/// `npy_heapsort`, `npy_timsort`).
///
/// # Safety
/// `base` must be valid for reads and writes of `num * elsize` bytes, which are
/// not accessed otherwise during the call except by `cmp` through its arguments.
pub unsafe fn sort<E, F>(
    base: *mut u8,
    num: usize,
    elsize: usize,
    kind: SortKind,
    cmp: F,
) -> Result<(), SortError<E>>
where
    F: FnMut(*const u8, *const u8) -> Result<Ordering, E>,
{
    // Items that have zero size don't make sense to sort.
    if elsize == 0 || num < 2 {
        return Ok(());
    }
    let mut items = Items::new(base, elsize, cmp)?;
    unsafe { sort_seq(&mut items, num, kind) }
}

/// Rearranges the indices in `perm` so that they list the elements of `keys` in
/// sorted order (`npy_aquicksort`, `npy_aheapsort`, `npy_atimsort`).
///
/// The sort starts from the order that `perm` already describes. To sort an array
/// from scratch, fill it with `0..num` first. Passing the result of an earlier
/// stable sort is how [`lexsort`](crate::lexsort) works.
///
/// # Safety
/// `perm` must be valid for reads and writes of `num` values, each of which must
/// be the index of an element of `elsize` bytes that is readable through `keys`.
pub unsafe fn argsort<E, F>(
    keys: *const u8,
    perm: *mut isize,
    num: usize,
    elsize: usize,
    kind: SortKind,
    cmp: F,
) -> Result<(), SortError<E>>
where
    F: FnMut(*const u8, *const u8) -> Result<Ordering, E>,
{
    unsafe { argsort_strided(keys, elsize as isize, perm, num, elsize, kind, cmp) }
}

/// [`argsort`] for elements that are `stride` bytes apart.
///
/// # Safety
/// As for [`argsort`], with element `i` at `keys + i * stride`.
pub unsafe fn argsort_strided<E, F>(
    keys: *const u8,
    stride: isize,
    perm: *mut isize,
    num: usize,
    elsize: usize,
    kind: SortKind,
    cmp: F,
) -> Result<(), SortError<E>>
where
    F: FnMut(*const u8, *const u8) -> Result<Ordering, E>,
{
    if elsize == 0 || num < 2 {
        return Ok(());
    }
    unsafe { sort_seq(&mut ItemIndices::new(perm, keys, stride, cmp), num, kind) }
}

/// The top-down merge sort that NumPy uses as the stable sort of new-style
/// dtypes, in particular `StringDType` (`npy_mergesort_impl`).
///
/// It always gives the same result as [`sort`] with [`SortKind::Stable`] if the
/// comparison is consistent, but makes different comparisons.
///
/// # Safety
/// As for [`sort`].
pub unsafe fn mergesort<E, F>(
    base: *mut u8,
    num: usize,
    elsize: usize,
    cmp: F,
) -> Result<(), SortError<E>>
where
    F: FnMut(*const u8, *const u8) -> Result<Ordering, E>,
{
    if elsize == 0 || num < 2 {
        return Ok(());
    }
    let mut items = Items::new(base, elsize, cmp)?;
    unsafe { crate::timsort::mergesort(&mut items, num) }
}

/// The index version of [`mergesort`] (`npy_amergesort_impl`).
///
/// # Safety
/// As for [`argsort`].
pub unsafe fn argmergesort<E, F>(
    keys: *const u8,
    perm: *mut isize,
    num: usize,
    elsize: usize,
    cmp: F,
) -> Result<(), SortError<E>>
where
    F: FnMut(*const u8, *const u8) -> Result<Ordering, E>,
{
    if elsize == 0 || num < 2 {
        return Ok(());
    }
    let mut indices = ItemIndices::new(perm, keys, elsize as isize, cmp);
    unsafe { crate::timsort::mergesort(&mut indices, num) }
}

/// Partitions `num` elements around any set of positions.
///
/// NumPy has no partial sort for types with a comparison function. It sorts the
/// whole array with quicksort, which is a valid partition for every `kth`, and so
/// does this function.
///
/// # Safety
/// As for [`sort`].
pub unsafe fn partition<E, F>(
    base: *mut u8,
    num: usize,
    elsize: usize,
    cmp: F,
) -> Result<(), SortError<E>>
where
    F: FnMut(*const u8, *const u8) -> Result<Ordering, E>,
{
    unsafe { sort(base, num, elsize, SortKind::Quick, cmp) }
}

/// The index version of [`partition`], a full quicksort as well.
///
/// # Safety
/// As for [`argsort`].
pub unsafe fn argpartition<E, F>(
    keys: *const u8,
    perm: *mut isize,
    num: usize,
    elsize: usize,
    cmp: F,
) -> Result<(), SortError<E>>
where
    F: FnMut(*const u8, *const u8) -> Result<Ordering, E>,
{
    unsafe { argsort(keys, perm, num, elsize, SortKind::Quick, cmp) }
}

/// Finds where to insert each of `key_len` keys into the sorted array `arr`
/// (`npy_binsearch<side>`).
///
/// The search for a key starts from a bound found for the previous one, which
/// makes sorted keys fast. `cmp` is therefore also called with two keys; its
/// first argument says what the second one refers to, the third is always the
/// current key. Results that were already computed when an error occurs stay in
/// `ret`.
///
/// # Safety
/// `arr` and `key` must be such that `arr + i * arr_str` for `i` in `0..arr_len`
/// and `key + i * key_str` for `i` in `0..key_len` are valid arguments for `cmp`,
/// and `ret` must be valid for writes of `key_len` values of type `isize` at
/// stride `ret_str`. All strides are in bytes.
pub unsafe fn searchsorted<E, F>(
    arr: *const u8,
    key: *const u8,
    ret: *mut u8,
    arr_len: isize,
    key_len: isize,
    arr_str: isize,
    key_str: isize,
    ret_str: isize,
    side: Side,
    cmp: F,
) -> Result<(), E>
where
    F: FnMut(Operand, *const u8, *const u8) -> Result<Ordering, E>,
{
    let element = |i: isize| Some(unsafe { arr.offset(i * arr_str) });
    // The position after the last one may be expected. It need not have an address.
    let expect = |i: isize| prefetch(arr.wrapping_offset(i.wrapping_mul(arr_str)));
    let found = unsafe {
        generic_search(
            element, expect, key, ret, arr_len, key_len, key_str, ret_str, side, cmp,
        )
    };
    match found {
        Ok(()) => Ok(()),
        Err(SearchError::Compare(e)) => Err(e),
        Err(SearchError::IndexOutOfRange) => unreachable!("there is no sorter"),
    }
}

/// Like [`searchsorted`] for an array that is sorted by the indices in `sort`
/// (`npy_argbinsearch<side>`).
///
/// # Safety
/// As for [`searchsorted`]. In addition `sort` must be valid for reads of
/// `arr_len` values of type `isize` at stride `sort_str`. The values are checked
/// before they are used.
pub unsafe fn argsearchsorted<E, F>(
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
    cmp: F,
) -> Result<(), SearchError<E>>
where
    F: FnMut(Operand, *const u8, *const u8) -> Result<Ordering, E>,
{
    let expect = |i: isize| prefetch(sort.wrapping_offset(i.wrapping_mul(sort_str)));
    let element = |i: isize| unsafe {
        let index = sort.offset(i * sort_str).cast::<isize>().read_unaligned();
        (0..arr_len)
            .contains(&index)
            .then(|| arr.offset(index * arr_str))
    };
    unsafe {
        generic_search(
            element, expect, key, ret, arr_len, key_len, key_str, ret_str, side, cmp,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::convert::Infallible;

    /// Records that compare by their first field only, so that ties are visible.
    #[derive(Clone, Copy, PartialEq, Debug)]
    #[repr(C)]
    struct Record {
        key: u16,
        id: u32,
    }

    fn records(n: usize, modulus: u32) -> Vec<Record> {
        let mut x = 99u32;
        (0..n)
            .map(|i| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                Record {
                    key: ((x >> 10) % modulus) as u16,
                    id: i as u32,
                }
            })
            .collect()
    }

    unsafe fn by_key(a: *const u8, b: *const u8) -> Result<Ordering, Infallible> {
        unsafe { Ok((*a.cast::<Record>()).key.cmp(&(*b.cast::<Record>()).key)) }
    }

    const SIZE: usize = size_of::<Record>();

    #[test]
    fn stable_sorts_agree_with_std() {
        for n in [0, 1, 2, 3, 16, 17, 21, 64, 100, 1000, 3000] {
            for modulus in [1, 2, 50, 60000] {
                let v = records(n, modulus);
                let mut expected = v.clone();
                expected.sort_by_key(|r| r.key);
                let cmp = |a, b| unsafe { by_key(a, b) };

                let mut a = v.clone();
                unsafe { sort(a.as_mut_ptr().cast(), n, SIZE, SortKind::Stable, cmp).unwrap() };
                assert_eq!(a, expected);
                let mut a = v.clone();
                unsafe { mergesort(a.as_mut_ptr().cast(), n, SIZE, cmp).unwrap() };
                assert_eq!(a, expected);

                for merge in [false, true] {
                    let mut perm: Vec<isize> = (0..n as isize).collect();
                    let keys = v.as_ptr().cast();
                    unsafe {
                        if merge {
                            argmergesort(keys, perm.as_mut_ptr(), n, SIZE, cmp).unwrap();
                        } else {
                            let p = perm.as_mut_ptr();
                            argsort(keys, p, n, SIZE, SortKind::Stable, cmp).unwrap();
                        }
                    }
                    let a: Vec<Record> = perm.iter().map(|&i| v[i as usize]).collect();
                    assert_eq!(a, expected);
                }

                // Descending with ties in their original order.
                expected = v.clone();
                expected.sort_by_key(|r| core::cmp::Reverse(r.key));
                let mut a = v.clone();
                let reversed = |a, b| unsafe { by_key(b, a) };
                unsafe {
                    sort(a.as_mut_ptr().cast(), n, SIZE, SortKind::Stable, reversed).unwrap();
                }
                assert_eq!(a, expected);
            }
        }
    }

    #[test]
    fn unstable_sorts_sort() {
        for n in [5, 50, 1000] {
            for kind in [SortKind::Quick, SortKind::Heap] {
                let v = records(n, 100);
                let cmp = |a, b| unsafe { by_key(a, b) };
                let mut a = v.clone();
                unsafe { sort(a.as_mut_ptr().cast(), n, SIZE, kind, cmp).unwrap() };
                assert!(a.is_sorted_by_key(|r| r.key));
                let mut perm: Vec<isize> = (0..n as isize).collect();
                unsafe {
                    argsort(v.as_ptr().cast(), perm.as_mut_ptr(), n, SIZE, kind, cmp).unwrap();
                }
                let b: Vec<Record> = perm.iter().map(|&i| v[i as usize]).collect();
                assert_eq!(a, b, "values and indices are permuted alike");
            }
        }
    }

    #[test]
    fn zero_sized_elements_are_left_alone() {
        let mut perm: Vec<isize> = (0..100).collect();
        let expected = perm.clone();
        for kind in [SortKind::Quick, SortKind::Heap, SortKind::Stable] {
            let fail = |_, _| -> Result<Ordering, ()> { panic!("must not be called") };
            unsafe {
                let p = core::ptr::dangling_mut::<u8>();
                sort(p, 100, 0, kind, fail).unwrap();
                argsort(p, perm.as_mut_ptr(), 100, 0, kind, fail).unwrap();
            }
        }
        assert_eq!(perm, expected);
    }

    /// Contradictory, failing and panicking comparisons.
    #[test]
    fn hostile_comparisons_keep_a_permutation() {
        let n = 700usize;
        let v = records(n, 1000);
        let mut seed = 5u32;
        for round in 0..200u32 {
            for kind in 0..4 {
                let mut calls = 0;
                let limit = round * 40;
                let mut cmp = |_: *const u8, _: *const u8| {
                    calls += 1;
                    if round % 2 == 1 && calls > limit {
                        if round % 4 == 1 {
                            return Err(calls);
                        }
                        std::panic::resume_unwind(Box::new(()));
                    }
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    Ok([Ordering::Less, Ordering::Equal, Ordering::Greater]
                        [(seed >> 16) as usize % 3])
                };
                let mut a = v.clone();
                let mut perm: Vec<isize> = (0..n as isize).collect();
                for indirect in [false, true] {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                        let (p, q) = (a.as_mut_ptr().cast(), perm.as_mut_ptr());
                        let keys = v.as_ptr().cast();
                        let kinds = [SortKind::Quick, SortKind::Heap, SortKind::Stable];
                        match (indirect, kinds.get(kind)) {
                            (false, Some(&kind)) => sort(p, n, SIZE, kind, &mut cmp),
                            (false, None) => mergesort(p, n, SIZE, &mut cmp),
                            (true, Some(&kind)) => argsort(keys, q, n, SIZE, kind, &mut cmp),
                            (true, None) => argmergesort(keys, q, n, SIZE, &mut cmp),
                        }
                    }));
                }
                a.sort_by_key(|r| r.id);
                assert_eq!(a, v);
                perm.sort();
                assert!(perm.iter().enumerate().all(|(i, &p)| p == i as isize));
            }
        }
    }

    #[test]
    fn search_reuses_bounds() {
        let arr: Vec<u32> = (0..1000).map(|i| i / 3).collect();
        let mut keys: Vec<u32> = (0..400).collect();
        let cmp =
            |a: *const u8, b: *const u8| unsafe { *a.cast::<u32>() }.cmp(&unsafe { *b.cast() });
        for order in 0..3 {
            if order == 1 {
                keys.reverse();
            } else if order == 2 {
                keys.sort_by_key(|k| k.wrapping_mul(2654435761));
            }
            for side in [Side::Left, Side::Right] {
                let mut ret = vec![-1isize; keys.len()];
                let mut from_keys = 0;
                unsafe {
                    searchsorted::<Infallible, _>(
                        arr.as_ptr().cast(),
                        keys.as_ptr().cast(),
                        ret.as_mut_ptr().cast(),
                        arr.len() as isize,
                        keys.len() as isize,
                        4,
                        4,
                        size_of::<isize>() as isize,
                        side,
                        |operand, a, b| {
                            from_keys += (operand == Operand::PreviousKey) as usize;
                            Ok(cmp(a, b))
                        },
                    )
                    .unwrap();
                }
                assert_eq!(from_keys, keys.len());
                for (k, r) in keys.iter().zip(ret) {
                    let expected = match side {
                        Side::Left => arr.partition_point(|x| x < k),
                        Side::Right => arr.partition_point(|x| x <= k),
                    };
                    assert_eq!(r as usize, expected);
                }
            }
        }
    }

    #[test]
    fn search_reports_errors() {
        let arr = [1u8, 2, 3];
        let keys = [2u8, 3];
        let mut ret = [-1isize; 2];
        let mut calls = 0;
        let r = unsafe {
            searchsorted(
                arr.as_ptr(),
                keys.as_ptr(),
                ret.as_mut_ptr().cast(),
                3,
                2,
                1,
                1,
                size_of::<isize>() as isize,
                Side::Left,
                |_, a, b| {
                    calls += 1;
                    if calls == 4 {
                        Err("boom")
                    } else {
                        Ok((*a).cmp(&*b))
                    }
                },
            )
        };
        assert_eq!(r, Err("boom"));
        assert_eq!(ret, [1, -1]);
        assert_eq!(calls, 4);

        let sorter = [0isize, 3, 1];
        let r = unsafe {
            argsearchsorted::<Infallible, _>(
                arr.as_ptr(),
                keys.as_ptr(),
                sorter.as_ptr().cast(),
                ret.as_mut_ptr().cast(),
                3,
                2,
                1,
                1,
                size_of::<isize>() as isize,
                size_of::<isize>() as isize,
                Side::Right,
                |_, a, b| Ok((*a).cmp(&*b)),
            )
        };
        assert_eq!(r, Err(SearchError::IndexOutOfRange));
    }
}

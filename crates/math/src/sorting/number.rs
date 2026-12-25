//! Sorts and selection for the number types (`npysort/npysort_methods.cpp`,
//! `npysort/selection.cpp`).

use std::convert::Infallible;

use super::items::{Items, Less, NumberArgs, NumberOrder, Numbers};
use super::key::{Selection, SortKey};
use super::tim::Merging;
use super::{Algorithm, OutOfMemory, Pivots, SortKind, check_indices};
use super::{heap, merge, quick, select, tim};

/// Sorts numbers in place.
pub type SortFn<T> = fn(&mut [T]) -> Result<(), OutOfMemory>;

/// Sorts indices into its first argument.
pub type ArgSortFn<T> = fn(&[T], &mut [i64]) -> Result<(), OutOfMemory>;

/// An algorithm that never fails with numbers.
fn infallible(result: Result<(), Infallible>) {
    match result {
        Ok(()) => {}
    }
}

/// Call an algorithm with the order of numbers for `$descending`.
macro_rules! in_order {
    ($descending:expr, $error:ty, |$less:ident| $call:expr) => {
        if $descending {
            let $less = &mut NumberOrder::<true, $error>::new();
            $call
        } else {
            let $less = &mut NumberOrder::<false, $error>::new();
            $call
        }
    };
}

fn numbers<T>(v: &mut [T]) -> (Numbers<T>, usize) {
    (Numbers(v.as_mut_ptr()), v.len())
}

fn args<T>(v: &[T], idx: &mut [i64]) -> (NumberArgs<T>, usize) {
    check_indices(idx, v.len());
    (NumberArgs { idx: idx.as_mut_ptr(), values: v.as_ptr() }, idx.len())
}

// SAFETY of the calls below: the pointers come from slices whose lengths are
// passed on, and the indices have been checked. `SortKey` guarantees a consistent
// order, which the algorithms rely on.

/// Introsort. Equal numbers end up in any order.
pub fn quicksort<T: SortKey>(v: &mut [T], descending: bool) {
    let (a, n) = numbers(v);
    infallible(in_order!(descending, Infallible, |l| unsafe { quick::quicksort(a, n, l) }));
}

/// Introsort of the indices `idx` into `v`. Panics if one is out of bounds.
pub fn aquicksort<T: SortKey>(v: &[T], idx: &mut [i64], descending: bool) {
    let (a, n) = args(v, idx);
    infallible(in_order!(descending, Infallible, |l| unsafe { quick::quicksort(a, n, l) }));
}

/// Heapsort. Equal numbers end up in any order.
pub fn heapsort<T: SortKey>(v: &mut [T], descending: bool) {
    let (a, n) = numbers(v);
    infallible(in_order!(descending, Infallible, |l| unsafe { heap::heapsort(a, n, l) }));
}

/// Heapsort of the indices `idx` into `v`. Panics if one is out of bounds.
pub fn aheapsort<T: SortKey>(v: &[T], idx: &mut [i64], descending: bool) {
    let (a, n) = args(v, idx);
    infallible(in_order!(descending, Infallible, |l| unsafe { heap::heapsort(a, n, l) }));
}

/// Merge sort. Stable.
pub fn mergesort<T: SortKey>(v: &mut [T], descending: bool) -> Result<(), OutOfMemory> {
    let (a, n) = numbers(v);
    in_order!(descending, OutOfMemory, |l| unsafe { merge::mergesort(a, n, l) })
}

/// Merge sort of the indices `idx` into `v`. Panics if one is out of bounds.
pub fn amergesort<T: SortKey>(
    v: &[T],
    idx: &mut [i64],
    descending: bool,
) -> Result<(), OutOfMemory> {
    let (a, n) = args(v, idx);
    in_order!(descending, OutOfMemory, |l| unsafe { merge::mergesort(a, n, l) })
}

/// Timsort. Stable.
pub fn timsort<T: SortKey>(v: &mut [T], descending: bool) -> Result<(), OutOfMemory> {
    let (a, n) = numbers(v);
    in_order!(descending, OutOfMemory, |l| unsafe { tim::timsort(a, n, Merging::Power, l) })
}

/// Timsort of the indices `idx` into `v`. Panics if one is out of bounds.
pub fn atimsort<T: SortKey>(v: &[T], idx: &mut [i64], descending: bool) -> Result<(), OutOfMemory> {
    let (a, n) = args(v, idx);
    in_order!(descending, OutOfMemory, |l| unsafe { tim::timsort(a, n, Merging::Power, l) })
}

/// Move the number that belongs at `kth` there, with smaller or equal ones before
/// and larger or equal ones after it. `pivots` is filled with places that are known
/// afterwards; pass it on when selecting another `kth` of the same numbers. Without
/// it, start with a new range.
///
/// # Panics
/// If `kth` is out of bounds.
pub fn introselect<T: SortKey>(v: &mut [T], kth: usize, pivots: Option<&mut Pivots>) {
    let (a, n) = numbers(v);
    select_number::<T, _>(a, n, kth, pivots);
}

/// [`introselect`] for the indices `idx` into `v`. Panics if one is out of bounds.
pub fn aintroselect<T: SortKey>(v: &[T], idx: &mut [i64], kth: usize, pivots: Option<&mut Pivots>) {
    let (a, n) = args(v, idx);
    select_number::<T, _>(a, n, kth, pivots);
}

fn select_number<T: SortKey, I: Items<Key = T>>(
    a: I,
    n: usize,
    kth: usize,
    pivots: Option<&mut Pivots>,
) where
    NumberOrder<false>: Less<T, Error = Infallible>,
{
    assert!(kth < n, "kth(={kth}) out of bounds ({n})");
    let less = &mut NumberOrder::<false>::new();
    infallible(unsafe { select::introselect(a, n, kth, pivots, T::SELECTS_MAX, less) });
}

/// Panics unless all `kths` are inside `0..n`, also where they are not needed.
fn check_kths(kths: &[usize], n: usize) {
    for &kth in kths {
        assert!(kth < n, "kth(={kth}) out of bounds ({n})");
    }
}

/// `np.partition` of one lane: put every index of `kths` in its place. NumPy sorts
/// `kths` first; any order works, but gives another arrangement of the rest.
///
/// # Panics
/// If an element of `kths` is out of bounds.
pub fn partition<T: SortKey>(v: &mut [T], kths: &[usize]) {
    check_kths(kths, v.len());
    match T::SELECTION {
        Selection::FullSort => sort_like_introsort::<T, false>(v),
        Selection::Introselect => {
            let mut pivots = Pivots::new();
            for &kth in kths {
                introselect(v, kth, Some(&mut pivots));
            }
        }
    }
}

/// `np.argpartition` of one lane; see [`partition`]. NumPy starts with `idx` counting
/// up from 0.
///
/// # Panics
/// If an element of `idx` or `kths` is out of bounds.
pub fn argpartition<T: SortKey>(v: &[T], idx: &mut [i64], kths: &[usize]) {
    check_kths(kths, idx.len());
    match T::SELECTION {
        Selection::FullSort => aquicksort(v, idx, false),
        Selection::Introselect => {
            let (a, n) = args(v, idx);
            let mut pivots = Pivots::new();
            for &kth in kths {
                select_number::<T, _>(a, n, kth, Some(&mut pivots));
            }
        }
    }
}

/// The algorithm NumPy uses to sort numbers of type `T`, in either direction.
pub fn algorithm<T: SortKey>(kind: SortKind) -> Algorithm {
    match kind {
        SortKind::Quick | SortKind::Heap => Algorithm::Introsort,
        SortKind::Stable if T::RADIX => Algorithm::Radixsort,
        SortKind::Stable => Algorithm::Timsort,
    }
}

/// The function that sorts like `np.sort(kind=..., descending=...)`.
///
/// It is faster than NumPy's portable code where that does not change the result:
/// integers, dates and floating point numbers without both `0.0` and `-0.0`. For
/// other numbers the result is that of [`algorithm`]. The only difference is that
/// NaNs with different payloads keep their order where the faster code runs.
pub fn sort_kernel<T: SortKey>(kind: SortKind, descending: bool) -> SortFn<T> {
    match (algorithm::<T>(kind) == Algorithm::Introsort, descending) {
        (true, false) => sort_default::<T, false>,
        (true, true) => sort_default::<T, true>,
        (false, false) => sort_stable::<T, false>,
        (false, true) => sort_stable::<T, true>,
    }
}

fn sort_default<T: SortKey, const DESCENDING: bool>(v: &mut [T]) -> Result<(), OutOfMemory> {
    sort_like_introsort::<T, DESCENDING>(v);
    Ok(())
}

fn sort_like_introsort<T: SortKey, const DESCENDING: bool>(v: &mut [T]) {
    if !T::sort_fast(v, DESCENDING, true) {
        quicksort(v, DESCENDING);
    }
}

fn sort_stable<T: SortKey, const DESCENDING: bool>(v: &mut [T]) -> Result<(), OutOfMemory> {
    if !T::sort_fast(v, DESCENDING, true) { timsort(v, DESCENDING) } else { Ok(()) }
}

/// The function that sorts indices like `np.argsort(kind=..., descending=...)`,
/// including the order of indices of equal numbers. NumPy starts with indices
/// counting up from 0.
pub fn argsort_kernel<T: SortKey>(kind: SortKind, descending: bool) -> ArgSortFn<T> {
    match (algorithm::<T>(kind), descending) {
        (Algorithm::Introsort, false) => |v, idx| {
            aquicksort(v, idx, false);
            Ok(())
        },
        (Algorithm::Introsort, true) => |v, idx| {
            aquicksort(v, idx, true);
            Ok(())
        },
        (Algorithm::Timsort, false) => |v, idx| atimsort(v, idx, false),
        (Algorithm::Timsort, true) => |v, idx| atimsort(v, idx, true),
        (Algorithm::Radixsort, false) => |v, idx| T::argsort_radix(v, idx, false),
        (Algorithm::Radixsort, true) => |v, idx| T::argsort_radix(v, idx, true),
    }
}

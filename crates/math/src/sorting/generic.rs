//! Sorts, selection and binary search of opaque items with a comparison function
//! (`npysort/quicksort_generic.cpp`, `npysort/timsort_generic.cpp`, the `npy_`
//! functions of the other files): for strings, structured items and objects.
//!
//! `cmp(a, b)` gets pointers to two items, aligned like the data (an item may be a
//! copy in memory aligned to 16 bytes). It is called in the same sequence as in
//! NumPy, and an error stops the sort at once.
//!
//! # Safety
//! All functions need `data` to point to `n` contiguous items of `item_size` bytes
//! and `idx` to `n` valid indices into them, which nothing else accesses. The
//! comparison may do anything else, even be inconsistent, unwind or change the
//! items. But if it changes them while items are sorted in place, the kernel may
//! write back an old copy of an item: items that own something, such as references
//! to objects, should then be sorted in private memory. The `a...` functions never
//! write to the items.
//!
//! These functions sort in ascending order only: NumPy knows no descending sort for
//! such items and raises `TypeError: no current sort function meets the
//! requirements`, or `RuntimeError: unsupported sort kind` for `StringDType`.

use std::cmp::Ordering;

use super::items::{BlockArgs, Blocks, Buffer, Foreign, Items, Less};
use super::tim::Merging;
use super::{Algorithm, ArgSearchError, OutOfMemory, Pivots, Side, SortKind};
use super::{heap, merge, quick, search, select, tim};

/// Call `sort` with a view of the items and scratch memory for one of them.
unsafe fn with_blocks<E: From<OutOfMemory>>(
    data: *mut u8,
    item_size: usize,
    sort: impl FnOnce(Blocks) -> Result<(), E>,
) -> Result<(), E> {
    if item_size == 0 {
        // Items without contents are all equal.
        return Ok(());
    }
    let scratch = Buffer::with_room(1, item_size)?;
    sort(Blocks { data, size: item_size, scratch: scratch.memory() })
}

macro_rules! generic_sorts {
    ($($(#[$doc:meta])* $name:ident, $(#[$arg_doc:meta])* $arg_name:ident:
       |$a:ident, $n:ident, $less:ident| $call:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        /// See the [module documentation](self).
        pub unsafe fn $name<E, F>(
            data: *mut u8,
            $n: usize,
            item_size: usize,
            cmp: &mut F,
        ) -> Result<(), E>
        where
            E: From<OutOfMemory>,
            F: FnMut(*const u8, *const u8) -> Result<Ordering, E> + ?Sized,
        {
            let $less = &mut Foreign(cmp);
            with_blocks(data, item_size, |$a| $call)
        }

        $(#[$arg_doc])*
        ///
        /// # Safety
        /// See the [module documentation](self).
        pub unsafe fn $arg_name<E, F>(
            data: *const u8,
            idx: *mut i64,
            $n: usize,
            item_size: usize,
            cmp: &mut F,
        ) -> Result<(), E>
        where
            E: From<OutOfMemory>,
            F: FnMut(*const u8, *const u8) -> Result<Ordering, E> + ?Sized,
        {
            if item_size == 0 {
                return Ok(());
            }
            let $less = &mut Foreign(cmp);
            let $a = BlockArgs { idx, data, size: item_size };
            $call
        }
    )*};
}

generic_sorts! {
    /// Introsort of items: the default sort, and `np.partition` of all types without
    /// a selection algorithm.
    quicksort,
    /// Introsort of indices.
    aquicksort: |a, n, less| quick::quicksort(a, n, less);
    /// Heapsort of items.
    heapsort,
    /// Heapsort of indices.
    aheapsort: |a, n, less| heap::heapsort(a, n, less);
    /// Merge sort of items: the stable sort of `StringDType`.
    mergesort,
    /// Merge sort of indices.
    amergesort: |a, n, less| merge::mergesort(a, n, less);
    /// Timsort of items: the stable sort of objects and structured items.
    timsort,
    /// Timsort of indices, also used by `np.lexsort`.
    atimsort: |a, n, less| tim::timsort(a, n, Merging::Lengths, less);
}

/// The algorithm NumPy uses for items without sorts of their own. The stable sort
/// of `StringDType` is [`mergesort`] instead.
pub fn algorithm(kind: SortKind) -> Algorithm {
    match kind {
        SortKind::Quick | SortKind::Heap => Algorithm::Introsort,
        SortKind::Stable => Algorithm::Timsort,
    }
}

/// Sort items with the algorithm for `kind`.
///
/// # Safety
/// See the [module documentation](self).
pub unsafe fn sort<E, F>(
    kind: SortKind,
    data: *mut u8,
    n: usize,
    item_size: usize,
    cmp: &mut F,
) -> Result<(), E>
where
    E: From<OutOfMemory>,
    F: FnMut(*const u8, *const u8) -> Result<Ordering, E> + ?Sized,
{
    match kind {
        SortKind::Quick | SortKind::Heap => quicksort(data, n, item_size, cmp),
        SortKind::Stable => timsort(data, n, item_size, cmp),
    }
}

/// Sort indices with the algorithm for `kind`.
///
/// # Safety
/// See the [module documentation](self).
pub unsafe fn argsort<E, F>(
    kind: SortKind,
    data: *const u8,
    idx: *mut i64,
    n: usize,
    item_size: usize,
    cmp: &mut F,
) -> Result<(), E>
where
    E: From<OutOfMemory>,
    F: FnMut(*const u8, *const u8) -> Result<Ordering, E> + ?Sized,
{
    match kind {
        SortKind::Quick | SortKind::Heap => aquicksort(data, idx, n, item_size, cmp),
        SortKind::Stable => atimsort(data, idx, n, item_size, cmp),
    }
}

/// Move the item that belongs at `kth` there, with smaller or equal ones before and
/// larger or equal ones after it; see [`introselect`](super::introselect).
///
/// NumPy has no such function: its `np.partition` sorts the whole lane with
/// [`quicksort`] for all types that need a comparison function, and leaves the other
/// items in the order this gives.
///
/// # Safety
/// See the [module documentation](self).
///
/// # Panics
/// If `kth` is out of bounds.
pub unsafe fn introselect<E, F>(
    data: *mut u8,
    n: usize,
    item_size: usize,
    kth: usize,
    pivots: Option<&mut Pivots>,
    cmp: &mut F,
) -> Result<(), E>
where
    E: From<OutOfMemory>,
    F: FnMut(*const u8, *const u8) -> Result<Ordering, E> + ?Sized,
{
    let less = &mut Foreign(cmp);
    with_blocks(data, item_size, |a| select_item(a, n, kth, pivots, less))
}

/// [`introselect`] for indices.
///
/// # Safety
/// See the [module documentation](self).
///
/// # Panics
/// If `kth` is out of bounds.
pub unsafe fn aintroselect<E, F>(
    data: *const u8,
    idx: *mut i64,
    n: usize,
    item_size: usize,
    kth: usize,
    pivots: Option<&mut Pivots>,
    cmp: &mut F,
) -> Result<(), E>
where
    F: FnMut(*const u8, *const u8) -> Result<Ordering, E> + ?Sized,
{
    if item_size == 0 {
        return Ok(());
    }
    let a = BlockArgs { idx, data, size: item_size };
    select_item(a, n, kth, pivots, &mut Foreign(cmp))
}

unsafe fn select_item<I: Items, L: Less<I::Key>>(
    a: I,
    n: usize,
    kth: usize,
    pivots: Option<&mut Pivots>,
    less: &mut L,
) -> Result<(), L::Error> {
    assert!(kth < n, "kth(={kth}) out of bounds ({n})");
    select::introselect(a, n, kth, pivots, false, less)
}

/// Find where to insert `m` keys into `n` sorted items and write the places to `out`
/// as `i64`.
///
/// `cmp` gets an item of `arr` and a key; `cmp_keys` gets two keys and is used to
/// continue from the previous result, which makes searches for sorted keys fast.
/// The search stops at the first error.
///
/// # Safety
/// `arr`, `keys` and `out` must point to `n` items, `m` items and `m` `i64` with the
/// given steps in bytes. `out` need not be aligned and must not overlap the others.
pub unsafe fn binsearch<E, C, K>(
    side: Side,
    arr: *const u8,
    arr_step: isize,
    n: usize,
    keys: *const u8,
    key_step: isize,
    m: usize,
    out: *mut u8,
    out_step: isize,
    cmp: &mut C,
    cmp_keys: &mut K,
) -> Result<(), E>
where
    C: FnMut(*const u8, *const u8) -> Result<Ordering, E> + ?Sized,
    K: FnMut(*const u8, *const u8) -> Result<Ordering, E> + ?Sized,
{
    search::binsearch(side, arr, arr_step, n, keys, key_step, m, out, out_step, cmp, cmp_keys)
}

/// [`binsearch`] for items that `sorter`, `n` `i64` with a step of `sorter_step`
/// bytes, brings into order.
///
/// # Safety
/// As for [`binsearch`]. The values in `sorter` are checked.
pub unsafe fn argbinsearch<E, C, K>(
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
    cmp: &mut C,
    cmp_keys: &mut K,
) -> Result<(), ArgSearchError<E>>
where
    C: FnMut(*const u8, *const u8) -> Result<Ordering, E> + ?Sized,
    K: FnMut(*const u8, *const u8) -> Result<Ordering, E> + ?Sized,
{
    search::argbinsearch(
        side,
        arr,
        arr_step,
        n,
        keys,
        key_step,
        m,
        sorter,
        sorter_step,
        out,
        out_step,
        cmp,
        cmp_keys,
    )
}

//! Sorts and binary search of fixed-width strings: the string sorts of `npysort/`
//! with `string_tag` and `unicode_tag`.
//!
//! `item_size` is always in bytes. Strings are compared as unsigned bytes or code
//! points, trailing zeros included.
//!
//! # Safety
//! All functions need `data` to point to `n` contiguous strings of `item_size` bytes
//! and `idx` to `n` valid indices into them, which nothing else accesses meanwhile.

use std::cmp::Ordering;
use std::convert::Infallible;
use std::marker::PhantomData;

use super::items::{BlockArgs, Blocks, Buffer, Less};
use super::tim::Merging;
use super::{Algorithm, ArgSearchError, OutOfMemory, Side, SortKind, SorterOutOfRange};
use super::{generic, heap, merge, quick, tim};

/// The kind of characters in a string.
///
/// # Safety
/// `compare` must be a total order.
pub unsafe trait Chars: 'static {
    /// Compare two strings of `item_size` bytes at any address.
    ///
    /// # Safety
    /// Both pointers must be valid for reads of that many bytes.
    unsafe fn compare(a: *const u8, b: *const u8, item_size: usize) -> Ordering;
}

/// Byte strings (`S`), and items without structure (`V`).
pub enum Bytes {}

/// UCS4 strings (`U`) in native byte order.
pub enum Ucs4 {}

// SAFETY: lexicographic orders.
unsafe impl Chars for Bytes {
    #[inline(always)]
    unsafe fn compare(a: *const u8, b: *const u8, item_size: usize) -> Ordering {
        // Most comparisons are decided early.
        if item_size >= 8 {
            let word = |p: *const u8| u64::from_be_bytes(p.cast::<[u8; 8]>().read());
            let (x, y) = (word(a), word(b));
            if x != y {
                return x.cmp(&y);
            }
        }
        std::slice::from_raw_parts(a, item_size).cmp(std::slice::from_raw_parts(b, item_size))
    }
}

unsafe impl Chars for Ucs4 {
    #[inline(always)]
    unsafe fn compare(a: *const u8, b: *const u8, item_size: usize) -> Ordering {
        for i in 0..item_size / 4 {
            let x = a.cast::<u32>().add(i).read_unaligned();
            let y = b.cast::<u32>().add(i).read_unaligned();
            if x != y {
                return x.cmp(&y);
            }
        }
        Ordering::Equal
    }
}

/// Order of strings of one size.
struct StringOrder<C, const DESCENDING: bool> {
    item_size: usize,
    chars: PhantomData<C>,
}

impl<C: Chars, const DESCENDING: bool> Less<*const u8> for StringOrder<C, DESCENDING> {
    type Error = OutOfMemory;
    const TRUSTED: bool = true;

    #[inline(always)]
    unsafe fn lt(&mut self, a: *const u8, b: *const u8) -> Result<bool, OutOfMemory> {
        let first = if DESCENDING { Ordering::Greater } else { Ordering::Less };
        Ok(C::compare(a, b, self.item_size) == first)
    }
}

macro_rules! string_sorts {
    ($($(#[$doc:meta])* $name:ident, $(#[$arg_doc:meta])* $arg_name:ident:
       |$a:ident, $n:ident, $less:ident| $call:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        /// See the [module documentation](self).
        pub unsafe fn $name<C: Chars>(
            data: *mut u8,
            $n: usize,
            item_size: usize,
            descending: bool,
        ) -> Result<(), OutOfMemory> {
            if item_size == 0 {
                return Ok(());
            }
            let scratch = Buffer::with_room(1, item_size)?;
            let $a = Blocks { data, size: item_size, scratch: scratch.memory() };
            if descending {
                let $less = &mut StringOrder::<C, true> { item_size, chars: PhantomData };
                $call
            } else {
                let $less = &mut StringOrder::<C, false> { item_size, chars: PhantomData };
                $call
            }
        }

        $(#[$arg_doc])*
        ///
        /// # Safety
        /// See the [module documentation](self).
        pub unsafe fn $arg_name<C: Chars>(
            data: *const u8,
            idx: *mut i64,
            $n: usize,
            item_size: usize,
            descending: bool,
        ) -> Result<(), OutOfMemory> {
            if item_size == 0 {
                return Ok(());
            }
            let $a = BlockArgs { idx, data, size: item_size };
            if descending {
                let $less = &mut StringOrder::<C, true> { item_size, chars: PhantomData };
                $call
            } else {
                let $less = &mut StringOrder::<C, false> { item_size, chars: PhantomData };
                $call
            }
        }
    )*};
}

string_sorts! {
    /// Introsort of strings: the default sort, and `np.partition`.
    quicksort,
    /// Introsort of indices: the default argsort, and `np.argpartition`.
    aquicksort: |a, n, less| quick::quicksort(a, n, less);
    /// Heapsort of strings.
    heapsort,
    /// Heapsort of indices.
    aheapsort: |a, n, less| heap::heapsort(a, n, less);
    /// Merge sort of strings. Stable.
    mergesort,
    /// Merge sort of indices. Stable.
    amergesort: |a, n, less| merge::mergesort(a, n, less);
    /// Timsort of strings: the stable sort.
    timsort,
    /// Timsort of indices: the stable argsort.
    atimsort: |a, n, less| tim::timsort(a, n, Merging::Lengths, less);
}

/// `fn(data, n, item_size, descending)`: sorts strings in place.
pub type SortFn = unsafe fn(*mut u8, usize, usize, bool) -> Result<(), OutOfMemory>;

/// `fn(data, idx, n, item_size, descending)`: sorts indices of strings.
pub type ArgSortFn = unsafe fn(*const u8, *mut i64, usize, usize, bool) -> Result<(), OutOfMemory>;

/// The algorithm NumPy uses to sort strings.
pub fn algorithm(kind: SortKind) -> Algorithm {
    generic::algorithm(kind)
}

/// The function that sorts like `np.sort(kind=...)`.
pub fn sort_kernel<C: Chars>(kind: SortKind) -> SortFn {
    match kind {
        SortKind::Quick | SortKind::Heap => quicksort::<C>,
        SortKind::Stable => timsort::<C>,
    }
}

/// The function that sorts indices like `np.argsort(kind=...)`.
pub fn argsort_kernel<C: Chars>(kind: SortKind) -> ArgSortFn {
    match kind {
        SortKind::Quick | SortKind::Heap => aquicksort::<C>,
        SortKind::Stable => atimsort::<C>,
    }
}

/// Find where to insert `m` keys into `n` sorted strings, all of `item_size` bytes.
///
/// # Safety
/// `arr`, `keys` and `out` must point to `n` strings, `m` strings and `m` `i64` with
/// the given steps in bytes. `out` must not overlap the others. Nothing need be aligned.
pub unsafe fn searchsorted<C: Chars>(
    side: Side,
    item_size: usize,
    arr: *const u8,
    arr_step: isize,
    n: usize,
    keys: *const u8,
    key_step: isize,
    m: usize,
    out: *mut u8,
    out_step: isize,
) {
    let mut cmp = |a: *const u8, b: *const u8| Ok(C::compare(a, b, item_size));
    let mut cmp_keys = cmp;
    let result: Result<(), Infallible> = generic::binsearch(
        side,
        arr,
        arr_step,
        n,
        keys,
        key_step,
        m,
        out,
        out_step,
        &mut cmp,
        &mut cmp_keys,
    );
    match result {
        Ok(()) => {}
    }
}

/// [`searchsorted`] for strings that `sorter`, `n` `i64` with a step of `sorter_step`
/// bytes, brings into order. On an error `out` holds garbage.
///
/// # Safety
/// As for [`searchsorted`]. The values in `sorter` are checked.
pub unsafe fn argsearchsorted<C: Chars>(
    side: Side,
    item_size: usize,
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
    let mut cmp = |a: *const u8, b: *const u8| Ok::<_, Infallible>(C::compare(a, b, item_size));
    let mut cmp_keys = cmp;
    generic::argbinsearch(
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
        &mut cmp,
        &mut cmp_keys,
    )
    .map_err(|e| match e {
        ArgSearchError::SorterOutOfRange => SorterOutOfRange,
    })
}

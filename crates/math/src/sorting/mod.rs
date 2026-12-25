//! Sorting, selection and binary search kernels (`npysort/`, `npy_sort.h.src`).
//!
//! * This module: sorts of the number types ([`SortKey`]). The functions named after
//!   an algorithm are ports of NumPy's portable code and give equal items the same
//!   order as NumPy does, which shows in the results of the `a...` versions that
//!   sort indices. [`sort_kernel`] and [`argsort_kernel`] choose an algorithm like
//!   `np.sort` and `np.argsort` do.
//! * [`string`]: the same for fixed-width byte and UCS4 strings.
//! * [`generic`]: the same for items of any size with a comparison that may fail,
//!   behave inconsistently or change the items.
//!
//! All sorts take contiguous, aligned items in native byte order. Every sort leaves
//! a permutation of its input behind, also when it fails.

#[cfg(target_arch = "x86_64")]
mod avx512;
mod fast;
pub mod generic;
mod heap;
mod items;
mod key;
mod merge;
mod number;
mod quick;
mod radix;
mod search;
mod select;
pub mod string;
mod tim;

pub use key::{Datetime, Selection, SortKey, Timedelta};
pub use number::*;
pub use radix::{RadixKey, aradixsort, radixsort};
pub use search::{ArgSearchError, Side, SorterOutOfRange, argsearchsorted, searchsorted};
pub use select::Pivots;

/// A sort needed more memory than there is. NumPy raises a `MemoryError`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutOfMemory;

impl std::fmt::Display for OutOfMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("not enough memory to sort")
    }
}
impl std::error::Error for OutOfMemory {}

/// The `kind` argument of `np.sort`. `"mergesort"` is another name for `"stable"`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SortKind {
    /// `"quicksort"`, or `stable=False`.
    #[default]
    Quick,
    /// `"heapsort"`: accepted, but the same as `"quicksort"` since NumPy 2.5.
    Heap,
    /// `"stable"` and `"mergesort"`, or `stable=True`.
    Stable,
}

/// The algorithm behind a [`SortKind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algorithm {
    /// Quicksort that turns into heapsort when it recurses too deeply. Not stable.
    Introsort,
    /// Timsort. Stable.
    Timsort,
    /// Radix sort. Stable.
    Radixsort,
}

/// Panics unless all indices are inside `0..n`.
fn check_indices(idx: &[i64], n: usize) {
    // A negative index becomes a large one.
    let largest = idx.iter().fold(0, |max, &i| max.max(i as u64));
    assert!(
        idx.is_empty() || largest < n as u64,
        "index {} is out of bounds for {n} items",
        largest as i64
    );
}

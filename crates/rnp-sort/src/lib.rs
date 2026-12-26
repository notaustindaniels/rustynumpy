//! NumPy's sorting, partitioning and binary search kernels in Rust.
//!
//! This crate is a port of `numpy/_core/src/npysort` (NumPy 2.5.3) and of the
//! ordering rules in `numpy/_core/src/common/numpy_tag.h`. It works on plain
//! memory and knows nothing about arrays, dtypes or Python.
//!
//! * [`sort()`], [`argsort`], [`partition`], [`argpartition`] and [`searchsorted`]
//!   handle the built-in fixed-size types described by [`SortKey`].
//! * [`generic`] offers the same operations for elements of any byte size with a
//!   comparison supplied by the caller, which may fail.
//! * [`strings`] covers fixed-width byte and UCS4 strings.
//! * [`lexsort`] sorts by several keys.
//!
//! ```
//! use rnp_sort::{SortKind, argsort, partition, sort};
//!
//! let mut v = [2.5, f64::NAN, -1.0, 7.0];
//! let mut order = [0; 4];
//! argsort(&v, &mut order, SortKind::Stable, true)?; // descending
//! assert_eq!(order, [3, 0, 2, 1]); // NaN is last in both directions
//!
//! partition(&mut v, &[1]);
//! assert_eq!(v[1], 2.5);
//!
//! sort(&mut v, SortKind::Quick, false)?;
//! assert_eq!(v[..3], [-1.0, 2.5, 7.0]);
//! # Ok::<(), rnp_sort::NoMemory>(())
//! ```
//!
//! # Matching NumPy exactly
//!
//! Results agree with NumPy bit for bit, including the order in which an unstable sort
//! leaves equal elements. That order is visible in the result of an `argsort` or a
//! partition, and in the signs of zeros in a sorted array of floats. On x86-64 it depends
//! on the CPU, because NumPy uses Intel's `x86-simd-sort` there; this crate contains
//! ports of its AVX2 and AVX-512 code paths and selects among them the way NumPy does
//! (see [`cpu`]).
//!
//! Where NumPy's algorithm cannot make a difference, because the sort is stable or equal
//! elements are indistinguishable, this crate uses faster ones.
//!
//! There are two known differences, which are bugs of NumPy:
//!
//! * On CPUs with AVX-512 VBMI2 but without FP16 (Ice Lake, Zen 4), `np.sort` of `float16`
//!   can leave an array unsorted that consists mostly of two different negative numbers.
//!   This crate sorts it.
//! * `np.lexsort` misinterprets byte-swapped complex numbers and unicode strings.
//!   [`lexsort::ByteOrder`] offers both the correct and NumPy's behaviour.
//!
//! # Memory
//!
//! Many functions need a work buffer in proportion to the input. If there is not enough
//! memory they fall back to a slower algorithm or, if there is none, return [`NoMemory`].

pub mod cpu;
mod error;
pub mod generic;
mod introsort;
mod key;
pub mod lexsort;
mod radix;
mod search;
mod select;
mod seq;
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
mod simd;
mod sort;
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
mod stdsort;
pub mod strings;
mod timsort;

pub use error::{IndexOutOfRange, KthOutOfBounds, NoMemory, Side, SortError, SortKind};
pub use key::{Datetime64, Kind, SortKey};
pub use search::{Operand, SearchError, argsearchsorted, searchsorted};
pub use select::{PivotStack, prepare_kth};
pub use sort::{argintroselect, argpartition, argsort, introselect, partition, sort};

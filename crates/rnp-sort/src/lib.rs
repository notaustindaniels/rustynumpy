//! NumPy's sorting, partitioning and binary search kernels in Rust.
//!
//! This crate is a port of `numpy/_core/src/npysort` (NumPy 2.5.3) and of the
//! ordering rules in `numpy/_core/src/common/numpy_tag.h`. It works on plain
//! memory and knows nothing about arrays, dtypes or Python.
//!
//! * [`sort`], [`argsort`], [`partition`], [`argpartition`] and [`searchsorted`]
//!   handle the built-in fixed-size types described by [`SortKey`].
//! * [`generic`] offers the same operations for elements of any byte size with a
//!   comparison supplied by the caller, which may fail.
//! * [`strings`] covers fixed-width byte and UCS4 strings.
//! * [`lexsort`] sorts by several keys.
//!
//! # Matching NumPy exactly
//!
//! Results agree with NumPy bit for bit, including the order in which an
//! unstable sort leaves equal elements. On x86-64 that order depends on the CPU,
//! because NumPy uses Intel's `x86-simd-sort` there; this crate contains ports of
//! its AVX2 and AVX-512 code paths and selects among them the way NumPy does
//! (see [`cpu`]).

pub mod cpu;
mod error;
pub mod generic;
mod introsort;
mod key;
mod radix;
mod search;
mod select;
mod seq;
mod sort;
mod timsort;

pub use error::{IndexOutOfRange, KthOutOfBounds, NoMemory, Side, SortError, SortKind};
pub use key::{Datetime64, Kind, SortKey};
pub use search::{Operand, SearchError, argsearchsorted, searchsorted};
pub use select::{PivotStack, prepare_kth};
pub use sort::{argpartition, argsort, partition, sort};

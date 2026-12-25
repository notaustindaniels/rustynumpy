//! NumPy in Rust.
//!
//! This crate is the array engine: dtypes, broadcasting, casting, universal
//! functions, indexing and the algorithms built on them, with NumPy 2.5's
//! semantics and no Python dependency. The `rustynumpy` Python package is a thin
//! extension module on top of it.

pub mod alloc;
pub mod business;
pub mod compiled;
pub mod creation;
pub mod dims;
pub mod dtype;
pub mod einsum;
pub mod element;
pub mod error;
pub mod errstate;
pub mod flags;
pub mod gufuncs;
pub mod index;
pub mod loops;
pub mod nditer;
pub mod object;
pub mod overlap;
pub mod products;
pub mod raw;
pub mod refs;
pub mod select;
pub mod shape;
pub mod strings;
pub mod timeloops;
pub mod transfer;
pub mod ufunc;
pub mod vstring;
pub mod warn;

pub use rnp_datetime as datetime;
pub use rnp_fft as fft_kernels;
pub use rnp_format as format;
pub use rnp_linalg as linalg_kernels;
pub use rnp_math as math;
pub use rnp_random as random_kernels;
pub use rnp_sort as sort_kernels;
pub use rnp_text as text;

pub use dims::{Dims, MAXDIMS};
pub use dtype::{DType, TypeNum};
pub use element::Element;
pub use error::{Error, ErrorKind, Result};
pub use flags::{ArrayFlags, Casting, Order};
pub use raw::RawArray;

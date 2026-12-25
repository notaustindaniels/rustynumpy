//! N-dimensional arrays, dtypes, casting and universal functions: a port of
//! `numpy._core` to Rust.
//!
//! Start with [`NdArray`]. Most users should depend on the `rustynumpy` facade
//! crate instead, which re-exports everything under NumPy's names.

// Raw pointer kernels are the bread and butter of this crate.
#![allow(clippy::missing_safety_doc)]

#[cfg(not(target_pointer_width = "64"))]
compile_error!("rustynumpy supports 64-bit targets only");

pub mod args;
pub mod array;
pub mod cast;
pub mod compare;
pub mod create;
pub mod datetime;
pub mod dtype;
pub mod dtype_ops;
pub mod element;
pub mod error;
pub mod errstate;
pub mod index;
pub mod io;
pub mod iter;
pub mod linear;
pub mod loops;
pub mod manip;
pub mod object;
pub mod operand;
pub mod printing;
pub mod pyint;
pub mod pytext;
pub mod raw;
pub mod reductions;
pub mod scalar;
pub mod sorting;
pub mod storage;
pub mod strided;
pub mod strings;
pub mod ufunc;
pub mod umath;
pub mod warnings;

pub use args::{Axis, Casting, Order};
pub use array::{ArrayFlags, NdArray};
pub use dtype::{DType, TypeNum};
pub use element::{Element, c64, c128, f16};
pub use error::{Error, ErrorKind, Result};
pub use index::{Ellipsis, Index, NewAxis, Slice};
pub use operand::Operand;
pub use scalar::Scalar;
pub use umath::ufuncs;

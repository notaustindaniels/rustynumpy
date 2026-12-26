//! NumPy for Rust: n-dimensional arrays with the functions, dtypes, results and error messages of
//! NumPy, without Python.
//!
//! ```
//! use rustynumpy as np;
//! use rustynumpy::prelude::*;
//!
//! fn main() -> np::Result<()> {
//!     let a = np::arange(12)?.reshape((3, 4))?;
//!     let b = np::array([0.5, 1.0, 1.5, 2.0]);
//!     let c = &a * &b + 1;
//!     println!("{c}");
//!     println!("{:?}", c.mean(np::axis(0).keepdims(true))?);
//!     let last: f64 = c.at((-1, -1))?;
//!     assert_eq!(last, 23.0);
//!     Ok(())
//! }
//! ```

#![deny(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]

mod args;
mod array;
mod arrays;
mod calls;
mod creation;
mod datetimes;
mod dtype;
mod element;
mod error;
mod errstate;
#[path = "lib_/mod.rs"]
pub mod lib;
mod manipulation;
mod reductions;
#[cfg(doctest)]
mod rejected;
mod sorting;
mod text;
pub mod ufunc;
pub mod warnings;

pub(crate) use rustynumpy_core::math;

/// The engine that this crate is built on. It is `unsafe` in many places, and changes without
/// notice.
#[cfg(feature = "unstable-engine")]
#[doc(hidden)]
pub use rustynumpy_core as engine;

pub use args::{
    Accumulate, ArrayLike, ArrayList, Bound, Call, Casting, ClipMode, Ellipsis, Index, IndexItem,
    IndexListItem, Integer, IntoAxes, IntoIndex, IntoShape, IntoValue, IntoView, Item, ListItem,
    NewAxis, Order, Output, Outputs, Reduce, Slice, Sort, Value, Var, Writable, axis,
};
pub(crate) use array::dims_of;
pub use array::{
    Array, ArrayView, ArrayViewMut, Elements, IntoIter, Iter, NotBool, PartsMut, TypedIter,
    TypedIterMut, TypedView, TypedViewMut, Unpack, array, asarray, may_share_memory, shares_memory,
};
pub use arrays::Arrays;
pub use creation::{Eye, IntoRange, RangeItem, arange, eye, full, ones, zeros};
pub use datetimes::{IntoUnit, datetime64, timedelta64};
pub use dtype::{
    DType, Endian, Field, IntoDType, Kind, bool, bool_, bytes_, complex64, complex128, dtype,
    float16, float32, float64, int8, int16, int32, int64, intp, str_, uint8, uint16, uint32,
    uint64, uintp, void,
};
pub use element::{Element, Scalar};
pub use error::{Error, ErrorKind, Result};
pub use errstate::{ErrMode, ErrState, errstate, geterr};
pub use manipulation::{Join, Reshape, broadcast_to, concatenate, reshape, stack};
pub use reductions::{all, any, max, mean, min, prod, std, sum, var};
pub use sorting::{argsort, nonzero, sort};
pub use ufunc::functions::*;
pub use ufunc::{Inputs, UFunc};

/// `np.newaxis`
#[allow(non_upper_case_globals)]
pub const newaxis: NewAxis = NewAxis;

/// What most programs need besides `use rustynumpy as np`.
pub mod prelude {
    pub use crate::{Array, ArrayLike, ArrayView, ArrayViewMut, Element, s};
}

/// What the macros use.
#[doc(hidden)]
pub mod __private {
    pub use crate::args::{slice, slice_inclusive};
}

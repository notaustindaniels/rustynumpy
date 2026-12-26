#![doc = include_str!("../README.md")]
#![deny(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]

mod args;
mod array;
mod arrays;
mod calls;
mod constants;
mod creation;
mod datetimes;
mod dtype;
mod element;
mod error;
mod errstate;
mod indexing;
#[path = "lib_/mod.rs"]
pub mod lib;
mod logic;
mod manipulation;
mod mathematics;
mod products;
mod reductions;
#[cfg(doctest)]
mod rejected;
mod sorting;
mod text;
mod twodim;
mod types;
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
    IndexListItem, Integer, IntoAxes, IntoIndex, IntoInteger, IntoShape, IntoValue, IntoView, Item,
    ListItem, NewAxis, Order, Output, Outputs, Reduce, Slice, Sort, Value, Var, Writable, axis,
};
pub(crate) use array::dims_of;
pub use array::{
    Array, ArrayView, ArrayViewMut, Elements, IntoIter, Iter, NotBool, PartsMut, TypedIter,
    TypedIterMut, TypedView, TypedViewMut, Unpack, array, asarray, may_share_memory, shares_memory,
};
pub use arrays::Arrays;
pub use constants::*;
pub use creation::*;
pub use datetimes::{IntoUnit, datetime64, timedelta64};
pub use dtype::{
    DType, Endian, Field, IntoDType, Kind, bool, bool_, bytes_, complex64, complex128, dtype,
    float16, float32, float64, int8, int16, int32, int64, intp, str_, uint8, uint16, uint32,
    uint64, uintp, void,
};
pub use element::{Element, Scalar};
pub use error::{Error, ErrorKind, Result};
pub use errstate::{ErrMode, ErrState, errstate, geterr};
pub use indexing::*;
pub use logic::*;
pub use manipulation::*;
pub use mathematics::*;
pub use products::*;
pub use reductions::*;
pub use sorting::*;
pub use twodim::*;
pub use types::*;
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

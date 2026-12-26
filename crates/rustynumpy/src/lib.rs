#![doc = include_str!("../README.md")]
#![deny(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
// As an index, `1..-1` is everything but the first and the last element.
#![allow(clippy::reversed_empty_ranges)]

mod args;
mod array;
mod arrays;
mod calls;
mod constants;
mod creation;
mod datetimes;
mod dtype;
mod einsum;
mod element;
pub mod emath;
mod error;
mod errstate;
pub mod fft;
mod files;
mod histograms;
mod index_tricks;
mod indexing;
#[path = "lib_/mod.rs"]
pub mod lib;
pub mod linalg;
mod logic;
pub mod ma;
mod manipulation;
mod mathematics;
mod nanfunctions;
mod padding;
mod poly;
pub mod polynomial;
mod printing;
mod products;
pub mod random;
pub mod rec;
mod reductions;
#[cfg(doctest)]
mod rejected;
mod sets;
mod sorting;
mod statistics;
pub mod strings;
pub mod testing;
mod text;
mod twodim;
mod types;
pub mod ufunc;
pub mod warnings;
mod windows;

pub(crate) use rustynumpy_core::math;

/// The engine that this crate is built on. It is `unsafe` in many places, and changes without
/// notice.
#[cfg(feature = "unstable-engine")]
#[doc(hidden)]
pub use rustynumpy_core as engine;

pub use args::{
    Accumulate, ArrayLike, ArrayList, Bound, Call, Casting, ClipMode, Ellipsis, Index, IndexItem,
    IndexListItem, Integer, IntoAxes, IntoFloat, IntoIndex, IntoInteger, IntoShape, IntoValue,
    IntoView, Item, ListItem, NewAxis, Order, Output, Outputs, PerAxis, Reduce, Sequence, Slice,
    Sort, Source, Strings, Target, Value, Var, Writable, axis,
};
pub(crate) use array::dims_of;
pub use array::{
    Array, ArrayView, ArrayViewMut, Elements, Flags, IntoIter, Iter, NotBool, PartsMut, TypedIter,
    TypedIterMut, TypedView, TypedViewMut, Unpack, array, asarray, may_share_memory, shares_memory,
};
pub use arrays::Arrays;
pub use constants::*;
pub use creation::*;
pub use datetimes::*;
pub use dtype::names::*;
pub use dtype::{
    DType, Endian, Field, IntoDType, Kind, bool, bool_, bytes_, clongdouble, complex64, complex128,
    dtype, float16, float32, float64, int8, int16, int32, int64, intp, longdouble, str_, uint8,
    uint16, uint32, uint64, uintp, void,
};
pub use einsum::*;
pub use element::{Element, Scalar};
pub use error::{Error, ErrorKind, Result};
pub use errstate::{ErrMode, ErrState, errstate, geterr};
pub use files::*;
pub use histograms::*;
pub use index_tricks::*;
pub use indexing::*;
pub use logic::*;
pub use manipulation::*;
pub use mathematics::*;
pub use nanfunctions::*;
pub use padding::*;
pub use poly::*;
pub use printing::*;
pub use products::*;
pub use reductions::*;
pub use sets::*;
pub use sorting::*;
pub use statistics::*;
pub use twodim::*;
pub use types::*;
pub use ufunc::functions::*;
pub use ufunc::{Inputs, UFunc};
pub use windows::*;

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

//! Functions on masked arrays (`ma/core.py`).
//!
//! # Elementwise functions
//!
//! [`add`], [`sqrt`] and the others of `numpy.ma` compute with the data and mask every element
//! for which an operand is masked. Functions with a domain, such as [`sqrt`], [`log`] and
//! [`divide`], also mask what lies outside of it, without a warning. Below the mask, results have
//! the data of the first operand.
//!
//! ```
//! use rustynumpy_ma::MaskedArray;
//! use rustynumpy_ma::functions::{divide, log};
//! let x = MaskedArray::with_mask([1.0, 2.0, 3.0], [false, true, false])?;
//! let y = divide(&x, [2.0, 2.0, 0.0])?.into_array()?;
//! assert_eq!(y.filled(-1.0)?.to_vec::<f64>()?, [0.5, -1.0, -1.0]);
//! assert!(log(-1.0)?.is_masked());
//! # Ok::<(), rustynumpy_core::Error>(())
//! ```
//!
//! Every operand is anything that converts to a [`MaArg`](crate::MaArg). As in NumPy, plain
//! numbers become arrays of `int64` or `float64` here: a masked array of `float32` plus `1.5` is
//! one of `float64`.
//!
//! The objects behind these functions, with their keyword arguments and `reduce`, `accumulate`
//! and `outer`, are in [`ufuncs`]. The arithmetic operators of [`MaskedArray`] call the
//! functions and panic where they fail. [`call_ufunc`] applies a ufunc without a masked version,
//! such as `np.cbrt`, to masked arrays.
//!
//! # Reductions and methods
//!
//! Most other functions are methods of [`MaskedArray`], and the functions of the same name call
//! them: `sum(x, axis)` is `x.sum(axis)`. Masked elements do not count. The result is a
//! [`MaskedValue`](crate::MaskedValue): masked where nothing was left to count.
//!
//! # Output arrays
//!
//! `out` takes an [`MaOut`]: a plain array, or a masked array, which gets the mask of the result.
//! The function returns that array. This is the handle to use then: a mask that `out` did not have
//! before belongs to the returned one only.
//!
//! [`MaskedArray`]: crate::MaskedArray

pub(crate) mod args;
mod creation;
mod domain;
mod extrema;
mod inplace;
mod joining;
pub(crate) mod moments;
mod operators;
mod products;
mod reductions;
mod selection;
mod sorting;
pub mod ufuncs;
pub(crate) mod wrap;

pub use args::MaOut;
pub use creation::*;
pub use domain::Domain;
pub use extrema::*;
pub use joining::*;
pub use moments::*;
pub use products::*;
pub use reductions::*;
pub use selection::*;
pub use sorting::*;
pub use ufuncs::free::*;
pub use wrap::{MaUFuncOpts, call_ufunc};

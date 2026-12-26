//! `np.ma`: arrays with masked, i.e. missing, elements.
//!
//! A [`MaskedArray`] consists of an ordinary array, and of a mask that says which elements are
//! missing or not valid. The functions here do what those with the same names in the root of the
//! crate do, but leave these elements out:
//!
//! ```
//! # use rustynumpy as np;
//! let measured = np::array([21.5, -999.0, 22.0, 23.0]);
//! let t = np::ma::masked_equal(&measured, -999)?;
//!
//! assert_eq!(t.to_string(), "[21.5 -- 22.0 23.0]");
//! assert_eq!(t.mean(())?, 66.5 / 3.0);
//! assert_eq!(np::ma::diff(&t, ())?, [None, None, Some(1.0)]);
//! assert_eq!(t.filled(0)?, [21.5, 0.0, 22.0, 23.0]);
//! # Ok::<(), np::Error>(())
//! ```
//!
//! They accept [ordinary and masked arrays](MaskedLike), and lists with `None` for missing elements.
//! Unless there is something else to return, the result is a [`MaskedArray`], also if it has no
//! dimensions.
//!
//! # What depends on what
//!
//! * [`masked`] can be stored in an array, and compared with an element.
//! * An operator, and a function of two arrays, masks what is masked in one of them. Division by
//!   0, and other operations without a valid result like `np::ma::log(-1.0)`, mask the result, too.
//! * A reduction uses the elements that are not masked. If there are none, its result is masked.
//! * Assigning to an element unmasks it, unless the mask is [hard](MaskedArray::harden_mask).
//! * The data below the mask mean nothing. They often are what was there before, but no function
//!   guarantees that.

mod args;
mod clumps;
mod creation;
mod fill_values;
mod indexing;
mod iteration;
mod logic;
mod masked_array;
mod masks;
mod mathematics;
mod operators;
mod printing;
mod products;
mod reductions;
mod sets;
mod shapes;
mod sorting;
mod statistics;
pub mod ufunc;

pub use args::{FillValue, IntoMaskedIndex, MaskedArrayList, MaskedLike, MaskedValue};
pub use clumps::{
    clump_masked, clump_unmasked, compress_cols, compress_nd, compress_rowcols, compress_rows,
    flatnotmasked_contiguous, flatnotmasked_edges, mask_cols, mask_rowcols, mask_rows,
    notmasked_contiguous, notmasked_edges,
};
pub use creation::{
    FixInvalid, MaskOptions, MaskedValues, arange, array, asarray, empty, empty_like, fix_invalid,
    frombuffer, fromfunction, identity, indices, masked_all, masked_all_like, masked_array,
    masked_equal, masked_greater, masked_greater_equal, masked_inside, masked_invalid, masked_less,
    masked_less_equal, masked_not_equal, masked_outside, masked_values, masked_where, ones,
    ones_like, zeros, zeros_like,
};
pub use fill_values::{
    common_fill_value, default_fill_value, filled, maximum_fill_value, minimum_fill_value,
    set_fill_value,
};
pub use indexing::{choose, compress, diagonal, nonzero, put, putmask, take, where_};
pub use iteration::{IntoMaskedValue, Rows, apply_along_axis, apply_over_axes, ndenumerate};
pub use logic::{AllClose, AllEqual, allclose, allequal};
pub use masked_array::{Masked, MaskedArray, compressed, getdata, masked};
pub use masks::{
    MakeMask, MaskOr, OptionalMask, flatten_mask, getmask, getmaskarray, is_mask, is_masked, isMA,
    isMaskedArray, isarray, make_mask, make_mask_descr, make_mask_none, mask_or,
};
pub use mathematics::{angle, diff, ediff1d, vander};
pub use products::{
    Convolve, convolve, correlate, dot, dot_strict, inner, innerproduct, outer, outerproduct, trace,
};
pub use reductions::{
    all, amax, amin, anom, anomalies, any, argmax, argmin, around, count, count_masked, cumprod,
    cumsum, max, mean, min, prod, product, ptp, round, std, sum, var,
};
pub use sets::{intersect1d, isin, setdiff1d, setxor1d, union1d, unique, unique_all};
pub use shapes::{
    append, atleast_1d, atleast_2d, atleast_3d, clip, column_stack, concatenate, copy, diag,
    diagflat, dstack, expand_dims, flatten_structured_array, hsplit, hstack, ravel, repeat,
    reshape, resize, row_stack, squeeze, stack, swapaxes, transpose, vstack,
};
pub use sorting::{Sort, argsort, sort};
pub use statistics::{Cov, average, average_with_weights, corrcoef, cov, median};
pub use ufunc::functions::*;

use args::Argument;
use masked_array::MASKED;

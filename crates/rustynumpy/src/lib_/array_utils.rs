//! `np.lib.array_utils`: helpers for functions that take axes.

use crate::ArrayLike;
use crate::args::{Integer, IntoAxes, options::options};
use crate::error::Result;
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::dims::normalize_axis;

options! {
    /// Options of [`normalize_axis_index`] and [`normalize_axis_tuple`]. The name of the argument
    /// can also be given directly.
    NormalizeAxis from value(argname: &str) {
        /// `argname=` or `msg_prefix=`: the name of the argument, for messages.
        argname: some_into(String);
        /// `allow_duplicate=`: whether an axis can occur more than once.
        allow_duplicate: flag;
    }
}

/// `np.lib.array_utils.normalize_axis_index(axis, ndim, msg_prefix)`: the number of an axis, counted
/// from the first one.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::array_utils::normalize_axis_index;
///
/// assert_eq!(normalize_axis_index(-1, 3, ())?, 2);
/// let error = normalize_axis_index(3, 3, "axes_arg").unwrap_err();
/// assert_eq!(
///     error.message(),
///     "axes_arg: axis 3 is out of bounds for array of dimension 3"
/// );
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such axis.
#[track_caller]
pub fn normalize_axis_index(
    axis: impl Integer,
    ndim: usize,
    options: impl Into<NormalizeAxis>,
) -> Result<usize> {
    Ok(index(axis.to_isize(), ndim, &options.into())?)
}

fn index(axis: isize, ndim: usize, options: &NormalizeAxis) -> engine::Result<usize> {
    normalize_axis(axis, ndim).map_err(|error| match &options.argname {
        Some(name) => Error::axis_with_prefix(axis, ndim, Some(name.clone().into())),
        None => error,
    })
}

/// `np.lib.array_utils.normalize_axis_tuple(axis, ndim, argname, allow_duplicate)`: the numbers of one
/// or several axes, counted from the first one.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::array_utils::normalize_axis_tuple;
///
/// assert_eq!(normalize_axis_tuple((0, -1), 3, ())?, [0, 2]);
/// assert!(normalize_axis_tuple((0, -3), 3, ()).is_err());
/// # Ok::<(), np::Error>(())
/// ```
///
/// Without an axis (`()` or `None`), these are all of them.
///
/// # Errors
/// If there is no such axis, or one occurs more than once.
#[track_caller]
pub fn normalize_axis_tuple(
    axis: impl IntoAxes,
    ndim: usize,
    options: impl Into<NormalizeAxis>,
) -> Result<Vec<usize>> {
    let options = options.into();
    let axes = axis.into_axes();
    let Some(axes) = axes.list() else {
        return Ok((0..ndim).collect());
    };
    let axes = axes.iter().map(|&axis| index(axis, ndim, &options));
    let axes = axes.collect::<engine::Result<Vec<_>>>()?;
    let is_repeated = |(i, axis)| axes[..i].contains(axis);
    if !options.allow_duplicate && axes.iter().enumerate().any(is_repeated) {
        return Err(Error::value(match &options.argname {
            Some(name) => format!("repeated axis in `{name}` argument"),
            None => "repeated axis".to_owned(),
        }))?;
    }
    Ok(axes)
}

/// `np.lib.array_utils.byte_bounds(a)`: the addresses of the first byte of an array, and of the one
/// behind its last byte.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::array_utils::byte_bounds;
///
/// let a = np::zeros((2, 3), np::int16)?;
/// let (low, high) = byte_bounds(&a);
/// assert_eq!(high - low, 12);
/// # Ok::<(), np::Error>(())
/// ```
pub fn byte_bounds(a: impl ArrayLike) -> (usize, usize) {
    let a = a.asarray();
    let start = a.as_ptr().addr();
    if a.is_c_contiguous() {
        return (start, start + a.nbytes());
    }
    let (mut low, mut high) = (start, start + a.itemsize());
    for (&len, &stride) in a.shape().iter().zip(a.strides()) {
        let distance = (len as isize - 1) * stride;
        match stride < 0 {
            true => low = low.wrapping_add_signed(distance),
            false => high = high.wrapping_add_signed(distance),
        }
    }
    (low, high)
}

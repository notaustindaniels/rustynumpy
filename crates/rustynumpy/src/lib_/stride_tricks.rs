//! `np.lib.stride_tricks`: arrays whose elements share memory with each other.

use crate::args::{IntoAxes, IntoShape, IntoView};
use crate::error::Result;
use crate::{ArrayView, calls, dims_of};
use rustynumpy_core::Error;
use rustynumpy_core::dims::normalize_axis;

/// `np.lib.stride_tricks.as_strided(x, shape, strides)`: any elements of an array, at regular
/// distances in memory. The strides are in bytes; start from those of the
/// [array](ArrayView::strides).
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::stride_tricks::as_strided;
///
/// let x = np::arange(10)?;
/// assert_eq!(as_strided(&x, 3, 8)?, [0, 1, 2]);
/// assert_eq!(as_strided(&x, (3, 2), (24, 8))?, [[0, 1], [3, 4], [6, 7]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Unlike NumPy, this makes sure that all of these are elements of `x`.
///
/// # Errors
/// If some of the elements would not be elements of `x`.
#[track_caller]
pub fn as_strided<'a>(
    x: impl IntoView<'a>,
    shape: impl IntoShape,
    strides: impl IntoShape,
) -> Result<ArrayView<'a>> {
    let (shape, strides) = (shape.into_shape().0, strides.into_shape().0);
    Ok(calls::as_strided(&x.into_view(), &shape, &strides)?)
}

/// `np.lib.stride_tricks.sliding_window_view(x, window_shape, axis)`: every window of the given
/// shape. The windows are in the last axes of the result.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::stride_tricks::sliding_window_view;
///
/// let x = np::arange(5)?;
/// let windows = sliding_window_view(&x, 3, ())?;
/// assert_eq!(windows, [[0, 1, 2], [1, 2, 3], [2, 3, 4]]);
/// assert_eq!(windows.mean(-1)?, [1.0, 2.0, 3.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Without an axis (`()`), the window needs a size for each axis of the array.
///
/// # Errors
/// If the number of sizes is not that of the axes, or if a size is negative or larger than the
/// array.
#[track_caller]
pub fn sliding_window_view<'a>(
    x: impl IntoView<'a>,
    window_shape: impl IntoShape,
    axis: impl IntoAxes,
) -> Result<ArrayView<'a>> {
    let (x, window) = (x.into_view(), window_shape.into_shape().0);
    if window.iter().any(|&size| size < 0) {
        return Err(Error::value(
            "`window_shape` cannot contain negative values",
        ))?;
    }
    let axes = match axis.into_axes().list() {
        None if window.len() == x.ndim() => (0..x.ndim()).collect(),
        None => {
            return Err(Error::value(format!(
                "Since axis is `None`, must provide window_shape for all dimensions of `x`; got \
                 {} window_shape elements and `x.ndim` is {}.",
                window.len(),
                x.ndim()
            )))?;
        }
        Some(axes) => {
            let axes = axes.iter().map(|&axis| normalize_axis(axis, x.ndim()));
            let axes = axes.collect::<rustynumpy_core::Result<Vec<_>>>()?;
            if axes.len() != window.len() {
                return Err(Error::value(format!(
                    "Must provide matching length window_shape and axis; got {} window_shape \
                     elements and {} axes elements.",
                    window.len(),
                    axes.len()
                )))?;
            }
            axes
        }
    };
    let (mut shape, mut strides) = (dims_of(x.shape()), x.strides().to_vec());
    for (&axis, &size) in axes.iter().zip(&window) {
        // An axis can occur more than once.
        if shape[axis] < size {
            return Err(Error::value(
                "window shape cannot be larger than input array shape",
            ))?;
        }
        shape[axis] -= size - 1;
    }
    for (&axis, &size) in axes.iter().zip(&window) {
        shape.push(size);
        strides.push(x.strides()[axis]);
    }
    Ok(calls::as_strided(&x, &shape, &strides)?)
}

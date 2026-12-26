//! Selecting elements by their indices, and finding indices
//! (`numpy/lib/_shape_base_impl.py`, `numpy/_core/numeric.py`).

mod choosing;
mod iteration;
mod writing;

pub use choosing::*;
pub use iteration::*;
pub use writing::*;

use crate::args::{
    ArrayList, ClipMode, IntoAxes, IntoShape, IntoView, Order, Value, along, options::options,
};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, Arrays, calls};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::dims::normalize_axis;

options! {
    /// Options of [`np::take`](crate::take). The axis can also be given directly.
    Take from axes {
        /// `axis=`: the axis along which the elements are. Without one, the array is flattened.
        axis: axes;
        /// `mode=`: what to do with indices that are out of bounds. By default this is an error.
        mode: value(ClipMode) = ClipMode::Raise;
    }
}

/// `np.take(a, indices, axis, mode)`: the elements with these indices, or the parts along an axis.
/// The result has the shape of the indices instead of the axis.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 2, 3], [4, 5, 6]]);
/// assert_eq!(np::take(&a, [0, 2], 1)?, [[1, 3], [4, 6]]);
/// assert_eq!(np::take(&a, [0, -1], ())?, [1, 6]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// An index does the same: `a.get(s![.., [0, 2]])`.
///
/// # Errors
/// If an index is out of bounds, or there is no such axis.
#[track_caller]
pub fn take(a: impl ArrayLike, indices: impl ArrayLike, options: impl Into<Take>) -> Result<Array> {
    let options = options.into();
    let axis = options.axis.one(None)?;
    let mode = options.mode.engine();
    Ok(calls::take(&a.asarray(), &indices.asarray(), axis, mode)?)
}

/// `np.take_along_axis(arr, indices, axis)`: takes other elements along the axis at each place, as
/// `argsort` and `argmax` with `keepdims` return their indices. The default is the last axis, and
/// with `None` the array is flattened.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[30, 10, 20], [40, 60, 50]]);
/// let order = np::argsort(&a, 1)?;
/// assert_eq!(np::take_along_axis(&a, &order, 1)?, [[10, 20, 30], [40, 50, 60]]);
/// let best = a.argmax(np::axis(1).keepdims(true))?;
/// assert_eq!(np::take_along_axis(&a, &best, 1)?, [[30], [60]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If an index is out of bounds, or the arrays do not have the same number of dimensions.
#[track_caller]
pub fn take_along_axis(
    arr: impl ArrayLike,
    indices: impl ArrayLike,
    axis: impl IntoAxes,
) -> Result<Array> {
    let (arr, indices) = (arr.asarray(), indices.asarray());
    let (arr, axis) = match axis.into_axes().one(Some(-1))? {
        Some(axis) => (arr.view(), normalize_axis(axis, arr.ndim())?),
        None if indices.ndim() != 1 => {
            return Err(Error::value(
                "when axis=None, `indices` must have a single dimension.",
            ))?;
        }
        None => (arr.ravel()?, 0),
    };
    let index = index_along_axis(arr.shape(), &indices, axis)?;
    Ok(arr.get(&index)?.into_owned())
}

/// The index that selects the elements of an array with other indices at each place along an
/// axis (`_make_along_axis_idx`).
pub(crate) fn index_along_axis(
    shape: &[usize],
    indices: &ArrayView<'_>,
    axis: usize,
) -> engine::Result<Arrays> {
    if !indices.dtype().kind().is_integer() {
        return Err(Error::index("`indices` must be an integer array"));
    }
    if shape.len() != indices.ndim() {
        return Err(Error::value(
            "`indices` and `arr` must have the same number of dimensions",
        ));
    }
    let along = |(dim, &n): (usize, &usize)| {
        if dim == axis {
            return Ok(indices.to_owned());
        }
        let mut shape = vec![1; indices.ndim()];
        shape[dim] = -1;
        let numbers = Array::of_values((0..n as isize).map(|i| i as i64))?;
        Ok(numbers.reshaped(&shape)?.into_owned())
    };
    let index = shape.iter().enumerate().map(along);
    Ok(Arrays(index.collect::<engine::Result<_>>()?))
}

/// `np.compress(condition, a, axis)`: the elements or the parts along an axis for which the
/// condition is true. Without an axis (`()`), the array is flattened.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 2], [3, 4], [5, 6]]);
/// assert_eq!(np::compress([false, true, true], &a, 0)?, [[3, 4], [5, 6]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// An array of booleans as an index does the same.
///
/// # Errors
/// If there is no such axis, or something behind its end is true.
#[track_caller]
pub fn compress(
    condition: impl ArrayLike,
    a: impl ArrayLike,
    axis: impl IntoAxes,
) -> Result<Array> {
    let axis = axis.into_axes().one(None)?;
    Ok(calls::compress(&a.asarray(), &condition.asarray(), axis)?)
}

/// `np.where(condition, x, y)`: elements of `x` where the condition is true, and of `y` elsewhere.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([-2, 5, -3]);
/// assert_eq!(np::where_(a.less(0), 0, &a)?, [0, 5, 0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// `np.where(condition)`, without the others, is [`np::nonzero(condition)`](crate::nonzero).
///
/// # Errors
/// If the shapes do not fit together, or there is no common dtype.
#[doc(alias = "where")]
#[track_caller]
pub fn where_(condition: impl ArrayLike, x: impl Value, y: impl Value) -> Result<Array> {
    Ok(calls::where_(&condition.asarray(), &x.value(), &y.value())?)
}

/// `np.nonzero(a)`: the indices of all elements that are not 0, as an array for each axis.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[0, 7], [8, 0]]);
/// let [rows, columns] = np::nonzero(&a)?.unpack()?;
/// assert_eq!(rows, [0, 1]);
/// assert_eq!(columns, [1, 0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array has no dimensions.
#[track_caller]
pub fn nonzero(a: impl ArrayLike) -> Result<Arrays> {
    Ok(Arrays(calls::nonzero(&a.asarray())?))
}

/// `np.argwhere(a)`: the indices of all elements that are not 0, one after the other.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::argwhere([[0, 7], [8, 0]])?, [[0, 1], [1, 0]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn argwhere(a: impl ArrayLike) -> Result<Array> {
    let a = a.asarray();
    if a.ndim() == 0 {
        let indices = calls::argwhere(&crate::atleast_1d(&a))?;
        return Ok(calls::get(&indices, &along(1, ..0))?.into_owned());
    }
    Ok(calls::argwhere(&a)?)
}

/// `np.flatnonzero(a)`: the indices of all elements of the flattened array that are not 0.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::flatnonzero([[0, 7], [8, 0]])?, [1, 2]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn flatnonzero(a: impl ArrayLike) -> Result<Array> {
    let mut indices = calls::nonzero(&a.asarray().ravel()?)?;
    Ok(indices.swap_remove(0))
}

/// `np.unravel_index(indices, shape, order)`: the index along each axis for indices of the flattened
/// array.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 5], [9, 2]]);
/// let [row, column] = np::unravel_index(a.argmax(())?, a.shape(), ())?.unpack()?;
/// assert_eq!((row, column), (np::array(1), np::array(0)));
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If an index is out of bounds.
#[track_caller]
pub fn unravel_index(
    indices: impl ArrayLike,
    shape: impl IntoShape,
    order: impl Into<Order>,
) -> Result<Arrays> {
    let shape = shape.into_shape().0;
    let order = order.into().engine();
    Ok(Arrays(calls::unravel_index(
        &indices.asarray(),
        &shape,
        order,
    )?))
}

options! {
    /// Options of [`np::ravel_multi_index`](crate::ravel_multi_index). The mode can also be given
    /// directly.
    RavelMultiIndex from value(mode: ClipMode) {
        /// `mode=`: what to do with indices that are out of bounds. By default this is an error.
        mode: into(Modes) = Modes(vec![ClipMode::Raise]);
        /// `order=`: the order in which the elements are counted.
        order: value(Order) = Order::C;
    }
}

/// A [`ClipMode`] for all axes, or one for each of them.
#[derive(Clone, Debug)]
pub struct Modes(Vec<ClipMode>);

impl From<ClipMode> for Modes {
    fn from(mode: ClipMode) -> Modes {
        Modes(vec![mode])
    }
}

impl From<Vec<ClipMode>> for Modes {
    fn from(modes: Vec<ClipMode>) -> Modes {
        Modes(modes)
    }
}

impl<const N: usize> From<[ClipMode; N]> for Modes {
    fn from(modes: [ClipMode; N]) -> Modes {
        Modes(modes.into())
    }
}

/// `np.ravel_multi_index(multi_index, dims, mode, order)`: the index of the flattened array for
/// indices along each axis. This is the inverse of [`np::unravel_index`](unravel_index).
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::ravel_multi_index(([1, 0], [0, 2]), (2, 3), ())?, [3, 2]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If an index is out of bounds, or the number of index arrays is not that of the axes.
#[track_caller]
pub fn ravel_multi_index(
    multi_index: impl ArrayList,
    dims: impl IntoShape,
    options: impl Into<RavelMultiIndex>,
) -> Result<Array> {
    let options = options.into();
    let (dims, order) = (dims.into_shape().0, options.order.engine());
    let modes: Vec<_> = options.mode.0.iter().map(|mode| mode.engine()).collect();
    Ok(calls::ravel_multi_index(
        &multi_index.views(),
        &dims,
        &modes,
        order,
    )?)
}

options! {
    /// Options of [`np::diagonal`](crate::diagonal). The offset can also be given directly.
    Diagonal from integer(offset) {
        /// `offset=`: which diagonal. Positive numbers are above the main one.
        offset: integer;
        /// `axis1=`: the axis of the rows of the matrices, 0 by default.
        axis1: integer;
        /// `axis2=`: the axis of the columns of the matrices, 1 by default.
        axis2: integer = 1;
    }
}

/// `np.diagonal(a, offset, axis1, axis2)`: the elements on a diagonal of a matrix, or of each matrix
/// in an array.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 2], [3, 4]]);
/// assert_eq!(np::diagonal(&a, ())?, [1, 4]);
/// assert_eq!(np::diagonal(&a, 1)?, [2]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// To change these elements, use [`into_diagonal`](crate::ArrayViewMut::into_diagonal).
///
/// # Errors
/// If the array has fewer than two dimensions, or there are no such axes.
#[track_caller]
pub fn diagonal<'a>(a: impl IntoView<'a>, options: impl Into<Diagonal>) -> Result<ArrayView<'a>> {
    let Diagonal {
        offset,
        axis1,
        axis2,
    } = options.into();
    Ok(calls::diagonal(&a.into_view(), offset, axis1, axis2)?)
}

/// # Selecting elements
impl<'a> ArrayView<'a> {
    /// `a.take(indices, ...)`, see [`np::take`](crate::take).
    #[track_caller]
    pub fn take(&self, indices: impl ArrayLike, options: impl Into<Take>) -> Result<Array> {
        take(self, indices, options)
    }

    /// `a.compress(condition, axis)`, see [`np::compress`](crate::compress).
    #[track_caller]
    pub fn compress(&self, condition: impl ArrayLike, axis: impl IntoAxes) -> Result<Array> {
        compress(condition, self, axis)
    }

    /// `a.nonzero()`, see [`np::nonzero`](crate::nonzero).
    #[track_caller]
    pub fn nonzero(&self) -> Result<Arrays> {
        nonzero(self)
    }

    /// `a.diagonal(...)`, see [`np::diagonal`](crate::diagonal).
    #[track_caller]
    pub fn diagonal(&self, options: impl Into<Diagonal>) -> Result<ArrayView<'a>> {
        diagonal(self, options)
    }
}

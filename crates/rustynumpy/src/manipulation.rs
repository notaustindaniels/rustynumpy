//! Joining arrays, and other shapes of them.

use crate::args::{ArrayList, Casting, IntoShape, IntoView, Operand, Order, options::options};
use crate::dims_of;
use crate::error::Result;
use crate::{Array, ArrayView, calls};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::flags::CopyMode;

options! {
    /// Options of [`np::reshape`](crate::reshape). The order can also be given directly.
    Reshape from value(order: Order) {
        /// `order=`: the order in which the elements are read from the array, and put into the
        /// new one.
        order: value(Order) = Order::C;
        /// `copy=`: whether to copy the elements. If this is `false` and they have to be copied,
        /// the function fails. Without this option, it copies them if necessary.
        copy: some(bool);
    }
}

/// `np.reshape(a, shape, order, copy)`: the same elements in another shape. One dimension may be
/// -1: it follows from the number of elements.
///
/// The method [`reshape`](ArrayView::reshape) does the same without options.
///
/// # Errors
/// If the number of elements is not that of the shape.
#[track_caller]
pub fn reshape<'a>(
    a: impl IntoView<'a>,
    shape: impl IntoShape,
    options: impl Into<Reshape>,
) -> Result<ArrayView<'a>> {
    let options = options.into();
    let copy = match options.copy {
        None => CopyMode::IfNeeded,
        Some(true) => CopyMode::Always,
        Some(false) => CopyMode::Never,
    };
    let shape = shape.into_shape().0;
    Ok(calls::reshape(
        &a.into_view(),
        &shape,
        options.order.engine(),
        copy,
    )?)
}

/// `np.broadcast_to(array, shape)`: repeats an array along axes of length 1 and along new ones,
/// as operators do it.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::broadcast_to([1, 2], (3, 2))?, [[1, 2], [1, 2], [1, 2]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// This does not need any memory, since the repeated elements are always the same ones.
///
/// # Errors
/// If the array does not fit the shape.
#[track_caller]
pub fn broadcast_to<'a>(array: impl IntoView<'a>, shape: impl IntoShape) -> Result<ArrayView<'a>> {
    let shape = shape.into_shape().0;
    Ok(calls::broadcast_to(&array.into_view(), &shape)?)
}

options! {
    /// Options of functions that join arrays, like [`np::concatenate`](crate::concatenate) and
    /// [`np::stack`](crate::stack). An axis can also be given directly.
    Join from axes {
        /// `axis=`: the axis along which the arrays are joined. It is 0 by default.
        axis: axes;
        /// `dtype=`: the dtype of the result.
        dtype: dtype;
        /// `casting=`: how the elements may be converted.
        casting: value(Casting) = Casting::SameKind;
    }
}

/// `np.concatenate(arrays, axis)`: joins arrays along an axis that they have already.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 2], [3, 4]]);
/// assert_eq!(np::concatenate([&a, &a], 1)?, [[1, 2, 1, 2], [3, 4, 3, 4]]);
/// assert_eq!(np::concatenate((&a, [[5, 6]]), 0)?, [[1, 2], [3, 4], [5, 6]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// With `None` as axis, the arrays are flattened first.
///
/// # Errors
/// If the arrays do not have the same shape, except along the axis, or no common dtype.
#[track_caller]
pub fn concatenate(arrays: impl ArrayList, options: impl Into<Join>) -> Result<Array> {
    let options = options.into();
    let axis = options.axis.one(Some(0))?;
    let casting = options.casting.engine();
    Ok(calls::concatenate(
        &arrays.operands(),
        axis,
        options.dtype.get()?,
        casting,
    )?)
}

/// `np.stack(arrays, axis)`: joins arrays of the same shape along a new axis.
///
/// ```
/// # use rustynumpy as np;
/// let rows = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
/// assert_eq!(np::stack(&rows, 0)?, [[1.0, 2.0], [3.0, 4.0]]);
/// assert_eq!(np::stack(([1, 2], [3, 4]), 1)?, [[1, 3], [2, 4]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there are no arrays, or they have different shapes, or no common dtype.
#[track_caller]
pub fn stack(arrays: impl ArrayList, options: impl Into<Join>) -> Result<Array> {
    let options = options.into();
    let axis = options.axis.one(Some(0))?;
    let arrays: Vec<ArrayView<'_>> = arrays
        .operands()
        .into_iter()
        .map(Operand::into_view)
        .collect();
    let Some(first) = arrays.first() else {
        return Err(Error::value("need at least one array to stack"))?;
    };
    if arrays.iter().any(|array| array.shape() != first.shape()) {
        return Err(Error::value("all input arrays must have the same shape"))?;
    }
    let axis = engine::dims::normalize_axis(axis.unwrap_or(0), first.ndim() + 1)?;
    let mut shape = dims_of(first.shape());
    shape.insert(axis, 1);
    let expanded: Vec<ArrayView<'_>> = arrays
        .iter()
        .map(|array| array.reshaped(&shape))
        .collect::<engine::Result<_>>()?;
    let operands: Vec<Operand<'_>> = expanded.iter().map(Operand::Borrowed).collect();
    let (dtype, casting) = (options.dtype.get()?, options.casting.engine());
    Ok(calls::concatenate(
        &operands,
        Some(axis as isize),
        dtype,
        casting,
    )?)
}

//! Joining arrays, and other shapes of them (`numpy/_core/shape_base.py`,
//! `numpy/lib/_shape_base_impl.py`).

use crate::args::{
    ArrayList, Casting, Integer, IntoAxes, IntoShape, IntoView, Item, Operand, Order, Slice, along,
    distinct_axes, options::options,
};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, Arrays, Elements, calls, dims_of};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::dims::{Dims, normalize_axis};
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
    let axis = normalize_axis(axis.unwrap_or(0), first.ndim() + 1)?;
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

/// Another name of [`np::concatenate`](concatenate).
pub use self::concatenate as concat;

/// `np.hstack(arrays)`: joins arrays horizontally, which means along the second axis. Arrays with
/// one dimension are joined along the first one.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::hstack(([1, 2], [3]))?, [1, 2, 3]);
/// let a = np::array([[1, 2], [3, 4]]);
/// assert_eq!(np::hstack((&a, &a))?, [[1, 2, 1, 2], [3, 4, 3, 4]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// Those of [`np::concatenate`](concatenate).
#[track_caller]
pub fn hstack(arrays: impl ArrayList) -> Result<Array> {
    let arrays: Vec<ArrayView<'_>> = arrays.views().into_iter().map(atleast_1d).collect();
    let axis = match arrays.first() {
        Some(first) if first.ndim() == 1 => 0,
        _ => 1,
    };
    concatenate(&arrays, axis)
}

/// `np.vstack(arrays)`: joins arrays vertically, which means along the first axis. Arrays with
/// one dimension are rows.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::vstack(([1, 2], [[3, 4], [5, 6]]))?, [[1, 2], [3, 4], [5, 6]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// Those of [`np::concatenate`](concatenate).
#[doc(alias = "row_stack")]
#[track_caller]
pub fn vstack(arrays: impl ArrayList) -> Result<Array> {
    let arrays: Vec<ArrayView<'_>> = arrays.views().into_iter().map(atleast_2d).collect();
    concatenate(&arrays, 0)
}

/// `np.append(arr, values, axis)`: a new array with values at the end. Without an axis (`()`),
/// both are flattened first.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::append([1, 2], [3, 4], ())?, [1, 2, 3, 4]);
/// assert_eq!(np::append([[1, 2]], [[3, 4]], 0)?, [[1, 2], [3, 4]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// This copies the whole array. To collect values one by one, use a `Vec`, and make an array of
/// it at the end.
///
/// # Errors
/// Those of [`np::concatenate`](concatenate).
#[track_caller]
pub fn append(arr: impl ArrayLike, values: impl ArrayLike, axis: impl IntoAxes) -> Result<Array> {
    let (arr, values) = (arr.asarray(), values.asarray());
    match axis.into_axes().one(None)? {
        None => concatenate((arr.ravel()?, values.ravel()?), 0),
        Some(axis) => concatenate((arr, values), axis),
    }
}

/// `np.transpose(a, axes)`: the array with its axes in another order. `()` reverses them.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::transpose([[1, 2], [3, 4]], ())?, [[1, 3], [2, 4]]);
/// assert_eq!(np::transpose(np::ones((1, 2, 3), ())?, (1, 0, 2))?.shape(), [2, 1, 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are not the axes of the array, each of them once.
#[track_caller]
pub fn transpose<'a>(a: impl IntoView<'a>, axes: impl IntoAxes) -> Result<ArrayView<'a>> {
    a.into_view().transpose(axes)
}

/// Another name of [`np::transpose`](transpose).
pub use self::transpose as permute_dims;

/// `np.matrix_transpose(x)`: transposes the matrices in the last two axes.
///
/// # Errors
/// If the array has fewer than two dimensions.
#[track_caller]
pub fn matrix_transpose<'a>(x: impl IntoView<'a>) -> Result<ArrayView<'a>> {
    let x = x.into_view();
    if x.ndim() < 2 {
        return Err(Error::value(format!(
            "Input array must be at least 2-dimensional, but it is {}",
            x.ndim()
        )))?;
    }
    x.mt()
}

/// `np.swapaxes(a, axis1, axis2)`
///
/// # Errors
/// If there are no such axes.
#[track_caller]
pub fn swapaxes<'a>(
    a: impl IntoView<'a>,
    axis1: impl Integer,
    axis2: impl Integer,
) -> Result<ArrayView<'a>> {
    a.into_view().swapaxes(axis1, axis2)
}

/// `np.moveaxis(a, source, destination)`: moves axes to other places. The others stay in their
/// order.
///
/// ```
/// # use rustynumpy as np;
/// let images = np::zeros((10, 3, 32, 64), ())?;
/// assert_eq!(np::moveaxis(&images, 1, -1)?.shape(), [10, 32, 64, 3]);
/// assert_eq!(np::moveaxis(&images, (0, 1), (-1, -2))?.shape(), [32, 64, 3, 10]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there are no such axes, or the numbers of old and new places differ.
#[track_caller]
pub fn moveaxis<'a>(
    a: impl IntoView<'a>,
    source: impl IntoShape,
    destination: impl IntoShape,
) -> Result<ArrayView<'a>> {
    let (source, destination) = (source.into_shape().0, destination.into_shape().0);
    Ok(moved(&a.into_view(), &source, &destination)?)
}

fn moved<'a>(
    a: &ArrayView<'a>,
    source: &[isize],
    destination: &[isize],
) -> engine::Result<ArrayView<'a>> {
    let source = distinct_axes(source, a.ndim(), Some("source"))?;
    let destination = distinct_axes(destination, a.ndim(), Some("destination"))?;
    if source.len() != destination.len() {
        return Err(Error::value(
            "`source` and `destination` arguments must have the same number of elements",
        ));
    }
    let mut order: Dims = (0..a.ndim())
        .filter(|axis| !source.contains(axis))
        .map(|axis| axis as isize)
        .collect();
    let mut moves: Vec<(usize, usize)> = destination.into_iter().zip(source).collect();
    moves.sort_unstable();
    for (to, from) in moves {
        order.insert(to, from as isize);
    }
    calls::transpose(a, Some(&order))
}

/// `np.squeeze(a, axis)`: without the axes of length 1, or without the given ones.
///
/// # Errors
/// If one of the given axes has another length than 1.
#[track_caller]
pub fn squeeze<'a>(a: impl IntoView<'a>, axis: impl IntoAxes) -> Result<ArrayView<'a>> {
    a.into_view().squeeze(axis)
}

/// `np.expand_dims(a, axis)`: with new axes of length 1 at these places of the result.
///
/// ```
/// # use rustynumpy as np;
/// let x = np::array([1, 2]);
/// assert_eq!(np::expand_dims(&x, 0)?, [[1, 2]]);
/// assert_eq!(np::expand_dims(&x, (0, -1))?.shape(), [1, 2, 1]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If a place is out of bounds.
#[track_caller]
pub fn expand_dims<'a>(a: impl IntoView<'a>, axis: impl IntoShape) -> Result<ArrayView<'a>> {
    let (a, axes) = (a.into_view(), axis.into_shape().0);
    let ndim = a.ndim() + axes.len();
    let axes = distinct_axes(&axes, ndim, None)?;
    let mut lengths = a.shape().iter().map(|&n| n as isize);
    let shape: Dims = (0..ndim)
        .map(|axis| match axes.contains(&axis) {
            true => 1,
            false => lengths.next().expect("there is one for each of the others"),
        })
        .collect();
    Ok(a.reshaped(&shape)?)
}

/// `np.ravel(a, order)`: all elements in one dimension. This only copies them if they are not in
/// this order in memory.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 2], [3, 4]]);
/// assert_eq!(np::ravel(&a, ())?, [1, 2, 3, 4]);
/// assert_eq!(np::ravel(&a, np::Order::F)?, [1, 3, 2, 4]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory for a copy.
#[track_caller]
pub fn ravel<'a>(a: impl IntoView<'a>, order: impl Into<Order>) -> Result<ArrayView<'a>> {
    Ok(calls::ravel(&a.into_view(), order.into().engine())?)
}

/// `np.atleast_1d(a)`: a number becomes an array with one element. Others stay as they are.
pub fn atleast_1d<'a>(a: impl IntoView<'a>) -> ArrayView<'a> {
    let a = a.into_view();
    match a.shape() {
        [] => with_shape(&a, &[1]),
        _ => a,
    }
}

/// `np.atleast_2d(a)`: an array with one dimension becomes a row. Arrays with more dimensions stay
/// as they are.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::atleast_2d([1, 2]).shape(), [1, 2]);
/// assert_eq!(np::atleast_2d(5).shape(), [1, 1]);
/// # Ok::<(), np::Error>(())
/// ```
pub fn atleast_2d<'a>(a: impl IntoView<'a>) -> ArrayView<'a> {
    let a = a.into_view();
    match *dims_of(a.shape()) {
        [] => with_shape(&a, &[1, 1]),
        [n] => with_shape(&a, &[1, n]),
        _ => a,
    }
}

/// `np.atleast_3d(a)`: the shape `(n,)` becomes `(1, n, 1)`, and `(m, n)` becomes `(m, n, 1)`.
pub fn atleast_3d<'a>(a: impl IntoView<'a>) -> ArrayView<'a> {
    let a = a.into_view();
    match *dims_of(a.shape()) {
        [] => with_shape(&a, &[1, 1, 1]),
        [n] => with_shape(&a, &[1, n, 1]),
        [m, n] => with_shape(&a, &[m, n, 1]),
        _ => a,
    }
}

/// Adds axes of length 1.
fn with_shape<'a>(a: &ArrayView<'a>, shape: &[isize]) -> ArrayView<'a> {
    a.reshaped(shape)
        .expect("the number of elements is the same")
}

/// `np.flip(m, axis)`: the elements in reverse order, along the given axes or all of them (`()`).
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 2], [3, 4]]);
/// assert_eq!(np::flip(&a, ())?, [[4, 3], [2, 1]]);
/// assert_eq!(np::flip(&a, 0)?, [[3, 4], [1, 2]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such axis.
#[track_caller]
pub fn flip<'a>(m: impl IntoView<'a>, axis: impl IntoAxes) -> Result<ArrayView<'a>> {
    let (m, axes) = (m.into_view(), axis.into_axes());
    let axes = match axes.list() {
        Some(axes) => distinct_axes(axes, m.ndim(), None)?,
        None => (0..m.ndim()).collect(),
    };
    let mut index = vec![Item::from(..); m.ndim()];
    for axis in axes {
        index[axis] = Slice::new((), (), -1).into();
    }
    m.get(index)
}

/// `np.roll(a, shift, axis)`: shifts the elements along an axis. Those that are pushed out come in
/// at the other end. Without an axis (`()`), the array is flattened for that.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::roll([1, 2, 3, 4], 1, ())?, [4, 1, 2, 3]);
/// assert_eq!(np::roll([[1, 2], [3, 4], [5, 6]], -1, 0)?, [[3, 4], [5, 6], [1, 2]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// There may be several axes, each with its own shift.
///
/// # Errors
/// If there is no such axis, or the numbers of shifts and axes do not fit together.
#[track_caller]
pub fn roll(a: impl ArrayLike, shift: impl IntoShape, axis: impl IntoAxes) -> Result<Array> {
    let (a, shift, axes) = (a.asarray(), shift.into_shape().0, axis.into_axes());
    Ok(match axes.list() {
        Some(axes) => rolled(&a, &shift, axes)?,
        None => {
            let flat = rolled(&calls::ravel(&a, engine::Order::C)?, &shift, &[0])?;
            flat.reshaped(&a.raw().shape)?.into_owned()
        }
    })
}

fn rolled(a: &ArrayView<'_>, shift: &[isize], axes: &[isize]) -> engine::Result<Array> {
    let mut shifts = vec![0isize; a.ndim()];
    let axes: Vec<usize> = axes
        .iter()
        .map(|&axis| normalize_axis(axis, a.ndim()))
        .collect::<engine::Result<_>>()?;
    let n = match (shift.len(), axes.len()) {
        (m, n) if m == n || m == 1 => n,
        (m, 1) => m,
        (m, n) => {
            return Err(Error::value(format!(
                "shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is \
                 between arg 0 with shape ({m},) and arg 1 with shape ({n},)."
            )));
        }
    };
    for i in 0..n {
        let axis = axes[i % axes.len()];
        let len = (a.shape()[axis] as isize).max(1);
        let shift = shift[i % shift.len()].rem_euclid(len);
        shifts[axis] = (shifts[axis] + shift) % len;
    }
    let mut result = a.zeroed_like()?;
    copy_rolled(a, &mut *result.elements_mut()?, &shifts)?;
    Ok(result)
}

/// Along each axis, the last elements go to the front, and the others behind them.
fn copy_rolled(
    from: &ArrayView<'_>,
    to: &mut Elements<'_>,
    shifts: &[isize],
) -> engine::Result<()> {
    let Some(axis) = shifts.iter().position(|&shift| shift != 0) else {
        return calls::assign(to, &Operand::Borrowed(from));
    };
    let mut others = shifts.to_vec();
    let shift = std::mem::take(&mut others[axis]);
    for (source, target) in [
        (Slice::from(..-shift), Slice::from(shift..)),
        (Slice::from(-shift..), Slice::from(..shift)),
    ] {
        let from = calls::get(from, &along(axis, source))?;
        copy_rolled(&from, &mut *to.slice_mut(along(axis, target))?, &others)?;
    }
    Ok(())
}

/// `np.repeat(a, repeats, axis)`: repeats each element, or each part along an axis. Without an
/// axis (`()`), the array is flattened first.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::repeat([1, 2], 3, ())?, [1, 1, 1, 2, 2, 2]);
/// assert_eq!(np::repeat([[1, 2], [3, 4]], [2, 1], 0)?, [[1, 2], [1, 2], [3, 4]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// [`np::tile`](tile) repeats the whole array.
///
/// # Errors
/// If there is no such axis, or `repeats` is neither one number nor one for each part.
#[track_caller]
pub fn repeat(a: impl ArrayLike, repeats: impl ArrayLike, axis: impl IntoAxes) -> Result<Array> {
    let axis = axis.into_axes().one(None)?;
    Ok(calls::repeat(&a.asarray(), &repeats.asarray(), axis)?)
}

/// `np.tile(A, reps)`: repeats the whole array, along each axis as often as `reps` says.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::tile([1, 2], 2)?, [1, 2, 1, 2]);
/// assert_eq!(np::tile([1, 2], (2, 2))?, [[1, 2, 1, 2], [1, 2, 1, 2]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If a number is negative, or there is not enough memory.
#[allow(non_snake_case)]
#[track_caller]
pub fn tile(A: impl ArrayLike, reps: impl IntoShape) -> Result<Array> {
    let (a, mut reps) = (A.asarray(), reps.into_shape().0);
    let mut shape = dims_of(a.shape());
    while shape.len() < reps.len() {
        shape.insert(0, 1);
    }
    while reps.len() < shape.len() {
        reps.insert(0, 1);
    }
    let mut n = a.size() as isize;
    let mut tiled = a.duplicate()?;
    let result: Dims = shape
        .iter()
        .zip(&reps)
        .map(|(&n, &rep)| n.saturating_mul(rep))
        .collect();
    if n > 0 {
        for (&len, &rep) in shape.iter().zip(&reps) {
            if rep != 1 {
                tiled = repeat(tiled.reshaped(&[-1, n])?, rep, 0)?;
            }
            n /= len;
        }
    }
    Ok(tiled.reshaped(&result)?.into_owned())
}

/// `np.broadcast_arrays(*args)`: repeats all arrays so that they have the same shape, as
/// operators do it.
///
/// ```
/// # use rustynumpy as np;
/// let [x, y] = np::broadcast_arrays(([1, 2], [[3], [4]]))?.unpack()?;
/// assert_eq!(x, [[1, 2], [1, 2]]);
/// assert_eq!(y, [[3, 3], [4, 4]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the shapes do not fit together.
#[track_caller]
pub fn broadcast_arrays(arrays: impl ArrayList) -> Result<Arrays> {
    let arrays = arrays.views();
    let shape = calls::broadcast_shape(&arrays.iter().collect::<Vec<_>>())?;
    let arrays = arrays
        .iter()
        .map(|array| calls::broadcast_to(array, &shape));
    let arrays: Vec<ArrayView<'_>> = arrays.collect::<engine::Result<_>>()?;
    Ok(Arrays(
        arrays.into_iter().map(ArrayView::into_owned).collect(),
    ))
}

/// # Joining and repeating
impl ArrayView<'_> {
    /// `a.repeat(repeats, axis)`, see [`np::repeat`](crate::repeat).
    #[track_caller]
    pub fn repeat(&self, repeats: impl ArrayLike, axis: impl IntoAxes) -> Result<Array> {
        repeat(self, repeats, axis)
    }
}

//! `apply_along_axis`, `apply_over_axes` (`lib/_shape_base_impl.py`) and `vectorize`
//! (`lib/_function_base_impl.py`).

mod signature;
mod vectorize;

pub use vectorize::{Excluded, Kwargs, Otypes, Vectorize, VectorizeOpts};

use rustynumpy_core::args::{Axis, normalize_axis_index};
use rustynumpy_core::array::{expand_dims, ndindex};
use rustynumpy_core::create::{IntoArray, LikeOpts, asanyarray, asarray, zeros_like_with};
use rustynumpy_core::{Index, NdArray, Result, bail};

/// Call a function with every one-dimensional slice along an axis:
/// `np.apply_along_axis(func, axis, arr)`. The axes of its result replace the axis.
///
/// The first result determines dtype and shape for all of them.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_lib::apply::apply_along_axis;
/// let a = array([[1i64, 2, 3], [4, 5, 6]])?;
/// let sums = apply_along_axis(|row| row.sum(None), 1, &a)?;
/// assert_eq!(sums.to_vec::<i64>()?, [6, 15]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn apply_along_axis<R: IntoArray>(
    mut func: impl FnMut(&NdArray) -> Result<R>,
    axis: isize,
    arr: impl IntoArray,
) -> Result<NdArray> {
    let arr = asanyarray(arr)?;
    let axis = normalize_axis_index(axis, arr.ndim(), None)?;
    let lanes = rustynumpy_core::array::moveaxis(&arr, axis, -1)?;
    let outer = &lanes.shape()[..arr.ndim() - 1];
    let mut positions = ndindex(outer).map(|p| {
        let mut index: Vec<Index> = p.iter().map(|&i| Index::Int(i as isize)).collect();
        index.push(Index::Ellipsis);
        index
    });
    let Some(first) = positions.next() else {
        bail!(Value, "Cannot apply_along_axis when any iteration dimensions are 0");
    };
    let result = asanyarray(func(&lanes.index(&first)?)?)?;
    let shape = [outer, result.shape()].concat();
    let buffer = zeros_like_with(&result, &LikeOpts { shape: Some(shape), ..Default::default() })?;
    buffer.set_index(&first, &result)?;
    for position in positions {
        buffer.set_index(&position, asanyarray(func(&lanes.index(&position)?)?)?)?;
    }
    let (total, own) = (buffer.ndim(), result.ndim());
    let order: Vec<isize> =
        (0..axis).chain(total - own..total).chain(axis..total - own).map(|i| i as isize).collect();
    buffer.transpose(order)
}

/// Call a function such as [`NdArray::sum`] for one axis after the other:
/// `np.apply_over_axes(func, a, axes)`.
///
/// `func` gets the array and the axis, and returns an array with as many dimensions or
/// one less, in which case the axis is inserted again.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_lib::apply::apply_over_axes;
/// let a = array([[1i64, 2, 3], [4, 5, 6]])?;
/// let total = apply_over_axes(|a, axis| a.sum(axis), &a, [0, 1])?;
/// assert_eq!(total.shape(), [1, 1]);
/// assert_eq!(total.to_vec::<i64>()?, [21]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn apply_over_axes(
    mut func: impl FnMut(&NdArray, isize) -> Result<NdArray>,
    a: impl IntoArray,
    axes: impl Into<Axis>,
) -> Result<NdArray> {
    let mut val = asarray(a)?;
    let ndim = val.ndim() as isize;
    let axes = match axes.into() {
        Axis::One(axis) => vec![axis],
        Axis::Many(axes) => axes.to_vec(),
        Axis::None => {
            bail!(Type, "'<' not supported between instances of 'NoneType' and 'int'")
        }
    };
    for axis in axes {
        let axis = if axis < 0 { ndim.saturating_add(axis) } else { axis };
        let mut result = func(&val, axis)?;
        if result.ndim() != val.ndim() {
            result = expand_dims(&result, axis)?;
            if result.ndim() != val.ndim() {
                bail!(Value, "function is not returning an array of the correct shape");
            }
        }
        val = result;
    }
    Ok(val)
}

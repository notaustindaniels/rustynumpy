//! Functions about shapes, and joining of arrays (`concatenate`, `resize`, `diff` and their
//! neighbours in `ma/core.py`).

use rustynumpy_core::args::{IntoNewShape, NewShape, normalize_axis_index};
use rustynumpy_core::create::{self, IntoArray, Nested};
use rustynumpy_core::index::funcs::DiagonalOpts;
use rustynumpy_core::ufunc::UFunc;
use rustynumpy_core::{Axis, Index, NdArray, Order, Result, Slice, bail, err, manip, ufuncs};

use super::args::{data_of, masked_of};
use super::creation::MaWrapOpts;
use super::wrap::apply;
use crate::array::MaCountOpts;
use crate::masks::{Mask, getmaskarray};
use crate::{MaArg, MaskedArray, MaskedValue};

/// Join arrays along an axis: `np.ma.concatenate(arrays, axis)`. `None` flattens them first. The
/// result is masked where the arrays are.
///
/// ```
/// use rustynumpy_ma::{MaArg, MaskedArray};
/// use rustynumpy_ma::functions::concatenate;
/// let x = MaskedArray::with_mask([1, 2], [false, true])?;
/// let y = concatenate([MaArg::from(x), [3, 4].into()], 0)?;
/// assert_eq!(y.filled(-1)?.to_vec::<i64>()?, [1, -1, 3, 4]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn concatenate<T: Into<MaArg>>(
    arrays: impl IntoIterator<Item = T>,
    axis: impl Into<Axis>,
) -> Result<MaskedArray> {
    let (arrays, axis) = (arrays.into_iter().map(Into::into).collect::<Vec<MaArg>>(), axis.into());
    let data = arrays.iter().map(data_of).collect::<Result<Vec<_>>>()?;
    let mut out = MaskedArray::from_ndarray(create::concatenate(&data, axis.clone())?)?;
    if arrays.iter().any(|a| !a.mask().is_nomask()) {
        let masks = arrays.iter().map(getmaskarray).collect::<Result<Vec<_>>>()?;
        let mask = create::concatenate(&masks, axis)?.reshape(out.shape())?;
        out.set_raw_mask(Mask::Array(mask).shrunk()?);
    }
    Ok(out)
}

/// `b` after `a`: [`concatenate`] with two arrays.
pub fn append(
    a: impl Into<MaArg>,
    b: impl Into<MaArg>,
    axis: impl Into<Axis>,
) -> Result<MaskedArray> {
    concatenate([a.into(), b.into()], axis)
}

/// An array of any shape whose elements are those of `x`, over and over again:
/// `np.ma.resize(x, new_shape)`.
pub fn resize(x: impl Into<MaArg>, new_shape: impl IntoNewShape) -> Result<MaskedArray> {
    let (x, shape): (MaArg, NewShape) = (x.into(), new_shape.into_new_shape());
    let data = data_of(&x)?;
    let result = create::resize(&data, &shape[..])?;
    let mask = x.mask().map(|m| create::resize(m, &shape[..]))?;
    let mut out = match x.as_masked_array() {
        // Without elements, NumPy takes another way.
        Some(x) if result.size() == 0 || data.size() == 0 => MaskedArray::finalize(result, &x)?,
        _ => MaskedArray::from_ndarray(result)?,
    };
    if out.ndim() > 0 {
        out.set_raw_mask(mask);
    }
    Ok(out)
}

/// Take the diagonal of a matrix, or make a matrix with the elements of a vector on its diagonal:
/// `np.ma.diag(v, k)`. `k` counts the diagonals, upwards from the main one.
pub fn diag(v: impl Into<MaArg>, k: isize) -> Result<MaskedArray> {
    let v = v.into();
    let data = manip::diag(&data_of(&v)?, k)?;
    let Some(v) = v.as_masked_array() else { return MaskedArray::from_ndarray(data) };
    let mask = v.mask().map(|m| manip::diag(m, k))?;
    if v.ndim() == 2 {
        return MaskedArray::wrap(data, mask, &v);
    }
    let mut out = MaskedArray::from_ndarray(data)?;
    if !mask.is_nomask() {
        out.set_raw_mask(mask);
    }
    Ok(out)
}

/// Call a method for masked arrays and for plain ones, which stay plain. Lists become masked
/// arrays.
fn either(
    a: MaArg,
    masked: impl FnOnce(&MaskedArray) -> Result<MaskedArray>,
    plain: impl FnOnce(&NdArray) -> Result<NdArray>,
) -> Result<MaskedValue> {
    if let Some(a) = a.as_masked_array() {
        return Ok(masked(&a)?.into());
    }
    let result = plain(&data_of(&a)?)?;
    Ok(match a {
        MaArg::Nested(Nested::Array(_) | Nested::Scalars(_)) => MaskedValue::Value(result),
        _ => MaskedArray::from_ndarray(result)?.into(),
    })
}

/// A view with the axes in another order: see [`MaskedArray::transpose`]. Plain arrays stay
/// plain.
pub fn transpose(a: impl Into<MaArg>, axes: impl Into<Axis>) -> Result<MaskedValue> {
    let axes = axes.into();
    either(a.into(), |a| a.transpose(axes.clone()), |a| a.transpose(axes.clone()))
}

/// The array with another shape: see [`MaskedArray::reshape`]. Plain arrays stay plain.
pub fn reshape(a: impl Into<MaArg>, new_shape: impl IntoNewShape) -> Result<MaskedValue> {
    reshape_order(a, new_shape, Order::C)
}
/// `np.ma.reshape(a, new_shape, order)`
pub fn reshape_order(
    a: impl Into<MaArg>,
    new_shape: impl IntoNewShape,
    order: Order,
) -> Result<MaskedValue> {
    let shape: NewShape = new_shape.into_new_shape();
    either(a.into(), |a| a.reshape_order(&shape[..], order), |a| a.reshape_order(&shape[..], order))
}

/// New axes of length 1 at the given positions of the result (`np.expand_dims`). Plain arrays
/// and lists give plain arrays.
pub fn expand_dims(a: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<MaskedValue> {
    use rustynumpy_core::array::expand_dims;
    let (a, axis) = (a.into(), axis.into());
    match a.as_masked_array() {
        Some(a) => Ok(a.map(|a| expand_dims(a, axis.clone()))?.into()),
        None => Ok(MaskedValue::Value(expand_dims(&data_of(&a)?, axis)?)),
    }
}

/// One axis with all elements: see [`MaskedArray::ravel`].
pub fn ravel(a: impl Into<MaArg>) -> Result<MaskedArray> {
    masked_of(a)?.ravel()
}
/// `np.ma.ravel(a, order)`
pub fn ravel_order(a: impl Into<MaArg>, order: Order) -> Result<MaskedArray> {
    masked_of(a)?.ravel_order(order)
}

/// Every element repeated: see [`MaskedArray::repeat`].
pub fn repeat(
    a: impl Into<MaArg>,
    repeats: impl IntoArray,
    axis: impl Into<Axis>,
) -> Result<MaskedArray> {
    masked_of(a)?.repeat(repeats, axis)
}

/// A view with two axes exchanged.
pub fn swapaxes(a: impl Into<MaArg>, axis1: isize, axis2: isize) -> Result<MaskedArray> {
    masked_of(a)?.swapaxes(axis1, axis2)
}

/// The main diagonal of the first two axes, as a view.
pub fn diagonal(a: impl Into<MaArg>) -> Result<MaskedArray> {
    masked_of(a)?.diagonal()
}
/// `np.ma.diagonal(a, offset, axis1, axis2)`
pub fn diagonal_with(a: impl Into<MaArg>, opts: &DiagonalOpts) -> Result<MaskedArray> {
    masked_of(a)?.diagonal_with(opts)
}

/// A view without axes of length 1: all, or the given ones (`np.ma.squeeze(a, axis)`).
pub fn squeeze(a: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<MaskedArray> {
    squeeze_with(a, axis, &MaWrapOpts::default())
}
/// `np.ma.squeeze(a, axis, fill_value=fill_value, hardmask=hard_mask)`
pub fn squeeze_with(
    a: impl Into<MaArg>,
    axis: impl Into<Axis>,
    opts: &MaWrapOpts,
) -> Result<MaskedArray> {
    let a = a.into();
    opts.apply(match a.as_masked_array() {
        Some(a) => a.squeeze(axis)?.view()?,
        None => MaskedArray::from_ndarray(data_of(&a)?.squeeze(axis)?)?,
    })
}

/// The number of elements that are not masked: see [`MaskedArray::count`].
pub fn count(a: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<NdArray> {
    masked_of(a)?.count(axis)
}
/// `np.ma.count(a, axis, keepdims)`
pub fn count_with(
    a: impl Into<MaArg>,
    axis: impl Into<Axis>,
    opts: &MaCountOpts,
) -> Result<NdArray> {
    masked_of(a)?.count_with(axis, opts)
}

/// The number of axes.
pub fn ndim(a: impl Into<MaArg>) -> Result<usize> {
    Ok(data_of(&a.into())?.ndim())
}
/// The lengths of all axes.
pub fn shape(a: impl Into<MaArg>) -> Result<Vec<usize>> {
    Ok(data_of(&a.into())?.shape().to_vec())
}
/// The number of elements, masked ones included: all, or those along the given axes.
pub fn size(a: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<usize> {
    let (a, axis) = (data_of(&a.into())?, axis.into());
    Ok(match axis {
        Axis::None => a.size(),
        axis => axis.resolve(a.ndim())?.iter().map(|&axis| a.shape()[axis]).product(),
    })
}

/// Keyword arguments of [`diff_with`].
#[derive(Clone, Debug, Default)]
pub struct MaDiffOpts {
    /// Values before those of the array. A single one is repeated along the other axes, and loses
    /// its mask, as in NumPy.
    pub prepend: Option<MaArg>,
    /// Values after those of the array.
    pub append: Option<MaArg>,
    #[doc(hidden)]
    pub __more: (),
}

/// Differences between neighbours along `axis`, `n` times: `np.ma.diff(a, n, axis)`. The defaults in
/// NumPy are 1 and -1. A difference is masked if one of its elements is. Boolean arrays tell where
/// neighbours differ.
///
/// ```
/// use rustynumpy_ma::MaskedArray;
/// use rustynumpy_ma::functions::diff;
/// let x = MaskedArray::with_mask([1, 2, 4, 7], [false, false, false, true])?;
/// assert_eq!(diff(&x, 1, -1)?.into_array()?.filled(0)?.to_vec::<i64>()?, [1, 2, 0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn diff(a: impl Into<MaArg>, n: isize, axis: isize) -> Result<MaskedValue> {
    diff_with(a, n, axis, &MaDiffOpts::default())
}
/// `np.ma.diff(a, n, axis, prepend, append)`
pub fn diff_with(
    a: impl Into<MaArg>,
    n: isize,
    axis: isize,
    opts: &MaDiffOpts,
) -> Result<MaskedValue> {
    let a = a.into();
    if n == 0 {
        return Ok(match a {
            MaArg::Masked => MaskedValue::Masked,
            MaArg::Array(a) => a.into(),
            a => MaskedValue::Value(data_of(&a)?),
        });
    }
    if n < 0 {
        bail!(Value, "order must be non-negative but got {n}");
    }
    let mut a = masked_of(a)?;
    let ndim = a.ndim();
    if ndim == 0 {
        bail!(Value, "diff requires input that is at least one dimensional");
    }
    let shape = a.shape().to_vec();
    let widened = |value: &MaArg| -> Result<MaArg> {
        let value = masked_of(value)?;
        if value.ndim() > 0 {
            return Ok(value.into());
        }
        let mut shape = shape.clone();
        let position = if axis < 0 { axis.wrapping_add(ndim as isize) } else { axis };
        let length = usize::try_from(position).ok().and_then(|i| shape.get_mut(i));
        *length.ok_or_else(|| err!(Index, "list assignment index out of range"))? = 1;
        Ok(value.data().broadcast_to(&shape)?.into())
    };
    let MaDiffOpts { prepend, append, __more: () } = opts;
    if prepend.is_some() || append.is_some() {
        let mut parts = Vec::new();
        parts.extend(prepend.as_ref().map(widened).transpose()?);
        parts.push((&a).into());
        parts.extend(append.as_ref().map(widened).transpose()?);
        a = concatenate(parts, axis)?;
    }
    let axis = normalize_axis_index(axis, a.ndim(), None)?;
    let op: &UFunc = if a.dtype().num().is_bool() { &ufuncs::NOT_EQUAL } else { &ufuncs::SUBTRACT };
    let part = |a: &MaskedArray, start: Option<isize>, stop: Option<isize>| -> Result<MaArg> {
        let mut index = vec![Index::from(..); axis];
        index.push(Index::Slice(Slice { start, stop, step: None }));
        Ok(a.index(&index)?.into())
    };
    for _ in 0..n {
        let steps = [part(&a, Some(1), None)?, part(&a, None, Some(-1))?];
        a = apply(op, &steps)?.into_array()?;
        // Nothing is left to change.
        if a.shape()[axis] == 0 {
            break;
        }
    }
    Ok(a.into())
}

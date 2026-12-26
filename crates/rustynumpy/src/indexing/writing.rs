//! Changing elements that an index or a mask selects.

use super::index_along_axis;
use crate::args::{
    Casting, ClipMode, IntoAxes, IntoIndex, Operand, Output, Value, options::options,
};
use crate::error::Result;
use crate::{Array, ArrayLike, Elements, calls, dims_of};
use rustynumpy_core::Error;
use rustynumpy_core::dims::normalize_axis;

/// `np.put(a, ind, v, mode)`: replaces the elements with these indices of the flattened array. If
/// there are fewer values than indices, they are used again from the start.
///
/// ```
/// # use rustynumpy as np;
/// let mut a = np::array([[1, 2, 3], [4, 5, 6]]);
/// np::put(&mut a, [0, -1], [10, 60], ())?;
/// assert_eq!(a, [[10, 2, 3], [4, 5, 60]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If an index is out of bounds, unless the mode allows that, or a value cannot be converted to the
/// dtype. Some of the elements may have changed then.
#[track_caller]
pub fn put(
    mut a: impl Output,
    ind: impl ArrayLike,
    mut v: impl Value,
    mode: impl Into<ClipMode>,
) -> Result<()> {
    let mut v = v.take_value();
    a.detach(&mut v)?;
    let mut elements = a.target(true)?;
    let v = v.adapt_list(&elements.dtype())?;
    let mode = mode.into().engine();
    Ok(calls::put(&mut elements, &ind.asarray(), &v, mode)?)
}

/// `np.putmask(a, mask, values)`: replaces the elements for which the mask is true. If the values
/// do not have the shape of the array, they are repeated.
///
/// ```
/// # use rustynumpy as np;
/// let mut a = np::array([1, 2, 3, 4]);
/// let mask = a.greater(2);
/// np::putmask(&mut a, &mask, [10, 20, 30, 40])?;
/// assert_eq!(a, [1, 2, 30, 40]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Each element gets the value at its own position, unlike with [`np::place`](place) and
/// [`a.set(&mask, values)`](Array::set).
///
/// # Errors
/// If the mask has another size, or a value cannot be converted to the dtype.
#[track_caller]
pub fn putmask(mut a: impl Output, mask: impl ArrayLike, mut values: impl Value) -> Result<()> {
    let mut values = values.take_value();
    a.detach(&mut values)?;
    let mut elements = a.target(true)?;
    let values = values.adapt_list(&elements.dtype())?;
    Ok(calls::putmask(&mut elements, &mask.asarray(), &values)?)
}

/// `np.place(arr, mask, vals)`: replaces the elements for which the mask is true by one value after
/// the other. If there are not enough of them, they are used again from the start.
///
/// ```
/// # use rustynumpy as np;
/// let mut a = np::array([1, 2, 3, 4]);
/// let mask = a.greater(1);
/// np::place(&mut a, &mask, [10, 20])?;
/// assert_eq!(a, [1, 10, 20, 10]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// [`np::extract`](crate::extract) is the opposite.
///
/// # Errors
/// If the mask has another size, there is no value, or one cannot be converted to the dtype.
#[track_caller]
pub fn place(mut arr: impl Output, mask: impl ArrayLike, mut vals: impl Value) -> Result<()> {
    let mut vals = vals.take_value();
    arr.detach(&mut vals)?;
    let mut elements = arr.target(true)?;
    let vals = vals.adapt_list(&elements.dtype())?;
    Ok(calls::place(&mut elements, &mask.asarray(), &vals)?)
}

/// `np.put_along_axis(arr, indices, values, axis)`: replaces other elements along the axis at each
/// place, as `argsort` and `argmax` with `keepdims` return their indices. `()` is the last axis, and
/// with `None` these are indices of the flattened array.
///
/// ```
/// # use rustynumpy as np;
/// let mut a = np::array([[10, 30, 20], [60, 40, 50]]);
/// let largest = a.argmax(np::axis(1).keepdims(true))?;
/// np::put_along_axis(&mut a, &largest, 99, 1)?;
/// assert_eq!(a, [[10, 99, 20], [99, 40, 50]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// [`np::take_along_axis`](crate::take_along_axis) is the opposite.
///
/// # Errors
/// If an index is out of bounds, or the arrays do not have the same number of dimensions.
#[track_caller]
pub fn put_along_axis(
    mut arr: impl Output,
    indices: impl ArrayLike,
    mut values: impl Value,
    axis: impl IntoAxes,
) -> Result<()> {
    let mut values = values.take_value();
    arr.detach(&mut values)?;
    let mut elements = arr.target(true)?;
    let indices = indices.asarray();
    if let Some(axis) = axis.into_axes().one(Some(-1))? {
        let axis = normalize_axis(axis, elements.ndim())?;
        let index = index_along_axis(elements.shape(), &indices, axis)?;
        return Ok(calls::set_index(
            &mut elements,
            &index.into_index(),
            &values,
        )?);
    }
    if indices.ndim() != 1 {
        return Err(Error::value(
            "when axis=None, `indices` must have a single dimension.",
        ))?;
    }
    let places = index_along_axis(&[elements.size()], &indices, 0)?;
    let values = match values {
        Operand::Number(_) => values,
        // `put` would use values again if there are too few.
        values => {
            let values = values.into_view();
            let shape = dims_of(indices.shape());
            let broadcast = calls::broadcast_to(&values, &shape).map_err(|_| {
                Error::value(format!(
                    "shape mismatch: value array of shape {} could not be broadcast to indexing \
                     result of shape {}",
                    calls::shape_text(&values),
                    calls::shape_text(&indices)
                ))
            });
            Operand::View(broadcast?)
        }
    };
    let mode = ClipMode::Raise.engine();
    Ok(calls::put(&mut elements, &places[0], &values, mode)?)
}

options! {
    /// Options of [`np::copyto`](crate::copyto). The casting can also be given directly.
    CopyTo from value(casting: Casting) {
        /// `casting=`: how the values may be converted.
        casting: value(Casting) = Casting::SameKind;
        /// `where=`: only copies the elements for which this is true.
        where_: array;
    }
}

/// `np.copyto(dst, src, casting, where)`: copies values into an array. They are broadcast to its
/// shape.
///
/// ```
/// # use rustynumpy as np;
/// let mut a = np::array([1.0, f64::NAN, 3.0]);
/// let is_missing = np::isnan(&a)?;
/// np::copyto(&mut a, 0, np::CopyTo::new().where_(&is_missing))?;
/// assert_eq!(a, [1.0, 0.0, 3.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Unlike [`a.assign(src)`](Array::assign), this refuses to convert floats to integers.
///
/// # Errors
/// If the shapes do not fit, or the values must not be converted.
#[track_caller]
pub fn copyto(mut dst: impl Output, mut src: impl Value, options: impl Into<CopyTo>) -> Result<()> {
    let options = options.into();
    let mut src = src.take_value();
    dst.detach(&mut src)?;
    // Without a mask, everything there is will be replaced.
    let keep = options.where_.is_some();
    let before = dst.before();
    let result = dst.target(keep).and_then(|mut elements| {
        let mask = options.where_.as_deref();
        calls::copy_to(&mut elements, &src, options.casting.engine(), mask)
    });
    if let (Err(_), Some(before)) = (&result, before) {
        dst.restore(before);
    }
    Ok(result?)
}

/// # Changing single elements
impl Array {
    /// `a.put(indices, values, mode)`, see [`np::put`](crate::put).
    #[track_caller]
    pub fn put(
        &mut self,
        indices: impl ArrayLike,
        values: impl Value,
        mode: impl Into<ClipMode>,
    ) -> Result<()> {
        put(self, indices, values, mode)
    }
}

impl Elements<'_> {
    /// `a.put(indices, values, mode)`, see [`np::put`](crate::put).
    #[track_caller]
    pub fn put(
        &mut self,
        indices: impl ArrayLike,
        values: impl Value,
        mode: impl Into<ClipMode>,
    ) -> Result<()> {
        put(self, indices, values, mode)
    }
}

//! Selecting elements, and writing them.

use super::{Argument, MaskedArray, MaskedArrayList, MaskedLike, MaskedValue, masks};
use crate::args::{ClipMode, IntoAxes, Number, Operand};
use crate::error::Result;
use crate::{Array, ArrayLike, Arrays, Diagonal, Take, calls};
use rustynumpy_core as engine;

// ---- Inside of the module

/// `np.ma.where(condition, x, y)`
pub fn select(
    condition: &Argument<'_>,
    x: &Argument<'_>,
    y: &Argument<'_>,
) -> engine::Result<MaskedArray> {
    let is_true = condition.filled(Some(&Operand::Borrowed(&crate::array(false))))?;
    let [(x_data, x_mask), (y_data, y_mask)] = with_same_dtype(x, y)?;
    let data = crate::where_(&is_true, &x_data, &y_data)?;
    if condition.mask().is_none() && x.mask().is_none() && y.mask().is_none() {
        return Ok(data.into());
    }
    let mask = crate::where_(is_true, x_mask, y_mask)?;
    let everything = masks::everything(&mask.dtype())?;
    let mask = crate::where_(condition.full_mask()?, everything, mask)?;
    Ok(MaskedArray::from_parts(data, masks::shrunk(mask)?))
}

/// The elements and masks of two arrays. If one of them is just a masked element, like
/// `np::ma::masked`, it gets the dtype of the other one.
fn with_same_dtype(x: &Argument<'_>, y: &Argument<'_>) -> engine::Result<[(Array, Array); 2]> {
    let parts =
        |a: &Argument<'_>| -> engine::Result<_> { Ok((a.data().to_owned(), a.full_mask()?)) };
    let masked_like = |other: &(Array, Array)| {
        let data = Array::zeroed(&[], &other.0.dtype())?;
        Ok::<_, engine::Error>((data, masks::everything(&other.1.dtype())?))
    };
    let (mut x_parts, mut y_parts) = (parts(x)?, parts(y)?);
    match (x.is_masked_element()?, y.is_masked_element()?) {
        (true, false) => x_parts = masked_like(&y_parts)?,
        (false, true) => y_parts = masked_like(&x_parts)?,
        _ => (),
    }
    Ok([x_parts, y_parts])
}

// ---- The functions of NumPy

/// `np.ma.where(condition, x, y)`: the elements of `x` where a condition is true, and those of `y`
/// where it is not. Where the condition is masked, so is the result.
///
/// ```
/// # use rustynumpy as np;
/// let x = np::ma::array([0.0, 1.0, 2.0], [false, true, false])?;
/// assert_eq!(np::ma::where_(x.greater(1), &x, -1.0)?, [Some(-1.0), None, Some(2.0)]);
/// assert_eq!(np::ma::where_([true, false], [1, 2], np::ma::masked)?, [Some(1), None]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// With only a condition, use [`nonzero`].
///
/// # Errors
/// If the shapes do not fit together, or the dtypes have nothing in common.
#[doc(alias = "where")]
#[track_caller]
pub fn where_(
    condition: impl MaskedValue,
    x: impl MaskedValue,
    y: impl MaskedValue,
) -> Result<MaskedArray> {
    Ok(select(
        &condition.masked_value(),
        &x.masked_value(),
        &y.masked_value(),
    )?)
}

/// `np.ma.choose(indices, choices, mode)`: takes each element from the array that an index says. It
/// is masked if the index is, or the element there.
///
/// ```
/// # use rustynumpy as np;
/// let choices = [[1, 1, 1], [2, 2, 2], [3, 3, 3]];
/// assert_eq!(np::ma::choose([2, 1, 0], choices, ())?, [3, 2, 1]);
/// assert_eq!(np::ma::choose([Some(2), None, Some(0)], choices, ())?, [Some(3), None, Some(1)]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If an index is out of bounds, or the shapes do not fit together.
#[track_caller]
pub fn choose(
    indices: impl MaskedLike,
    choices: impl MaskedArrayList,
    mode: impl Into<ClipMode>,
) -> Result<MaskedArray> {
    let (indices, choices) = (indices.argument(), choices.arguments());
    let mode = mode.into();
    let index = indices.filled(Some(&Operand::Number(Number::Int(0))))?;
    let mut data = Vec::with_capacity(choices.len());
    let mut mask = Vec::with_capacity(choices.len());
    for choice in &choices {
        if choice.is_masked_element()? {
            data.push(crate::array(true));
            mask.push(crate::array(true));
        } else {
            data.push(choice.filled(None)?);
            mask.push(
                choice
                    .mask()
                    .cloned()
                    .unwrap_or_else(|| crate::array(false)),
            );
        }
    }
    let data = crate::choose(&index, data, mode)?;
    let mask = crate::choose(index, mask, mode)?;
    let mask = masks::union(Some(mask), indices.mask().cloned())?;
    let mask = mask.map(masks::shrunk).transpose()?.flatten();
    Ok(MaskedArray::from_parts(data, mask))
}

/// `np.ma.take(a, indices, axis)`: see [`MaskedArray::take`].
///
/// # Errors
/// If an index is out of bounds, or there is no such axis.
#[track_caller]
pub fn take(
    a: impl MaskedLike,
    indices: impl MaskedLike,
    options: impl Into<Take>,
) -> Result<MaskedArray> {
    a.argument().into_masked_array().take(indices, options)
}

/// `np.ma.compress(condition, a, axis)`: see [`MaskedArray::compress`].
///
/// # Errors
/// If the condition does not have one dimension, is too long, or there is no such axis.
#[track_caller]
pub fn compress(
    condition: impl MaskedLike,
    a: impl MaskedLike,
    axis: impl IntoAxes,
) -> Result<MaskedArray> {
    a.argument().into_masked_array().compress(condition, axis)
}

/// `np.ma.nonzero(a)`: see [`MaskedArray::nonzero`].
///
/// # Errors
/// If the array has no dimensions.
#[track_caller]
pub fn nonzero(a: impl MaskedLike) -> Result<Arrays> {
    a.argument().into_masked_array().nonzero()
}

/// `np.ma.diagonal(a, offset, axis1, axis2)`: see [`MaskedArray::diagonal`].
///
/// # Errors
/// If the array has less than two dimensions, or the axes do not exist or are the same.
#[track_caller]
pub fn diagonal(a: impl MaskedLike, options: impl Into<Diagonal>) -> Result<MaskedArray> {
    a.argument().into_masked_array().diagonal(options)
}

/// `np.ma.put(a, indices, values, mode)`: see [`MaskedArray::put`].
///
/// # Errors
/// If an index is out of bounds.
#[track_caller]
pub fn put(
    a: &mut MaskedArray,
    indices: impl ArrayLike,
    values: impl MaskedValue,
    mode: impl Into<ClipMode>,
) -> Result<()> {
    a.put(indices, values, mode)
}

/// `np.ma.putmask(a, mask, values)`: changes the elements for which `mask` is true to those of
/// `values`, which are masked afterwards if they are there. Unlike [`np::putmask`], this
/// broadcasts the values.
///
/// ```
/// # use rustynumpy as np;
/// let mut m = np::ma::arange(4)?;
/// np::ma::putmask(&mut m, [true, true, false, false], [Some(10), None, Some(12), None])?;
/// assert_eq!(m, [Some(10), None, Some(2), Some(3)]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// [`np::putmask`]: https://numpy.org/doc/stable/reference/generated/numpy.putmask.html
///
/// # Errors
/// If the shapes do not fit, or the values cannot be converted.
#[track_caller]
pub fn putmask(a: &mut MaskedArray, mask: impl ArrayLike, values: impl MaskedValue) -> Result<()> {
    let (selected, values) = (mask.asarray(), values.masked_value());
    let casting = engine::Casting::SameKind;
    let copy_mask = |target: &mut Array| {
        let mask = Operand::Owned(values.full_mask()?.into());
        calls::copy_to(
            &mut *target.elements_mut()?,
            &mask,
            casting,
            Some(&selected),
        )
    };
    match a.known_mask().cloned() {
        None if values.mask().is_none() => (),
        Some(_) if a.hardmask() && values.mask().is_none() => (),
        Some(known) if a.hardmask() => {
            let mut mask = known.clone();
            copy_mask(&mut mask)?;
            a.replace_known_mask(Some(masks::either(&known, &mask)?));
        }
        _ => a.with_editable_mask(copy_mask)?,
    }
    let data = Operand::Borrowed(&values.data());
    let target = &mut *a.data_mut().elements_mut()?;
    Ok(calls::copy_to(target, &data, casting, Some(&selected))?)
}

// ---- The methods

impl MaskedArray {
    /// `m.take(indices, axis)`: elements at some indices, or parts along an axis. Without an axis,
    /// the array is flattened. An element is masked if its index is.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([4, 3, 5, 7], [false, false, true, false])?;
    /// assert_eq!(m.take([0, 1, 2], ())?, [Some(4), Some(3), None]);
    /// assert_eq!(m.take([Some(0), None], ())?, [Some(4), None]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If an index is out of bounds, or there is no such axis.
    #[track_caller]
    pub fn take(&self, indices: impl MaskedLike, options: impl Into<Take>) -> Result<MaskedArray> {
        let (indices, options) = (indices.argument(), options.into());
        let positions = indices.filled(Some(&Operand::Number(Number::Int(0))))?;
        let taken = self.both(|array| Ok(array.take(&positions, options.clone())?))?;
        let Some(mask) = indices.mask() else {
            return Ok(MaskedArray::from_parts(
                taken.data().clone(),
                taken.known_mask().cloned(),
            ));
        };
        // A masked index counts for all elements that it selects.
        let axis = match options.axis.one(None)? {
            Some(axis) => engine::dims::normalize_axis(axis, self.ndim())?,
            None => 0,
        };
        let mut shape = mask.raw().shape.clone();
        shape.resize(taken.ndim() - axis, 1);
        let mask = mask.reshaped(&shape)?;
        let mask = calls::broadcast_to(&mask, &taken.data().raw().shape)?;
        let mask = masks::converted(&mask, &masks::dtype_for(&self.dtype())?)?;
        let mask = masks::union(Some(mask), taken.known_mask().cloned())?;
        Ok(MaskedArray::from_parts(taken.data().clone(), mask))
    }

    /// `m.compress(condition, axis)`: the elements, or the parts along an axis, for which a condition
    /// is true. Where the condition is masked, its data count.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([1, 2, 3, 4], [false, true, false, true])?;
    /// assert_eq!(m.compress([true, true, false], ())?, [Some(1), None]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// The elements that are not masked are [`compressed`](Self::compressed).
    ///
    /// # Errors
    /// If the condition does not have one dimension, is too long, or there is no such axis.
    #[track_caller]
    pub fn compress(&self, condition: impl MaskedLike, axis: impl IntoAxes) -> Result<MaskedArray> {
        let condition = condition.argument();
        let axis = axis.into_axes();
        let selected = condition.data();
        Ok(self.both(|array| Ok(array.compress(&selected, axis.clone())?))?)
    }

    /// `m.nonzero()`: the indices of the elements that are neither 0 nor masked.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([0, 1, 2], [false, false, true])?;
    /// assert_eq!(m.nonzero()?[0], [1]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the array has no dimensions.
    #[track_caller]
    pub fn nonzero(&self) -> Result<Arrays> {
        self.filled(0)?.nonzero()
    }

    /// `m.diagonal(offset, axis1, axis2)`: see [`np::diagonal`](crate::diagonal).
    ///
    /// # Errors
    /// If the array has less than two dimensions, or the axes do not exist or are the same.
    #[track_caller]
    pub fn diagonal(&self, options: impl Into<Diagonal>) -> Result<MaskedArray> {
        let options = options.into();
        Ok(self.both(|array| Ok(array.diagonal(options.clone())?.into_owned()))?)
    }

    /// `m.put(indices, values, mode)`: changes elements of the flattened array. They are masked if the
    /// value is.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut m = np::ma::array([1, 2, 3], [false, true, false])?;
    /// m.put([0, 1], [Some(10), Some(20)], ())?;
    /// assert_eq!(m, [10, 20, 3]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// If there are less values than indices, they are repeated. If the mask is
    /// [hard](Self::harden_mask), masked elements stay as they are.
    ///
    /// # Errors
    /// If an index is out of bounds.
    #[track_caller]
    pub fn put(
        &mut self,
        indices: impl ArrayLike,
        values: impl MaskedValue,
        mode: impl Into<ClipMode>,
    ) -> Result<()> {
        let mode = mode.into().engine();
        let (mut indices, values) = (
            indices.asarray().ravel()?.into_owned(),
            values.masked_value(),
        );
        let (mut data, mut mask) = (values.data().to_owned(), values.mask().cloned());
        if let Some(known) = self.known_mask()
            && self.hardmask()
        {
            let count = crate::arange(indices.size())?;
            let fitting = |array: Array| -> engine::Result<Array> {
                let flat = array.ravel()?;
                Ok(flat.take(crate::remainder(&count, flat.size())?, ())?)
            };
            let is_free = masks::of_records(known)?;
            let is_free = crate::logical_not(calls::take(&is_free, &indices, None, mode)?)?;
            data = fitting(data)?.get(&is_free)?.into_owned();
            mask = match mask {
                Some(mask) => Some(fitting(mask)?.get(&is_free)?.into_owned()),
                None => None,
            };
            indices = indices.get(&is_free)?.into_owned();
        }
        let target = &mut *self.data_mut().elements_mut()?;
        calls::put(target, &indices, &Operand::Borrowed(&data), mode)?;
        if self.known_mask().is_none() && mask.is_none() {
            return Ok(());
        }
        let mask = match mask {
            Some(mask) => mask,
            None => masks::nothing(&[1], &self.dtype())?,
        };
        let mask = Operand::Borrowed(&mask);
        self.with_editable_mask(|known| {
            calls::put(&mut *known.elements_mut()?, &indices, &mask, mode)
        })?;
        self.shrink_mask()
    }
}

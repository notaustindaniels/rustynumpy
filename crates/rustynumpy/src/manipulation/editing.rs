//! Arrays with more or fewer elements.

use super::{joining::with_ndim, moved};
use crate::args::{
    Index, IntoAxes, IntoIndex, IntoShape, IntoView, Item, Operand, Slice, Value, along,
    distinct_axes, options::options,
};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, calls, dims_of};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::dims::normalize_axis;

/// `np.insert(arr, obj, values, axis)`: a new array with values before the given index, or before
/// each of several indices. Without an axis (`()`), the array is flattened.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::insert([10, 20, 30], 1, 15, ())?, [10, 15, 20, 30]);
/// assert_eq!(np::insert([10, 20, 30], [0, 3], [5, 35], ())?, [5, 10, 20, 30, 35]);
/// let a = np::array([[1, 2], [3, 4]]);
/// assert_eq!(np::insert(&a, 1, [8, 9], 0)?, [[1, 2], [8, 9], [3, 4]]);
/// assert_eq!(np::insert(&a, 1, 0, 1)?, [[1, 0, 2], [3, 0, 4]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// `obj` can be an integer, a list or array of integers, a range, or a mask. All indices are those
/// of the array as it was. The values are converted to its dtype.
///
/// # Errors
/// If an index is out of bounds, there is no such axis, or the values do not fit.
#[track_caller]
pub fn insert<'i>(
    arr: impl ArrayLike,
    obj: impl IntoIndex<'i>,
    values: impl Value,
    axis: impl IntoAxes,
) -> Result<Array> {
    let (arr, axis) = along_axis(arr.asarray(), axis.into_axes().one(None)?)?;
    let len = arr.shape()[axis] as isize;
    let indices = match place(obj.into_index())? {
        Item::Array(mask) if mask.dtype() == crate::bool_ => match mask.ndim() {
            1 => crate::flatnonzero(mask)?.0,
            _ => Err(Error::value(
                "boolean array argument obj to insert must be one dimensional",
            ))?,
        },
        Item::Array(indices) if indices.ndim() > 1 => Err(Error::value(
            "index array argument obj to insert must be one dimensional or scalar",
        ))?,
        Item::Array(indices) => indices,
        Item::Integer(index) => crate::array(index).0,
        item => crate::arange(len)?.get([item])?,
    };
    let values = values.value().adapt_list(&arr.dtype())?;
    match indices.size() {
        1 => Ok(insert_at(&arr, &indices, &values, axis)?),
        _ => Ok(insert_at_each(&arr, &indices, &values, axis)?),
    }
}

/// Inserts one or more values at a single place.
fn insert_at(
    arr: &ArrayView<'_>,
    index: &ArrayView<'_>,
    values: &Operand<'_>,
    axis: usize,
) -> engine::Result<Array> {
    let mut start: isize = index.only_item()?;
    let len = arr.shape()[axis] as isize;
    if start < -len || start > len {
        return Err(Error::index(format!(
            "index {index} is out of bounds for axis {axis} with size {len}"
        )));
    }
    if start < 0 {
        start += len;
    }
    let shape = match values {
        Operand::Number(_) => &[][..],
        Operand::Borrowed(array) => array.shape(),
        Operand::Owned(array) | Operand::View(array) => array.shape(),
    };
    let mut converted = Array::zeroed(&dims_of(shape), &arr.dtype())?;
    calls::assign(&mut *converted.elements_mut()?, values)?;
    let mut values = with_ndim(&converted, arr.ndim())?;
    if index.ndim() == 0 {
        // `a[:, 0] = values` and `a[:, [0]] = values` broadcast in different ways. The values are
        // for the first one, but what follows is the second one.
        values = moved(&values, &[0], &[axis as isize])?;
    }
    let count = values.shape()[axis] as isize;
    let mut shape = dims_of(arr.shape());
    shape[axis] += count;
    let mut new = Array::zeroed(&shape, &arr.dtype())?;
    let end = start + count;
    let before = calls::get(arr, &along(axis, ..start))?;
    let after = calls::get(arr, &along(axis, start..))?;
    new.slice_mut(along(axis, ..start))?.assign(before)?;
    new.slice_mut(along(axis, start..end))?.assign(values)?;
    new.slice_mut(along(axis, end..))?.assign(after)?;
    Ok(new)
}

/// Inserts one value at each of the places.
fn insert_at_each(
    arr: &ArrayView<'_>,
    indices: &ArrayView<'_>,
    values: &Operand<'_>,
    axis: usize,
) -> engine::Result<Array> {
    if !indices.dtype().kind().is_integer() {
        return Err(Error::index(
            "arrays used as indices must be of integer (or boolean) type",
        ));
    }
    let len = arr.shape()[axis] as isize;
    let mut indices: Vec<isize> = indices
        .iter::<isize>()?
        .map(|index| if index < 0 { index + len } else { index })
        .collect();
    // Each value moves those behind it by one place.
    let mut order: Vec<usize> = (0..indices.len()).collect();
    order.sort_by_key(|&i| indices[i]);
    for (shift, i) in (0..).zip(order) {
        indices[i] += shift;
    }
    let mut shape = dims_of(arr.shape());
    shape[axis] += indices.len() as isize;
    let mut is_old = crate::ones(shape[axis], crate::bool_)?;
    is_old.set(&indices, false)?;
    let mut new = Array::zeroed(&shape, &arr.dtype())?;
    let mut elements = new.elements_mut()?;
    calls::set_index(&mut elements, &along(axis, &indices), values)?;
    calls::set_index(&mut elements, &along(axis, &is_old), &arr.operand())?;
    Ok(new)
}

/// `np.delete(arr, obj, axis)`: a new array without the parts at the given index, or at each of
/// several indices. Without an axis (`()`), the array is flattened.
///
/// ```
/// # use rustynumpy as np;
/// use rustynumpy::s;
/// assert_eq!(np::delete([10, 20, 30], 1, ())?, [10, 30]);
/// assert_eq!(np::delete([10, 20, 30, 40], s![::2], ())?, [20, 40]);
/// let a = np::array([[1, 2, 3], [4, 5, 6]]);
/// assert_eq!(np::delete(&a, [0, -1], 1)?, [[2], [5]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// `obj` can be an integer, a list or array of integers, a range, or a mask of what to delete.
///
/// # Errors
/// If an index is out of bounds, there is no such axis, or a mask has the wrong length.
#[track_caller]
pub fn delete<'i>(
    arr: impl ArrayLike,
    obj: impl IntoIndex<'i>,
    axis: impl IntoAxes,
) -> Result<Array> {
    let (arr, axis) = along_axis(arr.asarray(), axis.into_axes().one(None)?)?;
    Ok(deleted(&arr, place(obj.into_index())?, axis)?)
}

fn deleted(arr: &ArrayView<'_>, obj: Item<'_>, axis: usize) -> engine::Result<Array> {
    let len = arr.shape()[axis];
    let mut keep = crate::ones(len, crate::bool_)?;
    let single = match &obj {
        Item::Integer(index) => Some(*index),
        Item::Array(list) if list.size() == 1 && list.dtype().kind().is_integer() => {
            Some(list.only_item()?)
        }
        _ => None,
    };
    let bounds = -(len as isize)..len as isize;
    match (single, obj) {
        (Some(index), _) if bounds.contains(&index) => keep.set(index, false)?,
        (Some(index), _) => {
            return Err(Error::index(format!(
                "index {index} is out of bounds for axis {axis} with size {len}"
            )));
        }
        (None, Item::Array(mask)) if mask.dtype() == crate::bool_ => {
            if mask.shape() != [len] {
                return Err(Error::value(format!(
                    "boolean array argument obj to delete must be one dimensional and match the \
                     axis length of {len}"
                )));
            }
            keep.set(mask, false)?;
        }
        (None, obj) => keep.set([obj], false)?,
    }
    Ok(calls::get(arr, &along(axis, keep))?.into_owned())
}

/// The array and the axis as a number, or the flattened array if there is no axis.
fn along_axis(arr: ArrayView<'_>, axis: Option<isize>) -> engine::Result<(ArrayView<'_>, usize)> {
    match axis {
        Some(axis) => {
            let axis = normalize_axis(axis, arr.ndim())?;
            Ok((arr, axis))
        }
        None => Ok((calls::ravel(&arr, engine::Order::C)?, 0)),
    }
}

/// The only entry of an index. A tuple of integers is a list of them, as in Python.
fn place(index: Index<'_>) -> engine::Result<Item<'_>> {
    let integers = index.0.iter().map(|item| match item {
        Item::Integer(index) => Some(*index),
        _ => None,
    });
    match (integers.collect::<Option<Vec<isize>>>(), &index.0[..]) {
        (_, [Item::Integer(_) | Item::Slice(_) | Item::Array(_)]) => Ok(index.0[0].clone()),
        (Some(integers), _) => Ok(Item::Array(Array::of_vec(integers).0)),
        _ => Err(Error::index(
            "expected an integer, a range, or a list of integers or booleans",
        )),
    }
}

/// Which sides [`np::trim_zeros`](trim_zeros) looks at.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Trim {
    /// `"fb"`: both.
    #[default]
    Both,
    /// `"f"`: the front, which is where the indices are small.
    Front,
    /// `"b"`: the back.
    Back,
}

options! {
    /// Options of [`np::trim_zeros`](crate::trim_zeros). The side can also be given directly.
    TrimZeros from value(trim: Trim) {
        /// `trim=`: where to remove zeros.
        trim: value(Trim) = Trim::Both;
        /// `axis=`: the axes along which the array gets shorter. By default these are all.
        axis: axes;
    }
}

/// `np.trim_zeros(filt, trim, axis)`: the array without the zeros at the beginning and the end. If
/// there are several dimensions, it loses the outer rows and columns that only consist of zeros.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([0, 0, 1, 2, 0, 3, 0]);
/// assert_eq!(np::trim_zeros(&a, ())?, [1, 2, 0, 3]);
/// assert_eq!(np::trim_zeros(&a, np::Trim::Back)?, [0, 0, 1, 2, 0, 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such axis.
#[track_caller]
pub fn trim_zeros<'a>(
    filt: impl IntoView<'a>,
    options: impl Into<TrimZeros>,
) -> Result<ArrayView<'a>> {
    let (filt, options) = (filt.into_view(), options.into());
    let axes = match options.axis.list() {
        Some(axes) => distinct_axes(axes, filt.ndim(), Some("axis"))?,
        None => (0..filt.ndim()).collect(),
    };
    if axes.is_empty() {
        return Ok(filt);
    }
    let nonzero = calls::argwhere(&filt)?;
    let mut index = vec![Item::from(..); filt.ndim()];
    for axis in axes {
        let places: Vec<isize> = calls::get(&nonzero, &along(1, axis))?.to_vec()?;
        let (first, last) = (places.iter().min(), places.iter().max());
        index[axis] = match first.zip(last) {
            None => Item::from(..0),
            Some((&first, &last)) => Item::Slice(match options.trim {
                Trim::Both => Slice::from(first..last + 1),
                Trim::Front => Slice::from(first..),
                Trim::Back => Slice::from(..last + 1),
            }),
        };
    }
    Ok(calls::get(&filt, &index.into_index())?)
}

/// `np.resize(a, new_shape)`: a new array with this shape. If it is larger, the elements are repeated
/// as often as necessary.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::resize([1, 2, 3], (2, 4))?, [[1, 2, 3, 1], [2, 3, 1, 2]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The method [`resize`](Array::resize) of an array adds zeros instead, as in NumPy.
///
/// # Errors
/// If a dimension is negative, or there is not enough memory.
#[track_caller]
pub fn resize(a: impl ArrayLike, new_shape: impl IntoShape) -> Result<Array> {
    let (a, shape) = (a.asarray().ravel()?, new_shape.into_shape().0);
    if shape.iter().any(|&len| len < 0) {
        return Err(Error::value(
            "all elements of `new_shape` must be non-negative",
        ))?;
    }
    let (size, old_size) = (size_of_shape(&shape), a.size() as isize);
    if size == 0 || old_size == 0 {
        return Ok(Array::zeroed(&shape, &a.dtype())?);
    }
    let repeats = (size - 1) / old_size + 1;
    let repeated = calls::broadcast_to(&a, &[repeats, old_size])?.ravel()?;
    let elements = calls::get(&repeated, &along(0, ..size))?;
    Ok(elements.reshaped(&shape)?.into_owned())
}

/// As large as possible if it is too large, so that nobody finds the memory for it.
fn size_of_shape(shape: &[isize]) -> isize {
    match shape.contains(&0) {
        true => 0,
        false => shape.iter().fold(1, |size, &len| size.saturating_mul(len)),
    }
}

impl Array {
    /// `a.resize(new_shape)`: changes the shape and the size of this array. If it becomes larger,
    /// the new elements at the end are zeros. [`np::resize`](crate::resize) repeats the elements
    /// instead.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut a = np::array([[1, 2], [3, 4]]);
    /// a.resize((2, 3))?;
    /// assert_eq!(a, [[1, 2, 3], [4, 0, 0]]);
    /// a.resize(2)?;
    /// assert_eq!(a, [1, 2]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// The elements keep their order. (In NumPy, this is their order in memory.)
    ///
    /// # Errors
    /// If a dimension is negative, or there is not enough memory.
    #[track_caller]
    pub fn resize(&mut self, new_shape: impl IntoShape) -> Result<()> {
        let shape = new_shape.into_shape().0;
        if shape.iter().any(|&len| len < 0) {
            return Err(Error::value("negative dimensions not allowed"))?;
        }
        let size = size_of_shape(&shape);
        let kept = size.min(self.size() as isize);
        let mut elements = Array::zeroed(&[size], &self.dtype())?;
        let old = calls::get(&self.ravel()?, &along(0, ..kept))?;
        elements.slice_mut(..kept)?.assign(old)?;
        *self = elements.reshaped(&shape)?.into_owned();
        Ok(())
    }
}

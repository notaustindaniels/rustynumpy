//! Calling a function for parts of an array, and going over its elements.

use super::{MaskedArray, MaskedLike, MaskedValue, stack};
use crate::args::{Integer, IntoShape};
use crate::error::Result;
use crate::{ArrayView, IndexTuple, Scalar};
use rustynumpy_core::Error;
use rustynumpy_core::dims::normalize_axis;
use std::fmt;

/// What a function that is given to [`np::ma::apply_along_axis`](apply_along_axis) may return: a
/// number, an ordinary or a masked array, or a `Result` with one of these.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is no result that can be stored in a masked array",
    label = "neither a number, nor an array, nor a masked array, nor a `Result` with one of these"
)]
pub trait IntoMaskedValue {
    #[doc(hidden)]
    fn into_masked_value(self) -> Result<MaskedArray>;
}

impl<T: MaskedValue> IntoMaskedValue for T {
    fn into_masked_value(self) -> Result<MaskedArray> {
        Ok(self.masked_value().into_masked_array())
    }
}

impl<T: MaskedValue> IntoMaskedValue for std::result::Result<T, crate::Error> {
    fn into_masked_value(self) -> Result<MaskedArray> {
        self?.into_masked_value()
    }
}

/// `np.ma.apply_along_axis(func1d, axis, arr)`: calls a function with every vector along an axis, and
/// puts the results in the place of the vectors.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([[1, 0, 3], [4, 6, 0]], 0)?;
/// let first = np::ma::apply_along_axis(|row| row.min(()), 1, &m)?;
/// assert_eq!(first, [1, 4]);
/// let sorted = np::ma::apply_along_axis(|row| np::ma::sort(row, ()), 1, &m)?;
/// assert_eq!(sorted, [[Some(1), Some(3), None], [Some(4), Some(6), None]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such axis or no vector, the results have different shapes, or the function fails.
#[track_caller]
pub fn apply_along_axis<V: IntoMaskedValue>(
    mut func1d: impl FnMut(MaskedArray) -> V,
    axis: impl Integer,
    arr: impl MaskedLike,
) -> Result<MaskedArray> {
    let arr = arr.argument().into_masked_array();
    let axis = normalize_axis(axis.to_isize(), arr.ndim())?;
    let vectors = arr.both(|array| Ok(crate::moveaxis(array, axis, -1)?.into_owned()))?;
    let mut shape = arr.shape().to_vec();
    let length = shape.remove(axis);
    let count = shape.iter().product::<usize>();
    let mut results = Vec::with_capacity(count);
    for vector in vectors.reshape((count, length))?.rows()? {
        results.push(func1d(vector).into_masked_value()?);
    }
    let Some(first) = results.first() else {
        return Err(Error::value(
            "Cannot apply_along_axis when any iteration dimensions are 0",
        ))?;
    };
    let ndim = first.ndim();
    let axes = shape.len();
    shape.extend(first.shape());
    let results = stack(&results, 0)?.reshape(shape)?;
    let from: Vec<usize> = (axes..axes + ndim).collect();
    let to: Vec<usize> = (axis..axis + ndim).collect();
    Ok(results.both(|array| Ok(crate::moveaxis(array, &from, &to)?.into_owned()))?)
}

/// `np.ma.apply_over_axes(func, a, axes)`: calls `func(a, axis)` for one axis after the other, each
/// time with the last result. If that lost the axis, it is added again with length 1.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([[1, 2], [3, 4]], 4)?;
/// assert_eq!(np::ma::apply_over_axes(np::ma::sum, &m, (0, 1))?, [[6]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such axis, the function fails, or its result does not have the right number of
/// dimensions.
#[track_caller]
pub fn apply_over_axes<V: IntoMaskedValue>(
    mut func: impl FnMut(MaskedArray, usize) -> V,
    a: impl MaskedLike,
    axes: impl IntoShape,
) -> Result<MaskedArray> {
    let mut array = a.argument().into_masked_array();
    let ndim = array.ndim();
    for axis in axes.into_shape().0 {
        let axis = normalize_axis(axis, ndim)?;
        let result = func(array, axis).into_masked_value()?;
        array = match result.ndim() {
            n if n == ndim => result,
            n if n + 1 == ndim => super::expand_dims(result, axis)?,
            _ => Err(Error::value(
                "function is not returning an array of the correct shape",
            ))?,
        };
    }
    Ok(array)
}

/// `np.ma.ndenumerate(a)`: the indices and values of all elements that are not masked.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([[1.5, 0.0], [0.0, 4.0]], 0)?;
/// for ((i, j), x) in np::ma::ndenumerate::<f64, _>(&m)? {
///     println!("m[{i}, {j}] = {x}"); // for [0, 0] and [1, 1]
/// }
/// # Ok::<(), np::Error>(())
/// ```
///
/// For `compressed=False`, there is `np::ndindex(m.shape())?.zip(m.to_vec::<f64>()?)`.
///
/// # Errors
/// If the array has another number of dimensions, or the elements cannot be converted.
#[track_caller]
pub fn ndenumerate<T: Scalar, I: IndexTuple>(
    a: impl MaskedLike,
) -> Result<impl Iterator<Item = (I, T)>> {
    let a = a.argument().into_masked_array();
    let elements = a.to_vec::<T>()?;
    let indices = crate::ndindex::<I>(a.shape())?;
    Ok(indices
        .zip(elements)
        .filter_map(|(index, x)| Some((index, x?))))
}

impl MaskedArray {
    /// The parts along the first axis: `for row in m`.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([[1, 2], [3, 4]], [[false, true], [false, false]])?;
    /// let sums = m.rows()?.map(|row| row.sum(())?.item());
    /// assert_eq!(sums.collect::<np::Result<Vec<i64>>>()?, [1, 7]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the array has no dimensions.
    #[track_caller]
    pub fn rows(&self) -> Result<Rows> {
        let data = self.data().rows()?;
        let mask = match self.known_mask() {
            Some(mask) => Some(mask.rows()?),
            None => None,
        };
        let array = self.clone();
        Ok(Rows { array, data, mask })
    }
}

/// The parts of a masked array along the first axis: [`MaskedArray::rows`].
#[derive(Clone)]
pub struct Rows {
    array: MaskedArray,
    data: crate::IntoIter<'static>,
    mask: Option<crate::IntoIter<'static>>,
}

impl Rows {
    fn row(&self, data: ArrayView<'_>, mask: Option<ArrayView<'_>>) -> MaskedArray {
        self.array
            .derive(data.into_owned(), mask.map(ArrayView::into_owned))
    }
}

impl Iterator for Rows {
    type Item = MaskedArray;

    fn next(&mut self) -> Option<MaskedArray> {
        let data = self.data.next()?;
        let mask = self.mask.as_mut().and_then(Iterator::next);
        Some(self.row(data, mask))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.data.size_hint()
    }
}

impl DoubleEndedIterator for Rows {
    fn next_back(&mut self) -> Option<MaskedArray> {
        let data = self.data.next_back()?;
        let mask = self.mask.as_mut().and_then(DoubleEndedIterator::next_back);
        Some(self.row(data, mask))
    }
}

impl ExactSizeIterator for Rows {}

impl fmt::Debug for Rows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}

/// The parts along the first axis.
///
/// # Panics
/// If the array has no dimensions, as in Python.
impl IntoIterator for &MaskedArray {
    type Item = MaskedArray;
    type IntoIter = Rows;

    #[track_caller]
    fn into_iter(self) -> Rows {
        match self.rows() {
            Ok(rows) => rows,
            Err(error) => crate::error::fail(error),
        }
    }
}

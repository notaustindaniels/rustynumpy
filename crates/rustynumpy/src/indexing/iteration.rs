//! Going over the indices of an array, and over its vectors along an axis.

use crate::args::{Integer, IntoIndex, IntoShape, IntoValue, IntoView, Item, Value};
use crate::array::Iter;
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, Scalar, calls};
use rustynumpy_core::Error;
use rustynumpy_core::dims::normalize_axis;
use std::iter::Zip;

/// A tuple of integers with as many of them as an array has dimensions, like `(usize, usize)`. This
/// is what [`np::ndindex`](ndindex) and [`np::ndenumerate`](ndenumerate) return, and can be used as
/// an index.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a tuple of indices",
    label = "expected a tuple like `(usize, usize)`"
)]
pub trait IndexTuple {
    /// `[usize; N]`
    #[doc(hidden)]
    type Places: AsRef<[usize]> + AsMut<[usize]> + Clone + std::fmt::Debug;

    #[doc(hidden)]
    fn zeros() -> Self::Places;

    #[doc(hidden)]
    fn of(places: &Self::Places) -> Self;
}

macro_rules! index_tuples {
    ($($n:literal: $($t:ident $i:tt)*;)*) => {$(
        impl IndexTuple for ($($t,)*) {
            type Places = [usize; $n];

            fn zeros() -> [usize; $n] {
                [0; $n]
            }

            #[inline]
            #[allow(clippy::unused_unit)] // for no axes
            fn of(_places: &[usize; $n]) -> Self {
                ($(_places[$i],)*)
            }
        }
    )*};
}

index_tuples! {
    0: ;
    1: usize 0;
    2: usize 0 usize 1;
    3: usize 0 usize 1 usize 2;
    4: usize 0 usize 1 usize 2 usize 3;
    5: usize 0 usize 1 usize 2 usize 3 usize 4;
    6: usize 0 usize 1 usize 2 usize 3 usize 4 usize 5;
}

/// `np.ndindex(*shape)`: all indices of an array with this shape, in C order.
///
/// ```
/// # use rustynumpy as np;
/// let mut distances = np::zeros((2, 3), ())?;
/// for (i, j) in np::ndindex(distances.shape())? {
///     distances.set((i, j), i.abs_diff(j))?;
/// }
/// assert_eq!(distances, [[0, 1, 2], [1, 0, 1]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The number of dimensions has to be known: it is that of the tuple.
///
/// # Errors
/// If the shape has another number of dimensions, or one is negative.
#[track_caller]
pub fn ndindex<I: IndexTuple>(shape: impl IntoShape) -> Result<NdIndex<I>> {
    let shape = shape.into_shape().0;
    if shape.iter().any(|&len| len < 0) {
        return Err(Error::value("negative dimensions are not allowed"))?;
    }
    let lens: Vec<usize> = shape.iter().map(|&len| len as usize).collect();
    NdIndex::new(&lens)
}

/// `np.ndenumerate(arr)`: all indices of an array, together with the elements.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[0.0, 0.5], [2.0, 0.0]]);
/// for ((i, j), x) in np::ndenumerate::<f64, _>(&a)? {
///     if x != 0.0 {
///         println!("a[{i}, {j}] = {x}");
///     }
/// }
/// # Ok::<(), np::Error>(())
/// ```
///
/// The elements are converted as by [`item`](ArrayView::item).
///
/// # Errors
/// If the array has another number of dimensions, or the elements cannot be converted.
#[track_caller]
pub fn ndenumerate<'a, T: Scalar, I: IndexTuple>(
    arr: &'a ArrayView<'_>,
) -> Result<NdEnumerate<'a, T, I>> {
    Ok(NdEnumerate(NdIndex::new(arr.shape())?.zip(arr.iter()?)))
}

/// The indices of an array. From [`np::ndindex`](ndindex).
#[derive(Clone, Debug)]
pub struct NdIndex<I: IndexTuple> {
    shape: I::Places,
    next: I::Places,
    rest: usize,
}

impl<I: IndexTuple> NdIndex<I> {
    #[track_caller]
    fn new(shape: &[usize]) -> Result<NdIndex<I>> {
        let mut lens = I::zeros();
        let ndim = lens.as_ref().len();
        if shape.len() != ndim {
            return Err(crate::arrays::unpack_error(shape.len(), ndim))?;
        }
        lens.as_mut().copy_from_slice(shape);
        Ok(NdIndex {
            shape: lens,
            next: I::zeros(),
            rest: count(shape),
        })
    }
}

impl<I: IndexTuple> Iterator for NdIndex<I> {
    type Item = I;

    #[inline]
    fn next(&mut self) -> Option<I> {
        self.rest = self.rest.checked_sub(1)?;
        let index = I::of(&self.next);
        advance(self.next.as_mut(), self.shape.as_ref());
        Some(index)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.rest, Some(self.rest))
    }
}

impl<I: IndexTuple> ExactSizeIterator for NdIndex<I> {}

/// The indices and elements of an array. From [`np::ndenumerate`](ndenumerate).
#[derive(Debug)]
pub struct NdEnumerate<'a, T: Scalar, I: IndexTuple>(Zip<NdIndex<I>, Iter<'a, T>>);

impl<T: Scalar, I: IndexTuple> Iterator for NdEnumerate<'_, T, I> {
    type Item = (I, T);

    #[inline]
    fn next(&mut self) -> Option<(I, T)> {
        self.0.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}

impl<T: Scalar, I: IndexTuple> ExactSizeIterator for NdEnumerate<'_, T, I> {}

/// How many indices there are: as many as can be counted, if there are more.
pub(crate) fn count(shape: &[usize]) -> usize {
    match shape.contains(&0) {
        true => 0,
        false => shape
            .iter()
            .fold(1, |count, &len| count.saturating_mul(len)),
    }
}

/// The next index in C order. After the last one comes the first one again.
#[inline]
pub(crate) fn advance(index: &mut [usize], shape: &[usize]) {
    for (i, &len) in index.iter_mut().zip(shape).rev() {
        *i += 1;
        if *i < len {
            return;
        }
        *i = 0;
    }
}

/// `np.apply_along_axis(func1d, axis, arr)`: calls a function with every vector along an axis, and
/// puts the results in the place of the vectors.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[8, 1, 7], [4, 3, 9]]);
/// let spread = np::apply_along_axis(|row| Ok(row.max(())? - row.min(())?), 1, &a)?;
/// assert_eq!(spread, [7, 6]);
/// let sorted = np::apply_along_axis(|column| np::sort(column, ()), 0, &a)?;
/// assert_eq!(sorted, [[4, 1, 7], [8, 3, 9]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The function gets an [`ArrayView`] and returns a number or an array, or a `Result` with one of
/// these. The first result determines the dtype and the shape of all.
///
/// # Errors
/// If there is no such axis or no vector, the results have different shapes, or the function fails.
#[track_caller]
pub fn apply_along_axis<'a, V: IntoValue>(
    mut func1d: impl FnMut(ArrayView<'a>) -> V,
    axis: impl Integer,
    arr: impl IntoView<'a>,
) -> Result<Array> {
    let arr = arr.into_view();
    let axis = normalize_axis(axis.to_isize(), arr.ndim())?;
    let mut shape = arr.shape().to_vec();
    shape.remove(axis);
    let vectors = count(&shape);
    if vectors == 0 {
        return Err(Error::value(
            "Cannot apply_along_axis when any iteration dimensions are 0",
        ))?;
    }
    let mut place = vec![0; shape.len()];
    // The results come behind the other axes first.
    let mut results: Option<Array> = None;
    for _ in 0..vectors {
        let mut index: Vec<Item<'_>> = place.iter().map(|&i| Item::Integer(i as isize)).collect();
        index.push(Item::Ellipsis);
        let mut before = index.clone();
        before.insert(axis, Item::from(..));
        let vector = calls::get(&arr, &before.into_index())?;
        let mut value = func1d(vector).into_value()?;
        let value = value.take_value().into_view();
        let results = match &mut results {
            Some(results) => results,
            none => {
                let shape = [&shape[..], value.shape()].concat();
                none.insert(Array::zeroed(&crate::dims_of(&shape), &value.dtype())?)
            }
        };
        let mut elements = results.elements_mut()?;
        calls::set_index(&mut elements, &index.into_index(), &value.operand())?;
        advance(&mut place, &shape);
    }
    let results = results.expect("there is a vector");
    let from: Vec<usize> = (shape.len()..results.ndim()).collect();
    let to: Vec<usize> = (axis..axis + from.len()).collect();
    Ok(crate::moveaxis(results, from, to)?.into_owned())
}

/// `np.apply_over_axes(func, a, axes)`: calls `func(a, axis)` for one axis after the other, each time
/// with the last result. If that lost the axis, it is added again with length 1.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::arange(24)?.reshape((2, 3, 4))?;
/// assert_eq!(np::apply_over_axes(np::sum, &a, (0, 2))?, [[[60], [92], [124]]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Reductions like [`np::sum`](crate::sum) do the same if they get several axes and `keepdims`.
///
/// # Errors
/// If there is no such axis, the function fails, or its result does not have the right number of
/// dimensions.
#[track_caller]
pub fn apply_over_axes<V: IntoValue>(
    mut func: impl FnMut(Array, usize) -> V,
    a: impl ArrayLike,
    axes: impl IntoShape,
) -> Result<Array> {
    let mut array = a.asarray().into_owned();
    let ndim = array.ndim();
    for axis in axes.into_shape().0 {
        let axis = normalize_axis(axis, ndim)?;
        let mut value = func(array, axis).into_value()?;
        let result = value.take_value().into_view();
        array = match result.ndim() {
            n if n == ndim => result.into_owned(),
            n if n + 1 == ndim => crate::expand_dims(result, axis)?.into_owned(),
            _ => Err(Error::value(
                "function is not returning an array of the correct shape",
            ))?,
        };
    }
    Ok(array)
}

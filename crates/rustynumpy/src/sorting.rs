//! Sorting and searching.

use crate::args::{ArrayList, IntoAxes, Sort, options::options};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, Elements, Kind, calls};
use rustynumpy_core::TypeNum;
use rustynumpy_core::flags::SearchSide;

/// `np.sort(a, ...)`: a sorted copy.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[3, 1], [2, 4]]);
/// assert_eq!(np::sort(&a, ())?, [[1, 3], [2, 4]]);
/// assert_eq!(np::sort(&a, 0)?, [[2, 1], [3, 4]]);
/// assert_eq!(np::sort(&a, None)?, [1, 2, 3, 4]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// NaN comes last.
///
/// # Errors
/// If there is no such axis, or the elements cannot be compared.
#[track_caller]
pub fn sort(a: impl ArrayLike, options: impl Into<Sort>) -> Result<Array> {
    let options = options.into();
    let a = a.asarray();
    let axis = options.axis.one(Some(-1))?;
    let mut sorted = match axis {
        Some(_) => a.duplicate()?,
        None => a.flatten()?,
    };
    calls::sort(&mut *sorted.elements_mut()?, axis.unwrap_or(-1), &options)?;
    Ok(sorted)
}

/// `np.argsort(a, ...)`: the indices that would sort the array.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([3.0, 1.0, 2.0]);
/// let order = np::argsort(&a, ())?;
/// assert_eq!(order, [1, 2, 0]);
/// assert_eq!(a.get(&order)?, [1.0, 2.0, 3.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such axis, or the elements cannot be compared.
#[track_caller]
pub fn argsort(a: impl ArrayLike, options: impl Into<Sort>) -> Result<Array> {
    let options = options.into();
    let axis = options.axis.one(Some(-1))?;
    Ok(calls::argsort(&a.asarray(), axis, &options)?)
}

/// `np.lexsort(keys, axis)`: the indices that sort by several keys. The last one is the most
/// important one, and the others decide where it is equal. The default is the last axis.
///
/// ```
/// # use rustynumpy as np;
/// let (first, last) = (["Ann", "Bob", "Al"], ["Lee", "Kim", "Lee"]);
/// assert_eq!(np::lexsort((first, last), ())?, [1, 2, 0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the shapes differ, there is no such axis, or the elements cannot be compared.
#[track_caller]
pub fn lexsort(keys: impl ArrayList, axis: impl IntoAxes) -> Result<Array> {
    let axis = axis.into_axes().one(Some(-1))?.unwrap_or(-1);
    Ok(calls::lexsort(&keys.views(), axis)?)
}

/// `np.sort_complex(a)`: a sorted copy with complex elements. They are sorted by the real part, and
/// by the imaginary part where that is equal.
///
/// ```
/// # use rustynumpy as np;
/// let sorted = np::sort_complex([5, 3, 6])?;
/// assert_eq!(sorted, [3, 5, 6]);
/// assert_eq!(sorted.dtype(), np::complex128);
/// # Ok::<(), np::Error>(())
/// ```
///
/// With more than one dimension, it sorts along the last axis.
///
/// # Errors
/// If the elements cannot be compared, or are no numbers.
#[track_caller]
pub fn sort_complex(a: impl ArrayLike) -> Result<Array> {
    let sorted = sort(a, ())?;
    let dtype = sorted.dtype();
    let is_small = || matches!(sorted.itemsize(), 1 | 2);
    match dtype.kind() {
        Kind::Complex => Ok(sorted),
        Kind::SignedInteger | Kind::UnsignedInteger if is_small() => {
            sorted.astype(crate::complex64)
        }
        Kind::Float if dtype.engine().num() == TypeNum::LongDouble => sorted.astype("G"),
        _ => sorted.astype(crate::complex128),
    }
}

/// `np.partition(a, kth, axis)`: a copy in which the element at the index `kth` is where it is in
/// the sorted array. Smaller ones are before it, and larger ones behind it, in no particular order.
/// The default is the last axis, and with `None` the array is flattened.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::partition([7, 1, 5, 3, 9], 2, ())?;
/// assert_eq!(a.at::<i64>(2)?, 5);
/// # Ok::<(), np::Error>(())
/// ```
///
/// This is faster than sorting. `kth` may be a list of indices.
///
/// # Errors
/// If `kth` is out of bounds, there is no such axis, or the elements cannot be compared.
#[track_caller]
pub fn partition(a: impl ArrayLike, kth: impl ArrayLike, axis: impl IntoAxes) -> Result<Array> {
    let (a, axis) = (a.asarray(), axis.into_axes().one(Some(-1))?);
    let mut result = match axis {
        Some(_) => a.duplicate()?,
        None => a.flatten()?,
    };
    calls::partition(
        &mut *result.elements_mut()?,
        &kth.asarray(),
        axis.unwrap_or(-1),
    )?;
    Ok(result)
}

/// `np.argpartition(a, kth, axis)`: the indices that [`np::partition`](partition) the array.
///
/// ```
/// # use rustynumpy as np;
/// // The indices of the three smallest elements.
/// let a = np::array([7, 1, 5, 3, 9]);
/// let smallest = np::argpartition(&a, 2, ())?.get(..3)?;
/// assert_eq!(np::sort(a.get(smallest)?, ())?, [1, 3, 5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If `kth` is out of bounds, there is no such axis, or the elements cannot be compared.
#[track_caller]
pub fn argpartition(a: impl ArrayLike, kth: impl ArrayLike, axis: impl IntoAxes) -> Result<Array> {
    let axis = axis.into_axes().one(Some(-1))?;
    Ok(calls::argpartition(&a.asarray(), &kth.asarray(), axis)?)
}

/// Where a value goes that is equal to elements of the array, for
/// [`np::searchsorted`](searchsorted).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Side {
    /// `"left"`: before them.
    #[default]
    Left,
    /// `"right"`: behind them.
    Right,
}

options! {
    /// Options of [`np::searchsorted`](crate::searchsorted). The side can also be given directly.
    SearchSorted from value(side: Side) {
        /// `side=`: where a value goes that is equal to elements of the array.
        side: value(Side) = Side::Left;
        /// `sorter=`: the indices that sort the array, if it is not sorted.
        sorter: array;
    }
}

/// `np.searchsorted(a, v, side, sorter)`: where to insert values in a sorted array so that it stays
/// sorted.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([10, 20, 20, 30]);
/// assert_eq!(np::searchsorted(&a, [5, 20, 99], ())?, [0, 1, 4]);
/// assert_eq!(np::searchsorted(&a, 20, np::Side::Right)?, 3);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array does not have one dimension, or the elements cannot be compared.
#[track_caller]
pub fn searchsorted(
    a: impl ArrayLike,
    v: impl ArrayLike,
    options: impl Into<SearchSorted>,
) -> Result<Array> {
    let options = options.into();
    let side = match options.side {
        Side::Left => SearchSide::Left,
        Side::Right => SearchSide::Right,
    };
    let sorter = options.sorter.as_deref();
    Ok(calls::searchsorted(
        &a.asarray(),
        &v.asarray(),
        side,
        sorter,
    )?)
}

impl Array {
    /// `a.sort(...)`: sorts the elements of this array. [`np::sort`](crate::sort) returns a copy.
    ///
    /// # Errors
    /// If there is no such axis, or the elements cannot be compared.
    #[track_caller]
    pub fn sort(&mut self, options: impl Into<Sort>) -> Result<()> {
        self.view_mut()?.sort(options)
    }

    /// `a.partition(kth, axis)`: rearranges the elements of this array.
    /// [`np::partition`](crate::partition) returns a copy.
    ///
    /// # Errors
    /// If `kth` is out of bounds, there is no such axis, or the elements cannot be compared.
    #[track_caller]
    pub fn partition(&mut self, kth: impl ArrayLike, axis: impl IntoAxes) -> Result<()> {
        self.view_mut()?.partition(kth, axis)
    }
}

/// # Sorting and searching
impl ArrayView<'_> {
    /// `a.argsort(...)`, see [`np::argsort`](crate::argsort).
    #[track_caller]
    pub fn argsort(&self, options: impl Into<Sort>) -> Result<Array> {
        argsort(self, options)
    }

    /// `a.argpartition(kth, axis)`, see [`np::argpartition`](crate::argpartition).
    #[track_caller]
    pub fn argpartition(&self, kth: impl ArrayLike, axis: impl IntoAxes) -> Result<Array> {
        argpartition(self, kth, axis)
    }

    /// `a.searchsorted(v, ...)`, see [`np::searchsorted`](crate::searchsorted).
    #[track_caller]
    pub fn searchsorted(
        &self,
        v: impl ArrayLike,
        options: impl Into<SearchSorted>,
    ) -> Result<Array> {
        searchsorted(self, v, options)
    }
}

impl Elements<'_> {
    /// `a.sort(...)`: sorts the elements.
    #[track_caller]
    pub fn sort(&mut self, options: impl Into<Sort>) -> Result<()> {
        let options = options.into();
        // `None` is not possible here in Python.
        let axis = options.axis.one(Some(-1))?.unwrap_or(-1);
        Ok(calls::sort(self, axis, &options)?)
    }

    /// `a.partition(kth, axis)`: rearranges the elements.
    #[track_caller]
    pub fn partition(&mut self, kth: impl ArrayLike, axis: impl IntoAxes) -> Result<()> {
        let axis = axis.into_axes().one(Some(-1))?.unwrap_or(-1);
        Ok(calls::partition(self, &kth.asarray(), axis)?)
    }
}

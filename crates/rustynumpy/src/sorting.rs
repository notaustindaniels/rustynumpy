//! Sorting and searching.

use crate::args::Sort;
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, Arrays, Elements, calls};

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

/// `np.nonzero(a)`: the indices of all elements that are not 0, as an array for each axis.
///
/// # Errors
/// If the array has no dimensions.
#[track_caller]
pub fn nonzero(a: impl ArrayLike) -> Result<Arrays> {
    Ok(Arrays(calls::nonzero(&a.asarray())?))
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
}

/// # Sorting and searching
impl ArrayView<'_> {
    /// `a.argsort(...)`, see [`np::argsort`](crate::argsort).
    #[track_caller]
    pub fn argsort(&self, options: impl Into<Sort>) -> Result<Array> {
        argsort(self, options)
    }

    /// `a.nonzero()`, see [`np::nonzero`](crate::nonzero).
    #[track_caller]
    pub fn nonzero(&self) -> Result<Arrays> {
        nonzero(self)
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
}

//! Sorting, with the masked elements at one end.

use super::{MaskedArray, MaskedLike, fill_values};
use crate::args::Strings;
use crate::args::options::options;
use crate::error::Result;
use crate::{Array, ArrayLike as _, Kind, calls};
use rustynumpy_core as engine;

options! {
    /// Options of [`np::ma::sort`](crate::ma::sort) and [`np::ma::argsort`](crate::ma::argsort).
    /// The axis can also be given directly.
    Sort from axes {
        /// `axis=`: the axis to sort along, which is the last one by default. With `None` the
        /// array is flattened first.
        axis: axes;
        /// `kind="stable"`: whether elements that are equal stay in their order.
        stable: flag;
        /// `order=`: the fields of a structured array to compare first.
        order: into(Strings) = Strings::default();
        /// `endwith=`: whether the masked elements come last, which is the default, or first.
        endwith: value(bool) = true;
        /// `fill_value=`: sorts as if the masked elements had this value. `endwith` does not matter
        /// then.
        fill_value: number;
    }
}

// ---- Inside of the module

/// The indices that sort the array.
fn order(a: &MaskedArray, options: &Sort) -> engine::Result<Array> {
    let elements = match (&options.fill_value, options.endwith, a.dtype().kind()) {
        (Some(fill_value), ..) => {
            a.filled(fill_values::checked(&fill_value.operand(), &a.dtype())?)?
        }
        // NaN comes after all numbers, also after the infinite ones.
        (None, true, Kind::Float) => a.filled(crate::nan)?,
        (None, true, _) => a.filled(fill_values::extremum(&a.dtype(), false)?)?,
        (None, false, _) => a.filled(fill_values::extremum(&a.dtype(), true)?)?,
    };
    let (axis, options) = plain(options)?;
    calls::argsort(&elements, axis, &options)
}

/// The axis, and the options that ordinary arrays have, too.
fn plain(options: &Sort) -> engine::Result<(Option<isize>, crate::Sort)> {
    let axis = options.axis.one(Some(-1))?;
    let plain = crate::Sort::new()
        .stable(options.stable)
        .order(options.order.clone());
    Ok((axis, plain))
}

// ---- The functions of NumPy

/// `np.ma.sort(a, axis, ...)`: a sorted copy, with the masked elements at the end.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([3, 9, 1, 2], 9)?;
/// assert_eq!(np::ma::sort(&m, ())?, [Some(1), Some(2), Some(3), None]);
/// let options = np::ma::Sort::new().endwith(false);
/// assert_eq!(np::ma::sort(&m, options)?, [None, Some(1), Some(2), Some(3)]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Integers that are as large as the masked ones are thought to be may come after them, as in
/// NumPy.
///
/// # Errors
/// If there is no such axis, or the elements cannot be compared.
#[track_caller]
pub fn sort(a: impl MaskedLike, options: impl Into<Sort>) -> Result<MaskedArray> {
    let (mut a, mut options) = (a.argument().into_masked_array(), options.into());
    if options.axis.one(Some(-1))?.is_none() {
        a = a.ravel()?;
        options = options.axis(0);
    }
    a.sort(options)?;
    Ok(a)
}

/// `np.ma.argsort(a, axis, ...)`: the indices that would sort the array. The default is the last
/// axis, as the documentation of NumPy says, which itself still flattens the array.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([3, 9, 1, 2], 9)?;
/// assert_eq!(np::ma::argsort(&m, ())?, [2, 3, 0, 1]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such axis, or the elements cannot be compared.
#[track_caller]
pub fn argsort(a: impl MaskedLike, options: impl Into<Sort>) -> Result<Array> {
    a.argument().into_masked_array().argsort(options)
}

// ---- The methods

impl MaskedArray {
    /// `m.sort(axis, ...)`: sorts the array itself. [`np::ma::sort`](sort) returns a copy.
    ///
    /// # Errors
    /// If there is no such axis, or the elements cannot be compared.
    #[track_caller]
    pub fn sort(&mut self, options: impl Into<Sort>) -> Result<()> {
        let options = options.into();
        // `None` is not possible here in Python.
        let axis = options.axis.one(Some(-1))?.unwrap_or(-1);
        let options = options.axis(axis);
        if self.known_mask().is_none() {
            let (_, options) = plain(&options)?;
            calls::sort(&mut *self.data_mut().elements_mut()?, axis, &options)?;
            return Ok(());
        }
        let order = order(self, &options)?;
        *self = self.both(|array| Ok(crate::take_along_axis(array, &order, axis)?))?;
        Ok(())
    }

    /// `m.argsort(axis, ...)`: see [`np::ma::argsort`](argsort).
    ///
    /// # Errors
    /// If there is no such axis, or the elements cannot be compared.
    #[track_caller]
    pub fn argsort(&self, options: impl Into<Sort>) -> Result<Array> {
        Ok(order(self, &options.into())?)
    }
}

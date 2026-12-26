//! Angles, differences and powers.

use super::{MaskedArray, MaskedLike, concatenate, hstack};
use crate::args::along;
use crate::error::Result;
use crate::{Angle, Array, Diff, Ediff1d, Kind, Vander};
use rustynumpy_core::Error;
use rustynumpy_core::dims::normalize_axis;

/// `np.ma.angle(z, deg)`: the angles of complex numbers, see [`np::angle`](crate::angle).
///
/// # Errors
/// If these are no numbers.
#[track_caller]
pub fn angle(z: impl MaskedLike, options: impl Into<Angle>) -> Result<MaskedArray> {
    let z = z.argument().into_masked_array();
    let mask = z.known_mask().cloned();
    Ok(z.derive(crate::angle(z.data(), options)?, mask))
}

/// `np.ma.diff(a, n, axis, prepend, append)`: the differences between neighbours. They are masked if one
/// of these is.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([1, 2, 4, 7, 0], 0)?;
/// assert_eq!(np::ma::diff(&m, ())?, [Some(1), Some(2), Some(3), None]);
/// assert_eq!(np::ma::diff(&m, 2)?, [Some(1), Some(1), None]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array has no dimensions, there is no such axis, or `n` is negative.
#[track_caller]
pub fn diff(a: impl MaskedLike, options: impl Into<Diff>) -> Result<MaskedArray> {
    let (mut a, options) = (a.argument().into_masked_array(), options.into());
    if options.n == 0 {
        return Ok(a);
    }
    if options.n < 0 {
        return Err(Error::value(format!(
            "order must be non-negative but got {}",
            options.n
        )))?;
    }
    if a.ndim() == 0 {
        return Err(Error::value(
            "diff requires input that is at least one dimensional",
        ))?;
    }
    let axis = options.axis.one(Some(-1))?.unwrap_or(-1);
    let axis = normalize_axis(axis, a.ndim())?;
    if options.prepend.is_some() || options.append.is_some() {
        // A number is repeated along the other axes.
        let mut shape = a.shape().to_vec();
        shape[axis] = 1;
        let expanded = |values: Array| -> Result<MaskedArray> {
            match values.ndim() {
                0 => Ok(crate::broadcast_to(&values, &shape)?.into()),
                _ => Ok(values.into()),
            }
        };
        let mut parts = Vec::new();
        parts.extend(options.prepend.map(expanded).transpose()?);
        parts.push(a);
        parts.extend(options.append.map(expanded).transpose()?);
        a = concatenate(&parts, axis)?;
    }
    for _ in 0..options.n {
        let (next, previous) = (a.get(along(axis, 1..))?, a.get(along(axis, ..-1))?);
        a = match a.dtype().kind() {
            Kind::Bool => super::not_equal(next, previous)?,
            _ => super::subtract(next, previous)?,
        };
    }
    Ok(a)
}

/// `np.ma.ediff1d(arr, to_end, to_begin)`: the differences between neighbours of the flattened array,
/// perhaps with other numbers at the ends.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([1, 2, 4, 0], 0)?;
/// assert_eq!(np::ma::ediff1d(&m, ())?, [Some(1), Some(2), None]);
/// assert_eq!(np::ma::ediff1d(&m, 9)?, [Some(1), Some(2), None, Some(9)]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Unlike [`np::ediff1d`](crate::ediff1d), this chooses a dtype for all numbers.
///
/// # Errors
/// If the elements cannot be subtracted.
#[track_caller]
pub fn ediff1d(arr: impl MaskedLike, options: impl Into<Ediff1d>) -> Result<MaskedArray> {
    let (arr, options) = (arr.argument().into_masked_array().ravel()?, options.into());
    let differences = super::subtract(arr.get(1..)?, arr.get(..-1)?)?;
    if options.to_begin.is_none() && options.to_end.is_none() {
        return Ok(differences);
    }
    let mut parts = Vec::new();
    parts.extend(options.to_begin.map(MaskedArray::from));
    parts.push(differences);
    parts.extend(options.to_end.map(MaskedArray::from));
    hstack(&parts)
}

/// `np.ma.vander(x, n)`: the powers of each element as a row of a matrix, see
/// [`np::vander`](crate::vander). Rows of masked elements are 0.
///
/// ```
/// # use rustynumpy as np;
/// let x = np::ma::masked_equal([2, 9, 3], 9)?;
/// assert_eq!(np::ma::vander(&x, 3)?, [[4, 2, 1], [0, 0, 0], [9, 3, 1]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If `x` does not have exactly one dimension, or the number of columns is negative.
#[track_caller]
pub fn vander(x: impl MaskedLike, options: impl Into<Vander>) -> Result<Array> {
    let x = x.argument();
    let mut powers = crate::vander(x.data(), options)?;
    if let Some(mask) = x.mask() {
        powers.set(mask, 0)?;
    }
    Ok(powers)
}

//! Whether two arrays are equal, or almost.

use super::{MaskedArray, MaskedLike, masks};
use crate::Kind;
use crate::args::options::options;
use crate::error::Result;

options! {
    /// Options of [`np::ma::allequal`](crate::ma::allequal). `fill_value` can also be given
    /// directly.
    AllEqual from value(fill_value: bool) {
        /// `fill_value=`: whether masked elements are equal to everything, which is the default,
        /// or to nothing.
        fill_value: value(bool) = true;
    }
}

options! {
    /// Options of [`np::ma::allclose`](crate::ma::allclose). `masked_equal` can also be given
    /// directly.
    AllClose from value(masked_equal: bool) {
        /// `masked_equal=`: whether masked elements are close to everything, which is the default,
        /// or to nothing.
        masked_equal: value(bool) = true;
        /// `rtol=`: how large the difference may be, relative to the element of `b`: 1e-5 by
        /// default.
        rtol: value(f64) = 1e-5;
        /// `atol=`: how large the difference may be in any case: 1e-8 by default.
        atol: value(f64) = 1e-8;
    }
}

/// `np.ma.allequal(a, b, fill_value)`: whether all elements of two arrays are equal. Those that are
/// masked in one of them count as equal, or as different if `fill_value` is false.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([1, 2, 3], 2)?;
/// assert!(np::ma::allequal(&m, [1, 99, 3], ())?);
/// assert!(!np::ma::allequal(&m, [1, 99, 3], false)?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// `m == other` also compares which elements are masked.
///
/// # Errors
/// If the shapes do not fit together.
#[track_caller]
pub fn allequal(
    a: impl MaskedLike,
    b: impl MaskedLike,
    options: impl Into<AllEqual>,
) -> Result<bool> {
    let (a, b) = (a.argument(), b.argument());
    let has_mask = a.mask().is_some() || b.mask().is_some();
    if has_mask && !options.into().fill_value {
        return Ok(false);
    }
    let is_equal = crate::equal(a.data(), b.data())?;
    if !has_mask {
        return crate::all(is_equal, ())?.truth();
    }
    let mask = masks::either(&a.full_mask()?, &b.full_mask()?)?;
    crate::all(crate::logical_or(is_equal, mask)?, ())?.truth()
}

/// `np.ma.allclose(a, b, masked_equal, rtol, atol)`: whether all elements of two arrays are almost
/// equal: `abs(a - b) <= atol + rtol * abs(b)`. Those that are masked in one of them count as equal,
/// or as different if `masked_equal` is false.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([1.0, 2.0, 3.0], 2)?;
/// assert!(np::ma::allclose(&m, [1.0, 99.0, 3.000001], ())?);
/// assert!(!np::ma::allclose(&m, [1.0, 99.0, 3.000001], false)?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Infinite elements have to be at the same places with the same sign. NaN is close to nothing.
///
/// # Errors
/// If the shapes do not fit together, or these are no numbers.
#[track_caller]
pub fn allclose(
    a: impl MaskedLike,
    b: impl MaskedLike,
    options: impl Into<AllClose>,
) -> Result<bool> {
    let options = options.into();
    let x = a.argument().into_masked_array();
    let mut y = b.argument().into_masked_array();
    if y.dtype().kind() != Kind::Timedelta {
        y = y.astype(crate::result_type((y.data(), 1.0))?)?;
    }
    let mask = masks::union(x.known_mask().cloned(), y.known_mask().cloned())?;
    let is_infinite = |m: &MaskedArray, mask: Option<crate::Array>| {
        MaskedArray::from_parts(crate::isinf(m.data())?, mask).filled(false)
    };
    let x_infinite = is_infinite(&x, mask)?;
    let y_infinite = is_infinite(&y, y.known_mask().cloned())?;
    if !crate::all(crate::equal(&x_infinite, y_infinite)?, ())?.truth()? {
        return Ok(false);
    }
    let is_same = super::equal(&x, &y)?.filled(options.masked_equal)?;
    let limit = super::add(
        options.atol,
        super::multiply(options.rtol, super::absolute(&y)?)?,
    )?;
    let distance = super::ufunc::quietly(|| super::subtract(&x, &y))?;
    let is_close = super::less_equal(super::absolute(distance)?, limit)?;
    let is_close = is_close.filled(options.masked_equal)?;
    crate::all(crate::where_(x_infinite, is_same, is_close)?, ())?.truth()
}

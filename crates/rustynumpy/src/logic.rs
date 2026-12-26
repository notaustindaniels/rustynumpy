//! Comparing whole arrays (`numpy/_core/numeric.py`).

use crate::args::options::options;
use crate::error::Result;
use crate::warnings::{WarningKind, warn};
use crate::{Array, ArrayLike, ArrayView, ErrMode, Kind, Value, calls};
use rustynumpy_core as engine;

options! {
    /// Options of [`np::isclose`](crate::isclose) and [`np::allclose`](crate::allclose).
    IsClose {
        /// `rtol=`: the largest difference, as a multiple of `b`.
        rtol: into(f64) = 1e-5;
        /// `atol=`: the largest difference, which is added to that.
        atol: into(f64) = 1e-8;
        /// `equal_nan=`: whether NaN is close to NaN.
        equal_nan: flag;
    }
}

/// `np.isclose(a, b, ...)`: whether elements are almost equal, which means
/// `abs(a - b) <= atol + rtol * abs(b)`.
///
/// ```
/// # use rustynumpy as np;
/// use np::IsClose;
/// let third = np::array([1.0, 2.0]) / 3.0;
/// assert_eq!(np::isclose(&third * 3.0, [1.0, 2.1], ())?, [true, false]);
/// assert_eq!(np::isclose(&third * 3.0, [1.0, 2.1], IsClose::new().rtol(0.1))?, [true, true]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the shapes do not fit together, or these are no numbers.
#[track_caller]
pub fn isclose(a: impl ArrayLike, b: impl ArrayLike, options: impl Into<IsClose>) -> Result<Array> {
    Ok(are_close(&a, &b, &options.into())?)
}

fn are_close(a: &impl ArrayLike, b: &impl ArrayLike, options: &IsClose) -> engine::Result<Array> {
    // `b` is a float, since the absolute value of the smallest integer is negative.
    let b = b.asarray();
    let b = match b.dtype().kind() {
        Kind::Timedelta => b,
        _ => {
            let float = crate::args::Number::Float(1.0);
            let dtype = calls::result_type(&[b.operand(), crate::args::Operand::Number(float)])?;
            match dtype == b.dtype() {
                true => b,
                false => b.cast_to(dtype.engine())?.into(),
            }
        }
    };
    let IsClose {
        rtol,
        atol,
        equal_nan,
    } = *options;
    if !(rtol.is_finite() && atol.is_finite()) {
        let message = format!(
            "One of rtol or atol is not valid, atol: {}, rtol: {}",
            crate::array(atol),
            crate::array(rtol)
        );
        match crate::geterr().invalid {
            ErrMode::Warn => warn(WarningKind::Runtime, message),
            ErrMode::Raise => {
                return Err(engine::Error::new(
                    engine::ErrorKind::FloatingPoint,
                    message,
                ));
            }
            _ => {}
        }
    }
    let close = || -> Result<Array> {
        let distance = crate::absolute(crate::subtract(a, &b)?)?;
        let allowed = crate::add(atol, crate::multiply(rtol, crate::absolute(&b)?)?)?;
        let is_close = crate::less_equal(distance, allowed)? & crate::isfinite(&b)?;
        let mut result = is_close | crate::equal(a, &b)?;
        if equal_nan {
            result |= crate::isnan(a)? & crate::isnan(&b)?;
        }
        Ok(result)
    };
    let quiet = crate::geterr().invalid(ErrMode::Ignore);
    Ok(crate::errstate(quiet, close)?)
}

/// `np.allclose(a, b, ...)`: whether all elements are almost equal, see [`np::isclose`](isclose).
///
/// ```
/// # use rustynumpy as np;
/// assert!(np::allclose(np::array([0.1, 0.2]) * 3.0, [0.3, 0.6], ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the shapes do not fit together, or these are no numbers.
#[track_caller]
pub fn allclose(a: impl ArrayLike, b: impl ArrayLike, options: impl Into<IsClose>) -> Result<bool> {
    let close = are_close(&a, &b, &options.into())?;
    Ok(calls::count_nonzero(&close)? == close.size())
}

options! {
    /// Options of [`np::array_equal`](crate::array_equal).
    ArrayEqual {
        /// `equal_nan=`: whether NaN is equal to NaN.
        equal_nan: flag;
    }
}

/// `np.array_equal(a1, a2, equal_nan)`: whether both arrays have the same shape, and all elements are
/// equal.
///
/// ```
/// # use rustynumpy as np;
/// assert!(np::array_equal([1, 2], [1.0, 2.0], ())?);
/// assert!(!np::array_equal([[1, 1]], 1, ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// For arrays, `a == b` does the same.
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn array_equal(a1: impl Value, a2: impl Value, options: impl Into<ArrayEqual>) -> Result<bool> {
    let (a1, a2) = (a1.value().into_view(), a2.value().into_view());
    let can_have_nan = |array: &ArrayView<'_>| {
        let kind = array.dtype().kind();
        !(kind.is_integer() || kind == Kind::Bool)
    };
    let has_nan = options.into().equal_nan && (can_have_nan(&a1) || can_have_nan(&a2));
    if !has_nan || a1.shape() != a2.shape() {
        return Ok(calls::array_equal(&a1.operand(), &a2.operand())?);
    }
    let both_nan = crate::isnan(&a1)? & crate::isnan(&a2)?;
    let equal = calls::equal(&a1.operand(), &a2.operand(), true)? | both_nan;
    Ok(calls::count_nonzero(&equal)? == equal.size())
}

/// `np.array_equiv(a1, a2)`: whether all elements are equal after both arrays have been broadcast to
/// the same shape.
///
/// ```
/// # use rustynumpy as np;
/// assert!(np::array_equiv([1, 2], [[1, 2], [1, 2]])?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn array_equiv(a1: impl Value, a2: impl Value) -> Result<bool> {
    let (a1, a2) = (a1.value().into_view(), a2.value().into_view());
    if calls::broadcast_shape(&[&a1, &a2]).is_err() {
        return Ok(false);
    }
    let equal = calls::equal(&a1.operand(), &a2.operand(), true)?;
    Ok(calls::count_nonzero(&equal)? == equal.size())
}

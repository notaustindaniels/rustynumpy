//! Real and complex values, infinities and NaN (`numpy/lib/_type_check_impl.py`,
//! `numpy/lib/_ufunclike_impl.py`).

use crate::args::{IntoFloat, IntoView, Number, Single, options::options};
use crate::error::Result;
use crate::warnings::{WarningKind, warn};
use crate::{Array, ArrayLike, ArrayView, ArrayViewMut, DType, Kind, bool_, calls};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::flags::Casting;

/// `np.real(val)`: the real parts of complex numbers. Other arrays stay as they are.
///
/// ```
/// # use rustynumpy as np;
/// let z = np::array([np::complex128::new(1.0, 2.0)]);
/// assert_eq!(np::real(&z)?, [1.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// To change them, use [`Array::real_mut`].
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn real<'a>(val: impl IntoView<'a>) -> Result<ArrayView<'a>> {
    val.into_view().real()
}

/// `np.imag(val)`: the imaginary parts of complex numbers. For other arrays these are zeros.
///
/// To change them, use [`Array::imag_mut`].
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn imag<'a>(val: impl IntoView<'a>) -> Result<ArrayView<'a>> {
    val.into_view().imag()
}

/// `np.iscomplex(x)`: which elements have an imaginary part that is not 0.
///
/// ```
/// # use rustynumpy as np;
/// let z = [np::complex128::new(1.0, 2.0), np::complex128::new(1.0, 0.0)];
/// assert_eq!(np::iscomplex(z)?, [true, false]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// [`np::iscomplexobj`](crate::iscomplexobj) looks at the dtype.
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn iscomplex(x: impl ArrayLike) -> Result<Array> {
    let x = x.asarray();
    match x.dtype().kind() {
        Kind::Complex => crate::not_equal(x.imag()?, 0),
        _ => crate::zeros(x.shape(), bool_),
    }
}

/// `np.isreal(x)`: which elements have an imaginary part that is 0.
///
/// ```
/// # use rustynumpy as np;
/// let z = [np::complex128::new(1.0, 2.0), np::complex128::new(1.0, 0.0)];
/// assert_eq!(np::isreal(z)?, [false, true]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// [`np::isrealobj`](crate::isrealobj) looks at the dtype. This function is only for numbers: as in
/// NumPy, the result is `false` for strings and dates.
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn isreal(x: impl ArrayLike) -> Result<Array> {
    // `==`, which is also possible for strings.
    Ok(x.asarray().imag()?.equal(0))
}

/// `np.real_if_close(a, tol)`: the real parts of complex numbers, if all imaginary parts are almost 0.
/// Otherwise the array as it is.
///
/// ```
/// # use rustynumpy as np;
/// let z = np::array([np::complex128::new(2.1, 4e-14), np::complex128::new(5.2, 3e-15)]);
/// assert_eq!(np::real_if_close(&z, 1000)?, [2.1, 5.2]);
/// assert_eq!(np::real_if_close(&z, ())?.dtype(), np::complex128);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The imaginary parts must be smaller than `tol` times the distance from 1 to the next number, 100
/// by default (`()`). If `tol` is at most 1, it is the limit itself.
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn real_if_close<'a>(a: impl IntoView<'a>, tol: impl IntoFloat) -> Result<ArrayView<'a>> {
    let a = a.into_view();
    if a.dtype().kind() != Kind::Complex {
        return Ok(a);
    }
    let (imag, tol) = (a.imag()?, tol.into_float().unwrap_or(100.0));
    let limit = match tol > 1.0 {
        true => crate::spacing(crate::ones((), imag.dtype())?)? * tol,
        false => crate::array(tol),
    };
    match crate::absolute(&imag)?.less(limit).all(())?.truth()? {
        true => a.real(),
        false => Ok(a),
    }
}

options! {
    /// Options of [`np::nan_to_num`](crate::nan_to_num). The number for NaN can also be given
    /// directly.
    NanToNum from number(nan) {
        /// `nan=`: what replaces NaN, 0 by default.
        nan: number;
        /// `posinf=`: what replaces infinity. By default, this is the largest number of the dtype.
        posinf: number;
        /// `neginf=`: what replaces minus infinity. By default, this is the smallest number of the
        /// dtype.
        neginf: number;
    }
}

/// `np.nan_to_num(x, nan, posinf, neginf)`: replaces NaN by 0, and infinities by very large numbers.
///
/// ```
/// # use rustynumpy as np;
/// let x = np::array([1.0, np::nan, -np::inf]);
/// assert_eq!(np::nan_to_num(&x, ())?, [1.0, 0.0, f64::MIN]);
/// assert_eq!(np::nan_to_num(&x, np::NanToNum::new().neginf(-9))?, [1.0, 0.0, -9.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The replacements can also be arrays that are broadcast to the shape of `x`. Arrays without
/// floats stay as they are. The default replacements for infinity come from
/// [`crate::finfo`], whose limits fit in an `f64` even for `longdouble`.
/// There is no `copy=False`: use `x = np::nan_to_num(x, ())?`.
///
/// # Errors
/// If a replacement cannot be converted to the dtype.
#[track_caller]
pub fn nan_to_num(x: impl ArrayLike, options: impl Into<NanToNum>) -> Result<Array> {
    let options = options.into();
    let mut x = crate::copy(x)?;
    match x.dtype().kind() {
        Kind::Float => replace(&mut x.elements_mut()?, &options)?,
        Kind::Complex => {
            replace(&mut x.real_mut()?, &options)?;
            replace(&mut x.imag_mut()?, &options)?;
        }
        _ => {}
    }
    Ok(x)
}

fn replace(x: &mut ArrayViewMut<'_>, options: &NanToNum) -> engine::Result<()> {
    let zero = Single::Number(Number::Float(0.0));
    let nan = options.nan.clone().unwrap_or(zero);
    let posinf = match &options.posinf {
        Some(number) => number.clone(),
        None => largest(1.0, &x.dtype())?,
    };
    let neginf = match &options.neginf {
        Some(number) => number.clone(),
        None => largest(-1.0, &x.dtype())?,
    };
    for (mask, value) in [
        (crate::isnan(&*x)?, nan),
        (isposinf(&*x)?, posinf),
        (isneginf(&*x)?, neginf),
    ] {
        calls::copy_to(x, &value.operand(), Casting::SameKind, Some(&mask))?;
    }
    Ok(())
}

/// The Rust API exposes finite limits as f64. In particular an infinity
/// replaced in extended precision must still be finite on conversion to f64.
fn largest(sign: f64, dtype: &DType) -> engine::Result<Single> {
    let max = crate::finfo(dtype)?.max;
    Ok(Single::Number(Number::Float(sign * max)))
}

/// `np.isposinf(x)`: which elements are positive infinity.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::isposinf([-np::inf, 0.0, np::inf])?, [false, false, true]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// For complex numbers and dates, whose infinities have no sign.
#[track_caller]
pub fn isposinf(x: impl ArrayLike) -> Result<Array> {
    let x = x.asarray();
    let is_inf = crate::isinf(&x)?;
    check_has_sign(&x)?;
    crate::logical_and(is_inf, !crate::signbit(&x)?)
}

/// `np.isneginf(x)`: which elements are negative infinity.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::isneginf([-np::inf, 0.0, np::inf])?, [true, false, false]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// For complex numbers and dates, whose infinities have no sign.
#[track_caller]
pub fn isneginf(x: impl ArrayLike) -> Result<Array> {
    let x = x.asarray();
    let is_inf = crate::isinf(&x)?;
    check_has_sign(&x)?;
    crate::logical_and(is_inf, crate::signbit(&x)?)
}

fn check_has_sign(x: &ArrayView<'_>) -> engine::Result<()> {
    match x.dtype().kind() {
        Kind::Complex | Kind::Datetime | Kind::Timedelta => Err(Error::type_(format!(
            "This operation is not supported for {} values because it would be ambiguous.",
            x.dtype()
        ))),
        _ => Ok(()),
    }
}

/// `np.fix(x)`: rounds towards zero.
///
/// NumPy has deprecated this function, and [warns](crate::warnings) about it.
/// [`np::trunc`](crate::trunc) is the same.
///
/// # Errors
/// If these are no real numbers.
#[track_caller]
pub fn fix(x: impl ArrayLike) -> Result<Array> {
    warn(
        WarningKind::Deprecation,
        "numpy.fix is deprecated. Use numpy.trunc instead, which is faster and follows the Array \
         API standard.",
    );
    crate::trunc(x)
}

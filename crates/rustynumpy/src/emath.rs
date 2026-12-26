//! `np.emath`: functions whose results are complex where there is no real one
//! (`numpy/lib/_scimath_impl.py`).
//!
//! ```
//! # use rustynumpy as np;
//! assert!(np::sqrt(-1.0)?.item::<f64>()?.is_nan());
//! assert_eq!(np::emath::sqrt(-1.0)?, np::complex128::new(0.0, 1.0));
//! assert_eq!(np::emath::sqrt(4.0)?, 2.0);
//! # Ok::<(), np::Error>(())
//! ```
//!
//! If the numbers of an array are real, the result is complex if at least one of its elements has
//! to be.

use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, Endian, complex64, complex128};

/// Complex numbers that are at least as precise.
fn to_complex(x: &ArrayView<'_>) -> Result<Array> {
    let is_small = [
        crate::float32,
        crate::int8,
        crate::int16,
        crate::uint8,
        crate::uint16,
        complex64,
    ];
    match is_small.contains(&x.dtype().new_byteorder(Endian::Native)) {
        true => x.astype(complex64),
        false => x.astype(complex128),
    }
}

fn is_any_negative(x: &ArrayView<'_>) -> Result<bool> {
    (crate::isreal(x)? & crate::less(x, 0)?).any(())?.truth()
}

/// Complex numbers if there are negative ones.
fn complex_if_negative(x: ArrayView<'_>) -> Result<ArrayView<'_>> {
    match is_any_negative(&x)? {
        true => Ok(to_complex(&x)?.into()),
        false => Ok(x),
    }
}

/// Floats if there are negative integers.
fn float_if_negative(x: ArrayView<'_>) -> Result<ArrayView<'_>> {
    match is_any_negative(&x)? {
        true => Ok((x * 1.0).into()),
        false => Ok(x),
    }
}

/// Complex numbers if there are some below -1 or above 1.
fn complex_if_large(x: ArrayView<'_>) -> Result<ArrayView<'_>> {
    let is_large = crate::isreal(&x)? & crate::absolute(&x)?.greater(1);
    match is_large.any(())?.truth()? {
        true => Ok(to_complex(&x)?.into()),
        false => Ok(x),
    }
}

/// `np.emath.sqrt(x)`: the square roots, complex numbers for negative ones.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::emath::sqrt([-4.0, 9.0])?.imag()?, [2.0, 0.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no numbers.
#[track_caller]
pub fn sqrt(x: impl ArrayLike) -> Result<Array> {
    crate::sqrt(complex_if_negative(x.asarray())?)
}

/// `np.emath.log(x)`: the natural logarithms, complex numbers for negative ones.
///
/// ```
/// # use rustynumpy as np;
/// let expected = np::complex128::new(0.0, np::pi);
/// assert!(np::allclose(np::emath::log(-1)?, expected, ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no numbers.
#[track_caller]
pub fn log(x: impl ArrayLike) -> Result<Array> {
    crate::log(complex_if_negative(x.asarray())?)
}

/// `np.emath.log2(x)`: the logarithms to the base 2, complex numbers for negative ones.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::emath::log2(-1)?.real()?, 0.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no numbers.
#[track_caller]
pub fn log2(x: impl ArrayLike) -> Result<Array> {
    crate::log2(complex_if_negative(x.asarray())?)
}

/// `np.emath.log10(x)`: the logarithms to the base 10, complex numbers for negative ones.
///
/// ```
/// # use rustynumpy as np;
/// assert!(np::allclose(np::emath::log10(-100)?.real()?, 2.0, ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no numbers.
#[track_caller]
pub fn log10(x: impl ArrayLike) -> Result<Array> {
    crate::log10(complex_if_negative(x.asarray())?)
}

/// `np.emath.logn(n, x)`: the logarithms of `x` to the base `n`, complex numbers for negative ones.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::emath::logn(2, [4, 8])?, [2.0, 3.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no numbers, or the shapes do not fit together.
#[track_caller]
pub fn logn(n: impl ArrayLike, x: impl ArrayLike) -> Result<Array> {
    crate::divide(log(x)?, log(n)?)
}

/// `np.emath.power(x, p)`: `x` to the power of `p`. These are complex numbers if there are negative
/// ones in `x`, and floats if there are negative ones in `p`.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::emath::power([2, 4], -1)?, [0.5, 0.25]);
/// assert_eq!(np::emath::power(-4, 2)?.dtype(), np::complex128);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no numbers, or the shapes do not fit together.
#[track_caller]
pub fn power(x: impl ArrayLike, p: impl ArrayLike) -> Result<Array> {
    crate::power(
        complex_if_negative(x.asarray())?,
        float_if_negative(p.asarray())?,
    )
}

/// `np.emath.arccos(x)`: the angles whose cosine is `x`, complex numbers for those below -1 or above 1.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::emath::arccos(1)?, 0.0);
/// assert_eq!(np::emath::arccos(2)?.real()?, 0.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no numbers.
#[track_caller]
pub fn arccos(x: impl ArrayLike) -> Result<Array> {
    crate::arccos(complex_if_large(x.asarray())?)
}

/// `np.emath.arcsin(x)`: the angles whose sine is `x`, complex numbers for those below -1 or above 1.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::emath::arcsin(0)?, 0.0);
/// assert_eq!(np::emath::arcsin(2)?.dtype(), np::complex128);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no numbers.
#[track_caller]
pub fn arcsin(x: impl ArrayLike) -> Result<Array> {
    crate::arcsin(complex_if_large(x.asarray())?)
}

/// `np.emath.arctanh(x)`: the inverse of the hyperbolic tangent, complex numbers for those below -1 or above 1.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::emath::arctanh(0)?, 0.0);
/// assert_eq!(np::emath::arctanh(2)?.dtype(), np::complex128);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no numbers.
#[track_caller]
pub fn arctanh(x: impl ArrayLike) -> Result<Array> {
    crate::arctanh(complex_if_large(x.asarray())?)
}

//! Functions that switch to complex numbers where needed (`lib/_scimath_impl.py`), known in
//! Python as `np.emath` and `np.lib.scimath`.

use rustynumpy_core::create::{IntoArray, asarray};
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::{DType, NdArray, Result, TypeNum, umath};

use crate::number::div;
use crate::type_check::isreal;

/// `_tocomplex`: `complex64` for dtypes that it can hold.
fn to_complex(a: &NdArray) -> Result<NdArray> {
    use TypeNum::*;
    let small = matches!(a.dtype().num(), Float | Byte | Short | UByte | UShort | CFloat);
    a.astype(if small { DType::C64 } else { DType::C128 })
}

/// Is `test` true for any of the elements that are real numbers?
fn any_real(a: &NdArray, test: impl FnOnce(&NdArray) -> Result<NdArray>) -> Result<bool> {
    let real = isreal(a)?;
    truth_value(&umath::bitwise_and(real, test(a)?)?.any(None)?)
}

fn fix_negative(x: impl IntoArray) -> Result<NdArray> {
    let x = asarray(x)?;
    if any_real(&x, |x| x.lt(0))? { to_complex(&x) } else { Ok(x) }
}

fn fix_above_one(x: impl IntoArray) -> Result<NdArray> {
    let x = asarray(x)?;
    if any_real(&x, |x| umath::absolute(x)?.gt(1))? { to_complex(&x) } else { Ok(x) }
}

/// Square root, imaginary for negative numbers: `np.emath.sqrt(x)`.
///
/// ```
/// use rustynumpy_core::c128;
/// use rustynumpy_lib::scimath::sqrt;
/// assert_eq!(sqrt([1.0, 4.0])?.to_vec::<f64>()?, [1.0, 2.0]);
/// assert_eq!(sqrt(-4.0)?.item::<c128>()?, c128::new(0.0, 2.0));
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn sqrt(x: impl IntoArray) -> Result<NdArray> {
    umath::sqrt(fix_negative(x)?)
}

/// Natural logarithm, complex for negative numbers: `np.emath.log(x)`.
pub fn log(x: impl IntoArray) -> Result<NdArray> {
    umath::log(fix_negative(x)?)
}

/// Logarithm to base 10, complex for negative numbers: `np.emath.log10(x)`.
pub fn log10(x: impl IntoArray) -> Result<NdArray> {
    umath::log10(fix_negative(x)?)
}

/// Logarithm to base 2, complex for negative numbers: `np.emath.log2(x)`.
pub fn log2(x: impl IntoArray) -> Result<NdArray> {
    umath::log2(fix_negative(x)?)
}

/// Logarithm of `x` to base `n`, complex if one of them is negative: `np.emath.logn(n, x)`.
pub fn logn(n: impl IntoArray, x: impl IntoArray) -> Result<NdArray> {
    let (x, n) = (fix_negative(x)?, fix_negative(n)?);
    div(umath::log(x)?, umath::log(n)?)?.to_array()
}

/// `x ** p`, complex for negative `x` and in floating point for negative `p`:
/// `np.emath.power(x, p)`.
///
/// ```
/// use rustynumpy_lib::scimath::power;
/// assert_eq!(power([2i64, 4], 2i64)?.to_vec::<i64>()?, [4, 16]);
/// assert_eq!(power([2i64, 4], -2i64)?.to_vec::<f64>()?, [0.25, 0.0625]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn power(x: impl IntoArray, p: impl IntoArray) -> Result<NdArray> {
    let x = fix_negative(x)?;
    let mut p = asarray(p)?;
    if any_real(&p, |p| p.lt(0))? {
        p = umath::multiply(p, 1.0)?;
    }
    umath::power(x, p)
}

/// Inverse cosine, complex outside of [-1, 1]: `np.emath.arccos(x)`.
pub fn arccos(x: impl IntoArray) -> Result<NdArray> {
    umath::arccos(fix_above_one(x)?)
}

/// Inverse sine, complex outside of [-1, 1]: `np.emath.arcsin(x)`.
pub fn arcsin(x: impl IntoArray) -> Result<NdArray> {
    umath::arcsin(fix_above_one(x)?)
}

/// Inverse hyperbolic tangent, complex outside of [-1, 1]: `np.emath.arctanh(x)`.
pub fn arctanh(x: impl IntoArray) -> Result<NdArray> {
    umath::arctanh(fix_above_one(x)?)
}

//! The limits of numbers (`numpy/_core/getlimits.py`).

use crate::error::Result;
use crate::{DType, IntoDType, Kind};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use std::fmt;

/// The smallest and the largest number of an integer dtype.
pub(crate) fn integer_limits(dtype: &DType) -> (i128, i128) {
    let bits = 8 * dtype.itemsize() as u32;
    match dtype.kind() {
        Kind::UnsignedInteger => (0, (1 << bits) - 1),
        _ => (-(1 << (bits - 1)), (1 << (bits - 1)) - 1),
    }
}

/// The limits of an integer dtype, from [`np::iinfo`](iinfo).
#[derive(Clone, PartialEq, Debug)]
#[non_exhaustive]
pub struct IInfo {
    /// The dtype.
    pub dtype: DType,
    /// The number of bits.
    pub bits: usize,
    /// The smallest number.
    pub min: i128,
    /// The largest number.
    pub max: i128,
}

/// The same text as in Python.
impl fmt::Display for IInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let line = "-".repeat(63);
        let IInfo {
            dtype, min, max, ..
        } = self;
        writeln!(f, "Machine parameters for {dtype}\n{line}")?;
        writeln!(f, "min = {min}\nmax = {max}\n{line}")
    }
}

/// `np.iinfo(dtype)`: the limits of an integer dtype.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::iinfo(np::int8)?.max, 127);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If this is no integer dtype.
#[track_caller]
pub fn iinfo(dtype: impl IntoDType) -> Result<IInfo> {
    let dtype = dtype.into_dtype()?.unwrap_or(crate::float64);
    if !dtype.kind().is_integer() {
        return Err(Error::value(format!(
            "Invalid integer data type '{}'.",
            dtype.kind().letter()
        )))?;
    }
    let (min, max) = integer_limits(&dtype);
    Ok(IInfo {
        bits: 8 * dtype.itemsize(),
        min,
        max,
        dtype,
    })
}

/// The limits of a float dtype, from [`np::finfo`](finfo).
///
/// The numbers are `f64` for all dtypes, which can hold those of the smaller ones exactly.
#[derive(Clone, PartialEq, Debug)]
#[non_exhaustive]
pub struct FInfo {
    /// The dtype. For a complex one, it is that of the real and the imaginary part.
    pub dtype: DType,
    /// The number of bits.
    pub bits: usize,
    /// The distance from 1 to the next larger number.
    pub eps: f64,
    /// The distance from 1 to the next smaller number.
    pub epsneg: f64,
    /// The largest number.
    pub max: f64,
    /// The smallest number, `-max`.
    pub min: f64,
    /// The smallest positive number with full precision.
    pub smallest_normal: f64,
    /// The smallest positive number.
    pub smallest_subnormal: f64,
    /// Another name of `smallest_normal`.
    pub tiny: f64,
    /// How many decimal digits are precise.
    pub precision: i32,
    /// `10 ** -precision`
    pub resolution: f64,
    /// The exponent of `eps`, which is a power of 2.
    pub machep: i32,
    /// The exponent of `epsneg`, which is a power of 2.
    pub negep: i32,
    /// The smallest exponent of a number with full precision.
    pub minexp: i32,
    /// The smallest power of 2 that is too large.
    pub maxexp: i32,
    /// The number of bits of the exponent.
    pub nexp: i32,
    /// The number of bits of the exponent, without the special values.
    pub iexp: i32,
    /// The number of bits of the mantissa.
    pub nmant: i32,
}

/// `np.finfo(dtype)`: the limits of a float or complex dtype.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::finfo(np::float64)?.eps, f64::EPSILON);
/// assert_eq!(np::finfo(np::float16)?.max, 65504.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If this is no float or complex dtype.
#[track_caller]
pub fn finfo(dtype: impl IntoDType) -> Result<FInfo> {
    let Some(given) = dtype.into_dtype()? else {
        return Err(Error::type_("dtype must not be None"))?;
    };
    let (dtype, nmant, maxexp, precision) = match given.engine().num() {
        engine::TypeNum::FLOAT16 => (crate::float16, 10, 16, 3),
        engine::TypeNum::FLOAT32 | engine::TypeNum::COMPLEX64 => (crate::float32, 23, 128, 6),
        engine::TypeNum::FLOAT64 | engine::TypeNum::COMPLEX128 => (crate::float64, 52, 1024, 15),
        engine::TypeNum::LongDouble | engine::TypeNum::CLongDouble => {
            (crate::longdouble, 52, 1024, 15)
        }
        _ => {
            return Err(Error::value(format!(
                "data type {given:?} not compatible with finfo"
            )))?;
        }
    };
    let (minexp, bits) = (2 - maxexp, 8 * dtype.itemsize());
    let eps = 2f64.powi(-nmant);
    // `2 ** maxexp` itself is too large for the largest dtype.
    let max = (2.0 - eps) * 2f64.powi(maxexp - 1);
    // Rounded to the dtype, in which NumPy calculates it.
    let resolution = match nmant {
        10 => crate::math::f16::from_f64(1e-3).to_f64(),
        23 => f64::from(1e-6f32),
        _ => 1e-15,
    };
    let exponents = f64::from(maxexp - minexp);
    Ok(FInfo {
        dtype,
        bits,
        eps,
        epsneg: eps / 2.0,
        max,
        min: -max,
        smallest_normal: 2f64.powi(minexp),
        smallest_subnormal: 2f64.powi(minexp) * eps,
        tiny: 2f64.powi(minexp),
        precision,
        resolution,
        machep: -nmant,
        negep: -nmant - 1,
        minexp,
        maxexp,
        nexp: (exponents + 2.0).log2().ceil() as i32,
        iexp: exponents.log2().ceil() as i32,
        nmant,
    })
}

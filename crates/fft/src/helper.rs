//! `fftshift`, `ifftshift`, `fftfreq`, `rfftfreq` (`fft/_helper.py`).

use rustynumpy_core::args::{Axis, Casting};
use rustynumpy_core::create::{ArangeOpts, arange_with, python_divide};
use rustynumpy_core::dtype::can_cast_dtypes;
use rustynumpy_core::error::Result;
use rustynumpy_core::manip::roll;
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::ufunc::{UFunc, UFuncOpts};
use rustynumpy_core::{DType, NdArray, Operand, TypeNum, bail, c128, errstate, ufuncs, umath};
use rustynumpy_math::fpe::FpFlags;

use crate::transforms::length;

/// Swap the halves of the given axes (`None`: of all axes), so that frequency zero, which the
/// transforms put first, comes to the middle.
///
/// An axis that does not exist is an `IndexError`.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_fft::{fftshift, ifftshift};
///
/// let a = NdArray::from_vec(vec![0, 1, 2, -2, -1]);
/// let shifted = fftshift(&a, None)?;
/// assert_eq!(shifted.to_vec::<i32>()?, [-2, -1, 0, 1, 2]);
/// assert_eq!(ifftshift(&shifted, None)?.to_vec::<i32>()?, [0, 1, 2, -2, -1]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn fftshift(x: &NdArray, axes: impl Into<Axis>) -> Result<NdArray> {
    shift(x, axes.into(), 1)
}

/// Inverse of [`fftshift`]. The two differ for axes of odd length.
pub fn ifftshift(x: &NdArray, axes: impl Into<Axis>) -> Result<NdArray> {
    shift(x, axes.into(), -1)
}

fn shift(x: &NdArray, axes: Axis, sign: i64) -> Result<NdArray> {
    let axes: Vec<isize> = match axes {
        Axis::None => (0..x.ndim() as isize).collect(),
        Axis::One(axis) => vec![axis],
        Axis::Many(axes) => axes.to_vec(),
    };
    let half = |&axis: &isize| Ok(sign * (length(x, &Axis::One(axis))? / 2) as i64);
    let shifts: Vec<i64> = axes.iter().map(half).collect::<Result<_>>()?;
    roll(x, shifts, axes)
}

/// The frequencies that belong to the `n` points of [`fft`](crate::fft): zero, the positive
/// ones, then the negative ones, in cycles per unit of the sample distance `d`.
///
/// `n` is an integer; an array without axes stands for a NumPy scalar. `d` is usually a number,
/// but can be an array that goes together with the result. A `d` or `n` of zero is a
/// `ZeroDivisionError`.
///
/// ```
/// use rustynumpy_fft::fftfreq;
///
/// assert_eq!(fftfreq(4, 0.5)?.to_vec::<f64>()?, [0.0, 0.5, -1.0, -0.5]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn fftfreq(n: impl Into<Operand>, d: impl Into<Operand>) -> Result<NdArray> {
    let (n, d) = (n.into(), d.into());
    let value = count(&n)?;
    let unit = unit(&n, &value, &d)?;
    let Some(size) = value.as_i64() else {
        bail!(Value, "Maximum allowed dimension exceeded");
    };
    let Ok(size) = usize::try_from(size) else {
        bail!(Value, "negative dimensions are not allowed");
    };
    let results = NdArray::zeros(size, DType::I64)?;
    let split;
    let (stop, start): (Operand, Operand) = match &n {
        Operand::Weak(_) => {
            split = size.div_ceil(2) as isize;
            (split.into(), (-(size as isize / 2)).into())
        }
        Operand::Array(n) => {
            let stop = half(&scalar("scalar subtract", &ufuncs::SUBTRACT, n, Some(1), |n| n - 1)?)?;
            let stop = scalar("scalar add", &ufuncs::ADD, &stop, Some(1), |n| n + 1)?;
            let Ok(points) = isize::try_from(integer(&stop)?.expect("an integer")) else {
                // `n - 1` has wrapped around: `n` is zero as `uint64`.
                return umath::multiply(results, unit);
            };
            split = points;
            let start = scalar("scalar negative", &ufuncs::NEGATIVE, &half(n)?, None, |n| -n)?;
            (stop.into(), start.into())
        }
    };
    results.i(..split)?.assign(&range(0.into(), stop)?)?;
    results.i(split..)?.assign(&range(start, 0.into())?)?;
    umath::multiply(results, unit)
}

/// The frequencies that belong to the `n / 2 + 1` points of [`rfft`](crate::rfft). See
/// [`fftfreq`]; in contrast to that, the last one is positive. For a negative `n` there are none.
///
/// ```
/// use rustynumpy_fft::rfftfreq;
///
/// assert_eq!(rfftfreq(4, 0.5)?.to_vec::<f64>()?, [0.0, 0.5, 1.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn rfftfreq(n: impl Into<Operand>, d: impl Into<Operand>) -> Result<NdArray> {
    let (n, d) = (n.into(), d.into());
    let value = count(&n)?;
    let unit = unit(&n, &value, &d)?;
    let stop: Operand = match &n {
        Operand::Weak(_) => PyInt::from((value.to_bigint() >> 1u32) + 1).into(),
        Operand::Array(n) => {
            scalar("scalar add", &ufuncs::ADD, &half(n)?, Some(1), |n| n + 1)?.into()
        }
    };
    umath::multiply(range(0.into(), stop)?, unit)
}

/// The value of `n`, which has to be an integer.
fn count(n: &Operand) -> Result<PyInt> {
    let value = match n {
        Operand::Weak(WeakScalar::Int(n)) => return Ok(n.clone()),
        Operand::Array(n) if n.ndim() == 0 && n.dtype().num() == TypeNum::TimeDelta => {
            // This is an integer for NumPy, too, but there is no reciprocal of it.
            umath::divide(1.0, n)?;
            None
        }
        Operand::Array(n) if n.ndim() == 0 => integer(n)?,
        _ => None,
    };
    match value {
        Some(value) => Ok(value.into()),
        None => bail!(Value, "n should be an integer"),
    }
}

/// The only element of an integer array.
fn integer(a: &NdArray) -> Result<Option<i128>> {
    let num = a.dtype().num();
    Ok(if num.is_unsigned() {
        Some(a.astype(DType::U64)?.item::<u64>()?.into())
    } else if num.is_integer() {
        Some(a.astype(DType::I64)?.item::<i64>()?.into())
    } else {
        None
    })
}

/// `1.0 / (n * d)`, the distance between two frequencies. `value` is that of `n`.
fn unit(n: &Operand, value: &PyInt, d: &Operand) -> Result<Operand> {
    let is_scalar = |a: &NdArray| a.ndim() == 0;
    let product: Operand = match (n, d) {
        (Operand::Weak(_), Operand::Weak(d)) => match d {
            WeakScalar::Int(d) => PyInt::from(value.to_bigint() * d.to_bigint()).into(),
            WeakScalar::Float(d) => (value.to_f64()? * d).into(),
            WeakScalar::Complex(d) => (c128::new(value.to_f64()?, 0.0) * d).into(),
        },
        (_, Operand::Array(d)) if !is_scalar(d) => umath::multiply(n, d)?.into(),
        _ => {
            let (product, mut flags) =
                ufuncs::MULTIPLY.call_status(&[n.clone(), d.clone()], &UFuncOpts::default())?;
            let other = match d {
                Operand::Weak(WeakScalar::Int(d)) => Some(d.clone()),
                Operand::Weak(_) => None,
                Operand::Array(d) => integer(d)?.map(PyInt::from),
            };
            if let (Some(other), Some(product)) = (other, integer(&product[0])?)
                && value.to_bigint() * other.to_bigint() != PyInt::from(product).to_bigint()
            {
                flags |= FpFlags::OVERFLOW;
            }
            errstate::report(if meet(n, d) { "scalar multiply" } else { "multiply" }, flags)?;
            product[0].clone().into()
        }
    };
    match &product {
        Operand::Array(a) if !is_scalar(a) || !meet(&1.0.into(), &product) => {
            Ok(umath::divide(1.0, product)?.into())
        }
        _ => python_divide(&1.0.into(), &product, false),
    }
}

/// Does NumPy's scalar arithmetic (`scalarmath.c.src`) know what to do with these numbers? If
/// none of them can be converted to the type of the other, they become arrays, and warnings do
/// not mention scalars.
fn meet(a: &Operand, b: &Operand) -> bool {
    let (number, scalar) = match (a, b) {
        (Operand::Array(a), Operand::Array(b)) => {
            let safe = |from: &NdArray, to: &NdArray| {
                can_cast_dtypes(from.dtype(), to.dtype(), Casting::Safe)
            };
            return safe(a, b) || safe(b, a);
        }
        (Operand::Weak(number), Operand::Array(scalar))
        | (Operand::Array(scalar), Operand::Weak(number)) => (number, scalar.dtype().num()),
        _ => return true,
    };
    match number {
        WeakScalar::Int(_) => true,
        WeakScalar::Float(_) => scalar.is_float() || scalar.is_complex(),
        WeakScalar::Complex(_) => scalar.is_complex(),
    }
}

/// `n // 2` for a NumPy scalar.
fn half(n: &NdArray) -> Result<NdArray> {
    scalar("scalar floor_divide", &ufuncs::FLOOR_DIVIDE, n, Some(2), |n| n.div_euclid(2))
}

/// An operation on a NumPy integer, and maybe a plain one. In contrast to that on arrays it warns
/// if the result, which is `exact`, does not fit.
fn scalar(
    name: &str,
    ufunc: &UFunc,
    n: &NdArray,
    other: Option<i64>,
    exact: fn(i128) -> i128,
) -> Result<NdArray> {
    let inputs: Vec<Operand> = [n.into()].into_iter().chain(other.map(Operand::from)).collect();
    let (result, mut flags) = ufunc.call_status(&inputs, &UFuncOpts::default())?;
    if integer(n)?.map(exact) != integer(&result[0])? {
        flags |= FpFlags::OVERFLOW;
    }
    errstate::report(name, flags)?;
    Ok(result[0].clone())
}

/// `np.arange(start, stop, dtype=int)`
fn range(start: Operand, stop: Operand) -> Result<NdArray> {
    arange_with(start, stop, 1, &ArangeOpts { dtype: Some(DType::I64), ..Default::default() })
}

//! Integers with a sign and 128 bits, and arithmetic that notices overflow
//! (`npy_extint128.h`).

use super::arguments::unpack;
use crate::prelude::*;
use crate::support::convert::{parsed_int, parsed_long_long};
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::types::PyInt;
use rustynumpy_core::math::extint128::ExtInt128;

#[cold]
fn overflow() -> PyErr {
    PyOverflowError::new_err("")
}

/// `int128_from_pylong`: anything that `int` can convert.
fn int128(obj: &Obj<'_>) -> PyResult<ExtInt128> {
    let number = obj.py().get_type::<PyInt>().call1((obj,))?;
    let is_negative = number.lt(0)?;
    let magnitude = if is_negative { number.neg()? } else { number };
    let magnitude = magnitude.extract::<u128>().map_err(|_| overflow())?;
    // `False` stands for a negative zero.
    let is_minus_zero = magnitude == 0 && obj.is_instance_of::<PyBool>();
    Ok(ExtInt128::new(is_negative || is_minus_zero, magnitude))
}

/// `pylong_from_int128`
fn python_int(py: Python<'_>, number: ExtInt128) -> PyResult<Obj<'_>> {
    let magnitude = number.magnitude().into_pyobject(py)?;
    if number.is_sign_negative() {
        magnitude.neg()
    } else {
        Ok(magnitude.into_any())
    }
}

/// Fails if an operation reports an overflow.
fn exact<T>((value, overflows): (T, bool)) -> PyResult<T> {
    if overflows {
        Err(overflow())
    } else {
        Ok(value)
    }
}

/// `extint_safe_binop(a, b, op)`: 64-bit addition, subtraction or multiplication.
pub fn safe_binop<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [a, b, op] = unpack(args, "extint_safe_binop")?;
    let (a, b) = (parsed_long_long(a)?, parsed_long_long(b)?);
    let result = match parsed_int(op)? {
        1 => a.overflowing_add(b),
        2 => a.overflowing_sub(b),
        3 => a.overflowing_mul(b),
        _ => return Err(PyValueError::new_err("invalid op")),
    };
    Ok(exact(result)?.into_pyobject(py)?.into_any())
}

pub fn to_128<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [a] = unpack(args, "extint_to_128")?;
    python_int(py, parsed_long_long(a)?.into())
}

pub fn to_64<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [a] = unpack(args, "extint_to_64")?;
    Ok(exact(int128(a)?.to_i64())?.into_pyobject(py)?.into_any())
}

pub fn mul_64_64<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [a, b] = unpack(args, "extint_mul_64_64")?;
    python_int(
        py,
        ExtInt128::mul_i64(parsed_long_long(a)?, parsed_long_long(b)?),
    )
}

pub fn add_128<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [a, b] = unpack(args, "extint_add_128")?;
    python_int(py, exact(int128(a)?.overflowing_add(int128(b)?))?)
}

pub fn sub_128<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [a, b] = unpack(args, "extint_sub_128")?;
    python_int(py, exact(int128(a)?.overflowing_sub(int128(b)?))?)
}

pub fn neg_128<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [a] = unpack(args, "extint_neg_128")?;
    python_int(py, -int128(a)?)
}

pub fn shl_128<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [a] = unpack(args, "extint_shl_128")?;
    python_int(py, int128(a)?.shl())
}

pub fn shr_128<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [a] = unpack(args, "extint_shr_128")?;
    python_int(py, int128(a)?.shr())
}

pub fn gt_128<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [a, b] = unpack(args, "extint_gt_128")?;
    let greater = int128(a)? > int128(b)?;
    Ok(PyBool::new(py, greater).to_owned().into_any())
}

/// The arguments of the divisions, whose divisor must be positive.
fn operands(args: &Args<'_, '_>, name: &str) -> PyResult<(ExtInt128, i64)> {
    let [a, b] = unpack(args, name)?;
    let b = parsed_long_long(b)?;
    if b <= 0 {
        return Err(PyValueError::new_err(""));
    }
    Ok((int128(a)?, b))
}

pub fn divmod_128_64<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (a, b) = operands(args, "extint_divmod_128_64")?;
    let (quotient, remainder) = a.divmod_i64(b);
    let result = (python_int(py, quotient)?, remainder).into_pyobject(py)?;
    Ok(result.into_any())
}

pub fn floordiv_128_64<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (a, b) = operands(args, "extint_floordiv_128_64")?;
    python_int(py, a.div_floor_i64(b))
}

pub fn ceildiv_128_64<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (a, b) = operands(args, "extint_ceildiv_128_64")?;
    python_int(py, a.div_ceil_i64(b))
}

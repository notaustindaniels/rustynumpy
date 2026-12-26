//! `StringDType` elements and the objects of programs without Python
//! ([`Value`]).

use num_bigint::BigInt;
use num_traits::FromPrimitive;

use super::set;
use super::setitem::{set_number, set_scalar, set_text};
use crate::create::weak_from_scalar;
use crate::dtype::DType;
use crate::element::f16;
use crate::error::Result;
use crate::object::runtime;
use crate::object::value::Value;
use crate::operand::WeakScalar;
use crate::scalar::Scalar;

/// Is the missing-value object `na` equal to a scalar? See
/// [`crate::object::ObjectRuntime::equals_metadata`].
pub(crate) fn equals(na: &Value, value: &Scalar) -> bool {
    match value {
        // SAFETY: without Python all objects are values.
        Scalar::Object(o) => is_equal(na, unsafe { Value::from_ref(o) }),
        Scalar::Bytes(v) => matches!(na, Value::Bytes(b) if b == v),
        // NumPy compares in the precision of its scalar.
        Scalar::F32(v) => real(na).is_some_and(|na| na as f32 == *v),
        Scalar::F16(v) => real(na).is_some_and(|na| f16::from_f64(na) == *v),
        Scalar::F64(v) if v.is_nan() => matches!(na, Value::Float(na) if na.is_nan()),
        value => match (number(na), weak_from_scalar(value)) {
            (Some(a), Ok(b)) => equal_numbers(&a, &b),
            _ => false,
        },
    }
}

/// `a == b`, where NaN equals itself like for missing values.
fn is_equal(a: &Value, b: &Value) -> bool {
    match (number(a), number(b)) {
        (Some(WeakScalar::Float(a)), Some(WeakScalar::Float(b))) if a.is_nan() => b.is_nan(),
        (Some(a), Some(b)) => equal_numbers(&a, &b),
        _ => a == b,
    }
}

fn number(value: &Value) -> Option<WeakScalar> {
    Some(match value {
        Value::Bool(v) => WeakScalar::Int(i64::from(*v).into()),
        Value::Int(v) => WeakScalar::Int(v.clone()),
        Value::Float(v) => WeakScalar::Float(*v),
        Value::Complex(v) => WeakScalar::Complex(*v),
        _ => return None,
    })
}

fn real(value: &Value) -> Option<f64> {
    match number(value)? {
        WeakScalar::Int(v) => v.to_f64().ok(),
        WeakScalar::Float(v) => Some(v),
        WeakScalar::Complex(_) => None,
    }
}

/// Python's exact comparison.
fn equal_numbers(a: &WeakScalar, b: &WeakScalar) -> bool {
    use WeakScalar::*;
    match (a, b) {
        (Int(a), Int(b)) => a == b,
        (Float(a), Float(b)) => a == b,
        (Int(a), Float(b)) | (Float(b), Int(a)) => {
            b.fract() == 0.0 && BigInt::from_f64(*b).is_some_and(|b| b == a.to_bigint())
        }
        (Complex(a), Complex(b)) => a.re == b.re && a.im == b.im,
        (Complex(a), b) | (b, Complex(a)) => a.im == 0.0 && equal_numbers(&Float(a.re), b),
    }
}

/// `element[()] = value`
///
/// # Safety
/// As for [`set_scalar`].
pub(crate) unsafe fn store(value: &Value, dtype: &DType, dst: *mut u8) -> Result<()> {
    let params = dtype.vstring_params();
    let na = params.na.as_ref().and_then(|na| na.object.downcast_ref::<Value>());
    // SAFETY: guaranteed by the caller.
    unsafe {
        match value {
            Value::Str(v) => {
                let text = v.chars().map(u32::from).collect();
                set_scalar(dtype, &Scalar::Str(text), false, dst)
            }
            Value::Bytes(v) => set_scalar(dtype, &Scalar::Bytes(v.clone()), false, dst),
            value if na.is_some_and(|na| is_equal(na, value)) => {
                set(dst, None);
                Ok(())
            }
            Value::Bool(v) => set_scalar(dtype, &Scalar::Bool(*v), false, dst),
            Value::Int(v) => set_number(dtype, &WeakScalar::Int(v.clone()), dst),
            Value::Float(v) => set_scalar(dtype, &Scalar::F64(*v), false, dst),
            Value::Complex(v) => set_scalar(dtype, &Scalar::C128(*v), false, dst),
            value => set_text(dtype, dst, || runtime().str(&value.clone().into())),
        }
    }
}

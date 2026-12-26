//! Arrays and NumPy scalars among the values: their operators are those of arrays
//! (`number.c`, `scalarmath.c.src`, `scalartypes.c.src`).

use std::hash::{DefaultHasher, Hash, Hasher};
use std::hint::black_box;

use num_bigint::BigInt;
use rustynumpy_math::fpe::{self, FpFlags};

use super::compare::{hash_tuple, unsupported};
use super::convert::{from_scalar, load, natural_number, to_nested};
use super::number::{hash_complex, hash_float, hash_int, rounded, valid_hash};
use super::{Value, compare as values, nested, ops};
use crate::args::{Casting, Order};
use crate::array::NdArray;
use crate::create::{self, scalar_arithmetic, weak_from_scalar};
use crate::datetime::calendar::{DateTimeFields, NAT, TimeDeltaFields};
use crate::dtype::{DType, DateTimeUnit, TypeNum, can_cast_dtypes};
use crate::dtype_ops;
use crate::error::{Error, Result};
use crate::object::{BinOp, CmpOp, UnOp};
use crate::operand::{Operand, WeakScalar};
use crate::pyint::PyInt;
use crate::scalar::Scalar;
use crate::ufunc::UFunc;
use crate::umath::ufuncs;
use crate::{bail, errstate, umath};

/// Are these two references to one array? A view of all elements counts as the same.
pub(super) fn is_same(a: &NdArray, b: &NdArray) -> bool {
    a.data_ptr() == b.data_ptr()
        && a.dtype().is_same(b.dtype())
        && a.shape() == b.shape()
        && a.strides() == b.strides()
}

/// Are both values the same array?
pub(super) fn are_same(a: &Value, b: &Value) -> bool {
    matches!((a, b), (Value::Array(a), Value::Array(b)) if is_same(a, b))
}

/// The type of a NumPy scalar as error messages show it.
pub(super) fn scalar_type_name(v: &Scalar) -> &'static str {
    match v {
        Scalar::Bool(_) => "numpy.bool",
        Scalar::I8(_) => "numpy.int8",
        Scalar::U8(_) => "numpy.uint8",
        Scalar::I16(_) => "numpy.int16",
        Scalar::U16(_) => "numpy.uint16",
        Scalar::I32(_) => "numpy.int32",
        Scalar::U32(_) => "numpy.uint32",
        Scalar::I64(_) => "numpy.int64",
        Scalar::U64(_) => "numpy.uint64",
        Scalar::LongLong(_) => "numpy.longlong",
        Scalar::ULongLong(_) => "numpy.ulonglong",
        Scalar::F16(_) => "numpy.float16",
        Scalar::F32(_) => "numpy.float32",
        Scalar::F64(_) => "numpy.float64",
        Scalar::LongDouble(_) => "numpy.longdouble",
        Scalar::C64(_) => "numpy.complex64",
        Scalar::C128(_) => "numpy.complex128",
        Scalar::CLongDouble(_) => "numpy.clongdouble",
        Scalar::Bytes(_) => "numpy.bytes_",
        Scalar::Str(_) => "numpy.str_",
        Scalar::VString(_) => "str",
        Scalar::DateTime(..) => "numpy.datetime64",
        Scalar::TimeDelta(..) => "numpy.timedelta64",
        Scalar::Void(_) => "numpy.void",
        Scalar::Object(_) => "object",
    }
}

/// `np.asarray(v)`
fn to_array(v: &Value) -> Result<NdArray> {
    match v {
        Value::Array(a) => Ok(a.clone()),
        Value::Scalar(v) => create::array(v),
        other => create::array(to_nested(other)?),
    }
}

/// The value as an operand: Python numbers adapt to the array.
fn operand(v: &Value) -> Result<Operand> {
    if let (Some(v), false) = (v.number(), matches!(v, Value::Bool(_))) {
        return Ok(Operand::Weak(v));
    }
    to_array(v).map(Operand::Array)
}

/// The element of an array without dimensions.
pub(super) fn item(a: &NdArray) -> Result<Value> {
    result(a.clone())
}

/// The object for the result of a calculation: a single element is a scalar
/// (`PyArray_Return`).
fn result(a: NdArray) -> Result<Value> {
    if a.ndim() > 0 {
        return Ok(Value::Array(a));
    }
    Ok(match a.to_scalar()? {
        object @ Scalar::Object(_) => from_scalar(&object)?,
        v => Value::Scalar(v),
    })
}

/// What the operator of a NumPy number does with the other operand (`convert_to_@name@` of
/// `scalarmath.c.src`).
enum Other {
    /// It is a number that fits, and becomes one of the same type.
    Same(NdArray),
    /// The other operand is the one that has to know.
    Knows,
    /// The operands become arrays.
    Array,
}

fn convert(own: TypeNum, other: &Value) -> Result<Other> {
    if let Value::Scalar(v) = other {
        let num = v.num();
        if !num.is_number() && !num.is_bool() {
            return Ok(Other::Array);
        }
        let casts = |a: TypeNum, b: TypeNum| {
            can_cast_dtypes(&DType::from(a), &DType::from(b), Casting::Safe)
        };
        if num == own || casts(num, own) {
            return Ok(Other::Same(NdArray::from_scalar(v).astype(DType::from(own))?));
        }
        return Ok(if casts(own, num) { Other::Knows } else { Other::Array });
    }
    match other.number() {
        None => Ok(Other::Array),
        Some(WeakScalar::Float(_)) if own.is_integer() => Ok(Other::Array),
        Some(WeakScalar::Complex(_)) if !own.is_complex() => Ok(Other::Array),
        Some(v) => {
            let out = NdArray::zeros((), DType::from(own))?;
            // SAFETY: the only element of a new array.
            unsafe { create::store_weak(&v, out.dtype(), out.data_ptr())? };
            Ok(Other::Same(out))
        }
    }
}

/// `a` and `b` as Python objects, if one is a NumPy scalar and the other an object that is
/// nothing like an array (`find_binary_operation_path`).
fn unboxed(a: &Value, b: &Value) -> Result<Option<(Value, Value)>> {
    let is_plain = |v: &Value| {
        use Value::{Date, DateTime, TimeDelta};
        matches!(v, Value::None | Value::DType(_) | Date(_) | DateTime(_) | TimeDelta(_))
    };
    let item = |v: &Scalar| from_scalar(v).map(|v| Some(v).filter(|v| !v.is_numpy()));
    Ok(match (a, b) {
        (Value::Scalar(a), b) if is_plain(b) => item(a)?.map(|a| (a, b.clone())),
        (a, Value::Scalar(b)) if is_plain(a) => item(b)?.map(|b| (a.clone(), b)),
        _ => None,
    })
}

/// The type of a value that has the operators of NumPy's numbers.
fn number_type(v: &Value) -> Option<TypeNum> {
    match v {
        Value::Scalar(v) if v.num().is_number() && !v.num().is_bool() => Some(v.num()),
        _ => None,
    }
}

pub(super) fn binary(op: BinOp, a: &Value, b: &Value) -> Result<Value> {
    if matches!(a, Value::Array(_)) || matches!(b, Value::Array(_)) {
        return array_binary(op, a, b);
    }
    if op == BinOp::MatMul {
        // Only arrays have this operator.
        return Err(ops::unsupported(op, a, b));
    }
    for is_forward in [true, false] {
        let (own, other) = if is_forward { (a, b) } else { (b, a) };
        let Some(num) = number_type(own) else {
            // Texts leave the operators to the other operand.
            if own.is_numpy() && !is_text(own) {
                return array_binary(op, a, b);
            }
            continue;
        };
        use BinOp::*;
        match op {
            LShift | RShift | And | Or | Xor if !num.is_integer() => {
                return array_binary(op, a, b);
            }
            FloorDiv | DivMod | Mod if num.is_complex() => continue,
            _ => {}
        }
        // The quotient of integers is a `float64`, and with it every Python `int`.
        let is_quotient = op == TrueDiv && num.is_integer();
        let converted = match (is_quotient, other.number()) {
            (true, Some(WeakScalar::Int(_))) => convert(TypeNum::Double, other)?,
            _ => convert(num, other)?,
        };
        match converted {
            Other::Same(other) => {
                let out = if is_quotient { DType::F64 } else { num.into() };
                let (own, other) = (to_array(own)?.astype(&out)?, other.astype(&out)?);
                let (a, b) = if is_forward { (own, other) } else { (other, own) };
                return number_binary(op, a, b);
            }
            Other::Knows => {}
            Other::Array => return array_binary(op, a, b),
        }
    }
    Err(ops::unsupported(op, a, b))
}

/// The ufunc of an operator, except for `divmod`, which has two results.
fn ufunc(op: BinOp) -> &'static UFunc {
    match op {
        BinOp::Add => &ufuncs::ADD,
        BinOp::Sub => &ufuncs::SUBTRACT,
        BinOp::Mul => &ufuncs::MULTIPLY,
        BinOp::TrueDiv => &ufuncs::DIVIDE,
        BinOp::FloorDiv => &ufuncs::FLOOR_DIVIDE,
        BinOp::Mod => &ufuncs::REMAINDER,
        BinOp::DivMod => &ufuncs::DIVMOD,
        BinOp::Pow => &ufuncs::POWER,
        BinOp::LShift => &ufuncs::LEFT_SHIFT,
        BinOp::RShift => &ufuncs::RIGHT_SHIFT,
        BinOp::And => &ufuncs::BITWISE_AND,
        BinOp::Or => &ufuncs::BITWISE_OR,
        BinOp::Xor => &ufuncs::BITWISE_XOR,
        BinOp::MatMul => &ufuncs::MATMUL,
    }
}

/// The operator of arrays.
fn array_binary(op: BinOp, a: &Value, b: &Value) -> Result<Value> {
    if let Some((a, b)) = unboxed(a, b)? {
        return ops::binary(op, &a, &b);
    }
    if op == BinOp::DivMod {
        let (quotient, remainder) = umath::divmod(operand(a)?, operand(b)?)?;
        return Ok(Value::Tuple(vec![result(quotient)?, result(remainder)?]));
    }
    if let (BinOp::Pow, Value::Array(a)) = (op, a) {
        return result(a.pow(operand(b)?)?);
    }
    result(ufunc(op).call([operand(a)?, operand(b)?])?)
}

/// The operator of two NumPy numbers of one type. They also report integer overflow, and all
/// errors under another name than arrays.
fn number_binary(op: BinOp, a: NdArray, b: NdArray) -> Result<Value> {
    let is_integer = a.dtype().num().is_integer();
    let is_half = a.dtype().num() == TypeNum::Half;
    let is_complex = a.dtype().num().is_complex();
    let before = fpe::get();
    let exact: fn(BigInt, BigInt) -> Option<BigInt> = match op {
        BinOp::Add => |a, b| Some(a + b),
        BinOp::Sub => |a, b| Some(a - b),
        BinOp::Mul => |a, b| Some(a * b),
        // Division reports it, and a power never does.
        _ => |_, _| None,
    };
    let name = match op {
        BinOp::LShift => "lshift",
        BinOp::RShift => "rshift",
        BinOp::And => "and",
        BinOp::Or => "or",
        BinOp::Xor => "xor",
        _ => ufunc(op).name(),
    };
    let mut remainder = None;
    let call = |a: &Operand, b: &Operand| match op {
        BinOp::DivMod => {
            let (quotient, rest) = umath::divmod(a.clone(), b.clone())?;
            remainder = Some(rest);
            Ok(quotient)
        }
        // For half precision it is calculated together with the quotient, whose errors count.
        BinOp::Mod if is_half => Ok(umath::divmod(a.clone(), b.clone())?.1),
        BinOp::Mul if is_complex => multiply_complex(a, b),
        // The bits of the divisor are not 0, so that NumPy also calculates the remainder.
        BinOp::FloorDiv if is_negative_zero_half(b)? => Ok(umath::divmod(a.clone(), b.clone())?.0),
        _ => ufunc(op).call([a.clone(), b.clone()]),
    };
    let name = format!("scalar {name}");
    let out = scalar_arithmetic(&name, &a.into(), &b.into(), false, call, exact)?;
    if is_integer {
        // Integers do not touch the flags of the CPU, which a loop around this checks.
        fpe::clear();
        fpe::raise(before);
    }
    let out = match out {
        Operand::Array(a) => result(a)?,
        Operand::Weak(v) => v.into(),
    };
    match remainder {
        Some(rest) => Ok(Value::Tuple(vec![out, result(rest)?])),
        None => Ok(out),
    }
}

fn is_negative_zero_half(v: &Operand) -> Result<bool> {
    let Operand::Array(v) = v else { return Ok(false) };
    if v.dtype().num() != TypeNum::Half {
        return Ok(false);
    }
    Ok(matches!(v.to_scalar()?, Scalar::F16(v) if v.to_bits() == 0x8000))
}

/// The product of two complex numbers of one type. It is rounded after every step, while the
/// loops of arrays keep the exact products for the sum where the CPU can do so.
fn multiply_complex(a: &Operand, b: &Operand) -> Result<NdArray> {
    let scalar = |v: &Operand| match v {
        Operand::Array(a) => a.to_scalar(),
        Operand::Weak(_) => unreachable!("numbers with a type"),
    };
    let (a, b) = (scalar(a)?, scalar(b)?);
    fpe::clear();
    let product = match black_box((a, b)) {
        (Scalar::C64(a), Scalar::C64(b)) => Scalar::C64(black_box(a * b)),
        (Scalar::C128(a), Scalar::C128(b)) => Scalar::C128(black_box(a * b)),
        (Scalar::CLongDouble(a), Scalar::CLongDouble(b)) => Scalar::CLongDouble(black_box(a * b)),
        _ => unreachable!("complex numbers of one type"),
    };
    // The flags stay as they are: a loop around this reports them, too.
    errstate::report("multiply", fpe::get())?;
    Ok(NdArray::from_scalar(&product))
}

pub(super) fn unary(op: UnOp, a: &Value) -> Result<Value> {
    let ufunc = match op {
        UnOp::Neg => &ufuncs::NEGATIVE,
        UnOp::Pos => &ufuncs::POSITIVE,
        UnOp::Abs => &ufuncs::ABSOLUTE,
        UnOp::Invert => &ufuncs::INVERT,
    };
    let out = result(ufunc.call([operand(a)?])?)?;
    // The scalars that the operation maps to themselves although it should not.
    if let (Value::Scalar(x), Value::Scalar(y)) = (a, &out)
        && x.num().is_integer()
        && matches!(op, UnOp::Neg | UnOp::Abs)
        && let (WeakScalar::Int(x), WeakScalar::Int(y)) =
            (weak_from_scalar(x)?, weak_from_scalar(y)?)
    {
        let (x, y) = (x.to_bigint(), y.to_bigint());
        if y != if op == UnOp::Abs { BigInt::from(x.magnitude().clone()) } else { -x } {
            errstate::report(&format!("scalar {}", ufunc.name()), FpFlags::OVERFLOW)?;
        }
    }
    Ok(out)
}

pub(super) fn compare(op: CmpOp, a: &Value, b: &Value) -> Result<Value> {
    if matches!(a, Value::Array(_)) || matches!(b, Value::Array(_)) {
        return array_compare(op, a, b);
    }
    for (own, other, op) in [(a, b, op), (b, a, op.reflected())] {
        let Some(num) = number_type(own) else {
            if own.is_numpy() && !is_text(own) {
                return array_compare(op, own, other);
            }
            continue;
        };
        if num.is_integer() && matches!(other, Value::Int(_)) {
            let own = to_natural(own)?;
            let Value::Bool(v) = values::compare(op, &own, other, false)? else {
                unreachable!("two integers");
            };
            return Ok(Value::Scalar(Scalar::Bool(v)));
        }
        match convert(num, other)? {
            Other::Same(other) => {
                let own = to_array(own)?;
                let parts = |v: &NdArray| match weak_from_scalar(&v.to_scalar()?)? {
                    WeakScalar::Float(v) => Ok((v, 0.0)),
                    WeakScalar::Complex(v) => Ok::<_, Error>((v.re, v.im)),
                    WeakScalar::Int(_) => Ok((0.0, 0.0)),
                };
                let (x, y) = (parts(&own)?, parts(&other)?);
                // The imaginary parts are compared if the real parts are equal.
                let is_nan =
                    x.0.is_nan() || y.0.is_nan() || x.0 == y.0 && (x.1.is_nan() || y.1.is_nan());
                let mut flags = fpe::get();
                if op.is_ordering() && num != TypeNum::Half && is_nan {
                    // The CPU reports it in C, and with it a loop around this. Numbers of half
                    // precision are compared as integers.
                    flags |= FpFlags::INVALID;
                }
                if num.is_complex() && op.is_ordering() {
                    // Unlike arrays, these only look at the imaginary parts of equal real parts.
                    let part = if x.0 == y.0 { (x.1, y.1) } else { (x.0, y.0) };
                    fpe::clear();
                    fpe::raise(flags);
                    return Ok(Value::Scalar(Scalar::Bool(op.holds(part.0.partial_cmp(&part.1)))));
                }
                // `NaN` is no reason for a warning here.
                let v = errstate::ignoring(errstate::ALL, || own.rich_compare(&other.into(), op))?;
                fpe::clear();
                fpe::raise(flags);
                return result(v);
            }
            Other::Knows => {}
            Other::Array => return array_compare(op, own, other),
        }
    }
    match op {
        CmpOp::Eq => Ok(Value::Bool(false)),
        CmpOp::Ne => Ok(Value::Bool(true)),
        _ => Err(unsupported(op, a, b)),
    }
}

/// The comparison of arrays.
fn array_compare(op: CmpOp, a: &Value, b: &Value) -> Result<Value> {
    if let Some((a, b)) = unboxed(a, b)? {
        return values::compare(op, &a, &b, false);
    }
    // Python asks the array, whichever side it is on.
    let (array, other, op) = match a.is_numpy() && !is_text(a) {
        true => (a, b, op),
        false => (b, a, op.reflected()),
    };
    if let Some(v) = to_array(array)?.try_rich_compare(&operand(other)?, op)? {
        return result(v);
    }
    if other.is_numpy()
        && let Some(v) = to_array(other)?.try_rich_compare(&operand(array)?, op.reflected())?
    {
        return result(v);
    }
    match op {
        CmpOp::Eq => Ok(Value::Bool(false)),
        CmpOp::Ne => Ok(Value::Bool(true)),
        _ => Err(unsupported(op, array, other)),
    }
}

/// `np.str_` and `np.bytes_` have the comparisons of Python's types.
fn is_text(v: &Value) -> bool {
    matches!(v, Value::Scalar(Scalar::Str(_) | Scalar::Bytes(_)))
}

/// The Python number that a NumPy number stands for.
fn to_natural(v: &Value) -> Result<Value> {
    match v {
        Value::Scalar(v) => natural_number(v),
        v => Ok(v.clone()),
    }
}

/// The only element of an array without dimensions, or the scalar itself.
fn element(v: &Value) -> Result<Option<Scalar>> {
    match v {
        Value::Scalar(v) => Ok(Some(v.clone())),
        Value::Array(v) if v.ndim() == 0 => v.to_scalar().map(Some),
        _ => Ok(None),
    }
}

/// `float(v)` for an argument that has to be a number (`PyFloat_AsDouble`).
pub(super) fn to_float(v: &Value) -> Result<f64> {
    let not_real = || Err(crate::err!(Type, "must be real number, not {}", v.type_name()));
    match v {
        Value::Array(a) if a.ndim() > 0 => {
            bail!(Type, "only 0-dimensional arrays can be converted to Python scalars")
        }
        Value::Scalar(Scalar::Str(_) | Scalar::Bytes(_)) => not_real(),
        // Scalars, unlike arrays, drop the imaginary part, with a warning.
        Value::Scalar(v) if v.num().is_complex() || v.num() == TypeNum::User => {
            match NdArray::from_scalar(v).astype(DType::F64)?.to_scalar()? {
                Scalar::F64(v) => Ok(v),
                _ => unreachable!("an element of a float64 array"),
            }
        }
        Value::Scalar(_) | Value::Array(_) => {
            let item = natural_number(&element(v)?.expect("one element"))?;
            nested("", 10, || match text_to_number(&item, TypeNum::Double) {
                Some(number) => to_float(&number?.into()),
                None if item.is_numpy() || item.is_real() => to_float(&item),
                None => bail!(
                    Type,
                    "float() argument must be a string or a real number, not '{}'",
                    item.type_name()
                ),
            })
        }
        v => match v.number() {
            Some(WeakScalar::Int(v)) => v.to_f64(),
            Some(WeakScalar::Float(v)) => Ok(v),
            _ => not_real(),
        },
    }
}

/// `int(v)`, or `None` if the type of the value has no such conversion.
pub(super) fn to_int(v: &Value) -> Option<Result<PyInt>> {
    match v {
        Value::Scalar(Scalar::Str(_) | Scalar::Bytes(_)) => None,
        Value::Scalar(v) if v.num() == TypeNum::User => None,
        Value::Scalar(scalar) if scalar.num().is_complex() => {
            Some(to_float(v).and_then(|v| rounded(v, f64::trunc)))
        }
        Value::Scalar(_) | Value::Array(_) => {
            let item = element(v).transpose()?.and_then(|v| natural_number(&v));
            let item = match item {
                Ok(item) => item,
                Err(e) => return Some(Err(e)),
            };
            let number = nested("", 10, || match text_to_number(&item, TypeNum::Long) {
                Some(number) => Ok(to_int(&number?.into())),
                None => Ok(to_int(&item)),
            });
            number.unwrap_or_else(|e| Some(Err(e)))
        }
        v => match v.number()? {
            WeakScalar::Int(v) => Some(Ok(v)),
            WeakScalar::Float(v) => Some(rounded(v, f64::trunc)),
            WeakScalar::Complex(_) => None,
        },
    }
}

const INVALID_LITERAL: &str = "invalid literal for int() with base 10: ";

/// `int(v)` or `float(v)` of a text.
fn text_to_number(v: &Value, to: TypeNum) -> Option<Result<WeakScalar>> {
    let text = match &*v.without_text_type() {
        Value::Bytes(v) => Scalar::Bytes(v.clone()),
        v => Scalar::Str(v.code_points()?),
    };
    let number = create::parse_number(&text, to).map_err(|e| match v {
        Value::Scalar(Scalar::Str(_)) if e.message().starts_with(INVALID_LITERAL) => {
            // It shows the object, not the text in it.
            let shown = v.repr().unwrap_or_default();
            let shown: String = shown.chars().take(200).collect();
            crate::err!(Value, "{INVALID_LITERAL}{shown}")
        }
        _ => e,
    });
    Some(number)
}

/// The elements of an array along its first axis, or the fields of a structured scalar: what
/// Python iterates over.
pub(super) fn items(v: &Value) -> Result<Option<Vec<Value>>> {
    let items: Vec<NdArray> = match v {
        Value::Array(a) if a.ndim() > 0 => {
            (0..a.shape()[0] as isize).map(|i| a.i(i)).collect::<Result<_>>()?
        }
        Value::Scalar(Scalar::Void(v)) => match v.dtype().fields() {
            Some(fields) => fields.iter().map(|f| v.field_view(&f.name)).collect::<Result<_>>()?,
            // The first index is already out of bounds.
            None => Vec::new(),
        },
        _ => return Ok(None),
    };
    items.into_iter().map(result).collect::<Result<_>>().map(Some)
}

/// What the object shows of its memory (the buffer protocol).
pub(super) fn buffer(v: &Value) -> Result<Option<Vec<u8>>> {
    Ok(match v {
        Value::Bytes(v) | Value::Scalar(Scalar::Bytes(v)) => Some(v.clone()),
        Value::Scalar(Scalar::Object(_) | Scalar::VString(_)) => None,
        Value::Scalar(v) => Some(NdArray::from_scalar(v).tobytes(Order::C)?),
        Value::Array(a) if !a.dtype().has_object() && a.is_c_contiguous() => {
            Some(a.tobytes(Order::C)?)
        }
        _ => None,
    })
}

pub(super) fn is_true(a: &Value) -> Result<bool> {
    dtype_ops::truth_value(&to_array(a)?)
}

/// `a.conjugate()`
pub(super) fn conjugate(a: &Value) -> Result<Value> {
    let array = to_array(a)?;
    let num = array.dtype().num();
    match num {
        _ if num.is_complex() || matches!(num, TypeNum::Object | TypeNum::User) => {
            result(ufuncs::CONJUGATE.call([array.into()])?)
        }
        _ if num.is_number() || num.is_bool() => Ok(a.clone()),
        _ => bail!(Type, "cannot conjugate non-numeric dtype"),
    }
}

pub(super) fn get_attr(a: &Value, name: &str) -> Result<Option<Value>> {
    let part = |part: NdArray| match a {
        Value::Array(_) => Ok(Some(Value::Array(part))),
        _ => result(part).map(Some),
    };
    match name {
        "real" => part(to_array(a)?.real()?),
        "imag" => part(to_array(a)?.imag()?),
        "dtype" => Ok(Some(Value::DType(match a {
            Value::Array(a) => a.dtype().clone(),
            _ => to_array(a)?.dtype().clone(),
        }))),
        _ => Ok(None),
    }
}

/// Hash of a NumPy scalar: that of the Python number it is equal to.
pub(super) fn hash_scalar(v: &Scalar) -> Result<i64> {
    let any_hash = |v: &dyn Fn(&mut DefaultHasher)| {
        let mut hasher = DefaultHasher::new();
        v(&mut hasher);
        valid_hash(hasher.finish() as i64)
    };
    if let Ok(number) = weak_from_scalar(v) {
        return Ok(match number {
            WeakScalar::Int(v) => hash_int(&v),
            WeakScalar::Float(v) => hash_float(v),
            WeakScalar::Complex(v) => hash_complex(v),
        });
    }
    match v {
        // Equal times with different units have the same fields.
        Scalar::DateTime(v, meta) if *v != NAT && meta.base != DateTimeUnit::Generic => {
            let fields = DateTimeFields::from_value(*v, *meta)?;
            Ok(any_hash(&|h| fields.hash(h)))
        }
        Scalar::TimeDelta(v, _) if *v == NAT => Ok(any_hash(&|h| v.hash(h))),
        Scalar::TimeDelta(v, meta) => match meta.base {
            DateTimeUnit::Generic => bail!(Value, "Can't hash generic timedelta64"),
            DateTimeUnit::Y | DateTimeUnit::M => {
                let months = if meta.base == DateTimeUnit::Y { 12 } else { 1 };
                Ok(hash_int(&v.wrapping_mul(meta.num.into()).wrapping_mul(months).into()))
            }
            _ => {
                let fields = TimeDeltaFields::from_value(*v, *meta)?;
                match fields.day.abs() <= 999_999_999 && fields.ps == 0 && fields.as_ == 0 {
                    true => values::hash(&Value::TimeDelta(fields)),
                    false => Ok(any_hash(&|h| fields.hash(h))),
                }
            }
        },
        Scalar::DateTime(v, _) => Ok(any_hash(&|h| v.hash(h))),
        Scalar::Void(v) if v.dtype().has_fields() => {
            if v.is_writeable() {
                return Err(Error::type_("unhashable type: 'writeable void-scalar'"));
            }
            // SAFETY: the only element of the array.
            let Value::Tuple(items) = (unsafe { load(v.dtype(), v.data_ptr())? }) else {
                unreachable!("an element with fields");
            };
            Ok(hash_tuple(&items.iter().map(values::hash).collect::<Result<Vec<_>>>()?))
        }
        // The other scalars are texts and bytes, which are equal to those of Python.
        v => values::hash(&from_scalar(v)?),
    }
}

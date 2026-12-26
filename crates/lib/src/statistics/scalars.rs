//! Python's operators between numbers that are no arrays (`umath/scalarmath.c.src`), and small
//! helpers that the statistics, histograms and `pad` share.
//!
//! Where NumPy's Python code computes with scalars, the results are those of the ufunc, but
//! floating point errors are reported as `scalar add`, and integers report an overflow. Here
//! scalars are arrays without dimensions, so that the callers decide which of the two applies.

use rustynumpy_core::args::Casting;
use rustynumpy_core::create::{CopytoOpts, IntoArray, Nested, copyto_with};
use rustynumpy_core::dtype::can_cast_dtypes;
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::index::{Ellipsis, Slice};
use rustynumpy_core::object::runtime;
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::ufunc::{UFunc, UFuncOpts};
use rustynumpy_core::umath::ufuncs;
use rustynumpy_core::{
    DType, Error, Index, NdArray, Operand, Result, Scalar, TypeNum, bail, c128, errstate, umath,
};
use rustynumpy_math::fpe::FpFlags;

/// `a + b`
pub(crate) fn add(a: impl Into<Operand>, b: impl Into<Operand>) -> Result<Operand> {
    operate(&ufuncs::ADD, a.into(), b.into())
}
/// `a - b`
pub(crate) fn subtract(a: impl Into<Operand>, b: impl Into<Operand>) -> Result<Operand> {
    operate(&ufuncs::SUBTRACT, a.into(), b.into())
}
/// `a * b`
pub(crate) fn multiply(a: impl Into<Operand>, b: impl Into<Operand>) -> Result<Operand> {
    operate(&ufuncs::MULTIPLY, a.into(), b.into())
}
/// `a / b`
pub(crate) fn divide(a: impl Into<Operand>, b: impl Into<Operand>) -> Result<Operand> {
    operate(&ufuncs::DIVIDE, a.into(), b.into())
}

/// `a op b` as Python computes it, if operands without dimensions are scalars.
fn operate(ufunc: &UFunc, a: Operand, b: Operand) -> Result<Operand> {
    let (x, y) = match (&a, &b) {
        (Operand::Weak(x), Operand::Weak(y)) => return python_numbers(ufunc, x, y),
        _ if !(a.shape().is_empty() && b.shape().is_empty()) => {
            return Ok(ufunc.call([a, b])?.into());
        }
        _ => (a.class().type_num(), b.class().type_num()),
    };
    if let (Some(x), Some(y)) = (text_type(x), text_type(y))
        && ufunc.name() == "subtract"
    {
        bail!(Type, "unsupported operand type(s) for -: '{x}' and '{y}'");
    }
    if x == Some(TypeNum::Object) || y == Some(TypeNum::Object) {
        return Ok(unboxed(ufunc.call([a, b])?)?.into());
    }
    let (mut out, mut flags) = ufunc.call_status(&[a.clone(), b.clone()], &<_>::default())?;
    let result = out.pop().expect("a ufunc returns all outputs");
    let is_scalar = is_scalar_arithmetic(&a, &b);
    if is_scalar && ufunc.name() != "divide" && overflows(ufunc, &a, &b, &result)? {
        flags |= FpFlags::OVERFLOW;
    }
    if !flags.is_empty() {
        if is_scalar {
            errstate::report(&format!("scalar {}", ufunc.name()), flags)?;
        } else {
            errstate::report(ufunc.name(), flags)?;
        }
    }
    Ok(result.into())
}

/// The type that Python names in errors of operators on NumPy's strings.
fn text_type(num: Option<TypeNum>) -> Option<&'static str> {
    match num {
        Some(TypeNum::Unicode) => Some("numpy.str_"),
        Some(TypeNum::String) => Some("numpy.bytes_"),
        _ => None,
    }
}

/// Scalars calculate on their own if the dtype of one can hold the other. NumPy leaves
/// everything else to the ufunc, also if the first one is a boolean.
fn is_scalar_arithmetic(a: &Operand, b: &Operand) -> bool {
    let is_number = |a: &NdArray| a.dtype().num().is_number();
    match (a, b) {
        (Operand::Array(a), Operand::Array(b)) => {
            is_number(a)
                && !a.dtype().num().is_bool()
                && is_number(b)
                && (can_cast_dtypes(a.dtype(), b.dtype(), Casting::Safe)
                    || can_cast_dtypes(b.dtype(), a.dtype(), Casting::Safe))
        }
        (Operand::Array(a), _) | (_, Operand::Array(a)) => is_number(a),
        _ => true,
    }
}

/// Did the result of an operation on integers wrap around?
fn overflows(ufunc: &UFunc, a: &Operand, b: &Operand, result: &NdArray) -> Result<bool> {
    if !result.dtype().num().is_integer() {
        return Ok(false);
    }
    let (Some(x), Some(y)) = (integer(a)?, integer(b)?) else { return Ok(false) };
    let exact = match ufunc.name() {
        "add" => x.checked_add(y),
        "subtract" => x.checked_sub(y),
        _ => x.checked_mul(y),
    };
    Ok(exact != integer(&result.into())?)
}

/// The value of an integer or boolean.
pub(crate) fn integer(v: &Operand) -> Result<Option<i128>> {
    Ok(Some(match v {
        Operand::Weak(WeakScalar::Int(v)) => match (v.as_i64(), v.as_u64()) {
            (Some(v), _) => v.into(),
            (_, Some(v)) => v.into(),
            _ => return Ok(None),
        },
        Operand::Weak(_) => return Ok(None),
        Operand::Array(a) => match a.to_scalar()? {
            Scalar::Bool(v) => v.into(),
            Scalar::I8(v) => v.into(),
            Scalar::U8(v) => v.into(),
            Scalar::I16(v) => v.into(),
            Scalar::U16(v) => v.into(),
            Scalar::I32(v) => v.into(),
            Scalar::U32(v) => v.into(),
            Scalar::I64(v) | Scalar::LongLong(v) => v.into(),
            Scalar::U64(v) | Scalar::ULongLong(v) => v.into(),
            _ => return Ok(None),
        },
    }))
}

/// `_Py_c_quot`, which reports no floating point errors.
fn divide_complex(a: c128, b: c128) -> Result<c128> {
    if b.re == 0.0 && b.im == 0.0 {
        bail!(ZeroDivision, "complex division by zero");
    }
    Ok(if b.re.abs() >= b.im.abs() {
        let ratio = b.im / b.re;
        let denominator = b.re + b.im * ratio;
        c128::new((a.re + a.im * ratio) / denominator, (a.im - a.re * ratio) / denominator)
    } else if b.im.abs() >= b.re.abs() {
        let ratio = b.re / b.im;
        let denominator = b.re * ratio + b.im;
        c128::new((a.re * ratio + a.im) / denominator, (a.im * ratio - a.re) / denominator)
    } else {
        c128::new(f64::NAN, f64::NAN)
    })
}

/// Arithmetic of Python itself.
fn python_numbers(ufunc: &UFunc, a: &WeakScalar, b: &WeakScalar) -> Result<Operand> {
    if let (WeakScalar::Int(x), WeakScalar::Int(y)) = (a, b)
        && ufunc.name() != "divide"
    {
        let (x, y) = (x.to_bigint(), y.to_bigint());
        let exact = match ufunc.name() {
            "add" => x + y,
            "subtract" => x - y,
            _ => x * y,
        };
        return Ok(Operand::Weak(WeakScalar::Int(exact.into())));
    }
    let real = |v: &WeakScalar| match v {
        WeakScalar::Int(v) => v.to_f64().map(Some),
        WeakScalar::Float(v) => Ok(Some(*v)),
        WeakScalar::Complex(_) => Ok(None),
    };
    let (Some(x), Some(y)) = (real(a)?, real(b)?) else {
        if ufunc.name() == "divide" {
            let complex = |v: &WeakScalar| match (v, real(v)?) {
                (_, Some(re)) => Ok::<_, Error>(c128::new(re, 0.0)),
                (WeakScalar::Complex(v), _) => Ok(*v),
                _ => unreachable!("only complex numbers are not real"),
            };
            return Ok(divide_complex(complex(a)?, complex(b)?)?.into());
        }
        return Ok(ufunc.call([a.clone().into(), b.clone().into()])?.into());
    };
    Ok(match ufunc.name() {
        "add" => x + y,
        "subtract" => x - y,
        "multiply" => x * y,
        _ if y == 0.0 => bail!(
            ZeroDivision,
            "{}division by zero",
            if matches!(a, WeakScalar::Int(_)) && matches!(b, WeakScalar::Int(_)) {
                ""
            } else {
                "float "
            }
        ),
        _ => x / y,
    }
    .into())
}

/// `bool(a < b)`
pub(crate) fn is_less(a: &Operand, b: &Operand) -> Result<bool> {
    if let (Operand::Weak(x), Operand::Weak(y)) = (a, b)
        && (matches!(x, WeakScalar::Complex(_)) || matches!(y, WeakScalar::Complex(_)))
    {
        let (x, y) = (python_type(x), python_type(y));
        bail!(Type, "'<' not supported between instances of '{x}' and '{y}'");
    }
    match integers(a, b) {
        Some((a, b)) => Ok(a.to_bigint() < b.to_bigint()),
        None => compare(&ufuncs::LESS, a, b),
    }
}

/// `type(v).__name__`
pub(crate) fn python_type(v: &WeakScalar) -> &'static str {
    match v {
        WeakScalar::Int(_) => "int",
        WeakScalar::Float(_) => "float",
        WeakScalar::Complex(_) => "complex",
    }
}

/// `bool(a == b)`
pub(crate) fn is_equal(a: &Operand, b: &Operand) -> Result<bool> {
    match integers(a, b) {
        Some((a, b)) => Ok(a == b),
        None => compare(&ufuncs::EQUAL, a, b),
    }
}

/// Comparisons of scalars report no invalid values, unlike those of arrays.
fn compare(ufunc: &UFunc, a: &Operand, b: &Operand) -> Result<bool> {
    let (results, _) = ufunc.call_status(&[a.clone(), b.clone()], &UFuncOpts::default())?;
    truth_value(&results[0])
}

/// Both numbers, if they are Python integers, which the ufuncs would compare as objects.
fn integers<'a>(a: &'a Operand, b: &'a Operand) -> Option<(&'a PyInt, &'a PyInt)> {
    match (a, b) {
        (Operand::Weak(WeakScalar::Int(a)), Operand::Weak(WeakScalar::Int(b))) => Some((a, b)),
        _ => None,
    }
}

/// `np.any(a)`
pub(crate) fn any(a: &NdArray) -> Result<bool> {
    truth_value(&a.any(None)?)
}

/// What an object is as an operand: where NumPy continues with the Python object that a single
/// element of an object array is, this gives the array it is converted to.
pub(crate) fn unboxed(a: NdArray) -> Result<NdArray> {
    if a.ndim() != 0 || a.dtype().num() != TypeNum::Object {
        return Ok(a);
    }
    let dtype = match type_name(&a)?.as_str() {
        "int" => {
            // Integers that do not fit remain objects.
            let fits = |dtype| a.astype(dtype).ok();
            return Ok(fits(DType::I64)
                .or_else(|| fits(DType::builtin(TypeNum::ULongLong)))
                .unwrap_or(a));
        }
        "float" => DType::F64,
        "complex" => DType::C128,
        "bool" => DType::BOOL,
        // NumPy scalars have the names of their dtypes.
        name => match name.parse::<DType>() {
            Ok(dtype) if dtype.num().is_number() || dtype.num().is_bool() => dtype,
            _ => return Ok(a),
        },
    };
    a.astype(dtype)
}

/// [`unboxed`] for arithmetic of Python: its numbers do not influence the dtype of the result,
/// and booleans are integers.
pub(crate) fn python_operand(a: NdArray) -> Result<Operand> {
    let is_python = a.ndim() == 0
        && a.dtype().num() == TypeNum::Object
        && matches!(type_name(&a)?.as_str(), "bool" | "int" | "float" | "complex");
    if !is_python {
        return Ok(unboxed(a)?.into());
    }
    Ok(match unboxed(a)?.to_scalar()? {
        Scalar::Object(v) => large_integer(&runtime().str(&v)?).into(),
        Scalar::Bool(v) => i64::from(v).into(),
        Scalar::I64(v) => v.into(),
        Scalar::U64(v) => PyInt::from(v).into(),
        Scalar::F64(v) => v.into(),
        Scalar::C128(v) => v.into(),
        other => NdArray::from_scalar(&other).into(),
    })
}

/// The integer with these decimal digits.
fn large_integer(text: &str) -> PyInt {
    let digits = text.trim_start_matches('-');
    let zero = PyInt::from(0).to_bigint();
    let value = digits.bytes().fold(zero, |value, c| value * 10 + i32::from(c - b'0'));
    if text.starts_with('-') { (-value).into() } else { value.into() }
}

/// A new array without dimensions that stands for a NumPy scalar, which is always in native byte
/// order.
pub(crate) fn native(a: NdArray) -> Result<NdArray> {
    if a.dtype().is_native() { Ok(a) } else { a.astype(a.dtype().to_native()) }
}

/// `out[...] = result`, where a result without dimensions is a scalar.
pub(crate) fn write(out: &NdArray, result: &NdArray) -> Result<()> {
    write_at(out, &[Ellipsis.into()], result)
}

/// `out[index] = result`, where a result without dimensions is a scalar.
pub(crate) fn write_at(out: &NdArray, index: &[Index], result: &NdArray) -> Result<()> {
    if result.ndim() == 0 && result.dtype().num() != TypeNum::Object {
        return out.set_index(index, Nested::Scalars(result.clone()));
    }
    if result.ndim() == 0 {
        return out.set_index(index, from_object(result.clone())?);
    }
    out.set_index(index, result)
}

/// An array with a single object as a value to assign: numbers of Python must fit into the array
/// they are written to, and those of NumPy keep their dtype.
pub(crate) fn from_object(a: NdArray) -> Result<Nested> {
    if type_name(&a)? == "bool" {
        return Ok(a.astype(DType::BOOL)?.item::<bool>()?.into_nested());
    }
    Ok(match python_operand(a)? {
        Operand::Weak(v) => v.into_nested(),
        Operand::Array(a) if a.dtype().num() == TypeNum::Object => a.into_nested(),
        Operand::Array(a) => Nested::Scalars(a),
    })
}

/// `type(a[()]).__name__` for a single object.
pub(crate) fn type_name(a: &NdArray) -> Result<String> {
    Ok(match a.to_scalar()? {
        Scalar::Object(object) => runtime().type_name(&object),
        _ => a.dtype().num().name().to_owned(),
    })
}

/// `np.issubdtype(dtype, np.inexact)`
pub(crate) fn is_inexact(dtype: &DType) -> bool {
    dtype.num().is_float() || dtype.num().is_complex()
}

/// Keyword arguments for writing to `out` with `casting="unsafe"`.
pub(crate) fn unsafe_into(out: &NdArray) -> UFuncOpts {
    UFuncOpts {
        out: [Some(out.clone())].into_iter().collect(),
        casting: Casting::Unsafe,
        ..Default::default()
    }
}

/// `np.copyto(a, value, where=mask, casting=casting)`
pub(crate) fn copy_where(
    a: &NdArray,
    value: impl Into<Operand>,
    mask: &NdArray,
    casting: Casting,
) -> Result<()> {
    copyto_with(a, value, &CopytoOpts { casting, where_: Some(mask.clone()), ..Default::default() })
}

/// The index `(slice(None),) * axis + (entry, ...)`
pub(crate) fn at_axis(axis: usize, entry: impl Into<Index>) -> Vec<Index> {
    let mut index = vec![Index::from(..); axis];
    index.push(entry.into());
    index.push(Ellipsis.into());
    index
}

/// `slice(start, stop)`
pub(crate) fn slice(start: isize, stop: isize) -> Slice {
    (start..stop).into()
}

/// `np.diff(a)` for one dimension.
pub(crate) fn neighbour_differences(a: &NdArray) -> Result<NdArray> {
    let (after, before) = (a.i(1..)?, a.i(..-1)?);
    match a.dtype().num() {
        TypeNum::Bool => umath::not_equal(after, before),
        _ => umath::subtract(after, before),
    }
}

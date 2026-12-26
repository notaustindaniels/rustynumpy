//! Arithmetic of single numbers as `numpy.polynomial` (`polyutils.py`, `_polybase.py`) gets it from
//! Python: NumPy's scalars report their errors as "scalar add" and so on, and numbers without a
//! dtype calculate as Python's `int`, `float` and `complex`.
//!
//! Domains, limits and scales are such numbers. Whether they have a dtype decides about the dtype
//! of results: `mapdomain` of a `float32` array stays `float32` for a domain `[0, 1]`, but not for
//! `np.array([0, 1])`.
//!
//! An [`NdArray`] without axes is taken for a NumPy scalar. Python's `bool` is the integer 0 or 1.

use std::cmp::Ordering;

use rustynumpy_core::dtype::{ResultArg, result_type};
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::errstate;
use rustynumpy_core::object::{ObjectRef, runtime};
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::printing::{array_str, scalar_str};
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::pytext::{parse_int, repr_complex, repr_f64};
use rustynumpy_core::ufunc::{UFunc, UFuncOpts};
use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{
    DType, NdArray, Operand, Result, Scalar, TypeNum, bail, c64, c128, err, ufuncs,
};
use rustynumpy_math::fpe::FpFlags;

use WeakScalar::{Complex, Float, Int};

/// `a + b`
pub fn add(a: &Operand, b: &Operand) -> Result<Operand> {
    if let (Operand::Weak(x), Operand::Weak(y)) = (a, b) {
        return Ok(Operand::Weak(match (x, y) {
            (Int(x), Int(y)) => Int(match small(x, y, i64::checked_add) {
                Some(v) => v,
                None => (x.to_bigint() + y.to_bigint()).into(),
            }),
            _ if is_complex(x, y) => Complex(to_complex(x)? + to_complex(y)?),
            _ => Float(to_float(x)? + to_float(y)?),
        }));
    }
    with_dtype(&ufuncs::ADD, "scalar add", a, b, |x, y| x.checked_add(y))
}

/// `a - b`
pub fn subtract(a: &Operand, b: &Operand) -> Result<Operand> {
    if let (Operand::Weak(x), Operand::Weak(y)) = (a, b) {
        return Ok(Operand::Weak(match (x, y) {
            (Int(x), Int(y)) => Int(match small(x, y, i64::checked_sub) {
                Some(v) => v,
                None => (x.to_bigint() - y.to_bigint()).into(),
            }),
            _ if is_complex(x, y) => Complex(to_complex(x)? - to_complex(y)?),
            _ => Float(to_float(x)? - to_float(y)?),
        }));
    }
    with_dtype(&ufuncs::SUBTRACT, "scalar subtract", a, b, |x, y| x.checked_sub(y))
}

/// `a * b`
pub fn multiply(a: &Operand, b: &Operand) -> Result<Operand> {
    if let (Operand::Weak(x), Operand::Weak(y)) = (a, b) {
        return Ok(Operand::Weak(match (x, y) {
            (Int(x), Int(y)) => Int(match small(x, y, i64::checked_mul) {
                Some(v) => v,
                None => (x.to_bigint() * y.to_bigint()).into(),
            }),
            _ if is_complex(x, y) => Complex(times(to_complex(x)?, to_complex(y)?)),
            _ => Float(to_float(x)? * to_float(y)?),
        }));
    }
    with_dtype(&ufuncs::MULTIPLY, "scalar multiply", a, b, |x, y| x.checked_mul(y))
}

/// `a / b`
pub fn divide(a: &Operand, b: &Operand) -> Result<Operand> {
    if let (Operand::Weak(x), Operand::Weak(y)) = (a, b) {
        return Ok(Operand::Weak(match (x, y) {
            (Int(x), Int(y)) => Float(divide_integers(x, y)?),
            _ if is_complex(x, y) => Complex(divide_complex(to_complex(x)?, to_complex(y)?)?),
            _ => {
                let (x, y) = (to_float(x)?, to_float(y)?);
                if y == 0.0 {
                    bail!(ZeroDivision, "float division by zero");
                }
                Float(x / y)
            }
        }));
    }
    // The quotient of integers is a float, so there is no overflow to look for.
    with_dtype(&ufuncs::DIVIDE, "scalar divide", a, b, |_, _| None)
}

/// `-a`
pub fn negative(a: &Operand) -> Result<Operand> {
    match a {
        Operand::Weak(Int(v)) => Ok(Int((-v.to_bigint()).into()).into()),
        Operand::Weak(Float(v)) => Ok((-v).into()),
        Operand::Weak(Complex(v)) => Ok((-v).into()),
        Operand::Array(a) if a.ndim() == 0 && a.dtype().num().is_number() => {
            let (r, flags) = ufuncs::NEGATIVE.call_status(&[a.into()], &UFuncOpts::default())?;
            errstate::report("scalar negative", flags)?;
            Ok(r[0].clone().into())
        }
        Operand::Array(a) => settle(ufuncs::NEGATIVE.call([a.into()])?),
    }
}

/// `a ** n`
pub fn power(a: &Operand, n: usize) -> Result<Operand> {
    match a {
        Operand::Weak(Int(v)) => power(&Operand::Weak(Float(v.to_f64()?)), n),
        Operand::Weak(Float(v)) => {
            let r = errstate::ignoring(errstate::ALL, || {
                ufuncs::POWER.call([NdArray::from_elem(*v).into(), (n as f64).into()])
            })?;
            let r = r.item::<f64>()?;
            if r.is_infinite() && v.is_finite() {
                bail!(Overflow, "(34, 'Numerical result out of range')");
            }
            Ok(r.into())
        }
        // `c_powu`, which Python has for exponents up to 100
        Operand::Weak(Complex(v)) if n <= 100 => {
            let (mut result, mut square, mut mask) = (c128::new(1.0, 0.0), *v, 1);
            while n >= mask {
                if n & mask != 0 {
                    result = times(result, square);
                }
                mask <<= 1;
                square = times(square, square);
            }
            if !(result.re.is_finite() && result.im.is_finite())
                && v.re.is_finite()
                && v.im.is_finite()
            {
                bail!(Overflow, "complex exponentiation");
            }
            Ok(result.into())
        }
        Operand::Weak(Complex(v)) => {
            let r = ufuncs::POWER.call([NdArray::from_elem(*v).into(), (n as f64).into()])?;
            Ok(r.item::<c128>()?.into())
        }
        Operand::Array(_) => with_dtype(&ufuncs::POWER, "scalar power", a, &n.into(), |x, n| {
            x.checked_pow(u32::try_from(n).ok()?)
        }),
    }
}

fn small(x: &PyInt, y: &PyInt, f: fn(i64, i64) -> Option<i64>) -> Option<PyInt> {
    f(x.as_i64()?, y.as_i64()?).map(PyInt::from)
}

fn is_complex(x: &WeakScalar, y: &WeakScalar) -> bool {
    matches!(x, Complex(_)) || matches!(y, Complex(_))
}

/// `float(v)`
pub fn to_float(v: &WeakScalar) -> Result<f64> {
    match v {
        Int(v) => v.to_f64(),
        Float(v) => Ok(*v),
        Complex(_) => {
            bail!(Type, "float() argument must be a string or a real number, not 'complex'")
        }
    }
}

fn to_complex(v: &WeakScalar) -> Result<c128> {
    match v {
        Complex(v) => Ok(*v),
        v => Ok(c128::new(to_float(v)?, 0.0)),
    }
}

/// `_Py_c_prod`
fn times(a: c128, b: c128) -> c128 {
    c128::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

/// `_Py_c_quot`
fn divide_complex(a: c128, b: c128) -> Result<c128> {
    if b.re == 0.0 && b.im == 0.0 {
        bail!(ZeroDivision, "complex division by zero");
    }
    Ok(if b.re.abs() >= b.im.abs() {
        let ratio = b.im / b.re;
        let denom = b.re + b.im * ratio;
        c128::new((a.re + a.im * ratio) / denom, (a.im - a.re * ratio) / denom)
    } else if b.im.abs() >= b.re.abs() {
        let ratio = b.re / b.im;
        let denom = b.re * ratio + b.im;
        c128::new((a.re * ratio + a.im) / denom, (a.im * ratio - a.re) / denom)
    } else {
        c128::new(f64::NAN, f64::NAN)
    })
}

/// The quotient of two Python integers, rounded once.
fn divide_integers(x: &PyInt, y: &PyInt) -> Result<f64> {
    const EXACT: i64 = 1 << 53;
    if y.is_zero() {
        bail!(ZeroDivision, "division by zero");
    }
    if let (Some(x), Some(y)) = (x.as_i64(), y.as_i64())
        && x.abs_diff(0) <= EXACT as u64
        && y.abs_diff(0) <= EXACT as u64
    {
        return Ok(x as f64 / y as f64);
    }
    let magnitude = |v: &PyInt| if v.is_negative() { -v.to_bigint() } else { v.to_bigint() };
    let (mut n, mut d) = (magnitude(x), magnitude(y));
    // Shift so that the quotient has 61 or 62 bits: enough to round, with a bit for the rest.
    let shift = 61 + d.bits() as i64 - n.bits() as i64;
    if shift > 0 {
        n <<= shift;
    } else {
        d <<= -shift;
    }
    let rest = !PyInt::from(&n % &d).is_zero();
    let quotient = PyInt::from(n / d).as_u64().expect("at most 62 bits") | rest as u64;
    let mut v = quotient as f64;
    let mut left = -shift;
    while left != 0 && v != 0.0 && v.is_finite() {
        let part = left.clamp(-1000, 1000);
        v *= f64::from_bits(((1023 + part) as u64) << 52);
        left -= part;
    }
    if v.is_infinite() {
        bail!(Overflow, "integer division result too large for a float");
    }
    Ok(if x.is_negative() != y.is_negative() { -v } else { v })
}

/// An operation with at least one operand that has a dtype. `exact` is the result for integers
/// of any size, or `None` if there is none to compare with.
fn with_dtype(
    ufunc: &UFunc,
    name: &str,
    a: &Operand,
    b: &Operand,
    exact: impl FnOnce(i128, i128) -> Option<i128>,
) -> Result<Operand> {
    if let (Some(x), Some(y)) = (double(a), double(b))
        && let Some(r) = quick(name, x, y)
    {
        return Ok(NdArray::from_elem(r).into());
    }
    let is_bool = |v: &Operand| matches!(v, Operand::Array(a) if a.dtype().num().is_bool());
    let is_scalar = |v: &Operand| match v {
        Operand::Weak(_) => true,
        Operand::Array(a) => a.ndim() == 0 && (a.dtype().num().is_number() || is_bool(v)),
    };
    // NumPy's `bool` has no arithmetic of its own, it calls the ufunc.
    let by_bool = is_bool(a) || is_bool(b) && matches!(a, Operand::Weak(_));
    if by_bool || !is_scalar(a) || !is_scalar(b) {
        return settle(ufunc.call([a.clone(), b.clone()])?);
    }
    // `float64` is a Python `float`, so a `complex` on its left calculates without NumPy.
    if let (Operand::Weak(Complex(_)), Operand::Array(v)) = (a, b)
        && v.dtype().num() == TypeNum::Double
    {
        let b = Operand::from(v.item::<f64>()?);
        return match name {
            "scalar add" => add(a, &b),
            "scalar subtract" => subtract(a, &b),
            "scalar multiply" => multiply(a, &b),
            _ => divide(a, &b),
        };
    }
    let dtype = result_type([ResultArg::from(a), ResultArg::from(b)])?;
    // Two types that need a third one are left to the ufunc.
    let has_it = |v: &Operand| matches!(v, Operand::Array(a) if a.dtype().num() == dtype.num());
    if !has_it(a) && !has_it(b) {
        return settle(ufunc.call([a.clone(), b.clone()])?);
    }
    // Python's numbers are converted first, which can overflow under a name of its own.
    let converted = |v: &Operand| match v {
        Operand::Weak(w) if dtype.num().is_float() || dtype.num().is_complex() => {
            Ok(w.to_array(&dtype)?.into())
        }
        v => Ok::<Operand, rustynumpy_core::Error>(v.clone()),
    };
    let (a, b) = (converted(a)?, converted(b)?);
    let (r, mut flags) = ufunc.call_status(&[a.clone(), b.clone()], &UFuncOpts::default())?;
    let mut r = r[0].clone();
    if dtype.num().is_complex() && name == "scalar multiply" {
        r = plain_product(&a, &b, &dtype)?;
    }
    if r.dtype().num().is_integer()
        && let (Some(x), Some(y)) = (integer(&a)?, integer(&b)?)
        && let Some(expected) = exact(x, y)
        && integer(&r.clone().into())? != Some(expected)
    {
        flags |= FpFlags::OVERFLOW;
    }
    errstate::report(name, flags)?;
    Ok(r.into())
}

/// The value of a `float64` scalar, or of a number of Python that becomes one next to it.
fn double(v: &Operand) -> Option<f64> {
    match v {
        Operand::Weak(Float(v)) => Some(*v),
        Operand::Weak(Int(v)) => v.as_i64().map(|v| v as f64),
        Operand::Array(a) if a.ndim() == 0 && a.dtype().num() == TypeNum::Double => a.item().ok(),
        _ => None,
    }
}

/// The result for two `float64` scalars, unless there may be a floating point error to report.
/// This saves most of the time that short series take.
fn quick(name: &str, x: f64, y: f64) -> Option<f64> {
    let (r, is_exact_zero) = match name {
        "scalar add" => (x + y, true),
        "scalar subtract" => (x - y, true),
        "scalar multiply" => (x * y, x == 0.0 || y == 0.0),
        "scalar divide" if y != 0.0 => (x / y, x == 0.0),
        _ => return None,
    };
    // Infinite operands can have finite quotients.
    let is_fine = x.is_finite() && y.is_finite() && (r.is_normal() || r == 0.0 && is_exact_zero);
    is_fine.then_some(r)
}

/// The product of two complex scalars. Ufuncs fuse some operations if the CPU can, which changes
/// the last bits, but NumPy's scalars do not.
fn plain_product(a: &Operand, b: &Operand, dtype: &DType) -> Result<NdArray> {
    let (a, b) = (a.to_array()?.astype(dtype)?, b.to_array()?.astype(dtype)?);
    if dtype.num() == TypeNum::CFloat {
        let (a, b) = (a.item::<c64>()?, b.item::<c64>()?);
        let re = a.re * b.re - a.im * b.im;
        return Ok(NdArray::from_elem(c64::new(re, a.re * b.im + a.im * b.re)));
    }
    let wide = |v: NdArray| v.astype(DType::C128)?.item::<c128>();
    NdArray::from_elem(times(wide(a)?, wide(b)?)).astype(dtype)
}

/// The value of a scalar of integer or boolean dtype, or of a Python integer that is not huge.
fn integer(v: &Operand) -> Result<Option<i128>> {
    let v = match v {
        Operand::Weak(Int(v)) => v.clone(),
        Operand::Array(a) => match weak(&a.to_scalar()?) {
            Some(Int(v)) => v,
            _ => return Ok(None),
        },
        _ => return Ok(None),
    };
    Ok(v.as_i64().map(i128::from).or(v.as_u64().map(i128::from)))
}

/// The Python number with the value of a scalar, or `None` if it is no number.
pub fn weak(v: &Scalar) -> Option<WeakScalar> {
    use Scalar::*;
    Some(match v {
        Bool(v) => Int((*v as i64).into()),
        I8(v) => Int((*v).into()),
        U8(v) => Int((*v).into()),
        I16(v) => Int((*v).into()),
        U16(v) => Int((*v).into()),
        I32(v) => Int((*v).into()),
        U32(v) => Int((*v).into()),
        I64(v) | LongLong(v) => Int((*v).into()),
        U64(v) | ULongLong(v) => Int((*v).into()),
        F16(v) => Float(v.to_f64()),
        F32(v) => Float(*v as f64),
        F64(v) | LongDouble(v) => Float(*v),
        C64(v) => Complex(c128::new(v.re as f64, v.im as f64)),
        C128(v) | CLongDouble(v) => Complex(*v),
        _ => return None,
    })
}

/// What Python has in place of an array of objects without axes: the object. If that is a number,
/// it calculates as one.
pub fn settle(a: NdArray) -> Result<Operand> {
    if a.ndim() > 0 || a.dtype().num() != TypeNum::Object {
        return Ok(Operand::Array(a));
    }
    let Scalar::Object(o) = a.to_scalar()? else {
        return Ok(Operand::Array(a));
    };
    Ok(match object_number(&o)? {
        Some(v) => Operand::Weak(v),
        None => Operand::Array(a),
    })
}

/// The value of the element of an array of objects without axes, if it is a Python `bool`. As an
/// [`Operand`] it is an integer.
pub fn object_bool(a: &NdArray) -> Result<Option<bool>> {
    if a.ndim() > 0 || a.dtype().num() != TypeNum::Object {
        return Ok(None);
    }
    match a.to_scalar()? {
        Scalar::Object(o) if runtime().type_name(&o) == "bool" => Ok(Some(runtime().is_true(&o)?)),
        _ => Ok(None),
    }
}

/// The value of a Python `int`, `bool`, `float` or `complex`.
fn object_number(o: &ObjectRef) -> Result<Option<WeakScalar>> {
    let rt = runtime();
    let dtype = match rt.type_name(o).as_str() {
        "bool" => DType::BOOL,
        "int" => DType::I64,
        "float" => DType::F64,
        "complex" => DType::C128,
        _ => return Ok(None),
    };
    let value = NdArray::zeros((), &dtype)?;
    // SAFETY: the array holds one element of the dtype, which has no fields.
    match unsafe { rt.store(o, &dtype, value.data_ptr()) } {
        Ok(()) => Ok(weak(&value.to_scalar()?)),
        Err(_) if dtype == DType::I64 => {
            let digits: Vec<u32> = rt.str(o)?.chars().map(u32::from).collect();
            Ok(parse_int(&digits, 10).map(|v| Int(v.into())))
        }
        Err(e) => Err(e),
    }
}

/// `bool(v)`
pub fn is_true(v: &Operand) -> Result<bool> {
    match v {
        Operand::Weak(Int(v)) => Ok(!v.is_zero()),
        Operand::Weak(Float(v)) => Ok(*v != 0.0),
        Operand::Weak(Complex(v)) => Ok(v.re != 0.0 || v.im != 0.0),
        Operand::Array(a) => truth_value(a),
    }
}

/// `bool(v == n)`
pub fn equals(v: &Operand, n: i32) -> Result<bool> {
    match v {
        Operand::Weak(Int(v)) => Ok(v.cmp_i64(n.into()) == Ordering::Equal),
        Operand::Weak(Float(v)) => Ok(*v == f64::from(n)),
        Operand::Weak(Complex(v)) => Ok(v.re == f64::from(n) && v.im == 0.0),
        Operand::Array(a) => truth_value(&a.eq(n)?),
    }
}

/// `bool(v < 0)`
pub fn is_negative(v: &Operand) -> Result<bool> {
    match v {
        Operand::Weak(Int(v)) => Ok(v.is_negative()),
        Operand::Weak(Float(v)) => Ok(*v < 0.0),
        Operand::Weak(Complex(_)) => {
            bail!(Type, "'<' not supported between instances of 'complex' and 'int'")
        }
        Operand::Array(a) => match complex_scalar(a)? {
            Some(v) => Ok(v.re < 0.0 || v.re == 0.0 && v.im < 0.0),
            None => truth_value(&a.lt(0)?),
        },
    }
}

/// `bool(v >= 0)`
pub fn is_nonnegative(v: &Operand) -> Result<bool> {
    match v {
        Operand::Weak(Int(v)) => Ok(!v.is_negative()),
        Operand::Weak(Float(v)) => Ok(*v >= 0.0),
        Operand::Weak(Complex(_)) => {
            bail!(Type, "'>=' not supported between instances of 'complex' and 'int'")
        }
        Operand::Array(a) => match complex_scalar(a)? {
            Some(v) => Ok(v.re > 0.0 || v.re == 0.0 && v.im >= 0.0),
            None => truth_value(&a.ge(0)?),
        },
    }
}

/// The value of a complex scalar. NumPy orders them by their real parts even if an imaginary part
/// is NaN, and reports no floating point error, unlike the ufuncs do for arrays.
fn complex_scalar(a: &NdArray) -> Result<Option<c128>> {
    if a.ndim() > 0 || !a.dtype().num().is_complex() {
        return Ok(None);
    }
    Ok(Some(a.astype(DType::C128)?.item()?))
}

/// `int(v)`, and whether that is equal to `v`.
pub fn to_int(v: &Operand) -> Result<(PyInt, bool)> {
    let value = match v {
        Operand::Weak(v) => v.clone(),
        Operand::Array(a) if a.ndim() > 0 => {
            bail!(Type, "only 0-dimensional arrays can be converted to Python scalars")
        }
        Operand::Array(a) => match (settle(a.clone())?, a.to_scalar()?) {
            (Operand::Weak(v), _) => v,
            (_, scalar) => match weak(&scalar) {
                Some(Complex(v)) => {
                    warn(
                        Category::Complex,
                        "Casting complex values to real discards the imaginary part",
                    )?;
                    let int = truncate(v.re)?;
                    let equal = v.re.fract() == 0.0 && v.im == 0.0;
                    return Ok((int, equal));
                }
                Some(v) => v,
                None => {
                    let int = a.astype(DType::I64)?;
                    return Ok((int.item::<i64>()?.into(), truth_value(&a.eq(&int)?)?));
                }
            },
        },
    };
    match value {
        Int(v) => Ok((v, true)),
        Float(v) => Ok((truncate(v)?, v.fract() == 0.0)),
        Complex(_) => bail!(
            Type,
            "int() argument must be a string, a bytes-like object or a real number, not 'complex'"
        ),
    }
}

fn truncate(v: f64) -> Result<PyInt> {
    if v.is_nan() {
        bail!(Value, "cannot convert float NaN to integer");
    }
    if v.is_infinite() {
        bail!(Overflow, "cannot convert float infinity to integer");
    }
    if v.abs() < 9e18 {
        return Ok((v as i64).into());
    }
    // An integer: its 53 bits, moved to the left.
    let bits = v.abs().to_bits();
    let digits = PyInt::from((bits & ((1 << 52) - 1)) | 1 << 52).to_bigint();
    let int = digits << ((bits >> 52) as i64 - 1075);
    Ok(if v < 0.0 { -int } else { int }.into())
}

/// `operator.index(v)`
pub fn index(v: &Operand) -> Result<PyInt> {
    let no_integer = |name: &str| err!(Type, "'{name}' object cannot be interpreted as an integer");
    match v {
        Operand::Weak(Int(v)) => Ok(v.clone()),
        Operand::Weak(v) => Err(no_integer(type_name(v))),
        Operand::Array(a) if a.ndim() == 0 && a.dtype().num().is_integer() => {
            match weak(&a.to_scalar()?) {
                Some(Int(v)) => Ok(v),
                _ => unreachable!("the dtype is one of integers"),
            }
        }
        Operand::Array(a) if a.ndim() == 0 => match settle(a.clone())? {
            Operand::Weak(Int(v)) => Ok(v),
            _ => Err(no_integer(&format!("numpy.{}", a.dtype().name()))),
        },
        Operand::Array(_) => {
            bail!(Type, "only integer scalar arrays can be converted to a scalar index")
        }
    }
}

/// `str(v)`
pub fn text(v: &Operand) -> Result<String> {
    match v {
        Operand::Weak(Int(v)) => Ok(v.to_string()),
        Operand::Weak(Float(v)) => Ok(repr_f64(*v)),
        Operand::Weak(Complex(v)) => Ok(repr_complex(v.re, v.im)),
        Operand::Array(a) if a.ndim() == 0 => scalar_str(&a.to_scalar()?),
        Operand::Array(a) => array_str(a),
    }
}

/// `type(v).__name__` of a Python number
pub fn type_name(v: &WeakScalar) -> &'static str {
    match v {
        Int(_) => "int",
        Float(_) => "float",
        Complex(_) => "complex",
    }
}

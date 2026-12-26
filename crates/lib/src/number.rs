//! Arithmetic of numbers as Python and NumPy's scalars do it (`scalarmath.c.src`).
//!
//! NumPy's functions written in Python compute with whatever they get: plain numbers follow
//! Python's rules, NumPy scalars report floating point errors and integer overflow under a name
//! of their own ("scalar add"), and arrays go through ufuncs. Arrays without axes count as scalars here.

use rustynumpy_core::args::Casting;
use rustynumpy_core::dtype::{DType, ResultArg, TypeNum, can_cast};
use rustynumpy_core::object::runtime;
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::ufunc::{UFunc, UFuncOpts};
use rustynumpy_core::{
    Error, ErrorKind, NdArray, Operand, Result, Scalar, c128, err, errstate, pytext, ufuncs,
};
use rustynumpy_math::fpe::FpFlags;

/// What an element of an object array is in Python's arithmetic: numbers are taken out of their
/// objects. Everything else stays as it is.
pub(crate) fn python_number(one: NdArray) -> Result<Operand> {
    let Scalar::Object(object) = one.to_scalar()? else { return Ok(one.into()) };
    let read = |dtype: DType| -> Result<Scalar> {
        let number = NdArray::zeros((), &dtype)?;
        // SAFETY: the only element of that dtype.
        unsafe { runtime().store(&object, &dtype, number.data_ptr())? };
        number.to_scalar()
    };
    Ok(match &runtime().type_name(&object)[..] {
        "bool" => read(DType::BOOL)?.into(),
        "float" => match read(DType::F64)? {
            Scalar::F64(v) => v.into(),
            v => v.into(),
        },
        "complex" => match read(DType::C128)? {
            Scalar::C128(v) => v.into(),
            v => v.into(),
        },
        "int" => {
            let digits: Vec<u32> = runtime().repr(&object)?.chars().map(u32::from).collect();
            PyInt::from(pytext::int_from_str(&digits, 10)?).into()
        }
        _ => one.into(),
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Op {
    Add,
    Subtract,
    Multiply,
    Divide,
}

/// `a + b`
pub(crate) fn add(a: impl Into<Operand>, b: impl Into<Operand>) -> Result<Operand> {
    binary(Op::Add, a.into(), b.into())
}
/// `a - b`
pub(crate) fn sub(a: impl Into<Operand>, b: impl Into<Operand>) -> Result<Operand> {
    binary(Op::Subtract, a.into(), b.into())
}
/// `a * b`
pub(crate) fn mul(a: impl Into<Operand>, b: impl Into<Operand>) -> Result<Operand> {
    binary(Op::Multiply, a.into(), b.into())
}
/// `a / b`. The quotient of two plain integers beyond 2**53 may be off by one rounding, unless
/// `b` is a power of two.
pub(crate) fn div(a: impl Into<Operand>, b: impl Into<Operand>) -> Result<Operand> {
    binary(Op::Divide, a.into(), b.into())
}

/// `-a`
pub(crate) fn neg(a: impl Into<Operand>) -> Result<Operand> {
    let a = a.into();
    Ok(match &a {
        Operand::Weak(WeakScalar::Int(v)) => PyInt::from(-v.to_bigint()).into(),
        Operand::Weak(WeakScalar::Float(v)) => (-v).into(),
        Operand::Weak(WeakScalar::Complex(v)) => (-v).into(),
        Operand::Array(x) => {
            let negated = ufuncs::NEGATIVE.call([a.clone()])?;
            // Negated scalars are checked for overflow, which for unsigned types is anything
            // but zero.
            if is_scalar(&a) && x.dtype().num().is_unsigned() && truth(&a)? {
                errstate::report("scalar negative", FpFlags::OVERFLOW)?;
            }
            negated.into()
        }
    })
}

/// `divmod(a, 2)`
pub(crate) fn divmod2(a: &Operand) -> Result<(Operand, Operand)> {
    match a {
        Operand::Weak(WeakScalar::Int(v)) => {
            let v = v.to_bigint();
            // Shifts and masks round down, as Python's `//` does.
            let half: PyInt = (&v >> 1u32).into();
            let rem = PyInt::from(v - (half.to_bigint() << 1u32));
            Ok((half.into(), rem.into()))
        }
        _ => {
            let (half, rem) = ufuncs::DIVMOD.call2([a.clone(), 2.into()])?;
            Ok((half.into(), rem.into()))
        }
    }
}

/// `bool(a)`
pub(crate) fn truth(a: &Operand) -> Result<bool> {
    match a {
        Operand::Weak(WeakScalar::Int(v)) => Ok(!v.is_zero()),
        Operand::Weak(WeakScalar::Float(v)) => Ok(*v != 0.0),
        Operand::Weak(WeakScalar::Complex(v)) => Ok(v.re != 0.0 || v.im != 0.0),
        Operand::Array(a) => rustynumpy_core::dtype_ops::truth_value(a),
    }
}

/// Is it one number with a dtype, which NumPy would represent as a scalar?
fn is_scalar(a: &Operand) -> bool {
    matches!(a, Operand::Array(a) if a.ndim() == 0 && a.dtype().num().is_number())
}

/// Do NumPy's scalars compute this themselves? Otherwise they leave it to the ufunc, which has
/// another name in warnings: `convert_to_<type>` in `scalarmath.c.src`.
fn is_scalar_math(a: &Operand, b: &Operand) -> bool {
    if !is_scalar(a) && !is_scalar(b) {
        return false;
    }
    let holds = |scalar: TypeNum, number: &WeakScalar| match number {
        WeakScalar::Int(_) => !scalar.is_bool(),
        WeakScalar::Float(_) => scalar.is_float() || scalar.is_complex(),
        WeakScalar::Complex(_) => scalar.is_complex(),
    };
    match (a, b) {
        (Operand::Array(a), Operand::Array(b)) => {
            let (x, y) = (a.dtype(), b.dtype());
            let safe = |from, to| can_cast(ResultArg::from(from), to, Casting::Safe);
            b.ndim() == 0
                && a.ndim() == 0
                && !x.num().is_bool()
                && (safe(x, y).unwrap_or(false) || safe(y, x).unwrap_or(false))
        }
        (Operand::Array(a), Operand::Weak(w)) | (Operand::Weak(w), Operand::Array(a)) => {
            holds(a.dtype().num(), w)
        }
        _ => false,
    }
}

fn binary(op: Op, a: Operand, b: Operand) -> Result<Operand> {
    if let (Operand::Weak(x), Operand::Weak(y)) = (&a, &b) {
        return python(op, x, y).map(Operand::from);
    }
    // To Python, `np.float64` is a `float`.
    if let (Operand::Weak(x @ WeakScalar::Complex(_)), Operand::Array(y)) = (&a, &b)
        && y.ndim() == 0
        && y.dtype().num() == TypeNum::Double
    {
        return python(op, x, &WeakScalar::Float(y.item()?)).map(Operand::from);
    }
    let (ufunc, name): (&UFunc, _) = match op {
        Op::Add => (&ufuncs::ADD, "scalar add"),
        Op::Subtract => (&ufuncs::SUBTRACT, "scalar subtract"),
        Op::Multiply => (&ufuncs::MULTIPLY, "scalar multiply"),
        Op::Divide => (&ufuncs::DIVIDE, "scalar divide"),
    };
    if !is_scalar_math(&a, &b) {
        return Ok(ufunc.call([a, b])?.into());
    }
    let operands = [a, b];
    let (mut out, mut flags) = ufunc.call_status(&operands, &UFuncOpts::default())?;
    let out = out.remove(0);
    if overflows(op, &operands, &out)? {
        flags |= FpFlags::OVERFLOW;
    }
    errstate::report(name, flags)?;
    Ok(out.into())
}

/// Did an integer result wrap around? Scalars report that, unlike arrays.
fn overflows(op: Op, [a, b]: &[Operand; 2], out: &NdArray) -> Result<bool> {
    if !out.dtype().num().is_integer() {
        return Ok(false);
    }
    let (Some(x), Some(y)) = (integer(a)?, integer(b)?) else { return Ok(false) };
    let exact = match op {
        Op::Add => Some(x + y),
        Op::Subtract => Some(x - y),
        Op::Multiply => x.checked_mul(y),
        Op::Divide => return Ok(false),
    };
    Ok(exact != integer(&out.into())?)
}

/// The value of an integer with at most 64 bits or of a boolean.
fn integer(v: &Operand) -> Result<Option<i128>> {
    Ok(match v {
        Operand::Weak(WeakScalar::Int(v)) => {
            v.as_i64().map(i128::from).or_else(|| v.as_u64().map(i128::from))
        }
        Operand::Weak(_) => None,
        Operand::Array(a) if a.dtype().num().is_unsigned() => {
            Some(a.astype(DType::U64)?.item::<u64>()?.into())
        }
        Operand::Array(a) => Some(a.astype(DType::I64)?.item::<i64>()?.into()),
    })
}

fn float(v: &WeakScalar) -> Result<f64> {
    match v {
        WeakScalar::Int(v) => v.to_f64(),
        WeakScalar::Float(v) => Ok(*v),
        WeakScalar::Complex(_) => unreachable!("the caller handles complex numbers"),
    }
}
fn complex(v: &WeakScalar) -> Result<c128> {
    match v {
        WeakScalar::Complex(v) => Ok(*v),
        v => Ok(c128::new(float(v)?, 0.0)),
    }
}

fn zero_division(message: &str) -> Error {
    Error::new(ErrorKind::ZeroDivision, message)
}

fn python(op: Op, x: &WeakScalar, y: &WeakScalar) -> Result<WeakScalar> {
    if let (WeakScalar::Int(x), WeakScalar::Int(y)) = (x, y) {
        if op == Op::Divide && y.is_zero() {
            return Err(zero_division("division by zero"));
        }
        let (p, q) = (x.to_bigint(), y.to_bigint());
        match op {
            Op::Add => return Ok(WeakScalar::Int((p + q).into())),
            Op::Subtract => return Ok(WeakScalar::Int((p - q).into())),
            Op::Multiply => return Ok(WeakScalar::Int((p * q).into())),
            Op::Divide => {
                let float = |v: &PyInt| {
                    v.to_f64().map_err(|_| {
                        err!(Overflow, "integer division result too large for a float")
                    })
                };
                return Ok(WeakScalar::Float(float(x)? / float(y)?));
            }
        }
    }
    if let (WeakScalar::Complex(_), _) | (_, WeakScalar::Complex(_)) = (x, y) {
        let (x, y) = (complex(x)?, complex(y)?);
        return Ok(WeakScalar::Complex(match op {
            Op::Add => x + y,
            Op::Subtract => x - y,
            Op::Multiply => c128::new(x.re * y.re - x.im * y.im, x.re * y.im + x.im * y.re),
            Op::Divide => quotient(x, y)?,
        }));
    }
    let (x, y) = (float(x)?, float(y)?);
    Ok(WeakScalar::Float(match op {
        Op::Add => x + y,
        Op::Subtract => x - y,
        Op::Multiply => x * y,
        Op::Divide if y == 0.0 => return Err(zero_division("float division by zero")),
        Op::Divide => x / y,
    }))
}

/// `_Py_c_quot`
fn quotient(a: c128, b: c128) -> Result<c128> {
    if b.re == 0.0 && b.im == 0.0 {
        return Err(zero_division("complex division by zero"));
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

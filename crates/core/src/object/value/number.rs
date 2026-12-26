//! Arithmetic of Python's `int`, `float` and `complex` (`Objects/longobject.c`,
//! `Objects/floatobject.c`, `Objects/complexobject.c` of CPython 3.13).

use std::cmp::Ordering;

use num_bigint::{BigInt, BigUint};
use num_traits::{FromPrimitive, One, Signed, ToPrimitive, Zero};
use rustynumpy_math::fpe::{self, FpFlags};
use rustynumpy_math::real::Float as _;

use super::Value;
use crate::element::c128;
use crate::error::{Error, ErrorKind, Result};
use crate::object::{BinOp, UnOp};
use crate::operand::WeakScalar;
use crate::pyint::PyInt;
use crate::{bail, err};

/// Integers of more bits than this do not fit in the memory of any machine.
const MAX_BITS: u64 = 1 << 40;

#[cold]
pub(super) fn memory_error() -> Error {
    Error::new(ErrorKind::Memory, "")
}

/// Is there enough memory for a new integer of this many bits? `BigInt` would abort the process.
fn check_memory(bits: u64) -> Result<()> {
    let digits = usize::try_from(bits / 64 + 2).map_err(|_| memory_error())?;
    Vec::<u64>::new().try_reserve_exact(digits).map_err(|_| memory_error())
}

/// Do complex numbers have this operator?
pub(super) fn has_complex(op: BinOp) -> bool {
    matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::TrueDiv | BinOp::Pow)
}

/// `a op b`, or `None` if the types do not support it.
pub(super) fn binary(op: BinOp, a: &WeakScalar, b: &WeakScalar) -> Result<Option<Value>> {
    use WeakScalar::*;
    match (a, b) {
        (Int(a), Int(b)) => int_binary(op, a, b),
        (Complex(_), _) | (_, Complex(_)) => {
            if !has_complex(op) {
                return Ok(None);
            }
            complex_binary(op, to_complex(a)?, to_complex(b)?).map(Some)
        }
        _ => {
            use BinOp::*;
            if matches!(op, LShift | RShift | And | Or | Xor | MatMul) {
                return Ok(None);
            }
            float_binary(op, to_float(a)?, to_float(b)?)
        }
    }
}

fn to_float(v: &WeakScalar) -> Result<f64> {
    match v {
        WeakScalar::Int(v) => v.to_f64(),
        WeakScalar::Float(v) => Ok(*v),
        WeakScalar::Complex(v) => Ok(v.re),
    }
}

fn to_complex(v: &WeakScalar) -> Result<c128> {
    match v {
        WeakScalar::Complex(v) => Ok(*v),
        real => Ok(c128::new(to_float(real)?, 0.0)),
    }
}

pub(super) fn unary(op: UnOp, v: &WeakScalar) -> Result<Option<Value>> {
    Ok(Some(match (op, v) {
        (UnOp::Pos, v) => v.clone().into(),
        (UnOp::Neg, WeakScalar::Int(v)) => int(match v.as_i64().and_then(i64::checked_neg) {
            Some(v) => v.into(),
            None => (-v.to_bigint()).into(),
        }),
        (UnOp::Neg, WeakScalar::Float(v)) => Value::Float(-v),
        (UnOp::Neg, WeakScalar::Complex(v)) => Value::Complex(c128::new(-v.re, -v.im)),
        (UnOp::Abs, WeakScalar::Int(v)) => int(abs(v)),
        (UnOp::Abs, WeakScalar::Float(v)) => Value::Float(v.abs()),
        (UnOp::Abs, WeakScalar::Complex(v)) => {
            let length = f64::c_hypot(v.re, v.im);
            if length.is_infinite() && v.re.is_finite() && v.im.is_finite() {
                bail!(Overflow, "absolute value too large");
            }
            Value::Float(length)
        }
        (UnOp::Invert, WeakScalar::Int(v)) => int(match v.as_i64() {
            Some(v) => (!v).into(),
            None => (-(v.to_bigint() + 1i32)).into(),
        }),
        (UnOp::Invert, _) => return Ok(None),
    }))
}

fn int(v: PyInt) -> Value {
    Value::Int(v)
}

pub(super) fn abs(v: &PyInt) -> PyInt {
    match v.as_i64().and_then(i64::checked_abs) {
        Some(v) => v.into(),
        None => v.to_bigint().abs().into(),
    }
}

// ------------------------------------------------------------------------- //
// int

fn int_binary(op: BinOp, a: &PyInt, b: &PyInt) -> Result<Option<Value>> {
    let small = a.as_i64().zip(b.as_i64());
    // `f` for small numbers if the result is small too, else `g`.
    let either = |f: fn(i64, i64) -> Option<i64>, g: fn(BigInt, BigInt) -> BigInt| -> PyInt {
        match small.and_then(|(a, b)| f(a, b)) {
            Some(v) => v.into(),
            None => g(a.to_bigint(), b.to_bigint()).into(),
        }
    };
    Ok(Some(match op {
        BinOp::Add => int(either(i64::checked_add, |a, b| a + b)),
        BinOp::Sub => int(either(i64::checked_sub, |a, b| a - b)),
        BinOp::Mul => int(either(i64::checked_mul, |a, b| a * b)),
        BinOp::And => int(either(|a, b| Some(a & b), |a, b| a & b)),
        BinOp::Or => int(either(|a, b| Some(a | b), |a, b| a | b)),
        BinOp::Xor => int(either(|a, b| Some(a ^ b), |a, b| a ^ b)),
        BinOp::TrueDiv => Value::Float(int_true_divide(a, b)?),
        BinOp::FloorDiv | BinOp::DivMod if b.is_zero() => {
            bail!(ZeroDivision, "integer division or modulo by zero")
        }
        BinOp::Mod if b.is_zero() => bail!(ZeroDivision, "integer modulo by zero"),
        BinOp::FloorDiv => int(divmod(a, b).0),
        BinOp::Mod => int(divmod(a, b).1),
        BinOp::DivMod => {
            let (quotient, remainder) = divmod(a, b);
            Value::Tuple(vec![int(quotient), int(remainder)])
        }
        BinOp::Pow => return int_power(a, b).map(Some),
        BinOp::LShift => int(left_shift(a, b)?),
        BinOp::RShift => int(right_shift(a, b)?),
        BinOp::MatMul => return Ok(None),
    }))
}

/// Quotient rounded down, and the remainder with the sign of `b`, which is not zero.
pub(super) fn divmod(a: &PyInt, b: &PyInt) -> (PyInt, PyInt) {
    if let (Some(a), Some(b)) = (a.as_i64(), b.as_i64())
        && b != -1
    {
        let down = a % b != 0 && (a % b < 0) != (b < 0);
        let (quotient, remainder) = (a / b - down as i64, a % b + if down { b } else { 0 });
        return (quotient.into(), remainder.into());
    }
    let (quotient, remainder) = big_divmod(&a.to_bigint(), &b.to_bigint());
    (quotient.into(), remainder.into())
}

/// [`divmod`] of large numbers.
pub(super) fn big_divmod(a: &BigInt, b: &BigInt) -> (BigInt, BigInt) {
    let (quotient, remainder) = (a / b, a % b);
    if !remainder.is_zero() && remainder.is_negative() != b.is_negative() {
        return (quotient - 1, remainder + b);
    }
    (quotient, remainder)
}

/// `a / b`, rounded once (`long_true_divide`).
fn int_true_divide(a: &PyInt, b: &PyInt) -> Result<f64> {
    if b.is_zero() {
        bail!(ZeroDivision, "division by zero");
    }
    const EXACT: i64 = 1 << f64::MANTISSA_DIGITS;
    if let (Some(a), Some(b)) = (a.as_i64(), b.as_i64())
        && a.unsigned_abs() <= EXACT as u64
        && b.unsigned_abs() <= EXACT as u64
    {
        return Ok(a as f64 / b as f64);
    }
    ratio(&a.to_bigint(), &b.to_bigint())
        .ok_or_else(|| err!(Overflow, "integer division result too large for a float"))
}

/// The float nearest to `a / b`, ties to even; `None` if it is too large.
pub(super) fn ratio(a: &BigInt, b: &BigInt) -> Option<f64> {
    if a.is_zero() {
        return Some(if b.is_negative() { -0.0 } else { 0.0 });
    }
    let negative = a.is_negative() != b.is_negative();
    let (a, b) = (a.magnitude(), b.magnitude());
    // Scale to a quotient of at least 65 bits.
    let shift = a.bits() as i64 - b.bits() as i64 - 66;
    let (a, b) = if shift > 0 { (a.clone(), b << shift) } else { (a << -shift, b.clone()) };
    // One more bit stands for all that follow.
    let quotient = ((&a / &b) << 1u8) | BigUint::from(!(&a % &b).is_zero() as u8);
    let (shift, bits) = (shift - 1, quotient.bits() as i64);
    // Subnormal numbers have fewer bits.
    let keep = (bits + shift + 1074).min(f64::MANTISSA_DIGITS.into());
    if keep < 0 {
        return Some(if negative { -0.0 } else { 0.0 });
    }
    let drop = (bits - keep) as u64;
    let mut mantissa = (&quotient >> drop).to_u64()?;
    let half = quotient.bit(drop - 1);
    let below = quotient.trailing_zeros().is_some_and(|n| n < drop - 1);
    mantissa += (half && (below || mantissa & 1 == 1)) as u64;
    let exponent = drop as i64 + shift;
    if exponent > 1100 {
        return None;
    }
    let v = (mantissa as f64).c_ldexp(exponent as i32);
    v.is_finite().then_some(if negative { -v } else { v })
}

fn int_power(a: &PyInt, b: &PyInt) -> Result<Value> {
    if b.is_negative() {
        // The result is a float, except that the messages are those of `float`, too.
        return Ok(
            float_binary(BinOp::Pow, a.to_f64()?, b.to_f64()?)?.expect("floats have a power")
        );
    }
    if let (Some(x), Some(n)) = (a.as_i64(), b.as_i64().and_then(|n| u32::try_from(n).ok()))
        && let Some(v) = x.checked_pow(n)
    {
        return Ok(int(v.into()));
    }
    let base = a.to_bigint();
    // Powers of 0 and 1 are small whatever the exponent is.
    if base.magnitude().bits() <= 1 {
        let odd = b.to_bigint().bit(0);
        return Ok(int(if odd { a.clone() } else { abs(a) }));
    }
    let bits = b.as_u64().and_then(|n| n.checked_mul(base.bits() - 1));
    match (bits, b.as_u64().and_then(|n| u32::try_from(n).ok())) {
        (Some(bits), Some(n)) if bits < MAX_BITS => {
            // The last square and the result.
            check_memory(2 * bits)?;
            Ok(int(base.pow(n).into()))
        }
        _ => Err(memory_error()),
    }
}

fn left_shift(a: &PyInt, b: &PyInt) -> Result<PyInt> {
    if b.is_negative() {
        bail!(Value, "negative shift count");
    }
    if a.is_zero() {
        return Ok(a.clone());
    }
    match b.as_u64() {
        Some(n) if n < MAX_BITS => {
            if let Some(v) = a.as_i64()
                && n < 63
                && (v << n) >> n == v
            {
                return Ok((v << n).into());
            }
            check_memory(n)?;
            Ok((a.to_bigint() << n).into())
        }
        // The number of 30-bit digits has to fit a C `Py_ssize_t`.
        _ if b.to_bigint() < BigInt::from(30u64) << 63u8 => Err(memory_error()),
        _ => Err(err!(Overflow, "too many digits in integer")),
    }
}

fn right_shift(a: &PyInt, b: &PyInt) -> Result<PyInt> {
    if b.is_negative() {
        bail!(Value, "negative shift count");
    }
    if let (Some(v), Some(n)) = (a.as_i64(), b.as_u64()) {
        return Ok((v >> n.min(63)).into());
    }
    let v = a.to_bigint();
    Ok(match b.as_u64().filter(|&n| n < v.bits()) {
        // `>>` rounds down.
        Some(n) => (v >> n).into(),
        None => if a.is_negative() { -1i64 } else { 0 }.into(),
    })
}

/// `math.gcd` of two integers.
pub(super) fn gcd(a: &PyInt, b: &PyInt) -> PyInt {
    if let (Some(a), Some(b)) = (a.as_i64(), b.as_i64()) {
        return rustynumpy_math::real::gcd(a.unsigned_abs(), b.unsigned_abs()).into();
    }
    let (mut a, mut b) = (a.to_bigint().abs(), b.to_bigint().abs());
    while !b.is_zero() {
        let rest = &a % &b;
        a = std::mem::replace(&mut b, rest);
    }
    a.into()
}

/// `n.bit_count()`
pub(super) fn bit_count(v: &PyInt) -> u64 {
    match v.as_i64() {
        Some(v) => v.unsigned_abs().count_ones().into(),
        None => v.to_bigint().magnitude().count_ones(),
    }
}

/// Integer part of a finite float.
pub(super) fn truncated(v: f64) -> BigInt {
    BigInt::from_f64(v.trunc()).unwrap_or_default()
}

/// `v.as_integer_ratio()` of a finite float.
pub(super) fn integer_ratio(v: f64) -> (BigInt, BigInt) {
    let (mantissa, exponent) = v.c_frexp();
    let mantissa = BigInt::from(mantissa.c_ldexp(53) as i64);
    let exponent = i64::from(exponent) - 53;
    if exponent >= 0 {
        return (mantissa << exponent, BigInt::one());
    }
    let shared = mantissa.trailing_zeros().unwrap_or(0).min(exponent.unsigned_abs());
    (mantissa >> shared, BigInt::one() << (exponent.unsigned_abs() - shared))
}

// ------------------------------------------------------------------------- //
// float

fn float_binary(op: BinOp, a: f64, b: f64) -> Result<Option<Value>> {
    Ok(Some(match op {
        BinOp::Add => Value::Float(a + b),
        BinOp::Sub => Value::Float(a - b),
        BinOp::Mul => Value::Float(a * b),
        BinOp::TrueDiv if b == 0.0 => bail!(ZeroDivision, "float division by zero"),
        BinOp::FloorDiv if b == 0.0 => bail!(ZeroDivision, "float floor division by zero"),
        BinOp::Mod if b == 0.0 => bail!(ZeroDivision, "float modulo by zero"),
        BinOp::DivMod if b == 0.0 => bail!(ZeroDivision, "float divmod()"),
        BinOp::TrueDiv => Value::Float(a / b),
        BinOp::FloorDiv => Value::Float(float_divmod(a, b).0),
        BinOp::Mod => Value::Float(float_remainders(a, b).1),
        BinOp::DivMod => {
            let (quotient, remainder) = float_divmod(a, b);
            Value::Tuple(vec![Value::Float(quotient), Value::Float(remainder)])
        }
        BinOp::Pow => return float_power(a, b).map(Some),
        _ => return Ok(None),
    }))
}

/// The remainder with the sign of `a`, and that with the sign of `b` (`float_rem`).
fn float_remainders(a: f64, b: f64) -> (f64, f64) {
    let remainder = f64::c_fmod(a, b);
    if remainder == 0.0 {
        return (remainder, 0f64.copysign(b));
    }
    if remainder.is_nan() {
        // The CPU reports comparisons of NaN in C.
        fpe::raise(FpFlags::INVALID);
    }
    let other_sign = (b < 0.0) != (remainder < 0.0);
    (remainder, if other_sign { remainder + b } else { remainder })
}

/// `_float_div_mod`
fn float_divmod(a: f64, b: f64) -> (f64, f64) {
    let (exact, remainder) = float_remainders(a, b);
    let mut quotient = (a - exact) / b;
    if exact != 0.0 && (b < 0.0) != (exact < 0.0) {
        quotient -= 1.0;
    }
    if quotient == 0.0 {
        return (0f64.copysign(a / b), remainder);
    }
    let floor = quotient.floor();
    (if quotient - floor > 0.5 { floor + 1.0 } else { floor }, remainder)
}

/// `float_pow`
fn float_power(a: f64, b: f64) -> Result<Value> {
    let odd = || f64::c_fmod(b.abs(), 2.0) == 1.0;
    if b == 0.0 {
        return Ok(Value::Float(1.0));
    }
    if a.is_nan() {
        return Ok(Value::Float(a));
    }
    if b.is_nan() {
        return Ok(Value::Float(if a == 1.0 { 1.0 } else { b }));
    }
    if b.is_infinite() {
        let a = a.abs();
        return Ok(Value::Float(match a == 1.0 {
            true => 1.0,
            false if (b > 0.0) == (a > 1.0) => b.abs(),
            false => 0.0,
        }));
    }
    if a.is_infinite() {
        return Ok(Value::Float(match (b > 0.0, odd()) {
            (true, true) => a,
            (true, false) => a.abs(),
            (false, true) => 0f64.copysign(a),
            (false, false) => 0.0,
        }));
    }
    if a == 0.0 {
        if b < 0.0 {
            bail!(ZeroDivision, "0.0 cannot be raised to a negative power");
        }
        return Ok(Value::Float(if odd() { a } else { 0.0 }));
    }
    if a < 0.0 && b != b.floor() {
        let (a, b) = (c128::new(a, 0.0), c128::new(b, 0.0));
        return complex_binary(BinOp::Pow, a, b);
    }
    let magnitude = if a.abs() == 1.0 { 1.0 } else { f64::c_pow(a.abs(), b) };
    if magnitude.is_infinite() {
        bail!(Overflow, "(34, 'Numerical result out of range')");
    }
    Ok(Value::Float(if a < 0.0 && odd() { -magnitude } else { magnitude }))
}

/// Compare an integer with a float, exactly. `None` for NaN.
pub(super) fn cmp_int_float(a: &PyInt, b: f64) -> Option<Ordering> {
    if b.is_nan() {
        return None;
    }
    if b.is_infinite() {
        return Some(if b > 0.0 { Ordering::Less } else { Ordering::Greater });
    }
    let whole = b.trunc();
    let order = match a.as_i64() {
        // All floats of this size are integers of 64 bits.
        Some(a) if whole.abs() < 9e18 => a.cmp(&(whole as i64)),
        _ => a.to_bigint().cmp(&truncated(whole)),
    };
    // What the float has beyond its integer part decides.
    Some(order.then_with(|| 0f64.partial_cmp(&(b - whole)).expect("a finite number")))
}

// ------------------------------------------------------------------------- //
// complex

fn complex_binary(op: BinOp, a: c128, b: c128) -> Result<Value> {
    Ok(Value::Complex(match op {
        BinOp::Add => c128::new(a.re + b.re, a.im + b.im),
        BinOp::Sub => c128::new(a.re - b.re, a.im - b.im),
        BinOp::Mul => multiply(a, b),
        BinOp::TrueDiv => match quotient(a, b) {
            Some(v) => v,
            None => bail!(ZeroDivision, "complex division by zero"),
        },
        _ => complex_power(a, b)?,
    }))
}

/// `_Py_c_prod`
fn multiply(a: c128, b: c128) -> c128 {
    c128::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

/// `_Py_c_quot`; `None` for a division by zero.
fn quotient(a: c128, b: c128) -> Option<c128> {
    let (re, im) = (b.re.abs(), b.im.abs());
    if b.re.is_nan() || b.im.is_nan() {
        // The CPU reports comparisons of NaN in C.
        fpe::raise(FpFlags::INVALID);
    }
    Some(if re >= im {
        if re == 0.0 {
            return None;
        }
        let ratio = b.im / b.re;
        let denominator = b.re + b.im * ratio;
        c128::new((a.re + a.im * ratio) / denominator, (a.im - a.re * ratio) / denominator)
    } else if im >= re {
        let ratio = b.re / b.im;
        let denominator = b.re * ratio + b.im;
        c128::new((a.re * ratio + a.im) / denominator, (a.im * ratio - a.re) / denominator)
    } else {
        c128::new(f64::NAN, f64::NAN)
    })
}

/// `complex_pow`
fn complex_power(a: c128, b: c128) -> Result<c128> {
    const ONE: c128 = c128::new(1.0, 0.0);
    let zero = || err!(ZeroDivision, "0.0 to a negative or complex power");
    let result = if b.im == 0.0 && b.re == b.re.floor() && b.re.abs() <= 100.0 {
        // By multiplication for small integers.
        let n = b.re as i64;
        if n == 0 {
            return Ok(ONE);
        }
        let (mut power, mut square, mut left) = (ONE, a, n.unsigned_abs());
        loop {
            if left & 1 == 1 {
                power = multiply(power, square);
            }
            left >>= 1;
            if left == 0 {
                break;
            }
            square = multiply(square, square);
        }
        if n > 0 { power } else { quotient(ONE, power).ok_or_else(zero)? }
    } else if a.re == 0.0 && a.im == 0.0 {
        if b.im != 0.0 || b.re < 0.0 {
            return Err(zero());
        }
        c128::new(0.0, 0.0)
    } else {
        let length = f64::c_hypot(a.re, a.im);
        let angle = f64::c_atan2(a.im, a.re);
        let (mut magnitude, mut phase) = (f64::c_pow(length, b.re), angle * b.re);
        if b.im != 0.0 {
            magnitude *= f64::c_exp(-angle * b.im);
            phase += b.im * f64::c_log(length);
        }
        if phase.is_infinite() {
            // Python takes the domain error of `cos` for this one.
            return Err(zero());
        }
        c128::new(magnitude * f64::c_cos(phase), magnitude * f64::c_sin(phase))
    };
    if result.re.is_infinite() || result.im.is_infinite() {
        bail!(Overflow, "complex exponentiation");
    }
    Ok(result)
}

// ------------------------------------------------------------------------- //
// Rounding to an integer

/// How `math.floor`, `ceil` and `trunc` round.
pub(super) fn rounded(v: f64, round: fn(f64) -> f64) -> Result<PyInt> {
    if v.is_nan() {
        bail!(Value, "cannot convert float NaN to integer");
    }
    if v.is_infinite() {
        bail!(Overflow, "cannot convert float infinity to integer");
    }
    let v = round(v);
    Ok(if v.abs() < 9e18 { (v as i64).into() } else { truncated(v).into() })
}

/// `round(a / b)` for integers, ties to even (`divide_nearest`). `b` must not be zero.
pub(super) fn divide_nearest(a: &BigInt, b: &BigInt) -> BigInt {
    let (quotient, remainder) = big_divmod(a, b);
    // The remainder has the sign of `b`.
    let twice: BigInt = remainder.abs() * 2;
    match twice.cmp(&b.abs()) {
        Ordering::Greater => quotient + 1,
        Ordering::Equal if quotient.bit(0) => quotient + 1,
        _ => quotient,
    }
}

// ------------------------------------------------------------------------- //
// Hashes (`Python/pyhash.c`): equal numbers have equal hashes.

const MODULUS: u64 = (1 << 61) - 1;

/// Hashes are never -1, which C code takes for an error.
pub(super) fn valid_hash(v: i64) -> i64 {
    if v == -1 { -2 } else { v }
}

pub(super) fn hash_int(v: &PyInt) -> i64 {
    let magnitude = match v.as_i64() {
        Some(v) => v.unsigned_abs() % MODULUS,
        None => (v.to_bigint().magnitude() % MODULUS).to_u64().expect("below the modulus"),
    };
    valid_hash(if v.is_negative() { -(magnitude as i64) } else { magnitude as i64 })
}

/// `_Py_HashDouble`, but 0 for NaN, whose hash is that of the object in Python.
pub(super) fn hash_float(v: f64) -> i64 {
    if v.is_nan() {
        return 0;
    }
    if v.is_infinite() {
        return if v > 0.0 { 314159 } else { -314159 };
    }
    let (mut mantissa, mut exponent) = v.abs().c_frexp();
    let mut x = 0u64;
    while mantissa != 0.0 {
        x = ((x << 28) & MODULUS) | (x >> (61 - 28));
        mantissa *= 268435456.0;
        exponent -= 28;
        let digit = mantissa as u64;
        mantissa -= digit as f64;
        x += digit;
        if x >= MODULUS {
            x -= MODULUS;
        }
    }
    let shift = exponent.rem_euclid(61);
    x = ((x << shift) & MODULUS) | (x >> (61 - shift));
    valid_hash(if v < 0.0 { -(x as i64) } else { x as i64 })
}

pub(super) fn hash_complex(v: c128) -> i64 {
    valid_hash(hash_float(v.re).wrapping_add(hash_float(v.im).wrapping_mul(1000003)))
}

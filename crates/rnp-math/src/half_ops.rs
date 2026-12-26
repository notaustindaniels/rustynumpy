//! Element operations behind NumPy's ufuncs for `float16`.
//!
//! Ported from the half precision sections of `umath/loops.c.src`,
//! `umath/loops_half.dispatch.c.src`, `umath/clip.cpp`, `npymath/halffloat.cpp`
//! and `common/half.hpp`. Functions are named after the ufuncs, like those for
//! `float32` and `float64` in [`crate::real`].
//!
//! NumPy evaluates most `float16` functions in `float32` and rounds the result.
//! [`via_f32`] and [`via_f32_2`] do that for any function of [`crate::real`]:
//!
//! ```
//! use rnp_math::{f16, half_ops, real};
//! let x = half_ops::via_f32(f16::ONE, real::exp);
//! assert_eq!(x.to_bits(), 0x4170);
//! ```
//!
//! What follows after them is everything that works on the bits directly, breaks
//! ties differently, or has several results. The integer comparisons used here
//! never raise floating point flags; conversions back to `float16` raise
//! `overflow` and `underflow`.

use crate::half::f16;
use crate::real;

/// Evaluates a function of one argument in single precision.
#[inline]
pub fn via_f32(x: f16, f: impl FnOnce(f32) -> f32) -> f16 {
    f16::from_f32(f(x.to_f32()))
}

/// Evaluates a function of two arguments in single precision.
#[inline]
pub fn via_f32_2(a: f16, b: f16, f: impl FnOnce(f32, f32) -> f32) -> f16 {
    f16::from_f32(f(a.to_f32(), b.to_f32()))
}

/// `a + b`, computed in single precision.
///
/// Reductions must not be built from this: NumPy keeps the running value of
/// `add.reduce`, `multiply.reduce` and friends in single precision and rounds
/// once per inner loop.
#[inline]
pub fn add(a: f16, b: f16) -> f16 {
    via_f32_2(a, b, |a, b| a + b)
}

/// `a - b`, computed in single precision. See the note on [`add`].
#[inline]
pub fn subtract(a: f16, b: f16) -> f16 {
    via_f32_2(a, b, |a, b| a - b)
}

/// `a * b`, computed in single precision. See the note on [`add`].
#[inline]
pub fn multiply(a: f16, b: f16) -> f16 {
    via_f32_2(a, b, |a, b| a * b)
}

/// `a / b`, computed in single precision. See the note on [`add`].
#[inline]
pub fn divide(a: f16, b: f16) -> f16 {
    via_f32_2(a, b, |a, b| a / b)
}

/// `np.divmod` (`npy_half_divmod`).
#[inline]
pub fn divmod(a: f16, b: f16) -> (f16, f16) {
    let (div, rem) = real::divmod(a.to_f32(), b.to_f32());
    (f16::from_f32(div), f16::from_f32(rem))
}

/// `np.floor_divide`.
///
/// The operator `//` of NumPy scalars reports other flags: it is [`divide`] if `b` is
/// `0.0`, and `divmod(a, b).0` otherwise, also for `-0.0`.
#[inline]
pub fn floor_divide(a: f16, b: f16) -> f16 {
    via_f32_2(a, b, real::floor_divide)
}

/// `np.remainder`.
///
/// The operator `%` of NumPy scalars is `divmod(a, b).1`, whose flags include those of
/// the quotient.
#[inline]
pub fn remainder(a: f16, b: f16) -> f16 {
    via_f32_2(a, b, real::remainder)
}

/// `np.modf`: the fractional and the integral part.
#[inline]
pub fn modf(x: f16) -> (f16, f16) {
    let (fraction, integral) = real::modf(x.to_f32());
    (f16::from_f32(fraction), f16::from_f32(integral))
}

/// `np.frexp`.
#[inline]
pub fn frexp(x: f16) -> (f16, i32) {
    let (mantissa, exponent) = real::frexp(x.to_f32());
    (f16::from_f32(mantissa), exponent)
}

/// `np.ldexp`.
#[inline]
pub fn ldexp(x: f16, e: i32) -> f16 {
    via_f32(x, |x| real::ldexp(x, e))
}

/// `np.ldexp` for 64-bit exponents, which are saturated to `i32`.
#[inline]
pub fn ldexp_i64(x: f16, e: i64) -> f16 {
    via_f32(x, |x| real::ldexp_i64(x, e))
}

/// `np.square`.
#[inline]
pub fn square(x: f16) -> f16 {
    via_f32(x, real::square)
}

/// `np.reciprocal`.
#[inline]
pub fn reciprocal(x: f16) -> f16 {
    via_f32(x, real::reciprocal)
}

/// `np.spacing` (`npy_half_spacing`).
///
/// Unlike [`real::spacing`] the result is never negative, and `invalid` is raised
/// for infinities and NaN.
#[inline]
pub fn spacing(x: f16) -> f16 {
    x.spacing()
}

/// `np.nextafter` (`npy_half_nextafter`). Raises `overflow` when a finite `x`
/// steps to infinity; unlike [`real::nextafter`] it never raises `underflow`.
#[inline]
pub fn nextafter(x: f16, y: f16) -> f16 {
    x.nextafter(y)
}

/// `np.copysign`.
#[inline]
pub fn copysign(x: f16, y: f16) -> f16 {
    x.copysign(y)
}

/// `np.equal`. False if either is NaN; zeros of either sign are equal.
#[inline]
pub fn equal(a: f16, b: f16) -> bool {
    !(a.is_nan() | b.is_nan()) & equal_nonan(a, b)
}

/// `np.not_equal`. True if either is NaN.
#[inline]
pub fn not_equal(a: f16, b: f16) -> bool {
    !equal(a, b)
}

/// `np.less`. False if either is NaN.
#[inline]
pub fn less(a: f16, b: f16) -> bool {
    !(a.is_nan() | b.is_nan()) & less_nonan(a, b)
}

/// `np.less_equal`. False if either is NaN.
#[inline]
pub fn less_equal(a: f16, b: f16) -> bool {
    !(a.is_nan() | b.is_nan()) & less_equal_nonan(a, b)
}

/// `np.greater`. False if either is NaN.
#[inline]
pub fn greater(a: f16, b: f16) -> bool {
    less(b, a)
}

/// `np.greater_equal`. False if either is NaN.
#[inline]
pub fn greater_equal(a: f16, b: f16) -> bool {
    less_equal(b, a)
}

/// [`equal`] for arguments known not to be NaN (`npy_half_eq_nonan`).
#[inline]
pub fn equal_nonan(a: f16, b: f16) -> bool {
    let (a, b) = (a.to_bits(), b.to_bits());
    (a == b) | ((a | b) == 0x8000)
}

/// [`less`] for arguments known not to be NaN (`npy_half_lt_nonan`).
#[inline]
pub fn less_nonan(a: f16, b: f16) -> bool {
    order_key(a) < order_key(b)
}

/// [`less_equal`] for arguments known not to be NaN (`npy_half_le_nonan`).
#[inline]
pub fn less_equal_nonan(a: f16, b: f16) -> bool {
    order_key(a) <= order_key(b)
}

/// Maps sign and magnitude to an integer that sorts like the value, with both
/// zeros mapping to 0.
#[inline]
fn order_key(x: f16) -> i16 {
    let magnitude = (x.to_bits() & 0x7fff) as i16;
    if x.is_sign_negative() {
        -magnitude
    } else {
        magnitude
    }
}

/// `np.maximum`: the larger value, or NaN if either is NaN.
///
/// Equal values give `a`, where [`real::maximum`] gives `b`.
#[inline]
pub fn maximum(a: f16, b: f16) -> f16 {
    if greater_equal(a, b) || a.is_nan() {
        a
    } else {
        b
    }
}

/// `np.minimum`: the smaller value, or NaN if either is NaN. Equal values give `a`.
#[inline]
pub fn minimum(a: f16, b: f16) -> f16 {
    if less_equal(a, b) || a.is_nan() { a } else { b }
}

/// `np.fmax`: the larger value, ignoring a NaN. Equal values give `a`.
#[inline]
pub fn fmax(a: f16, b: f16) -> f16 {
    if greater_equal(a, b) || b.is_nan() {
        a
    } else {
        b
    }
}

/// `np.fmin`: the smaller value, ignoring a NaN. Equal values give `a`.
#[inline]
pub fn fmin(a: f16, b: f16) -> f16 {
    if less_equal(a, b) || b.is_nan() { a } else { b }
}

/// `np.clip`: `min` first, then `max`, propagating NaN from any argument.
///
/// Values equal to a bound are left alone. There is no separate version for
/// constant bounds as in [`real::clip_const`].
#[inline]
pub fn clip(x: f16, min: f16, max: f16) -> f16 {
    minimum(maximum(x, min), max)
}

/// `np.sign`: -1, 0 or 1; NaN stays NaN and both zeros give `0.0`.
#[inline]
pub fn sign(x: f16) -> f16 {
    if x.is_nan() {
        x
    } else if x.is_zero() {
        f16::ZERO
    } else if x.is_sign_negative() {
        f16::NEG_ONE
    } else {
        f16::ONE
    }
}

/// `np.negative`: flips the sign bit, also of zeros and NaN.
#[inline]
pub fn negative(x: f16) -> f16 {
    -x
}

/// `np.absolute` and `np.fabs`: clears the sign bit.
#[inline]
pub fn absolute(x: f16) -> f16 {
    x.abs()
}

/// `np.isnan`.
#[inline]
pub fn isnan(x: f16) -> bool {
    x.is_nan()
}

/// `np.isinf`.
#[inline]
pub fn isinf(x: f16) -> bool {
    x.is_infinite()
}

/// `np.isfinite`.
#[inline]
pub fn isfinite(x: f16) -> bool {
    x.is_finite()
}

/// `np.signbit`.
#[inline]
pub fn signbit(x: f16) -> bool {
    x.is_sign_negative()
}

/// Truth value in the sense of `bool(x)`: anything but zero, including NaN.
#[inline]
pub fn is_nonzero(x: f16) -> bool {
    !x.is_zero()
}

/// `np.logical_and`.
#[inline]
pub fn logical_and(a: f16, b: f16) -> bool {
    is_nonzero(a) & is_nonzero(b)
}

/// `np.logical_or`.
#[inline]
pub fn logical_or(a: f16, b: f16) -> bool {
    is_nonzero(a) | is_nonzero(b)
}

/// `np.logical_xor`.
#[inline]
pub fn logical_xor(a: f16, b: f16) -> bool {
    is_nonzero(a) ^ is_nonzero(b)
}

/// `np.logical_not`.
#[inline]
pub fn logical_not(x: f16) -> bool {
    x.is_zero()
}

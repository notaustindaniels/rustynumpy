//! Real scalar functions (`npy_math_internal.h.src`, `ieee754.cpp`, and the scalar
//! operations of `umath/loops*.c.src`).
//!
//! All functions are generic over [`Real`]: `f16`, `f32` and `f64`. Halves are computed in
//! `f32` and rounded once at the end, as NumPy does. The names are those of C and
//! `npymath`, so `atan2` is what the ufunc `arctan2` calls. Errors are reported through the
//! hardware flags, see [`crate::fpe`].
//!
//! ```
//! use rustynumpy_math::real;
//!
//! assert_eq!(real::divmod(-7.0, 2.0), (-4.0, 1.0));
//! assert_eq!(real::spacing(1.0f32), f32::EPSILON);
//! assert_eq!(real::gcd(-12i8, 18), 6);
//! ```

use std::fmt::Debug;

use crate::fpe::{self, FpFlags, guarded};
use crate::{f16, half};

mod clib;
mod info;
mod int;

pub use clib::Float;
pub use info::{F16, F32, F64, FloatInfo};
pub use int::{Integer, gcd, lcm, lshift, popcount, rshift};

/// The floating point types of arrays: `f16`, `f32` and `f64`.
///
/// The methods whose names match a function of this module implement it.
pub trait Real: Copy + PartialEq + PartialOrd + Debug + Default + Send + Sync + 'static {
    /// The type NumPy computes in: `f32` for `f16`, otherwise the type itself.
    type Wide: Float;
    /// The machine limits, as in `np.finfo`.
    const INFO: FloatInfo<Self>;
    /// Exact conversion to the type NumPy computes in.
    fn widen(self) -> Self::Wide;
    /// Rounds a computed result to this type. Reports overflow and underflow.
    fn narrow(x: Self::Wide) -> Self;

    /// True for NaN.
    fn isnan(x: Self) -> bool;
    /// True for both infinities.
    fn isinf(x: Self) -> bool;
    /// True unless NaN or infinite.
    fn isfinite(x: Self) -> bool;
    /// See [`signbit`].
    fn signbit(x: Self) -> bool;
    /// See [`absolute`].
    fn absolute(x: Self) -> Self;
    /// See [`negative`].
    fn negative(x: Self) -> Self;
    /// See [`sign`].
    fn sign(x: Self) -> Self;
    /// See [`copysign`].
    fn copysign(x: Self, y: Self) -> Self;
    /// See [`nextafter`].
    fn nextafter(x: Self, y: Self) -> Self;
    /// See [`spacing`].
    fn spacing(x: Self) -> Self;
    /// See [`maximum`].
    fn maximum(x: Self, y: Self) -> Self;
    /// See [`minimum`].
    fn minimum(x: Self, y: Self) -> Self;
    /// See [`fmax`].
    fn fmax(x: Self, y: Self) -> Self;
    /// See [`fmin`].
    fn fmin(x: Self, y: Self) -> Self;
}

macro_rules! real_impl {
    ($($t:ident, $info:ident;)*) => {$(
        impl Real for $t {
            type Wide = $t;
            const INFO: FloatInfo<$t> = info::$info;

            #[inline(always)]
            fn widen(self) -> $t {
                self
            }
            #[inline(always)]
            fn narrow(x: $t) -> $t {
                x
            }
            #[inline(always)]
            fn isnan(x: $t) -> bool {
                x.is_nan()
            }
            #[inline(always)]
            fn isinf(x: $t) -> bool {
                x.is_infinite()
            }
            #[inline(always)]
            fn isfinite(x: $t) -> bool {
                x.is_finite()
            }
            #[inline(always)]
            fn signbit(x: $t) -> bool {
                x.is_sign_negative()
            }
            #[inline(always)]
            fn absolute(x: $t) -> $t {
                x.abs()
            }
            #[inline(always)]
            fn negative(x: $t) -> $t {
                -x
            }
            #[inline(always)]
            fn sign(x: $t) -> $t {
                if x == 0.0 {
                    0.0
                } else if x.is_nan() {
                    x
                } else {
                    (1.0 as $t).copysign(x)
                }
            }
            #[inline(always)]
            fn copysign(x: $t, y: $t) -> $t {
                x.copysign(y)
            }
            #[inline]
            fn nextafter(x: $t, y: $t) -> $t {
                Float::c_nextafter(x, y)
            }
            #[inline]
            fn spacing(x: $t) -> $t {
                if x.is_nan() {
                    // C subtracts it from itself, which makes a signalling NaN quiet. The
                    // compiler would drop arithmetic with a NaN.
                    let quiet = x.to_bits() | 1 << ($t::MANTISSA_DIGITS - 2);
                    if quiet != x.to_bits() {
                        fpe::raise(FpFlags::INVALID);
                    }
                    return $t::from_bits(quiet);
                }
                if x.is_infinite() {
                    return $t::NAN;
                }
                if x == 0.0 {
                    return $t::from_bits(1);
                }
                let next = $t::from_bits(x.to_bits() + 1);
                if next.is_infinite() {
                    fpe::raise(FpFlags::OVERFLOW);
                } else if next.abs() < $t::MIN_POSITIVE {
                    fpe::raise(FpFlags::UNDERFLOW);
                }
                next - x
            }
            // The order of the comparison decides which of two equal zeros is returned.
            // These are the semantics of the SSE instructions, which NumPy uses on x86.
            #[inline(always)]
            fn maximum(x: $t, y: $t) -> $t {
                if x > y || x.is_nan() { x } else { y }
            }
            #[inline(always)]
            fn minimum(x: $t, y: $t) -> $t {
                if x < y || x.is_nan() { x } else { y }
            }
            #[inline(always)]
            fn fmax(x: $t, y: $t) -> $t {
                if x > y || y.is_nan() { x } else { y }
            }
            #[inline(always)]
            fn fmin(x: $t, y: $t) -> $t {
                if x < y || y.is_nan() { x } else { y }
            }
        }
    )*};
}
real_impl! {
    f32, F32;
    f64, F64;
}

impl Real for f16 {
    type Wide = f32;
    const INFO: FloatInfo<f16> = info::F16;

    #[inline(always)]
    fn widen(self) -> f32 {
        half::to_f32(self)
    }
    #[inline(always)]
    fn narrow(x: f32) -> f16 {
        half::from_f32(x)
    }
    #[inline(always)]
    fn isnan(x: f16) -> bool {
        half::isnan(x)
    }
    #[inline(always)]
    fn isinf(x: f16) -> bool {
        half::isinf(x)
    }
    #[inline(always)]
    fn isfinite(x: f16) -> bool {
        half::isfinite(x)
    }
    #[inline(always)]
    fn signbit(x: f16) -> bool {
        half::signbit(x)
    }
    #[inline(always)]
    fn absolute(x: f16) -> f16 {
        f16::from_bits(x.to_bits() & 0x7fff)
    }
    #[inline(always)]
    fn negative(x: f16) -> f16 {
        f16::from_bits(x.to_bits() ^ 0x8000)
    }
    #[inline]
    fn sign(x: f16) -> f16 {
        if half::isnan(x) {
            x
        } else if half::iszero(x) {
            f16::ZERO
        } else {
            half::copysign(f16::ONE, x)
        }
    }
    #[inline(always)]
    fn copysign(x: f16, y: f16) -> f16 {
        half::copysign(x, y)
    }
    #[inline]
    fn nextafter(x: f16, y: f16) -> f16 {
        half::nextafter(x, y)
    }
    #[inline]
    fn spacing(x: f16) -> f16 {
        half::spacing(x)
    }
    #[inline]
    fn maximum(x: f16, y: f16) -> f16 {
        if half::ge(x, y) || half::isnan(x) { x } else { y }
    }
    #[inline]
    fn minimum(x: f16, y: f16) -> f16 {
        if half::le(x, y) || half::isnan(x) { x } else { y }
    }
    #[inline]
    fn fmax(x: f16, y: f16) -> f16 {
        if half::ge(x, y) || half::isnan(y) { x } else { y }
    }
    #[inline]
    fn fmin(x: f16, y: f16) -> f16 {
        if half::le(x, y) || half::isnan(y) { x } else { y }
    }
}

/// True for NaN.
#[inline(always)]
pub fn isnan<T: Real>(x: T) -> bool {
    T::isnan(x)
}

/// True for either infinity.
#[inline(always)]
pub fn isinf<T: Real>(x: T) -> bool {
    T::isinf(x)
}

/// True unless `x` is infinite or NaN.
#[inline(always)]
pub fn isfinite<T: Real>(x: T) -> bool {
    T::isfinite(x)
}

/// True if the sign bit is set, also for zeros and NaNs.
#[inline(always)]
pub fn signbit<T: Real>(x: T) -> bool {
    T::signbit(x)
}

/// Magnitude: clears the sign bit, also of NaNs.
#[inline(always)]
pub fn absolute<T: Real>(x: T) -> T {
    T::absolute(x)
}

/// Flips the sign bit, also of NaNs.
#[inline(always)]
pub fn negative<T: Real>(x: T) -> T {
    T::negative(x)
}

/// -1, 0 or 1 with the sign of `x`, always a positive zero; NaN for NaN.
#[inline(always)]
pub fn sign<T: Real>(x: T) -> T {
    T::sign(x)
}

/// `x` with the sign bit of `y`.
#[inline(always)]
pub fn copysign<T: Real>(x: T, y: T) -> T {
    T::copysign(x, y)
}

/// The next number after `x` in the direction of `y`. Raises OVERFLOW when it reaches
/// infinity and, except for halves, UNDERFLOW when it is subnormal.
#[inline]
pub fn nextafter<T: Real>(x: T, y: T) -> T {
    T::nextafter(x, y)
}

/// Difference between `x` and the next number of larger magnitude: negative for negative
/// numbers. For halves see [`half::spacing`]. NaN for infinities.
///
/// Raises OVERFLOW for the largest number and UNDERFLOW for subnormal ones.
#[inline]
pub fn spacing<T: Real>(x: T) -> T {
    T::spacing(x)
}

/// The larger number; NaN if one is NaN.
///
/// Of two zeros it returns the second (for halves the first), like NumPy on x86.
#[inline(always)]
pub fn maximum<T: Real>(x: T, y: T) -> T {
    T::maximum(x, y)
}

/// The smaller number; NaN if one is NaN. Zeros as for [`maximum`].
#[inline(always)]
pub fn minimum<T: Real>(x: T, y: T) -> T {
    T::minimum(x, y)
}

/// The larger number, ignoring a NaN if the other is a number. Zeros as for [`maximum`].
///
/// NumPy itself is inconsistent about two zeros of `f32`: where the length of an array is
/// not a multiple of the vector size, its last elements return the first one.
#[inline(always)]
pub fn fmax<T: Real>(x: T, y: T) -> T {
    T::fmax(x, y)
}

/// The smaller number, ignoring a NaN if the other is a number. Zeros as for [`fmax`].
#[inline(always)]
pub fn fmin<T: Real>(x: T, y: T) -> T {
    T::fmin(x, y)
}

/// Defines functions that widen their arguments, compute, and round the result.
macro_rules! functions {
    ($($(#[$doc:meta])* $name:ident($($x:ident),*) = $body:expr;)*) => {$(
        $(#[$doc])*
        #[inline(always)]
        pub fn $name<T: Real>($($x: T),*) -> T {
            $(let $x = $x.widen();)*
            T::narrow($body)
        }
    )*};
}

functions! {
    /// Sine. INVALID for infinities.
    sin(x) = Float::c_sin(x);
    /// Cosine. INVALID for infinities.
    cos(x) = Float::c_cos(x);
    /// Tangent. INVALID for infinities.
    tan(x) = Float::c_tan(x);
    /// Inverse sine. INVALID outside `[-1, 1]`.
    asin(x) = Float::c_asin(x);
    /// Inverse cosine. INVALID outside `[-1, 1]`.
    acos(x) = Float::c_acos(x);
    /// Inverse tangent.
    atan(x) = Float::c_atan(x);
    /// Hyperbolic sine.
    sinh(x) = Float::c_sinh(x);
    /// Hyperbolic cosine.
    cosh(x) = Float::c_cosh(x);
    /// Hyperbolic tangent.
    tanh(x) = Float::c_tanh(x);
    /// Inverse hyperbolic sine.
    asinh(x) = Float::c_asinh(x);
    /// Inverse hyperbolic cosine. INVALID below 1.
    acosh(x) = Float::c_acosh(x);
    /// Inverse hyperbolic tangent. DIVIDE for -1 and 1, INVALID beyond.
    atanh(x) = Float::c_atanh(x);
    /// `e**x`.
    exp(x) = Float::c_exp(x);
    /// `2**x`.
    exp2(x) = Float::c_exp2(x);
    /// `e**x - 1`, accurate near 0.
    expm1(x) = Float::c_expm1(x);
    /// Natural logarithm. DIVIDE for 0, INVALID for negative numbers.
    log(x) = Float::c_log(x);
    /// Base 2 logarithm. DIVIDE for 0, INVALID for negative numbers.
    log2(x) = Float::c_log2(x);
    /// Base 10 logarithm. DIVIDE for 0, INVALID for negative numbers.
    log10(x) = Float::c_log10(x);
    /// `log(1 + x)`, accurate near 0. DIVIDE for -1, INVALID below.
    log1p(x) = Float::c_log1p(x);
    /// Cube root.
    cbrt(x) = Float::c_cbrt(x);
    /// Square root. INVALID for negative numbers.
    sqrt(x) = Float::c_sqrt(x);
    /// Largest integer not above `x`.
    floor(x) = Float::c_floor(x);
    /// Smallest integer not below `x`.
    ceil(x) = Float::c_ceil(x);
    /// `x` without its fractional part.
    trunc(x) = Float::c_trunc(x);
    /// Nearest integer, ties to even.
    rint(x) = Float::c_rint(x);
    /// `x * x`.
    square(x) = x * x;
    /// `1 / x`. DIVIDE for 0.
    reciprocal(x) = T::Wide::from(1.0) / x;
    /// Degrees to radians.
    deg2rad(x) = x * (T::Wide::PI / T::Wide::from(180.0));
    /// Radians to degrees.
    rad2deg(x) = x * (T::Wide::from(180.0) / T::Wide::PI);
    /// `log2(1 + x)`.
    log2_1p(x) = wide_log2_1p(x);
    /// `2**x - 1`.
    exp2_1m(x) = Float::c_expm1(T::Wide::LN_2 * x);

    /// Sum.
    add(x, y) = x + y;
    /// Difference.
    subtract(x, y) = x - y;
    /// Product.
    multiply(x, y) = x * y;
    /// Quotient. DIVIDE if only `y` is 0, INVALID if both are.
    divide(x, y) = x / y;
    /// Angle of the point `(x, y)`, in `[-pi, pi]`.
    atan2(y, x) = Float::c_atan2(y, x);
    /// Length of the hypotenuse, without overflow in between.
    hypot(x, y) = Float::c_hypot(x, y);
    /// `x**y`.
    pow(x, y) = Float::c_pow(x, y);
    /// Remainder of the division truncated towards zero; it has the sign of `x`.
    /// INVALID if `y` is 0 or `x` infinite.
    fmod(x, y) = Float::c_fmod(x, y);
    /// `log(exp(x) + exp(y))`. INVALID for NaN.
    logaddexp(x, y) = wide_logaddexp(x, y);
    /// `log2(2**x + 2**y)`. INVALID for NaN.
    logaddexp2(x, y) = wide_logaddexp2(x, y);
    /// Quotient rounded down, consistent with [`remainder`]. DIVIDE or INVALID if `y` is 0.
    floor_divide(x, y) = wide_floor_divide(x, y);
    /// Python's `%`: the remainder of [`floor_divide`]; it has the sign of `y`.
    /// INVALID if `y` is 0 or `x` infinite.
    remainder(x, y) = wide_remainder(x, y);
}

/// The step function: 0 for negative `x`, 1 for positive, `h0` for 0, NaN for NaN.
#[inline]
pub fn heaviside<T: Real>(x: T, h0: T) -> T {
    let (zero, one) = (T::Wide::from(0.0), T::Wide::from(1.0));
    let (x, h0) = (x.widen(), h0.widen());
    T::narrow(if T::Wide::isnan(x) {
        T::Wide::NAN
    } else if x == zero {
        h0
    } else if T::Wide::signbit(x) {
        zero
    } else {
        one
    })
}

/// Python's `divmod`: [`floor_divide`] and [`remainder`] at once. If `y` is 0 it raises the
/// flags of both.
#[inline]
pub fn divmod<T: Real>(x: T, y: T) -> (T, T) {
    let (quotient, remainder) = wide_divmod(x.widen(), y.widen());
    (T::narrow(quotient), T::narrow(remainder))
}

/// Splits `x` into a mantissa in `[0.5, 1)` and a power of two. The exponent of zeros,
/// infinities and NaNs is 0.
#[inline]
pub fn frexp<T: Real>(x: T) -> (T, i32) {
    let (mantissa, exp) = x.widen().c_frexp();
    (T::narrow(mantissa), exp)
}

/// `x * 2**exp`, rounded once.
#[inline]
pub fn ldexp<T: Real>(x: T, exp: i32) -> T {
    T::narrow(x.widen().c_ldexp(exp))
}

/// [`ldexp`] for exponents of any size.
#[inline]
pub fn ldexp_i64<T: Real>(x: T, exp: i64) -> T {
    ldexp(x, exp.clamp(i32::MIN as i64, i32::MAX as i64) as i32)
}

/// Fractional and integer part, both with the sign of `x`.
#[inline]
pub fn modf<T: Real>(x: T) -> (T, T) {
    let (fraction, integer) = x.widen().c_modf();
    (T::narrow(fraction), T::narrow(integer))
}

#[inline]
fn wide_log2_1p<F: Float>(x: F) -> F {
    F::LOG2_E * F::c_log1p(x)
}

fn wide_logaddexp<F: Float>(x: F, y: F) -> F {
    if x == y {
        // Infinities of the same sign must not be subtracted.
        return x + F::LN_2;
    }
    let difference = guarded(x) - y;
    if difference > F::from(0.0) {
        x + F::c_log1p(F::c_exp(-difference))
    } else if difference <= F::from(0.0) {
        y + F::c_log1p(F::c_exp(difference))
    } else {
        // Comparing a NaN by order is an invalid operation in C.
        fpe::raise(FpFlags::INVALID);
        difference
    }
}

fn wide_logaddexp2<F: Float>(x: F, y: F) -> F {
    if x == y {
        return x + F::from(1.0);
    }
    let difference = guarded(x) - y;
    if difference > F::from(0.0) {
        x + wide_log2_1p(F::c_exp2(-difference))
    } else if difference <= F::from(0.0) {
        y + wide_log2_1p(F::c_exp2(difference))
    } else {
        fpe::raise(FpFlags::INVALID);
        difference
    }
}

#[inline]
fn wide_floor_divide<F: Float>(x: F, y: F) -> F {
    // Avoids the invalid modulus.
    if y == F::from(0.0) { x / guarded(y) } else { wide_divmod(x, y).0 }
}

#[inline]
fn wide_remainder<F: Float>(x: F, y: F) -> F {
    let modulus = F::c_fmod(x, y);
    // Without the quotient, whose errors are not raised here. (Vectorised comparisons raise
    // INVALID for NaN; those with `y` must not be moved to where it may be one.)
    if y == F::from(0.0) || F::isnan(modulus) {
        return modulus;
    }
    python_modulus(guarded(modulus), guarded(y)).0
}

/// Corrects the result of `fmod`: C truncates the quotient, Python rounds it down. Also
/// returns true if the quotient has to be one less.
#[inline]
fn python_modulus<F: Float>(modulus: F, y: F) -> (F, bool) {
    let zero = F::from(0.0);
    if modulus == zero {
        (F::copysign(zero, y), false)
    } else if (y < zero) != (modulus < zero) {
        // With the other sign, the sum could overflow.
        (guarded(modulus) + y, true)
    } else {
        (modulus, false)
    }
}

fn wide_divmod<F: Float>(x: F, y: F) -> (F, F) {
    let zero = F::from(0.0);
    let modulus = F::c_fmod(x, y);
    if y == zero {
        return (x / guarded(y), modulus);
    }
    if F::isnan(modulus) {
        return (modulus, modulus);
    }
    let (modulus, y) = (guarded(modulus), guarded(y));
    // Very nearly an integer.
    let mut quotient = (x - modulus) / y;
    let (modulus, one_less) = python_modulus(modulus, y);
    if one_less {
        quotient -= F::from(1.0);
    }
    let rounded = if quotient != zero {
        let down = quotient.c_floor();
        if quotient - down > F::from(0.5) { down + F::from(1.0) } else { down }
    } else {
        F::copysign(zero, guarded(x) / y)
    };
    (rounded, modulus)
}

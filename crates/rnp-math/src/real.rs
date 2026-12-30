//! Element operations behind NumPy's ufuncs for `float32` and `float64`.
//!
//! Ported from `npymath/npy_math_internal.h.src`, `npymath/ieee754.cpp`,
//! `umath/loops.c.src`, `umath/loops_minmax.dispatch.c.src`,
//! `umath/loops_umath_fp.dispatch.c.src` and `umath/clip.cpp`. Functions are
//! named after the ufuncs; [`crate::half_ops`] has the same set for `float16`.
//!
//! # Floating point flags
//!
//! Most functions leave the exception flags the way NumPy's loops do, also where
//! NumPy's choice is an accident of how its C code is written: `logaddexp` raises
//! `invalid` for a NaN argument because it compares it with `>`, while
//! `floor_divide` does not. Inexact is not tracked.
//!
//! The exceptions are functions that never raise anything in NumPy, because their
//! loops end with `npy_clear_floatstatus_barrier` or because their ufunc is declared
//! not to raise floating point errors: comparisons, `maximum`, `minimum`, `fmax`,
//! `fmin`, `clip`, `sign`, `absolute`, `negative`, `isnan`, `isinf`, `isfinite`,
//! `signbit` and the logical functions. Here they may raise `invalid` for NaN,
//! depending on the instructions the compiler picks. Loops over them have to discard
//! the flags as NumPy does, for example with [`crate::fpstatus::suppress`].

use crate::float::Float;
use crate::fpstatus;

/// `a > b` the way C compiles it: `invalid` is raised if either side is NaN.
#[inline(always)]
fn signaling_gt<T: Float>(a: T, b: T) -> bool {
    if a.is_nan() || b.is_nan() {
        fpstatus::raise_invalid();
        return false;
    }
    a > b
}

/// Python's `divmod(a, b)`: the floored quotient and a remainder with the sign of
/// `b` (`npy_divmod`).
///
/// `b == 0` gives `(a / b, nan)` with the flags of both parts.
#[inline]
pub fn divmod<T: Float>(a: T, b: T) -> (T, T) {
    if a.is_nan() || b.is_nan() {
        // Comparisons below might raise `invalid`, which NumPy does not.
        return (a + b, a + b);
    }
    let mut rem = a.c_fmod(b);
    if b == T::ZERO {
        // The remainder is what fmod says; for IEEE that is NaN.
        return (a.opaque() / b, rem);
    }

    // a - rem should be very nearly an integer multiple of b.
    let mut div = (a - rem) / b;

    // Adjust fmod's result to conform to Python's convention.
    if rem != T::ZERO {
        if (b < T::ZERO) != (rem < T::ZERO) {
            rem += b;
            div -= T::ONE;
        }
    } else {
        // If the remainder is zero ensure the correct sign.
        rem = T::ZERO.copysign(b);
    }

    // Snap the quotient to the nearest integral value.
    let floordiv = if div != T::ZERO {
        let floordiv = div.floor();
        // If the quotient overflowed this is `inf - inf`, which raises `invalid`.
        if (div - floordiv).opaque() > T::HALF {
            floordiv + T::ONE
        } else {
            floordiv
        }
    } else {
        // If the quotient is zero ensure the correct sign.
        T::ZERO.copysign((a.opaque() / b).opaque())
    };
    (floordiv, rem)
}

/// `np.floor_divide`: the floored quotient of [`divmod`].
///
/// Differs from `divmod(a, b).0` only in not raising `invalid` for `b == 0`.
#[inline]
pub fn floor_divide<T: Float>(a: T, b: T) -> T {
    if b == T::ZERO {
        a.opaque() / b
    } else {
        divmod(a, b).0
    }
}

/// `np.remainder`: the remainder of [`divmod`], with the sign of `b`.
///
/// The quotient is not computed, so its overflow, underflow or division by zero goes
/// unnoticed. That is what optimising compilers make of NumPy's `npy_remainder`.
#[inline]
pub fn remainder<T: Float>(a: T, b: T) -> T {
    let rem = a.c_fmod(b);
    if rem.is_nan() || b == T::ZERO {
        rem
    } else if rem == T::ZERO {
        T::ZERO.copysign(b)
    } else if b.is_sign_negative() != rem.is_sign_negative() {
        rem + b
    } else {
        rem
    }
}

/// `np.fmod`: C's remainder, with the sign of `a`.
#[inline]
pub fn fmod<T: Float>(a: T, b: T) -> T {
    a.c_fmod(b)
}

/// `np.power` for a general exponent: C's `pow`.
///
/// Loops whose exponent does not vary must go through [`PowerKernel`] instead to
/// agree with NumPy.
#[inline]
pub fn power<T: Float>(a: T, b: T) -> T {
    a.c_pow(b)
}

/// `np.float_power`: C's `pow`, without the shortcuts of [`PowerKernel`].
#[inline]
pub fn float_power<T: Float>(a: T, b: T) -> T {
    a.c_pow(b)
}

/// How `np.power` evaluates `x ** e` when `e` is a single value broadcast over the
/// whole inner loop (its stride is zero).
///
/// The shortcuts are visible in results: `(-inf) ** 0.5` is NaN through `sqrt` but
/// `inf` through `pow`, and `(-0.0) ** 0.5` is `-0.0` instead of `0.0`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PowerKernel {
    /// Exponent -1.
    Reciprocal,
    /// Exponent 0: fills with ones.
    OnesLike,
    /// Exponent 0.5.
    Sqrt,
    /// Exponent 1: copies.
    Positive,
    /// Exponent 2.
    Square,
    /// Anything else: calls `pow`.
    Pow,
}

impl PowerKernel {
    /// Chooses the kernel for an exponent that is constant over the loop.
    #[inline]
    pub fn for_exponent<T: Float>(e: T) -> PowerKernel {
        if e == -T::ONE {
            PowerKernel::Reciprocal
        } else if e == T::ZERO {
            PowerKernel::OnesLike
        } else if e == T::HALF {
            PowerKernel::Sqrt
        } else if e == T::ONE {
            PowerKernel::Positive
        } else if e == T::TWO {
            PowerKernel::Square
        } else {
            PowerKernel::Pow
        }
    }

    /// Evaluates `x ** e`, where `self` was chosen for `e`.
    #[inline]
    pub fn apply<T: Float>(self, x: T, e: T) -> T {
        match self {
            PowerKernel::Reciprocal => reciprocal(x),
            PowerKernel::OnesLike => T::ONE,
            PowerKernel::Sqrt => x.sqrt(),
            PowerKernel::Positive => x,
            PowerKernel::Square => square(x),
            PowerKernel::Pow => power(x, e),
        }
    }
}

/// `np.hypot`: `sqrt(x² + y²)` without undue overflow or underflow.
#[inline]
pub fn hypot<T: Float>(x: T, y: T) -> T {
    x.c_hypot(y)
}

/// `np.arctan2(y, x)`: the angle of the point `(x, y)`.
#[inline]
pub fn arctan2<T: Float>(y: T, x: T) -> T {
    y.c_atan2(x)
}

/// `np.copysign`: the magnitude of `x` with the sign of `y`.
#[inline]
pub fn copysign<T: Float>(x: T, y: T) -> T {
    x.copysign(y)
}

/// `np.nextafter`: the next value after `x` in the direction of `y`.
///
/// Raises `overflow` when a finite `x` steps to infinity and `underflow` when the
/// result is subnormal or zero.
#[inline]
pub fn nextafter<T: Float>(x: T, y: T) -> T {
    x.c_nextafter(y)
}

/// The value one unit further from zero than `x` (`_next(x, 1)` in `ieee754.cpp`).
#[inline]
fn next_away_from_zero<T: Float>(x: T) -> T {
    if x.is_nan() {
        return x;
    }
    // Zero of either sign steps to the smallest positive value. The C code means to
    // raise `underflow` here too, but compilers evaluate that part ahead of time.
    if x == T::ZERO {
        return T::from_raw_bits(1);
    }
    // Adding one to the magnitude steps through subnormals, binades and finally
    // to infinity.
    let next = T::from_raw_bits(x.raw_bits() + 1);
    if !next.is_finite() {
        fpstatus::raise_overflow();
    } else if next.abs() < T::MIN_POSITIVE {
        fpstatus::raise_underflow();
    }
    next
}

/// `np.spacing`: the signed distance from `x` to the adjacent value further from
/// zero (`npy_spacing`).
///
/// Infinities give NaN without raising anything; subnormal results raise
/// `underflow`.
#[inline]
pub fn spacing<T: Float>(x: T) -> T {
    if x.is_infinite() {
        return T::NAN;
    }
    next_away_from_zero(x) - x
}

/// `np.ldexp`: `x * 2**e`, rounded once.
#[inline]
pub fn ldexp<T: Float>(x: T, e: i32) -> T {
    let pow2 = |e: i32| T::from_raw_bits(((e + T::EXPONENT_BIAS) as u128) << T::SIGNIFICAND_BITS);
    let bias = T::EXPONENT_BIAS;
    let mut x = x;
    let mut e = e;
    // A power of two reaches from 1 - bias to bias. Larger steps are split; only
    // the last multiplication can round, because the scaling down leaves enough
    // bits above the subnormal range for a value that matters to stay exact.
    //
    // `opaque` keeps the compiler from trying the other steps too, whose overflow
    // and underflow would show.
    if e > bias {
        x = x.opaque() * pow2(bias);
        e -= bias;
        if e > bias {
            x = x.opaque() * pow2(bias);
            e = (e - bias).min(bias);
        }
    } else if e < 1 - bias {
        let down = 1 - bias + T::SIGNIFICAND_BITS as i32 + 1;
        x = x.opaque() * pow2(down);
        e -= down;
        if e < 1 - bias {
            x = x.opaque() * pow2(down);
            e = (e - down).max(1 - bias);
        }
    }
    x.opaque() * pow2(e)
}

/// `np.ldexp` for 64-bit exponents, which are saturated to `i32`.
///
/// That does not change results, as the exponent of a float has fewer bits.
#[inline]
pub fn ldexp_i64<T: Float>(x: T, e: i64) -> T {
    ldexp(x, e.clamp(i32::MIN as i64, i32::MAX as i64) as i32)
}

/// `np.frexp`: splits `x` into a mantissa in `[0.5, 1)` and a power of two.
///
/// Zeros, infinities and NaN are returned unchanged with exponent 0, like glibc. It adds
/// them to themselves, which reports signalling NaNs.
#[inline]
pub fn frexp<T: Float>(x: T) -> (T, i32) {
    let exp_mask = 2 * T::EXPONENT_BIAS + 1;
    let exponent = |x: T| (x.raw_bits() >> T::SIGNIFICAND_BITS) as i32 & exp_mask;
    let (mut x, mut e) = (x, exponent(x));
    let mut adjust = 0;
    if e == exp_mask || x == T::ZERO {
        return (x.opaque() + x, 0);
    }
    if e == 0 {
        // Subnormal: normalise by an exact multiplication. It would overflow for
        // large values, so `opaque` pins it to this branch.
        adjust = T::SIGNIFICAND_BITS as i32 + 1;
        x = x.opaque()
            * T::from_raw_bits(((adjust + T::EXPONENT_BIAS) as u128) << T::SIGNIFICAND_BITS);
        e = exponent(x);
    }
    let half_exponent = T::EXPONENT_BIAS - 1;
    let cleared = x.raw_bits() & !((exp_mask as u128) << T::SIGNIFICAND_BITS);
    let mantissa = cleared | (half_exponent as u128) << T::SIGNIFICAND_BITS;
    (T::from_raw_bits(mantissa), e - half_exponent - adjust)
}

/// `np.modf`: the fractional and the integral part, both with the sign of `x`.
#[inline]
pub fn modf<T: Float>(x: T) -> (T, T) {
    // `inf - inf` would raise `invalid`, and the compiler must not know that it is
    // not needed or it might compute it anyway.
    let finite = if x.is_infinite() { T::ZERO } else { x }.opaque();
    // Like in glibc, the product makes signalling NaNs quiet.
    let integral = finite.trunc() * T::ONE.opaque();
    let fraction = (finite - integral).copysign(x);
    (fraction, if x.is_infinite() { x } else { integral })
}

/// `log2(1 + x)` (`npy_log2_1p`).
#[inline]
pub fn log2_1p<T: Float>(x: T) -> T {
    T::from_f64(core::f64::consts::LOG2_E) * x.c_log1p()
}

/// `2**x - 1` (`npy_exp2_m1`).
#[inline]
pub fn exp2_m1<T: Float>(x: T) -> T {
    (T::LN_2 * x).c_expm1()
}

/// `np.logaddexp`: `log(exp(x) + exp(y))`.
///
/// Raises `invalid` for NaN arguments, and `underflow` when one argument
/// dominates by so much that the exponential of the difference underflows.
#[inline]
pub fn logaddexp<T: Float>(x: T, y: T) -> T {
    if x == y {
        // Handles infinities of the same sign without warnings.
        return x + T::LN_2;
    }
    let diff = x.opaque() - y;
    if signaling_gt(diff, T::ZERO) {
        x + (-diff).c_exp().c_log1p()
    } else if diff <= T::ZERO {
        y + diff.c_exp().c_log1p()
    } else {
        diff
    }
}

/// `np.logaddexp2`: `log2(2**x + 2**y)`. Raises flags like [`logaddexp`].
#[inline]
pub fn logaddexp2<T: Float>(x: T, y: T) -> T {
    if x == y {
        // Handles infinities of the same sign without warnings.
        return x + T::ONE;
    }
    let diff = x.opaque() - y;
    if signaling_gt(diff, T::ZERO) {
        x + log2_1p((-diff).c_exp2())
    } else if diff <= T::ZERO {
        y + log2_1p(diff.c_exp2())
    } else {
        diff
    }
}

/// `np.heaviside`: 0 for negative `x`, `h0` at zero, 1 for positive `x`.
#[inline]
pub fn heaviside<T: Float>(x: T, h0: T) -> T {
    // Looks at the sign bit because `x < 0` may raise `invalid` for NaN.
    if x.is_nan() {
        T::NAN
    } else if x == T::ZERO {
        h0
    } else if x.is_sign_negative() {
        T::ZERO
    } else {
        T::ONE
    }
}

/// `np.deg2rad` and `np.radians`.
#[inline]
pub fn deg2rad<T: Float>(x: T) -> T {
    x * (T::PI / T::from_f64(180.0))
}

/// `np.rad2deg` and `np.degrees`.
#[inline]
pub fn rad2deg<T: Float>(x: T) -> T {
    x * (T::from_f64(180.0) / T::PI)
}

/// `np.maximum`: the larger value, or NaN if either is NaN.
///
/// Equal values, such as zeros of opposite sign, give `b`.
#[inline]
pub fn maximum<T: Float>(a: T, b: T) -> T {
    if a.is_nan() || a > b { a } else { b }
}

/// `np.minimum`: the smaller value, or NaN if either is NaN.
///
/// Equal values, such as zeros of opposite sign, give `b`.
#[inline]
pub fn minimum<T: Float>(a: T, b: T) -> T {
    if a.is_nan() || a < b { a } else { b }
}

/// `np.fmax`: the larger value, ignoring a NaN if it is not a signalling one, as in glibc.
/// Equal values give `b`.
#[inline]
pub fn fmax<T: Float>(a: T, b: T) -> T {
    if is_signaling(a) || is_signaling(b) {
        T::NAN
    } else if b.is_nan() || a > b {
        a
    } else {
        b
    }
}

/// `np.fmin`: the smaller value, ignoring a NaN if it is not a signalling one, as in glibc.
/// Equal values give `b`.
#[inline]
pub fn fmin<T: Float>(a: T, b: T) -> T {
    if is_signaling(a) || is_signaling(b) {
        T::NAN
    } else if b.is_nan() || a < b {
        a
    } else {
        b
    }
}

#[inline]
fn is_signaling<T: Float>(x: T) -> bool {
    x.is_nan() && x.raw_bits() >> (T::SIGNIFICAND_BITS - 1) & 1 == 0
}

/// `np.clip` when at least one bound varies along the loop: `min` first, then
/// `max`, propagating NaN from any argument.
///
/// Equal values give the bound: `clip(-0.0, 0.0, 1.0)` is `0.0`. See
/// [`clip_const`] for the other half of the ufunc.
#[inline]
pub fn clip<T: Float>(x: T, min: T, max: T) -> T {
    minimum(maximum(x, min), max)
}

/// `np.clip` when both bounds are constant over the loop (strides of zero).
///
/// NumPy uses a different formula for this, by far the most common case. It
/// leaves values equal to a bound alone, so `clip_const(-0.0, 0.0, 1.0)` is
/// `-0.0`. If a bound is NaN every result is that NaN, `min` taking precedence.
#[inline]
pub fn clip_const<T: Float>(x: T, min: T, max: T) -> T {
    if min.is_nan() {
        return min;
    }
    if max.is_nan() {
        return max;
    }
    let x = if x < min { min } else { x };
    if x > max { max } else { x }
}

/// `np.sign`: -1, 0 or 1; NaN stays NaN and both zeros give `0.0`.
#[inline]
pub fn sign<T: Float>(x: T) -> T {
    if x > T::ZERO {
        T::ONE
    } else if x < T::ZERO {
        -T::ONE
    } else if x == T::ZERO {
        T::ZERO
    } else {
        x
    }
}

/// `np.negative`: flips the sign bit, also of zeros and NaN.
#[inline]
pub fn negative<T: Float>(x: T) -> T {
    -x
}

/// `np.absolute` and `np.fabs`: clears the sign bit.
#[inline]
pub fn absolute<T: Float>(x: T) -> T {
    x.abs()
}

/// `np.reciprocal`: `1 / x`.
#[inline]
pub fn reciprocal<T: Float>(x: T) -> T {
    T::ONE / x
}

/// `np.square`: `x * x`.
#[inline]
pub fn square<T: Float>(x: T) -> T {
    x * x
}

/// `np.isnan`.
#[inline]
pub fn isnan<T: Float>(x: T) -> bool {
    x.is_nan()
}

/// `np.isinf`.
#[inline]
pub fn isinf<T: Float>(x: T) -> bool {
    x.is_infinite()
}

/// `np.isfinite`.
#[inline]
pub fn isfinite<T: Float>(x: T) -> bool {
    x.is_finite()
}

/// `np.signbit`: true for negative values, `-0.0` and NaN with the sign bit set.
#[inline]
pub fn signbit<T: Float>(x: T) -> bool {
    x.is_sign_negative()
}

/// Truth value in the sense of `bool(x)`: anything but zero, including NaN.
#[inline]
pub fn is_nonzero<T: Float>(x: T) -> bool {
    x != T::ZERO
}

/// `np.logical_and`.
#[inline]
pub fn logical_and<T: Float>(a: T, b: T) -> bool {
    is_nonzero(a) & is_nonzero(b)
}

/// `np.logical_or`.
#[inline]
pub fn logical_or<T: Float>(a: T, b: T) -> bool {
    is_nonzero(a) | is_nonzero(b)
}

/// `np.logical_xor`.
#[inline]
pub fn logical_xor<T: Float>(a: T, b: T) -> bool {
    is_nonzero(a) ^ is_nonzero(b)
}

/// `np.logical_not`.
#[inline]
pub fn logical_not<T: Float>(x: T) -> bool {
    !is_nonzero(x)
}

/// `np.sqrt`. Raises `invalid` for negative arguments, but not for `-0.0`.
#[inline]
pub fn sqrt<T: Float>(x: T) -> T {
    x.sqrt()
}

// Some x86 implementations of the rounding intrinsics return NaNs
// unchanged. NumPy quiets signalling NaNs and reports invalid. As in
// frexp, pin the addition to the NaN branch so even the largest finite
// input can never set overflow. Long double uses the system functions.
#[inline]
fn rounded<T: Float>(x: T, op: impl FnOnce(T) -> T) -> T {
    if cfg!(target_arch = "x86_64") && size_of::<T>() <= 8 && x.is_nan() {
        x.opaque() + x
    } else {
        op(x)
    }
}

/// `np.rint`: rounds to the nearest integer, ties to even.
#[inline]
pub fn rint<T: Float>(x: T) -> T {
    rounded(x, T::rint)
}

/// `np.floor`.
#[inline]
pub fn floor<T: Float>(x: T) -> T {
    rounded(x, T::floor)
}

/// `np.ceil`.
#[inline]
pub fn ceil<T: Float>(x: T) -> T {
    rounded(x, T::ceil)
}

/// `np.trunc`.
#[inline]
pub fn trunc<T: Float>(x: T) -> T {
    rounded(x, T::trunc)
}

macro_rules! libm_functions {
    ($($(#[$doc:meta])* $name:ident => $method:ident;)*) => {$(
        $(#[$doc])*
        #[inline]
        pub fn $name<T: Float>(x: T) -> T {
            x.$method()
        }
    )*};
}

libm_functions! {
    /// `np.sin`, from the C library. Arrays should use [`crate::simd::sin_f32`],
    /// whose results differ from this in the last place.
    sin => c_sin;
    /// `np.cos`, from the C library. See the note on [`sin`].
    cos => c_cos;
    /// `np.tan`, from the C library.
    tan => c_tan;
    /// `np.arcsin`, from the C library.
    arcsin => c_asin;
    /// `np.arccos`, from the C library.
    arccos => c_acos;
    /// `np.arctan`, from the C library.
    arctan => c_atan;
    /// `np.sinh`, from the C library.
    sinh => c_sinh;
    /// `np.cosh`, from the C library.
    cosh => c_cosh;
    /// `np.tanh`, from the C library. Arrays should use [`crate::simd`].
    tanh => c_tanh;
    /// `np.arcsinh`, from the C library.
    arcsinh => c_asinh;
    /// `np.arccosh`, from the C library.
    arccosh => c_acosh;
    /// `np.arctanh`, from the C library.
    arctanh => c_atanh;
    /// `np.exp`, from the C library. Arrays should use [`crate::simd`].
    exp => c_exp;
    /// `np.exp2`, from the C library.
    exp2 => c_exp2;
    /// `np.expm1`, from the C library.
    expm1 => c_expm1;
    /// `np.log`, from the C library. Arrays should use [`crate::simd`].
    log => c_log;
    /// `np.log2`, from the C library.
    log2 => c_log2;
    /// `np.log10`, from the C library.
    log10 => c_log10;
    /// `np.log1p`, from the C library.
    log1p => c_log1p;
    /// `np.cbrt`, from the C library.
    cbrt => c_cbrt;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fpstatus::FpFlags;

    fn assert_same(result: &[f64], expected: &[f64]) {
        let bits = |x: &[f64]| {
            x.iter()
                .map(|x| x.to_bits() << x.is_nan() as u32)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            bits(result),
            bits(expected),
            "{result:?} instead of {expected:?}"
        );
    }

    /// `np.power(x, exponent)` with a scalar exponent.
    #[test]
    fn constant_exponents() {
        const INF: f64 = f64::INFINITY;
        const NAN: f64 = f64::NAN;
        let x = [-INF, -8.0, -0.0, 0.0, 4.0, INF, NAN];
        for (exponent, kernel, expected, flags) in [
            (
                -1.0,
                PowerKernel::Reciprocal,
                [-0.0, -0.125, -INF, INF, 0.25, 0.0, NAN],
                FpFlags::DIVIDE_BY_ZERO,
            ),
            (0.0, PowerKernel::OnesLike, [1.0; 7], FpFlags::NONE),
            (-0.0, PowerKernel::OnesLike, [1.0; 7], FpFlags::NONE),
            (
                0.5,
                PowerKernel::Sqrt,
                [NAN, NAN, -0.0, 0.0, 2.0, INF, NAN],
                FpFlags::INVALID,
            ),
            (1.0, PowerKernel::Positive, x, FpFlags::NONE),
            (
                2.0,
                PowerKernel::Square,
                [INF, 64.0, 0.0, 0.0, 16.0, INF, NAN],
                FpFlags::NONE,
            ),
            (
                3.0,
                PowerKernel::Pow,
                [-INF, -512.0, -0.0, 0.0, 64.0, INF, NAN],
                FpFlags::NONE,
            ),
        ] {
            assert_eq!(PowerKernel::for_exponent(exponent), kernel);
            let (powers, raised) = fpstatus::capture(|| x.map(|x| kernel.apply(x, exponent)));
            assert_same(&powers, &expected);
            assert_eq!(raised, flags, "exponent {exponent}");
        }
        assert_eq!(PowerKernel::for_exponent(NAN), PowerKernel::Pow);
    }

    #[test]
    fn signalling_nan() {
        const NAN: f64 = f64::NAN;
        let signalling = f64::from_bits(0x7ff4 << 48);
        assert_same(&[fmax(NAN, 1.0), fmin(1.0, NAN)], &[1.0; 2]);
        assert_same(&[fmax(signalling, 1.0), fmin(1.0, signalling)], &[NAN; 2]);
        for (x, flags) in [(NAN, FpFlags::NONE), (signalling, FpFlags::INVALID)] {
            let ((mantissa, exponent), raised) = fpstatus::capture(|| frexp(x));
            assert_eq!((mantissa.is_nan(), exponent, raised), (true, 0, flags));
        }
    }

    #[test]
    fn rounding_signals_and_quiets_nan() {
        for round in [rint::<f64>, floor, ceil, trunc] {
            let snan = f64::from_bits(0xfff0_0000_0000_0123);
            let qnan = f64::from_bits(0xfff8_0000_0000_0123);
            for (x, expected, flags) in [
                (snan, qnan, FpFlags::INVALID),
                (qnan, qnan, FpFlags::NONE),
                (f64::MAX, f64::MAX, FpFlags::NONE),
                (-0.0, -0.0, FpFlags::NONE),
            ] {
                let (actual, raised) = fpstatus::capture(|| round(x));
                assert_eq!((actual.to_bits(), raised), (expected.to_bits(), flags));
            }
        }
    }

    /// `np.clip(x, min, max)` treats zeros differently if the bounds are scalars.
    #[test]
    fn constant_bounds() {
        let x = [-0.0, 0.0, -1.0, 2.0, 1.0, f64::NAN];
        assert_same(
            &x.map(|x| clip_const(x, 0.0, 1.0)),
            &[-0.0, 0.0, 0.0, 1.0, 1.0, f64::NAN],
        );
        assert_same(
            &x.map(|x| clip(x, 0.0, 1.0)),
            &[0.0, 0.0, 0.0, 1.0, 1.0, f64::NAN],
        );
        assert_same(&x.map(|x| clip_const(x, f64::NAN, 1.0)), &[f64::NAN; 6]);
        assert_same(&x.map(|x| clip_const(x, 0.0, f64::NAN)), &[f64::NAN; 6]);
        // The upper bound wins.
        assert_same(
            &[clip_const(0.0, 3.0, 1.0), clip_const(5.0, 3.0, 1.0)],
            &[1.0, 1.0],
        );
    }
}

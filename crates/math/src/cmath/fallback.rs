//! NumPy's own versions of the complex functions of C99, for platforms whose C library does
//! not have them (`npymath/npy_math_complex.c.src`).
//!
//! NumPy took the hyperbolic functions, `csqrt` and the inverse functions from the msun library of
//! FreeBSD, and the algorithm of `clog` from CPython.
//!
//! Results and errors are those of the C code compiled for x86-64, including what is odd about them;
//! comments point it out. The inexact flag, which NumPy never reports, is not raised on purpose
//! as it is there.

// The digits of the constants are those of the original.
#![allow(clippy::excessive_precision)]

use num_complex::Complex;

use super::arith::{divide_both, multiply_both};
use crate::fpe::{self, FpFlags, guarded};
use crate::real::Float;

pub use super::inverse::{cacos, cacosh, casin, casinh, catan, catanh};

/// A constant that is given separately for both precisions.
#[inline(always)]
pub(super) fn constant<F: Float>(single: f32, double: f64) -> F {
    if F::MANT_DIG == f32::MANT_DIG { F::from(single) } else { F::from_f64(double) }
}

/// `x > y` as C compares: INVALID if `x` is NaN. Rust's operators raise nothing.
#[inline]
pub(super) fn greater<F: Float>(x: F, y: F) -> bool {
    if F::isnan(x) {
        fpe::raise(FpFlags::INVALID);
    }
    x > y
}

/// `y - y` for a number that is not finite: NaN, and INVALID for infinities.
///
/// The sign of the NaN, which decides about the sign of some zeros, is left to the CPU.
#[inline]
fn difference<F: Float>(y: F) -> F {
    if F::isinf(y) {
        fpe::raise(FpFlags::INVALID);
    }
    guarded(y) - y
}

/// From here on [`scaled_exp`] takes the place of `exp`, which overflows.
///
/// It does so a little earlier in double precision, from 709.78 on: between the two numbers
/// the functions return infinities although the result might be finite. So it is in NumPy.
#[inline(always)]
fn scaled_exp_lower<F: Float>() -> F {
    constant(88.722839, 710.47586007394386)
}

/// From here on a product with a number that is not 0 overflows as well.
#[inline(always)]
fn scaled_exp_upper<F: Float>() -> F {
    constant(192.69492, 1454.9159319953251)
}

/// `exp(x + iy) * 2**exp` for an `x` between the two limits.
fn scaled_exp<F: Float>(x: F, y: F, exp: i32) -> Complex<F> {
    let k = if F::MANT_DIG == f32::MANT_DIG { 235 } else { 1799 };
    let (mantissa, e) = F::c_exp(x - F::from(k as f32) * F::LN_2).c_frexp();
    let (cos, cos_exp) = F::c_cos(y).c_frexp();
    let (sin, sin_exp) = F::c_sin(y).c_frexp();
    let exp = exp + e + k;
    let (re, im) = multiply_both((mantissa, mantissa), (cos, sin));
    Complex::new(re.c_ldexp(exp + cos_exp), im.c_ldexp(exp + sin_exp))
}

/// `(factor * cos(y), factor * sin(y))`.
#[inline]
fn polar<F: Float>(factor: F, y: F) -> Complex<F> {
    let (cos, sin) = (F::c_cos(y), F::c_sin(y));
    let (re, im) = multiply_both((factor, factor), (cos, sin));
    Complex::new(re, im)
}

/// `e**z`.
pub fn cexp<F: Float>(z: Complex<F>) -> Complex<F> {
    let zero = F::from(0.0);
    let (x, y) = (z.re, z.im);
    if F::isfinite(x) {
        if x >= scaled_exp_lower() && x <= scaled_exp_upper() {
            return scaled_exp(x, y, 0);
        }
        // For an infinite angle sine and cosine raise INVALID.
        return polar(F::c_exp(x), y);
    }
    if F::isnan(x) {
        return if y == zero { z } else { Complex::new(F::NAN, F::NAN) };
    }
    if x > zero {
        if y == zero {
            z
        } else if F::isfinite(y) {
            polar(x, y)
        } else {
            // Unlike in most functions also for NaN.
            fpe::raise(FpFlags::INVALID);
            Complex::new(x, F::NAN)
        }
    } else if F::isfinite(y) {
        polar(zero, y)
    } else {
        Complex::new(zero, zero)
    }
}

/// Natural logarithm.
pub fn clog<F: Float>(z: Complex<F>) -> Complex<F> {
    let (zero, one, two) = (F::from(0.0), F::from(1.0), F::from(2.0));
    let (ax, ay) = (z.re.fabs(), z.im.fabs());
    let large = F::MAX / F::from(4.0);
    let re = if greater(ax, large) || greater(ay, large) {
        // The magnitude might overflow.
        F::c_log(F::c_hypot(ax / two, ay / two)) + F::LN_2
    } else if ax < F::MIN_POSITIVE && ay < F::MIN_POSITIVE {
        if ax > zero || ay > zero {
            // A subnormal magnitude would be inaccurate.
            let magnitude = F::c_hypot(ax.c_ldexp(F::MANT_DIG), ay.c_ldexp(F::MANT_DIG));
            F::c_log(magnitude) - F::from(F::MANT_DIG as f32) * F::LN_2
        } else {
            fpe::raise(FpFlags::DIVIDE);
            -F::INFINITY
        }
    } else {
        let h = F::c_hypot(ax, ay);
        // The limits are double precision numbers for both types.
        if 0.71 <= h.to_f64() && h.to_f64() <= 1.73 {
            // The logarithm of a rounded number close to 1 is inaccurate.
            let (larger, smaller) = if ax > ay { (ax, ay) } else { (ay, ax) };
            let smaller = guarded(smaller);
            F::c_log1p((larger - one) * (larger + one) + smaller * smaller) / two
        } else {
            F::c_log(h)
        }
    };
    Complex::new(re, F::c_atan2(z.im, z.re))
}

/// Square root in the right half plane.
///
/// For numbers so large that their magnitude might overflow the imaginary part of the result is
/// half of what it should be. So it is in NumPy.
pub fn csqrt<F: Float>(z: Complex<F>) -> Complex<F> {
    let (zero, half, two) = (F::from(0.0), F::from(0.5), F::from(2.0));
    let (mut x, mut y) = (z.re, z.im);
    if x == zero && y == zero {
        return Complex::new(zero, y);
    }
    if F::isinf(y) {
        return Complex::new(F::INFINITY, y);
    }
    if F::isnan(x) {
        if !F::isnan(y) {
            fpe::raise(FpFlags::INVALID);
        }
        return Complex::new(F::NAN, F::NAN);
    }
    if F::isinf(x) {
        let other = if F::isnan(y) { F::NAN } else { zero };
        return if x < zero {
            Complex::new(other.fabs(), F::copysign(x, y))
        } else {
            Complex::new(x, F::copysign(other, y))
        };
    }

    // From here on `|z| + |z.re|` might overflow.
    let threshold =
        F::MAX / (F::from(1.0) + constant(std::f32::consts::SQRT_2, std::f64::consts::SQRT_2));
    let scaled = if x.fabs() >= threshold {
        true
    } else {
        if F::isnan(y) {
            // C compares it by order.
            fpe::raise(FpFlags::INVALID);
        }
        y.fabs() >= threshold
    };
    if scaled {
        (x, y) = multiply_both((guarded(x), guarded(y)), (F::from(0.25), F::from(0.25)));
    }
    // Algorithm 312, Communications of the ACM 10 (1967).
    let t = ((x.fabs() + F::c_hypot(x, y)) * half).c_sqrt();
    let (re, im) =
        if x >= zero { (t, y / (two * t)) } else { (y.fabs() / (two * t), F::copysign(t, y)) };
    Complex::new(if scaled { guarded(re) * two } else { re }, im)
}

/// `a**b` for numbers other than 0, by way of the logarithm: what [`super::cpow`] uses in
/// general.
pub fn cpow<F: Float>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    cexp(super::multiply(clog(a), b))
}

/// [`super::cpow`] on a platform without the C function.
pub fn npy_cpow<F: Float>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    super::power(a, b, cpow)
}

/// Cosine.
pub fn ccos<F: Float>(z: Complex<F>) -> Complex<F> {
    ccosh(Complex::new(-z.im, z.re))
}

/// Sine.
pub fn csin<F: Float>(z: Complex<F>) -> Complex<F> {
    let w = csinh(Complex::new(-z.im, z.re));
    Complex::new(w.im, -w.re)
}

/// Tangent.
pub fn ctan<F: Float>(z: Complex<F>) -> Complex<F> {
    let w = ctanh(Complex::new(-z.im, z.re));
    Complex::new(w.im, -w.re)
}

/// From here on both `cosh(x)` and `sinh(x)` are `exp(|x|) / 2`.
#[inline(always)]
fn hyperbolic_big<F: Float>() -> F {
    constant(9.0, 22.0)
}

/// Half of the first power of two that overflows.
#[inline(always)]
fn hyperbolic_huge<F: Float>() -> F {
    constant(1.70141183e+38, 8.9884656743115795e+307)
}

/// Hyperbolic cosine.
pub fn ccosh<F: Float>(z: Complex<F>) -> Complex<F> {
    let (zero, one, half) = (F::from(0.0), F::from(1.0), F::from(0.5));
    let (x, y) = (z.re, z.im);
    if F::isfinite(x) && F::isfinite(y) {
        if y == zero {
            return Complex::new(F::c_cosh(x), x * y);
        }
        let ax = x.fabs();
        let (factors, angle);
        if ax < hyperbolic_big() {
            factors = (F::c_cosh(x), F::c_sinh(x));
            angle = (F::c_cos(y), F::c_sin(y));
        } else if ax < scaled_exp_lower() {
            let h = F::c_exp(ax) * half;
            factors = (h, F::copysign(h, x));
            angle = (F::c_cos(y), F::c_sin(y));
        } else if ax < scaled_exp_upper() {
            let w = scaled_exp(ax, y, -1);
            return Complex::new(w.re, w.im * F::copysign(one, x));
        } else {
            // Overflows.
            let h = hyperbolic_huge::<F>() * x;
            factors = (h * h, h);
            angle = (F::c_cos(y), F::c_sin(y));
        }
        let (re, im) = multiply_both(factors, angle);
        return Complex::new(re, im);
    }
    if F::isfinite(x) {
        let nan = difference(y);
        let im = x * nan;
        return Complex::new(nan, if x == zero { F::copysign(zero, im) } else { im });
    }
    if y == zero {
        return Complex::new(x * x, F::copysign(zero, x) * y);
    }
    if F::isinf(x) {
        if !F::isfinite(y) {
            return Complex::new(F::INFINITY, x * difference(y));
        }
        let (re, im) = multiply_both((F::INFINITY, x), (F::c_cos(y), F::c_sin(y)));
        return Complex::new(re, im);
    }
    if F::isinf(y) {
        fpe::raise(FpFlags::INVALID);
    }
    Complex::new(F::NAN, F::NAN)
}

/// Hyperbolic sine.
pub fn csinh<F: Float>(z: Complex<F>) -> Complex<F> {
    let (zero, one, half) = (F::from(0.0), F::from(1.0), F::from(0.5));
    let (x, y) = (z.re, z.im);
    if F::isfinite(x) && F::isfinite(y) {
        if y == zero {
            return Complex::new(F::c_sinh(x), y);
        }
        let ax = x.fabs();
        let (factors, angle);
        if ax < hyperbolic_big() {
            factors = (F::c_sinh(x), F::c_cosh(x));
            angle = (F::c_cos(y), F::c_sin(y));
        } else if ax < scaled_exp_lower() {
            let h = F::c_exp(ax) * half;
            factors = (F::copysign(h, x), h);
            angle = (F::c_cos(y), F::c_sin(y));
        } else if x < scaled_exp_upper() {
            // Also for negative numbers of any size: the exponential in there overflows.
            let w = scaled_exp(ax, y, -1);
            return Complex::new(w.re * F::copysign(one, x), w.im);
        } else {
            // Overflows.
            let h = hyperbolic_huge::<F>() * x;
            factors = (h, h * h);
            angle = (F::c_cos(y), F::c_sin(y));
        }
        let (re, im) = multiply_both(factors, angle);
        return Complex::new(re, im);
    }
    if F::isfinite(x) {
        let nan = difference(y);
        let im = x * nan;
        return if x == zero {
            Complex::new(F::copysign(zero, im), nan)
        } else {
            Complex::new(nan, im)
        };
    }
    if y == zero {
        return z;
    }
    if F::isinf(x) {
        if !F::isfinite(y) {
            return Complex::new(F::INFINITY, x * difference(y));
        }
        let (re, im) = multiply_both((x, F::INFINITY), (F::c_cos(y), F::c_sin(y)));
        return Complex::new(re, im);
    }
    if F::isinf(y) {
        fpe::raise(FpFlags::INVALID);
    }
    Complex::new(F::NAN, F::NAN)
}

/// Hyperbolic tangent, by the algorithm of W. Kahan, "Branch Cuts for Complex Elementary
/// Functions" (1987).
pub fn ctanh<F: Float>(z: Complex<F>) -> Complex<F> {
    let (zero, one) = (F::from(0.0), F::from(1.0));
    let (x, y) = (z.re, z.im);
    if F::isnan(x) {
        return Complex::new(x, if y == zero { y } else { F::NAN });
    }
    if F::isinf(x) {
        let sign = if F::isinf(y) { y } else { F::c_sin(y) * F::c_cos(y) };
        return Complex::new(F::copysign(one, x), F::copysign(zero, sign));
    }
    if !F::isfinite(y) {
        let nan = difference(y);
        return Complex::new(nan, nan);
    }
    if x.fabs() >= constant(11.0, 22.0) {
        // Here `sinh(x)**2` is `exp(2 * |x|) / 4`, which might overflow.
        let e = F::c_exp(-x.fabs());
        let im = F::from(4.0) * F::c_sin(y) * F::c_cos(y) * e * e;
        return Complex::new(F::copysign(one, x), im);
    }
    let tan = F::c_tan(y);
    let beta = one + tan * tan;
    let sinh = F::c_sinh(x);
    let cosh = (one + sinh * sinh).c_sqrt();
    let denominator = one + beta * sinh * sinh;
    let (re, im) = divide_both(beta * cosh * sinh, tan, denominator);
    Complex::new(re, im)
}

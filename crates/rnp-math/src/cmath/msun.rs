//! C99 complex functions that do not depend on the platform's C library.
//!
//! Ported from `npymath/npy_math_complex.c.src`, where NumPy keeps them for
//! platforms whose own versions are missing or known to be bad (MSVC, musl,
//! Cygwin). Most of the code there comes from FreeBSD's msun; `clog` is CPython's.
//!
//! On Linux with glibc and on macOS neither NumPy nor [`crate::cmath`] uses these.
//! Results differ from glibc's in the last few places, and near `|z| = 1` the
//! logarithm is considerably less accurate. Both agree on every special value: where
//! C99 Annex G leaves a sign open, and in the few cases where NumPy's versions are
//! wrong or have since been changed by msun and the C standard, these do what glibc
//! does. The comments mark such places.
//!
//! msun's license requires this notice:
//!
//! ```text
//! Copyright (c) 2007, 2011 David Schultz <das@FreeBSD.ORG>
//! Copyright (c) 2012 Stephen Montgomery-Smith <stephen@FreeBSD.ORG>
//! All rights reserved.
//!
//! Redistribution and use in source and binary forms, with or without
//! modification, are permitted provided that the following conditions
//! are met:
//! 1. Redistributions of source code must retain the above copyright
//!    notice, this list of conditions and the following disclaimer.
//! 2. Redistributions in binary form must reproduce the above copyright
//!    notice, this list of conditions and the following disclaimer in the
//!    documentation and/or other materials provided with the distribution.
//!
//! THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
//! ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
//! IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
//! ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
//! FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
//! DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
//! OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
//! HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
//! LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
//! OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
//! SUCH DAMAGE.
//! ```

// `x - x` turns infinity into NaN and raises `invalid`, and leaves NaN alone.
#![allow(clippy::eq_op)]

use super::{multiply, products, scale};
use crate::complex::Complex;
use crate::float::Float;
use crate::real::{frexp, ldexp};

/// Precision dependent constants of the algorithms below.
pub trait MsunFloat: Float {
    /// `log(MAX)`: from here on `exp(x)` needs scaling.
    const SCALED_CEXP_LOWER: Self;
    /// `log(2) + log(MAX) - log(smallest subnormal)`: from here on even scaling
    /// cannot save the result.
    const SCALED_CEXP_UPPER: Self;
    /// The multiple of `log(2)` that is subtracted from the argument to scale the result.
    const SCALED_CEXP_K: i32;
    /// From here on `cosh(x)` is `exp(|x|) / 2` to within rounding.
    const COSH_BIG: Self;
    /// A quarter of two to the power of the largest exponent plus one.
    const COSH_HUGE: Self;
    /// From here on `tanh(x)` is 1 to within rounding.
    const TANH_HUGE: Self;
    /// `4 * sqrt(MIN_POSITIVE)`, rounded up.
    const FOUR_SQRT_MIN: Self;
    /// `sqrt(MAX) / 4`, rounded down.
    const QUARTER_SQRT_MAX: Self;
    /// `sqrt(MIN_POSITIVE)`, rounded up.
    const SQRT_MIN: Self;
    /// `sqrt(6 * EPSILON)`.
    const SQRT_6_EPSILON: Self;
    /// `sqrt(3 * EPSILON)`.
    const SQRT_3_EPSILON: Self;
    /// `pi / 2 - PIO2_HI`, where `PIO2_HI` is `pi / 2` rounded.
    const PIO2_LO: Self;
}

impl MsunFloat for f32 {
    const SCALED_CEXP_LOWER: f32 = 88.722839;
    const SCALED_CEXP_UPPER: f32 = 192.69492;
    const SCALED_CEXP_K: i32 = 235;
    const COSH_BIG: f32 = 9.0;
    const COSH_HUGE: f32 = 1.70141183e+38;
    const TANH_HUGE: f32 = 11.0;
    const FOUR_SQRT_MIN: f32 = 4.3368086899420177e-19;
    const QUARTER_SQRT_MAX: f32 = 4.611685743549481e+18;
    const SQRT_MIN: f32 = 1.0842021724855044e-19;
    const SQRT_6_EPSILON: f32 = 8.4572793338e-4;
    const SQRT_3_EPSILON: f32 = 5.9801995673e-4;
    const PIO2_LO: f32 = 7.5497899549e-9;
}

impl MsunFloat for f64 {
    const SCALED_CEXP_LOWER: f64 = 710.47586007394386;
    const SCALED_CEXP_UPPER: f64 = 1454.9159319953251;
    const SCALED_CEXP_K: i32 = 1799;
    const COSH_BIG: f64 = 22.0;
    const COSH_HUGE: f64 = 8.9884656743115795e+307;
    const TANH_HUGE: f64 = 22.0;
    const FOUR_SQRT_MIN: f64 = 5.9666725849601654e-154;
    const QUARTER_SQRT_MAX: f64 = 3.3519519824856489e+153;
    const SQRT_MIN: f64 = 1.4916681462400413e-154;
    const SQRT_6_EPSILON: f64 = 3.65002414998885671e-08;
    const SQRT_3_EPSILON: f64 = 2.5809568279517849e-8;
    const PIO2_LO: f64 = 6.1232339957367659e-17;
}

#[inline]
fn pi_2<T: MsunFloat>() -> T {
    T::PI * T::HALF
}

#[inline]
fn four<T: MsunFloat>() -> T {
    T::TWO * T::TWO
}

/// `exp(x + iy) * 2**expt` for `x` in the range where `exp(x)` overflows but the
/// result need not.
///
/// Based on the technique of FreeBSD's `__frexp_exp` and `__ldexp_cexp` by David
/// Schultz.
fn scaled_cexp<T: MsunFloat>(x: T, y: T, expt: i32) -> Complex<T> {
    let k = T::SCALED_CEXP_K;
    let kln2 = T::from_i64(k as i64) * T::LN_2;
    let (mant, ex) = frexp((x - kln2).c_exp());
    let (mant_cos, ex_cos) = frexp(y.c_cos());
    let (mant_sin, ex_sin) = frexp(y.c_sin());
    let expt = expt + ex + k;
    let w = products((mant, mant_cos), (mant, mant_sin));
    let re = ldexp(w.re, expt + ex_cos).opaque();
    Complex::new(re, ldexp(w.im, expt + ex_sin))
}

/// `r * (cos(y) + i sin(y))`.
#[inline]
fn polar<T: MsunFloat>(r: T, y: T) -> Complex<T> {
    products((r, y.c_cos()), (r, y.c_sin()))
}

/// `exp(z)`.
pub fn cexp<T: MsunFloat>(z: Complex<T>) -> Complex<T> {
    let (r, i) = (z.re, z.im);
    if r.is_finite() {
        if i == T::ZERO {
            // As in msun. NumPy leaves it out and gets inf + NaN i on overflow.
            return Complex::new(r.c_exp(), i);
        }
        if !i.is_finite() {
            // Raises `invalid` for infinity.
            let _ = (i - i).opaque();
            return Complex::new(T::NAN, T::NAN.copysign(i));
        }
        if r >= T::SCALED_CEXP_LOWER && r <= T::SCALED_CEXP_UPPER {
            return scaled_cexp(r, i, 0);
        }
        polar(r.c_exp(), i)
    } else if r.is_nan() {
        if i == T::ZERO {
            z
        } else {
            Complex::new(r, T::NAN.copysign(i))
        }
    } else if r > T::ZERO {
        if i == T::ZERO {
            z
        } else if i.is_finite() {
            polar(r, i)
        } else {
            // +inf and an infinity, which raises `invalid`, or NaN, which does not.
            let _ = (i - i).opaque();
            Complex::new(r, T::NAN)
        }
    } else if i.is_finite() {
        polar(r.c_exp(), i)
    } else {
        // -inf and an infinity or NaN. The signs are unspecified.
        Complex::new(T::ZERO, T::ZERO.copysign(i))
    }
}

/// `log(z)`: the principal value, with the branch cut along the negative real axis.
///
/// The usual formula for the real part is `log(hypot(re, im))`. It needs care when
/// the magnitude is subnormal, exceeds the largest finite value, or is close to 1.
pub fn clog<T: MsunFloat>(z: Complex<T>) -> Complex<T> {
    let (ax, ay) = (z.re.abs(), z.im.abs());
    let quarter_max = T::MAX / four();
    let digits = T::MANTISSA_DIGITS as i32;
    let re = if ax > quarter_max || ay > quarter_max {
        let half = scale(Complex::new(ax, ay), T::HALF);
        half.re.c_hypot(half.im).c_log() + T::LN_2
    } else if ax < T::MIN_POSITIVE && ay < T::MIN_POSITIVE {
        if ax > T::ZERO || ay > T::ZERO {
            // hypot(ax, ay) would be subnormal.
            let ax = ldexp(ax, digits).opaque();
            ax.c_hypot(ldexp(ay, digits)).c_log() - T::from_i64(digits as i64) * T::LN_2
        } else {
            // log(0) is -inf and raises `divide by zero`.
            (-T::ONE / z.re.opaque()).opaque().copysign(-T::ONE)
        }
    } else {
        let h = ax.c_hypot(ay);
        if T::from_f64(0.71) <= h && h <= T::from_f64(1.73) {
            let (larger, smaller) = if ax > ay { (ax, ay) } else { (ay, ax) };
            ((larger - T::ONE) * (larger + T::ONE) + smaller * smaller).c_log1p() / T::TWO
        } else {
            h.c_log()
        }
    };
    Complex::new(re, z.im.c_atan2(z.re))
}

/// `sqrt(z)`: the root with a non-negative real part.
pub fn csqrt<T: MsunFloat>(z: Complex<T>) -> Complex<T> {
    let (mut a, mut b) = (z.re, z.im);
    if a == T::ZERO && b == T::ZERO {
        return Complex::new(T::ZERO, b);
    }
    if b.is_infinite() {
        return Complex::new(T::INFINITY, b);
    }
    if a.is_nan() {
        // C99 makes `invalid` optional here. msun raises it if b is a number, glibc
        // does not.
        return Complex::new(a, a);
    }
    if a.is_infinite() {
        // csqrt(inf + NaN i)  = inf +  NaN i
        // csqrt(inf + y i)    = inf +  0 i
        // csqrt(-inf + NaN i) = NaN +- inf i
        // csqrt(-inf + y i)   = 0   +  inf i
        return if a.is_sign_negative() {
            Complex::new((b - b).abs(), a.copysign(b))
        } else {
            Complex::new(a, (b - b).copysign(b))
        };
    }
    // The remaining special case, b is NaN, is handled by the normal path.

    // Components >= MAX / (1 + sqrt(2)) could overflow.
    let threshold = T::MAX / (T::ONE + T::from_f64(core::f64::consts::SQRT_2));
    let exponent = if a.abs() >= threshold || b.abs() >= threshold {
        -2
    } else if a.abs() < T::MIN_POSITIVE && b.abs() < T::MIN_POSITIVE {
        // Half of the smallest subnormal is zero. msun scales up as well, but NumPy's
        // version predates that and returns inf i for the square root of 5e-324 i.
        2 * (T::MANTISSA_DIGITS as i32 / 2 + 1)
    } else {
        0
    };
    if exponent != 0 {
        a = ldexp(a, exponent).opaque();
        b = ldexp(b, exponent);
    }

    // Algorithm 312, CACM vol 10, Oct 1967. In the other case, t may be zero: the compiler
    // must not divide by it ahead of time.
    let mut result = if a >= T::ZERO {
        let t = ((a + a.c_hypot(b)) * T::HALF).sqrt();
        Complex::new(t, b.opaque() / (T::TWO * t))
    } else {
        let t = ((-a + a.c_hypot(b)) * T::HALF).sqrt();
        Complex::new(b.abs().opaque() / (T::TWO * t), t.copysign(b))
    };
    if exponent != 0 {
        // NumPy forgets the imaginary part here, msun does not.
        result = scale(result, ldexp(T::ONE, -exponent / 2));
    }
    result
}

/// NumPy's complex power with the Rust replacement for the system
/// `cpow`, including NumPy's handling of zero and integer powers.
#[inline]
pub fn power<T: MsunFloat>(z: Complex<T>, w: Complex<T>) -> Complex<T> {
    super::power_with(z, w, cpow)
}

/// `z ** w` as `exp(w * log(z))`.
pub fn cpow<T: MsunFloat>(z: Complex<T>, w: Complex<T>) -> Complex<T> {
    // NumPy multiplies with the textbook formula here. C compilers follow Annex G when
    // they build the platform's own cpow.
    cexp(multiply_c99(clog(z), w))
}

/// Multiplication as specified by C99 Annex G: infinite factors give an infinite
/// product even if the textbook formula says NaN. The algorithm is that of the example
/// in section G.5.1.
fn multiply_c99<T: Float>(z: Complex<T>, w: Complex<T>) -> Complex<T> {
    let product = multiply(z, w);
    if !(product.re.is_nan() && product.im.is_nan()) {
        return product;
    }
    let (mut a, mut b, mut c, mut d) = (z.re, z.im, w.re, w.im);
    // Replaces infinities by 1 and everything else by 0.
    let unit = |x: T| if x.is_infinite() { T::ONE } else { T::ZERO }.copysign(x);
    let without_nan = |x: T| if x.is_nan() { T::ZERO.copysign(x) } else { x };
    let mut recalculate = false;
    if a.is_infinite() || b.is_infinite() {
        (a, b, c, d) = (unit(a), unit(b), without_nan(c), without_nan(d));
        recalculate = true;
    }
    if c.is_infinite() || d.is_infinite() {
        (a, b, c, d) = (without_nan(a), without_nan(b), unit(c), unit(d));
        recalculate = true;
    }
    if !recalculate && [a * c, b * d, a * d, b * c].iter().any(|x| x.is_infinite()) {
        // Recover infinities from overflow.
        (a, b, c, d) = (
            without_nan(a),
            without_nan(b),
            without_nan(c),
            without_nan(d),
        );
        recalculate = true;
    }
    if recalculate {
        scale(
            multiply(Complex::new(a, b), Complex::new(c, d)),
            T::INFINITY,
        )
    } else {
        product
    }
}

/// `cos(z) = cosh(iz)`.
pub fn ccos<T: MsunFloat>(z: Complex<T>) -> Complex<T> {
    ccosh(Complex::new(-z.im, z.re))
}

/// `sin(z) = -i sinh(iz)`.
pub fn csin<T: MsunFloat>(z: Complex<T>) -> Complex<T> {
    let w = csinh(Complex::new(-z.im, z.re));
    if z.im.is_infinite() && !z.re.is_finite() {
        // The sign is unspecified. Prefer a positive infinity in sin as in sinh.
        return Complex::new(w.im, w.re.abs());
    }
    Complex::new(w.im, -w.re)
}

/// `tan(z) = -i tanh(iz)`.
pub fn ctan<T: MsunFloat>(z: Complex<T>) -> Complex<T> {
    let w = ctanh(Complex::new(-z.im, z.re));
    Complex::new(w.im, -w.re)
}

/// `cosh(x + iy) = cosh(x) cos(y) + i sinh(x) sin(y)`.
///
/// The exceptional values follow C99 Annex G.
pub fn ccosh<T: MsunFloat>(z: Complex<T>) -> Complex<T> {
    let (x, y) = (z.re, z.im);
    let (x_finite, y_finite) = (x.is_finite(), y.is_finite());

    if x_finite && y_finite {
        if y == T::ZERO {
            return Complex::new(x.c_cosh(), x * y);
        }
        let abs_x = x.abs();
        if abs_x < T::COSH_BIG {
            return products((x.c_cosh(), y.c_cos()), (x.c_sinh(), y.c_sin()));
        }
        // From here on cosh(x) ~= exp(|x|) / 2.
        return if abs_x < T::SCALED_CEXP_LOWER {
            let h = abs_x.c_exp() * T::HALF;
            products((h, y.c_cos()), (h.copysign(x), y.c_sin()))
        } else if abs_x < T::SCALED_CEXP_UPPER {
            let w = scaled_cexp(abs_x, y, -1);
            Complex::new(w.re, w.im * T::ONE.copysign(x))
        } else {
            // The result always overflows.
            let h = T::COSH_HUGE * x;
            products((h * h, y.c_cos()), (h, y.c_sin()))
        };
    }

    // cosh(+-0 +- i inf) = NaN + i 0, raising `invalid`; the sign is unspecified.
    // cosh(+-0 +- i NaN) = NaN + i 0; the sign is unspecified.
    if x == T::ZERO && !y_finite {
        return Complex::new((y - y).opaque(), T::ZERO);
    }

    // cosh(+-inf +- i 0) = +inf + i (+-)(+-)0
    // cosh(NaN +- i 0)   = NaN + i +-0; the sign is unspecified.
    if y == T::ZERO && !x_finite {
        let sign = if x.is_nan() {
            T::ONE
        } else {
            T::ZERO.copysign(x)
        };
        return products((x, x), (sign, y));
    }

    // cosh(x +- i inf) = NaN + i NaN, raising `invalid` for finite nonzero x.
    // cosh(x + i NaN)  = NaN + i NaN
    if x_finite && !y_finite {
        let nan = (y - y).opaque();
        return Complex::new(nan, x * nan);
    }

    // cosh(+-inf + i NaN)  = +inf + i NaN
    // cosh(+-inf +- i inf) = +inf + i NaN, raising `invalid`.
    // cosh(+-inf + i y)    = +inf cos(y) +- i inf sin(y)
    if x.is_infinite() {
        if !y_finite {
            return products((x, x), (x, (y - y).opaque()));
        }
        return products((x * x, y.c_cos()), (x, y.c_sin()));
    }

    // cosh(NaN + i NaN)  = NaN + i NaN
    // cosh(NaN +- i inf) = NaN + i NaN; `invalid` is optional.
    // cosh(NaN + i y)    = NaN + i NaN
    Complex::new(x + y, x + y)
}

/// `sinh(x + iy) = sinh(x) cos(y) + i cosh(x) sin(y)`.
///
/// The exceptional values follow C99 Annex G.
pub fn csinh<T: MsunFloat>(z: Complex<T>) -> Complex<T> {
    let (x, y) = (z.re, z.im);
    let (x_finite, y_finite) = (x.is_finite(), y.is_finite());

    if x_finite && y_finite {
        if y == T::ZERO {
            return Complex::new(x.c_sinh(), y);
        }
        let abs_x = x.abs();
        if abs_x < T::COSH_BIG {
            return products((x.c_sinh(), y.c_cos()), (x.c_cosh(), y.c_sin()));
        }
        // From here on cosh(x) ~= exp(|x|) / 2.
        return if abs_x < T::SCALED_CEXP_LOWER {
            let h = abs_x.c_exp() * T::HALF;
            products((h.copysign(x), y.c_cos()), (h, y.c_sin()))
        } else if abs_x < T::SCALED_CEXP_UPPER {
            let w = scaled_cexp(abs_x, y, -1);
            Complex::new(w.re * T::ONE.copysign(x), w.im)
        } else {
            // The result always overflows.
            let h = T::COSH_HUGE * x;
            products((h, y.c_cos()), (h * h, y.c_sin()))
        };
    }

    // sinh(+-0 +- i inf) = +-0 + i NaN, raising `invalid`; the sign is unspecified.
    // sinh(+-0 +- i NaN) = +-0 + i NaN; the sign is unspecified.
    if x == T::ZERO && !y_finite {
        return Complex::new(x, (y - y).opaque());
    }

    // sinh(+-inf +- i 0) = +-inf + i +-0
    // sinh(NaN +- i 0)   = NaN + i +-0
    if y == T::ZERO && !x_finite {
        return z;
    }

    // sinh(x +- i inf) = NaN + i NaN, raising `invalid` for finite nonzero x.
    // sinh(x + i NaN)  = NaN + i NaN
    if x_finite && !y_finite {
        let nan = (y - y).opaque();
        return Complex::new(nan, x * nan);
    }

    // sinh(+-inf + i NaN)  = +-inf + i NaN; the sign is unspecified.
    // sinh(+-inf +- i inf) = +inf + i NaN, raising `invalid`.
    // sinh(+-inf + i y)    = +-inf cos(y) + i inf sin(y)
    if x.is_infinite() {
        if !y_finite {
            return products((x, x), (x, (y - y).opaque()));
        }
        return products((x, y.c_cos()), (T::INFINITY, y.c_sin()));
    }

    // sinh(NaN + i NaN)  = NaN + i NaN
    // sinh(NaN +- i inf) = NaN + i NaN; `invalid` is optional.
    // sinh(NaN + i y)    = NaN + i NaN
    Complex::new(x + y, x + y)
}

/// `tanh(z)`.
///
/// The algorithm is from W. Kahan, *Branch Cuts for Complex Elementary Functions
/// or Much Ado About Nothing's Sign Bit*, in *The State of the Art in Numerical
/// Analysis*, pp. 165 ff., Iserles and Powell, eds., 1987:
///
/// ```text
///             sinh(x) cos(y) + i cosh(x) sin(y)     beta rho s + i t
/// tanh(z)  =  ---------------------------------  =  ----------------
///             cosh(x) cos(y) + i sinh(x) sin(y)       1 + beta s^2
///
/// t = tan(y),  beta = 1 / cos^2(y),  s = sinh(x),  rho = cosh(x)
/// ```
pub fn ctanh<T: MsunFloat>(z: Complex<T>) -> Complex<T> {
    let (x, y) = (z.re, z.im);

    // ctanh(NaN + i 0) = NaN + i 0
    // ctanh(NaN + i y) = NaN + i NaN       for y != 0
    // ctanh(+-inf +- i inf) = +-1 +- 0
    // ctanh(+-inf + i y) = +-1 + 0 sin(2y) for finite y
    //
    // Infinite y is only singled out to avoid a spurious `invalid`.
    if !x.is_finite() {
        if x.is_nan() {
            return Complex::new(x, if y == T::ZERO { y } else { x * y });
        }
        let sign = if y.is_infinite() {
            y
        } else {
            y.c_sin() * y.c_cos()
        };
        return Complex::new(T::ONE.copysign(x), T::ZERO.copysign(sign));
    }

    // ctanh(+-0 + i NaN) = +-0 + i NaN
    // ctanh(+-0 +- i inf) = +-0 + i NaN
    // ctanh(x + i NaN) = NaN + i NaN
    // ctanh(x +- i inf) = NaN + i NaN
    //
    // C99 has no exception for zero. The later defect report 471 introduced it and msun
    // followed; NumPy's version is older.
    if !y.is_finite() {
        let nan = (y - y).opaque();
        return Complex::new(if x == T::ZERO { x } else { nan }, nan);
    }

    // ctanh(+-huge + i +-y) ~= +-1 +- i 2sin(2y)/exp(2x), using the approximation
    // sinh^2(huge) ~= exp(2*huge) / 4, rearranged to avoid spurious overflow.
    if x.abs() >= T::TANH_HUGE {
        let exp_mx = (-x.abs()).c_exp();
        return Complex::new(
            T::ONE.copysign(x),
            four::<T>() * y.c_sin() * y.c_cos() * exp_mx * exp_mx,
        );
    }

    // For `opaque` see `products`.
    let t = y.c_tan();
    let beta = (T::ONE + t * t).opaque();
    let s = x.c_sinh();
    let rho = (T::ONE + s * s).sqrt().opaque();
    let denom = T::ONE + beta.opaque() * s * s;
    let re = ((beta * rho * s) / denom).opaque();
    Complex::new(re, t.opaque() / denom)
}

// The inverse functions follow "Implementing the complex arcsine and arccosine
// functions using exception handling" by T. E. Hull, Thomas F. Fairgrieve, and Ping
// Tak Peter Tang, ACM Transactions on Mathematical Software, Volume 23 Issue 3,
// 1997, pages 299-335, https://dl.acm.org/doi/10.1145/275323.275324.
//
// Throughout z = x + iy, and
//
//   casinh(z) = sign(x)*log(A+sqrt(A*A-1)) + i*asin(B)
//
// where
//
//   A = (|z+i| + |z-i|) / 2
//   B = (|z+i| - |z-i|) / 2 = y/A
//
// These formulas become numerically unstable
//
//   (a) for Re(casinh(z)) when z is close to the line segment [-i, i], that is
//       when Re(casinh(z)) is close to 0;
//   (b) for Im(casinh(z)) when z is close to either of the intervals
//       [i, i*infinity) or (-i*infinity, -i], that is when |Im(casinh(z))| is
//       close to pi/2.
//
// This is overcome by defining
//
//   f(a, b) = (hypot(a, b) - b) / 2 = a*a / (hypot(a, b) + b) / 2
//
// Then if A < A_CROSSOVER, use
//
//   log(A + sqrt(A*A-1)) = log1p((A-1) + sqrt((A-1)*(A+1)))
//   A-1 = f(x, 1+y) + f(x, 1-y)
//
// and if B > B_CROSSOVER, use
//
//   asin(B) = atan2(y, sqrt(A*A - y*y)) = atan2(y, sqrt((A+y)*(A-y)))
//   A-y = f(x, y+1) + f(x, y-1)
//
// where without loss of generality x and y are assumed non-negative.
//
// Much of the difficulty comes from intermediate results that may overflow or
// underflow. The paper relies on exception handling; msun detects the conditions
// beforehand.

/// `f(a, b) = (hypot(a, b) - b) / 2`, given `hypot(a, b)`.
#[inline]
fn half_excess<T: MsunFloat>(a: T, b: T, hypot_a_b: T) -> T {
    // `opaque` ties the operations to their branch, and those of two calls in a row to
    // their call.
    if b < T::ZERO {
        ((hypot_a_b.opaque() - b) / T::TWO).opaque()
    } else if b == T::ZERO {
        (a.opaque() / T::TWO).opaque()
    } else {
        let a = a.opaque();
        (a * a / (hypot_a_b + b) / T::TWO).opaque()
    }
}

/// How to obtain `asin(B)` or `acos(B)`.
enum ArcArgument<T> {
    /// `B` itself is accurate enough.
    Direct(T),
    /// Use `atan2` of these instead: `sqrt(A*A - y*y)` and `y`, both scaled up by
    /// the same factor if that was necessary to avoid an underflow.
    Pair { sqrt_a2_y2: T, y: T },
}

/// The common part of `casinh(x + iy)` and `cacos(y + ix)`.
///
/// `x` and `y` must be non-negative and at most `1 / EPSILON`. Returns the real part
/// of `casinh(z)` and the argument for its imaginary part.
fn inverse_core<T: MsunFloat>(x: T, y: T) -> (T, ArcArgument<T>) {
    let one = T::ONE;
    let a_crossover = T::from_f64(10.0);
    let b_crossover = T::from_f64(0.6417);
    let eps = T::EPSILON;

    let r = x.c_hypot(y + one); // |z+i|
    let s = x.c_hypot(y.opaque() - one); // |z-i|

    // Mathematically A >= 1, but rounding errors may get in the way.
    let mut a = (r + s) / T::TWO;
    if a < one {
        a = one;
    }

    let rx = if a < a_crossover {
        // A-1 = fp + fm, where fp = f(x, 1+y) and fm = f(x, 1-y).
        if y == one && x < eps * eps / T::from_f64(128.0) {
            // fp is of order x^2, and fm = x/2. A = 1 (inexactly).
            x.sqrt()
        } else if x >= eps * (y - one).abs() {
            // No underflow because x >= EPSILON^2/128 >= FOUR_SQRT_MIN.
            let am1 = half_excess(x, one + y, r) + half_excess(x, one - y, s);
            (am1 + (am1 * (a + one)).sqrt()).c_log1p()
        } else if y < one {
            // fp = x*x/(1+y)/4, fm = x*x/(1-y)/4, and A = 1 (inexactly).
            x / ((one - y) * (one + y)).sqrt()
        } else {
            // A-1 = y-1 (inexactly).
            ((y - one) + ((y - one) * (y + one)).sqrt()).c_log1p()
        }
    } else {
        (a + (a * a - one).sqrt()).c_log()
    };

    if y < T::FOUR_SQRT_MIN {
        // y/A might underflow. For casinh that would be legitimate, but atan2 will
        // take care of it later on. For cacos it would not be legitimate.
        let scaled = scale(Complex::new(a, y), T::TWO / eps);
        return (
            rx,
            ArcArgument::Pair {
                sqrt_a2_y2: scaled.re,
                y: scaled.im,
            },
        );
    }

    // B = (|z+i| - |z-i|) / 2 = y/A
    let b = y / a;
    if b <= b_crossover {
        return (rx, ArcArgument::Direct(b));
    }

    // A-y = fp + fm, where fp = f(x, y+1) and fm = f(x, y-1).
    let mut new_y = y;
    let sqrt_a2_y2 = if y == one && x < eps / T::from_f64(128.0) {
        // fp is of order x^2, and fm = x/2. A = 1 (inexactly).
        x.sqrt() * ((a + y) / T::TWO).sqrt()
    } else if x >= eps * (y - one).abs() {
        // No underflow because x >= EPSILON/128 >= FOUR_SQRT_MIN and
        // x >= EPSILON^2 >= FOUR_SQRT_MIN.
        let amy = half_excess(x, y + one, r) + half_excess(x, y - one, s);
        (amy * (a + y)).sqrt()
    } else if y > one {
        // fp = x*x/(y+1)/4, fm = x*x/(y-1)/4, and A = y (inexactly).
        // y <= 1/EPSILON, so this scaling avoids any underflow.
        let scale = four::<T>() / eps / eps;
        new_y = y * scale;
        x * scale * y / ((y + one) * (y - one)).sqrt()
    } else {
        // fm = 1-y >= EPSILON, fp is of order x^2, and A = 1 (inexactly).
        ((one - y) * (one + y)).sqrt()
    };
    (
        rx,
        ArcArgument::Pair {
            sqrt_a2_y2,
            y: new_y,
        },
    )
}

/// `clog(x + iy)` for finite `|z|` larger than about `1 / EPSILON`, and infinities.
fn clog_for_large_values<T: MsunFloat>(x: T, y: T) -> Complex<T> {
    let (ax, ay) = (x.abs(), y.abs());
    let (ax, ay) = if ax < ay { (ay, ax) } else { (ax, ay) };
    let re = if ax > T::MAX / T::TWO {
        // hypot(x, y) could overflow. Divide by e and add 1 to the logarithm; that
        // works because e is larger than sqrt(2).
        let e = T::from_f64(core::f64::consts::E);
        // For `opaque` see `products`.
        let scaled = (x / e).opaque();
        scaled.c_hypot(y.opaque() / e).c_log() + T::ONE
    } else if ax > T::QUARTER_SQRT_MAX || ay < T::SQRT_MIN {
        // The squares could overflow or underflow.
        x.c_hypot(y).c_log()
    } else {
        (ax * ax + ay * ay).c_log() / T::TWO
    };
    Complex::new(re, y.c_atan2(x))
}

/// `arccos(z)`: the principal value, with branch cuts along the real axis outside of
/// `[-1, 1]`.
pub fn cacos<T: MsunFloat>(z: Complex<T>) -> Complex<T> {
    let recip_epsilon = T::ONE / T::EPSILON;
    let (x, y) = (z.re, z.im);
    let (ax, ay) = (x.abs(), y.abs());

    if x.is_nan() || y.is_nan() {
        // cacos(+-inf + i*NaN) = NaN + i*opt(-)inf
        if x.is_infinite() {
            return Complex::new(y + y, T::NEG_INFINITY);
        }
        // cacos(NaN + i*+-inf) = NaN + i*-+inf
        if y.is_infinite() {
            return Complex::new(x + x, -y);
        }
        // cacos(0 + i*NaN) = pi/2 + i*NaN
        if x == T::ZERO {
            return Complex::new(pi_2(), y + y);
        }
        return Complex::new(T::NAN, T::NAN);
    }

    if ax > recip_epsilon || ay > recip_epsilon {
        let w = clog_for_large_values(x, y);
        let ry = w.re + T::LN_2;
        return Complex::new(w.im.abs(), if y.is_sign_negative() { ry } else { -ry });
    }

    if x == T::ONE && y == T::ZERO {
        return Complex::new(T::ZERO, -y);
    }

    if ax < T::SQRT_6_EPSILON / four() && ay < T::SQRT_6_EPSILON / four() {
        return Complex::new(pi_2::<T>() - (x - T::PIO2_LO), -y);
    }

    let (ry, argument) = inverse_core(ay, ax);
    let rx = match argument {
        ArcArgument::Direct(b) => (if x.is_sign_negative() { -b } else { b }).c_acos(),
        ArcArgument::Pair {
            sqrt_a2_y2,
            y: new_x,
        } => sqrt_a2_y2.c_atan2(if x.is_sign_negative() { -new_x } else { new_x }),
    };
    Complex::new(rx, if y.is_sign_negative() { ry } else { -ry })
}

/// `arcsin(z) = i conj(arcsinh(i conj(z)))`.
pub fn casin<T: MsunFloat>(z: Complex<T>) -> Complex<T> {
    let w = casinh(Complex::new(z.im, z.re));
    Complex::new(w.im, w.re)
}

/// `arctan(z) = i conj(arctanh(i conj(z)))`.
pub fn catan<T: MsunFloat>(z: Complex<T>) -> Complex<T> {
    let w = catanh(Complex::new(z.im, z.re));
    Complex::new(w.im, w.re)
}

/// `arccosh(z)`: `i arccos(z)` or `-i arccos(z)`, whichever has a non-negative real
/// part.
pub fn cacosh<T: MsunFloat>(z: Complex<T>) -> Complex<T> {
    let w = cacos(z);
    let (rx, ry) = (w.re, w.im);
    // cacosh(NaN + i*NaN) = NaN + i*NaN
    if rx.is_nan() && ry.is_nan() {
        return Complex::new(ry, rx);
    }
    // cacosh(NaN + i*+-inf) = +inf + i*NaN
    // cacosh(+-inf + i*NaN) = +inf + i*NaN
    if rx.is_nan() {
        return Complex::new(ry.abs(), rx);
    }
    // cacosh(0 + i*NaN) = NaN + i*pi/2
    //
    // C99 says NaN + i*NaN, defect report 471 corrected it.
    if ry.is_nan() {
        return Complex::new(ry, rx);
    }
    Complex::new(ry.abs(), rx.copysign(z.im))
}

/// `arcsinh(z)`: the principal value, with branch cuts along the imaginary axis
/// outside of `[-i, i]`.
///
/// ```text
/// casinh(z) = z + O(z^3)                               as z -> 0
/// casinh(z) = sign(x)*clog(sign(x)*z) + O(1/z^2)       as z -> infinity
/// ```
///
/// The latter also holds for the imaginary part because `Im(casinh(z)) =
/// sign(x)*atan2(sign(x)*y, |x|) + O(y/z^3)` uniformly in `y`.
pub fn casinh<T: MsunFloat>(z: Complex<T>) -> Complex<T> {
    let recip_epsilon = T::ONE / T::EPSILON;
    let (x, y) = (z.re, z.im);
    let (ax, ay) = (x.abs(), y.abs());

    if x.is_nan() || y.is_nan() {
        // casinh(+-inf + i*NaN) = +-inf + i*NaN
        if x.is_infinite() {
            return Complex::new(x, y + y);
        }
        // casinh(NaN + i*+-inf) = inf + i*NaN; the sign is unspecified.
        if y.is_infinite() {
            return Complex::new(ay, x + x);
        }
        // casinh(NaN + i*0) = NaN + i*0
        if y == T::ZERO {
            return Complex::new(x + x, y);
        }
        return Complex::new(T::NAN, T::NAN);
    }

    if ax > recip_epsilon || ay > recip_epsilon {
        let w = if x.is_sign_negative() {
            clog_for_large_values(-x, -y)
        } else {
            clog_for_large_values(x, y)
        };
        return Complex::new((w.re + T::LN_2).copysign(x), w.im.copysign(y));
    }

    if ax < T::SQRT_6_EPSILON / four() && ay < T::SQRT_6_EPSILON / four() {
        return z;
    }

    let (rx, argument) = inverse_core(ax, ay);
    let ry = match argument {
        ArcArgument::Direct(b) => b.c_asin(),
        ArcArgument::Pair {
            sqrt_a2_y2,
            y: new_y,
        } => new_y.c_atan2(sqrt_a2_y2),
    };
    Complex::new(rx.copysign(x), ry.copysign(y))
}

/// `x*x + y*y`, or just `x*x` if `y*y` would underflow.
///
/// Assumes that the squares do not overflow, that `y` is non-negative and that
/// `|x| >= EPSILON`.
#[inline]
fn sum_squares<T: MsunFloat>(x: T, y: T) -> T {
    if y < T::SQRT_MIN {
        x * x
    } else {
        x * x + y * y
    }
}

/// `Re(1 / (x + iy)) = x / (x*x + y*y)` without unwarranted underflow.
///
/// Assumes that `x` and `y` are not NaN, and that one of them is larger than
/// `1 / EPSILON`. Dividing complex numbers instead would not do, because the
/// imaginary part might underflow.
///
/// Inspired by the C99 document n1124, section G.5.1, example 2.
fn real_part_reciprocal<T: MsunFloat>(x: T, y: T) -> T {
    let max_exponent = T::EXPONENT_BIAS + 1;
    let exponent = |v: T| (v.raw_bits() >> T::SIGNIFICAND_BITS) as i32 & (2 * T::EXPONENT_BIAS + 1);
    // Just half or one guard digit.
    let cutoff = T::MANTISSA_DIGITS as i32 / 2 + 1;
    let (ix, iy) = (exponent(x), exponent(y));
    if ix - iy >= cutoff || x.is_infinite() {
        return T::ONE / x; // +-inf -> +-0 is special
    }
    if iy - ix >= cutoff {
        return x / y / y;
    }
    if ix <= T::EXPONENT_BIAS + max_exponent / 2 - cutoff {
        return x / (x * x + y * y);
    }
    // 2**(1-ilogb(x))
    let factor = T::from_raw_bits(((2 * T::EXPONENT_BIAS + 1 - ix) as u128) << T::SIGNIFICAND_BITS);
    let z = scale(Complex::new(x, y), factor);
    z.re / (z.re * z.re + z.im * z.im) * factor
}

/// `arctanh(z)`: the principal value, with branch cuts along the real axis outside of
/// `[-1, 1]`.
pub fn catanh<T: MsunFloat>(z: Complex<T>) -> Complex<T> {
    let one = T::ONE;
    let recip_epsilon = one / T::EPSILON;
    let (x, y) = (z.re, z.im);
    let (ax, ay) = (x.abs(), y.abs());

    // This helps handle many cases.
    if y == T::ZERO && ax <= one {
        return Complex::new(x.c_atanh(), y);
    }

    // To ensure the same accuracy as atan(), and to filter out z = 0.
    if x == T::ZERO {
        return Complex::new(x, y.c_atan());
    }

    if x.is_nan() || y.is_nan() {
        // catanh(+-inf + i*NaN) = +-0 + i*NaN
        if x.is_infinite() {
            return Complex::new(T::ZERO.copysign(x), y + y);
        }
        // catanh(NaN + i*+-inf) = sign(NaN)0 + i*+-pi/2
        if y.is_infinite() {
            return Complex::new(T::ZERO.copysign(x), pi_2::<T>().copysign(y));
        }
        return Complex::new(T::NAN, T::NAN);
    }

    if ax > recip_epsilon || ay > recip_epsilon {
        return Complex::new(real_part_reciprocal(x, y), pi_2::<T>().copysign(y));
    }

    if ax < T::SQRT_3_EPSILON / T::TWO && ay < T::SQRT_3_EPSILON / T::TWO {
        return z;
    }

    let rx = if ax == one && ay < T::EPSILON {
        (T::LN_2 - ay.c_log()) / T::TWO
    } else {
        (four::<T>() * ax / sum_squares(ax - one, ay)).c_log1p() / four()
    };

    let ry = if ax == one {
        T::TWO.c_atan2(-ay)
    } else if ay < T::EPSILON {
        (T::TWO * ay).c_atan2((one - ax) * (one + ax))
    } else {
        (T::TWO * ay).c_atan2((one - ax) * (one + ax) - ay * ay)
    } / T::TWO;

    Complex::new(rx.copysign(x), ry.copysign(y))
}

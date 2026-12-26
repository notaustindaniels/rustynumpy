//! Inverse trigonometric and hyperbolic functions of complex numbers: the second half of
//! [`fallback`](super::fallback) (`npymath/npy_math_complex.c.src`, which has them from the
//! msun library of FreeBSD).
//!
//! The algorithm of `casinh` and `cacos` is that of T. E. Hull, T. F. Fairgrieve and
//! P. T. P. Tang, "Implementing the complex arcsine and arccosine functions using exception
//! handling" (1997). Its names `A`, `B`, `R` and `S` are used here in lower case.

// The digits of the constants are those of the original.
#![allow(clippy::excessive_precision)]

use num_complex::Complex;

use super::fallback::{constant, greater};
use crate::fpe::guarded;
use crate::real::Float;

/// `(hypot(a, b) - b) / 2` without cancellation, given the hypotenuse.
#[inline]
fn half_excess<F: Float>(a: F, b: F, hypot: F) -> F {
    let two = F::from(2.0);
    if b < F::from(0.0) {
        (hypot - b) / two
    } else if b == F::from(0.0) {
        a / two
    } else {
        guarded(a) * a / (hypot + b) / two
    }
}

/// What the inverse functions are computed from, for non-negative `x` and `y`.
struct Kernel<F> {
    /// Real part of `casinh(x + iy)`.
    re: F,
    angle: Angle<F>,
}

/// The imaginary part of `casinh(x + iy)`, in the form that keeps it accurate.
enum Angle<F> {
    /// Its sine.
    Sine(F),
    /// Numbers proportional to its sine and cosine.
    Sides(F, F),
}

/// Both arguments must be non-negative and at most `1 / EPSILON`.
fn kernel<F: Float>(x: F, y: F) -> Kernel<F> {
    let (one, two, eps) = (F::from(1.0), F::from(2.0), F::EPSILON);
    let r = F::c_hypot(x, y + one);
    let s = F::c_hypot(x, y - one);
    // At least 1 but for rounding errors.
    let mut a = (r + s) / two;
    if a < one {
        a = one;
    }

    let re = if a >= F::from(10.0) {
        F::c_log(a + (a * a - one).c_sqrt())
    } else if y == one && x < eps * eps / F::from(128.0) {
        x.c_sqrt()
    } else if x >= eps * (y - one).fabs() {
        let a_less_one = half_excess(x, one + y, r) + half_excess(x, one - y, s);
        F::c_log1p(a_less_one + (a_less_one * (a + one)).c_sqrt())
    } else if y < one {
        guarded(x) / ((one - y) * (one + y)).c_sqrt()
    } else {
        F::c_log1p((y - one) + ((y - one) * (y + one)).c_sqrt())
    };

    // Four times the square root of the smallest normal number.
    if y < constant(4.3368086899420177e-19, 5.9666725849601654e-154) {
        // `y / a` might underflow.
        return Kernel { re, angle: Angle::Sides(guarded(y) * (two / eps), a * (two / eps)) };
    }
    let b = y / a;
    // The arcsine is inaccurate near 1.
    let angle = if b <= constant(0.6417, 0.6417) {
        Angle::Sine(b)
    } else if y == one && x < eps / F::from(128.0) {
        Angle::Sides(y, x.c_sqrt() * ((a + y) / two).c_sqrt())
    } else if x >= eps * (y - one).fabs() {
        let a_less_y = half_excess(x, y + one, r) + half_excess(x, y - one, s);
        Angle::Sides(y, (a_less_y * (a + y)).c_sqrt())
    } else if y > one {
        // Scaled to avoid underflow.
        let scale = F::from(4.0) / eps / eps;
        Angle::Sides(y * scale, guarded(x) * scale * y / ((y + one) * (y - one)).c_sqrt())
    } else {
        Angle::Sides(y, ((one - y) * (one + y)).c_sqrt())
    };
    Kernel { re, angle }
}

/// Logarithm of a number whose magnitude is larger than about `1 / EPSILON`.
fn log_large<F: Float>(x: F, y: F) -> (F, F) {
    let (one, two) = (F::from(1.0), F::from(2.0));
    let (ax, ay) = (x.fabs(), y.fabs());
    let (larger, smaller) = if ax < ay { (ay, ax) } else { (ax, ay) };
    let quarter_sqrt_max = constant(4.611685743549481e+18, 3.3519519824856489e+153);
    let sqrt_min = constant(1.0842021724855044e-19, 1.4916681462400413e-154);
    let re = if larger > F::MAX / two {
        // The magnitude might overflow.
        F::c_log(F::c_hypot(x / F::E, y / F::E)) + one
    } else if larger > quarter_sqrt_max || smaller < sqrt_min {
        F::c_log(F::c_hypot(x, y))
    } else {
        F::c_log(larger * larger + smaller * smaller) / two
    };
    (re, F::c_atan2(y, x))
}

/// Up to a quarter of this, `sqrt(6 * EPSILON)`, `casinh(z)` is `z`.
#[inline(always)]
fn sqrt_6_epsilon<F: Float>() -> F {
    constant(8.4572793338e-4, 3.65002414998885671e-08)
}

/// Inverse cosine, with the real part in `[0, pi]`.
pub fn cacos<F: Float>(z: Complex<F>) -> Complex<F> {
    let (zero, one, four) = (F::from(0.0), F::from(1.0), F::from(4.0));
    let (x, y) = (z.re, z.im);
    let (ax, ay) = (x.fabs(), y.fabs());
    if F::isnan(x) || F::isnan(y) {
        return if F::isinf(x) {
            Complex::new(F::NAN, -F::INFINITY)
        } else if F::isinf(y) {
            Complex::new(F::NAN, -y)
        } else if x == zero {
            Complex::new(F::FRAC_PI_2, F::NAN)
        } else {
            Complex::new(F::NAN, F::NAN)
        };
    }
    let negate = |v: F| if F::signbit(y) { v } else { -v };
    let limit = one / F::EPSILON;
    if ax > limit || ay > limit {
        let (re, im) = log_large(x, y);
        return Complex::new(im.fabs(), negate(re + F::LN_2));
    }
    if x == one && y == zero {
        return Complex::new(zero, -y);
    }
    let tiny = sqrt_6_epsilon::<F>() / four;
    if ax < tiny && ay < tiny {
        // What the rounded pi/2 lacks.
        let low = constant(7.5497899549e-9, 6.1232339957367659e-17);
        return Complex::new(F::FRAC_PI_2 - (x - low), -y);
    }
    let k = kernel(ay, ax);
    let re = match k.angle {
        Angle::Sine(b) => F::c_acos(F::copysign(b, x)),
        Angle::Sides(sin, cos) => F::c_atan2(cos, F::copysign(sin, x)),
    };
    Complex::new(re, negate(k.re))
}

/// Inverse hyperbolic cosine, with a real part of at least 0.
pub fn cacosh<F: Float>(z: Complex<F>) -> Complex<F> {
    let w = cacos(z);
    if F::isnan(w.im) {
        // Also for a real part of 0, where the angle would be known.
        Complex::new(F::NAN, F::NAN)
    } else if F::isnan(w.re) {
        Complex::new(w.im.fabs(), w.re)
    } else {
        Complex::new(w.im.fabs(), F::copysign(w.re, z.im))
    }
}

/// Inverse hyperbolic sine, with the imaginary part in `[-pi/2, pi/2]`.
pub fn casinh<F: Float>(z: Complex<F>) -> Complex<F> {
    let (zero, one, four) = (F::from(0.0), F::from(1.0), F::from(4.0));
    let (x, y) = (z.re, z.im);
    let (ax, ay) = (x.fabs(), y.fabs());
    if F::isnan(x) || F::isnan(y) {
        return if F::isinf(x) {
            Complex::new(x, F::NAN)
        } else if F::isinf(y) {
            // An infinity with the sign of `y`.
            Complex::new(y, F::NAN)
        } else if y == zero {
            Complex::new(F::NAN, y)
        } else {
            Complex::new(F::NAN, F::NAN)
        };
    }
    let signed = |re: F, im: F| Complex::new(F::copysign(re, x), F::copysign(im, y));
    let limit = one / F::EPSILON;
    if ax > limit || ay > limit {
        let (re, im) = if F::signbit(x) { log_large(-x, -y) } else { log_large(x, y) };
        return signed(re + F::LN_2, im);
    }
    let tiny = sqrt_6_epsilon::<F>() / four;
    if ax < tiny && ay < tiny {
        return z;
    }
    let k = kernel(ax, ay);
    let im = match k.angle {
        Angle::Sine(b) => F::c_asin(b),
        Angle::Sides(sin, cos) => F::c_atan2(sin, cos),
    };
    signed(k.re, im)
}

/// Inverse sine, with the real part in `[-pi/2, pi/2]`.
pub fn casin<F: Float>(z: Complex<F>) -> Complex<F> {
    let w = casinh(Complex::new(z.im, z.re));
    Complex::new(w.im, w.re)
}

/// `x / (x*x + y*y)` without overflow or needless underflow, if one of the numbers is
/// larger than `1 / EPSILON` and `x` is not 0.
fn real_part_of_reciprocal<F: Float>(x: F, y: F) -> F {
    // Exponent of two of a normal number, less than that of all others for 0, more for infinity.
    let exponent = |v: F| (v.to_f64().to_bits() >> 52 & 0x7ff) as i32 - 1023;
    let one = F::from(1.0);
    let (x_exp, y_exp) = (exponent(x), exponent(y));
    let cutoff = F::MANT_DIG / 2 + 1;
    if x_exp - y_exp >= cutoff || F::isinf(x) {
        return one / x;
    }
    if y_exp - x_exp >= cutoff {
        return x / y / y;
    }
    if x_exp <= F::MAX_EXP / 2 - cutoff {
        let (x, y) = (guarded(x), guarded(y));
        return x / (x * x + y * y);
    }
    let scale = one.c_ldexp(1 - x_exp);
    let (x, y) = (x * scale, y * scale);
    x / (x * x + y * y) * scale
}

/// `x*x + y*y` for a finite `x` and a finite, non-negative `y`.
#[inline]
fn sum_of_squares<F: Float>(x: F, y: F) -> F {
    // The square of a small `y` would underflow.
    if y < constant(1.0842022e-19, 1.4916681462400413e-154) {
        x * x
    } else {
        x * x + guarded(y) * y
    }
}

/// Inverse hyperbolic tangent, with the imaginary part in `[-pi/2, pi/2]`.
pub fn catanh<F: Float>(z: Complex<F>) -> Complex<F> {
    let (zero, one, two, four) = (F::from(0.0), F::from(1.0), F::from(2.0), F::from(4.0));
    let (x, y) = (z.re, z.im);
    let (ax, ay) = (x.fabs(), y.fabs());
    if y == zero && !greater(ax, one) && !F::isnan(x) {
        return Complex::new(F::c_atanh(x), y);
    }
    if x == zero {
        return Complex::new(x, F::c_atan(y));
    }
    if F::isnan(x) || F::isnan(y) {
        return if F::isinf(x) {
            Complex::new(F::copysign(zero, x), F::NAN)
        } else if F::isinf(y) {
            Complex::new(F::copysign(zero, x), F::copysign(F::FRAC_PI_2, y))
        } else {
            Complex::new(F::NAN, F::NAN)
        };
    }
    let limit = one / F::EPSILON;
    if ax > limit || ay > limit {
        let re = real_part_of_reciprocal(x, y);
        return Complex::new(re, F::copysign(F::FRAC_PI_2, y));
    }
    // The square root of `3 * EPSILON`.
    let tiny = constant::<F>(5.9801995673e-4, 2.5809568279517849e-8) / two;
    if ax < tiny && ay < tiny {
        return z;
    }
    let re = if ax == one && ay < F::EPSILON {
        (F::LN_2 - F::c_log(ay)) / two
    } else {
        F::c_log1p(four * ax / sum_of_squares(ax - one, ay)) / four
    };
    let im = if ax == one {
        F::c_atan2(two, -ay) / two
    } else if ay < F::EPSILON {
        F::c_atan2(two * ay, (one - ax) * (one + ax)) / two
    } else {
        F::c_atan2(two * ay, (one - ax) * (one + ax) - guarded(ay) * ay) / two
    };
    Complex::new(F::copysign(re, x), F::copysign(im, y))
}

/// Inverse tangent, with the real part in `[-pi/2, pi/2]`.
pub fn catan<F: Float>(z: Complex<F>) -> Complex<F> {
    let w = catanh(Complex::new(z.im, z.re));
    Complex::new(w.im, w.re)
}

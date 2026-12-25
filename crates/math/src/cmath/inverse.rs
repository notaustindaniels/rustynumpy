//! Inverse trigonometric and hyperbolic functions of complex numbers
//! (`npymath/npy_math_complex.c.src`, which has them from the msun library of FreeBSD).
//!
//! The algorithm of `casinh` and `cacos` is that of T. E. Hull, T. F. Fairgrieve and
//! P. T. P. Tang, "Implementing the complex arcsine and arccosine functions using exception
//! handling" (1997). Its names `A`, `B`, `R` and `S` are used here in lower case.

use num_complex::Complex;

use super::{check_underflow, log_abs};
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

/// Both arguments must be non-negative and less than `1 / EPSILON`.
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

    if y < F::from(4.0) * F::MIN_POSITIVE.c_sqrt() {
        // `y / a` might underflow.
        return Kernel { re, angle: Angle::Sides(guarded(y) * (two / eps), a * (two / eps)) };
    }
    let b = y / a;
    // The arcsine is inaccurate near 1.
    let angle = if F::from_f64(0.6417) >= b {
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

/// Logarithm of a number larger than about `1 / EPSILON`.
fn log_large<F: Float>(x: F, y: F) -> (F, F) {
    let angle = if F::isinf(x) && F::isfinite(y) {
        // Without the underflow that `atan2` reports for tiny `y`.
        F::copysign(if x < F::from(0.0) { F::PI } else { F::from(0.0) }, y)
    } else {
        F::c_atan2(y, x)
    };
    (log_abs(Complex::new(x, y)), angle)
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
    let tiny = (F::from(6.0) * F::EPSILON).c_sqrt() / four;
    if ax < tiny && ay < tiny {
        return check_underflow(Complex::new(F::FRAC_PI_2 - (x - pi_2_low()), -y));
    }
    let k = kernel(ay, ax);
    let re = match k.angle {
        Angle::Sine(b) => F::c_acos(F::copysign(b, x)),
        Angle::Sides(sin, cos) => F::c_atan2(cos, F::copysign(sin, x)),
    };
    check_underflow(Complex::new(re, negate(k.re)))
}

/// What `FRAC_PI_2` lacks to pi/2, rounded to double precision.
#[inline]
fn pi_2_low<F: Float>() -> F {
    F::from_f64(if F::MANT_DIG == f64::MANT_DIG { 6.123233995736766e-17 } else { 7.5497899549e-9 })
}

/// Inverse hyperbolic cosine, with a real part of at least 0.
pub fn cacosh<F: Float>(z: Complex<F>) -> Complex<F> {
    let w = cacos(z);
    if z.re == F::from(0.0) && F::isnan(z.im) {
        // glibc keeps the angle.
        Complex::new(w.im, w.re)
    } else if F::isnan(w.re) && F::isnan(w.im) {
        w
    } else if F::isnan(w.re) {
        Complex::new(w.im.fabs(), w.re)
    } else if F::isnan(w.im) {
        Complex::new(w.im, w.im)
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
            Complex::new(ay, F::NAN)
        } else if y == zero {
            Complex::new(F::NAN, y)
        } else {
            Complex::new(F::NAN, F::NAN)
        };
    }
    let signed = |re: F, im: F| Complex::new(F::copysign(re, x), F::copysign(im, y));
    let limit = one / F::EPSILON;
    if ax > limit || ay > limit {
        let (re, im) = log_large(ax, ay);
        return signed(re + F::LN_2, im);
    }
    let tiny = (F::from(6.0) * F::EPSILON).c_sqrt() / four;
    if ax < tiny && ay < tiny {
        return check_underflow(z);
    }
    let k = kernel(ax, ay);
    let im = match k.angle {
        Angle::Sine(b) => F::c_asin(b),
        Angle::Sides(sin, cos) => F::c_atan2(sin, cos),
    };
    check_underflow(signed(k.re, im))
}

/// Inverse sine, with the real part in `[-pi/2, pi/2]`.
#[inline]
pub fn casin<F: Float>(z: Complex<F>) -> Complex<F> {
    let w = casinh(Complex::new(z.im, z.re));
    Complex::new(w.im, w.re)
}

/// `x / (x*x + y*y)` without overflow or needless underflow, if one of the numbers is
/// larger than `1 / EPSILON` and `x` is not 0.
fn real_part_of_reciprocal<F: Float>(x: F, y: F) -> F {
    let one = F::from(1.0);
    if F::isinf(x) || y == F::from(0.0) {
        return one / x;
    }
    if F::isinf(y) {
        return x / y / y;
    }
    let (x_exp, y_exp) = (x.c_frexp().1, y.c_frexp().1);
    let cutoff = F::MANT_DIG / 2 + 1;
    if x_exp - y_exp >= cutoff {
        return one / x;
    }
    if y_exp - x_exp >= cutoff {
        return x / y / y;
    }
    if x_exp - 1 <= F::MAX_EXP / 2 - cutoff {
        let (x, y) = (guarded(x), guarded(y));
        return x / (x * x + y * y);
    }
    let scale = one.c_ldexp(2 - x_exp);
    let (x, y) = (x * scale, y * scale);
    x / (x * x + y * y) * scale
}

/// Inverse hyperbolic tangent, with the imaginary part in `[-pi/2, pi/2]`.
pub fn catanh<F: Float>(z: Complex<F>) -> Complex<F> {
    let (zero, one, two, four) = (F::from(0.0), F::from(1.0), F::from(2.0), F::from(4.0));
    let (x, y) = (z.re, z.im);
    let (ax, ay) = (x.fabs(), y.fabs());
    if y == zero && ax <= one {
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
        return check_underflow(Complex::new(re, F::copysign(F::FRAC_PI_2, y)));
    }
    let tiny = (F::from(3.0) * F::EPSILON).c_sqrt() / two;
    if ax < tiny && ay < tiny {
        return check_underflow(z);
    }
    let re = if ax == one && ay < F::EPSILON {
        (F::LN_2 - F::c_log(ay)) / two
    } else {
        let d = ax - one;
        // The square of a small `y` would underflow.
        let y_square = if ay < F::MIN_POSITIVE.c_sqrt() { zero } else { guarded(ay) * ay };
        F::c_log1p(four * ax / (d * d + y_square)) / four
    };
    let im = if ax == one {
        F::c_atan2(two, -ay) / two
    } else if ay < F::EPSILON {
        F::c_atan2(two * ay, (one - ax) * (one + ax)) / two
    } else {
        F::c_atan2(two * ay, (one - ax) * (one + ax) - guarded(ay) * ay) / two
    };
    check_underflow(Complex::new(F::copysign(re, x), F::copysign(im, y)))
}

/// Inverse tangent, with the real part in `[-pi/2, pi/2]`.
#[inline]
pub fn catan<F: Float>(z: Complex<F>) -> Complex<F> {
    let w = catanh(Complex::new(z.im, z.re));
    Complex::new(w.im, w.re)
}

//! Complex functions (`npymath/npy_math_complex.c.src`, the `nc_*` functions of
//! `umath/funcs.inc.src` and the scalar operations of the complex loops in `umath/loops.c.src`).
//!
//! The functions of C99 keep their C names (`cexp`, `csqrt`, `cacosh`, ...) and are generic
//! over [`Float`], that is for `c64` and `c128`. On Linux NumPy does not use its own versions
//! of them but those of glibc; where the two differ, in special values, error flags or
//! rounding, this module follows glibc. With the same C library the results are the same bit
//! for bit, except for the inverse trigonometric and hyperbolic functions, which are those of
//! NumPy's fallback and can differ from glibc by a few units in the last place (at most 6 per
//! part in millions of random arguments).
//!
//! ```
//! use rustynumpy_math::{c128, cmath};
//!
//! assert_eq!(cmath::csqrt(c128::new(-4.0, 0.0)), c128::new(0.0, 2.0));
//! assert_eq!(cmath::cpow(c128::new(0.0, 1.0), c128::new(2.0, 0.0)), c128::new(-1.0, 0.0));
//! ```

use num_complex::Complex;

use crate::fpe::{self, FpFlags, guarded};
use crate::real::Float;

mod arith;
mod inverse;

pub use arith::*;
pub use inverse::{cacos, cacosh, casin, casinh, catan, catanh};

/// Largest integer whose exponential is finite.
#[inline]
fn exp_limit<F: Float>() -> F {
    (F::from((F::MAX_EXP - 1) as f32) * F::LN_2).c_trunc()
}

/// `(a * factor * e**x, b * factor * e**x)`, also if `e**x` itself is too large.
///
/// `factor` must be 1 unless `x` exceeds the limit.
#[inline]
fn times_exp<F: Float>(mut x: F, factor: F, mut a: F, mut b: F) -> (F, F) {
    let limit = exp_limit::<F>();
    if x > limit {
        let large = F::c_exp(limit);
        x -= limit;
        (a, b) = multiply_both((a, b), (large * factor, large * factor));
        // Two steps lead from the smallest subnormal number to large ones.
        if x > limit {
            x -= limit;
            (a, b) = multiply_both((a, b), (large, large));
        }
        if x > limit {
            return multiply_both((a, b), (F::MAX, F::MAX));
        }
    }
    let e = F::c_exp(x);
    multiply_both((a, b), (e, e))
}

/// `(z.re * factor, z.im * factor)`.
#[inline(always)]
fn scale<F: Float>(z: Complex<F>, factor: F) -> Complex<F> {
    let (re, im) = multiply_both((z.re, z.im), (factor, factor));
    Complex::new(re, im)
}

/// Sine and cosine. Unlike the function of the C library this raises nothing for a tiny
/// angle.
#[inline]
fn sin_cos<F: Float>(x: F) -> (F, F) {
    if x.fabs() > F::MIN_POSITIVE { (F::c_sin(x), F::c_cos(x)) } else { (x, F::from(1.0)) }
}

/// Raises UNDERFLOW if a part is subnormal, even if it is exact.
#[inline]
fn check_underflow<F: Float>(z: Complex<F>) -> Complex<F> {
    let subnormal = |v: F| v != F::from(0.0) && v.fabs() < F::MIN_POSITIVE;
    if subnormal(z.re) || subnormal(z.im) {
        fpe::raise(FpFlags::UNDERFLOW);
    }
    z
}

/// Magnitude, without overflow in between.
///
/// The ufunc `absolute` uses another formula, see [`absolute`].
#[inline]
pub fn cabs<F: Float>(z: Complex<F>) -> F {
    F::c_hypot(z.re, z.im)
}

/// Angle in `[-pi, pi]`.
#[inline]
pub fn carg<F: Float>(z: Complex<F>) -> F {
    F::c_atan2(z.im, z.re)
}

/// `e**z`.
pub fn cexp<F: Float>(z: Complex<F>) -> Complex<F> {
    let zero = F::from(0.0);
    let (x, y) = (z.re, z.im);
    if F::isfinite(x) && F::isfinite(y) {
        let (sin, cos) = sin_cos(y);
        let (re, im) = times_exp(x, F::from(1.0), cos, sin);
        return check_underflow(Complex::new(re, im));
    }
    if F::isfinite(x) {
        fpe::raise(FpFlags::INVALID);
        return Complex::new(F::NAN, F::NAN);
    }
    if F::isnan(x) {
        if y == zero {
            return z;
        }
        if !F::isnan(y) {
            fpe::raise(FpFlags::INVALID);
        }
        return Complex::new(F::NAN, F::NAN);
    }
    let modulus = if x > zero { F::INFINITY } else { zero };
    if y == zero {
        Complex::new(modulus, y)
    } else if F::isfinite(y) {
        let (sin, cos) = sin_cos(y);
        Complex::new(F::copysign(modulus, cos), F::copysign(modulus, sin))
    } else if x > zero {
        if F::isinf(y) {
            fpe::raise(FpFlags::INVALID);
        }
        Complex::new(F::INFINITY, F::NAN)
    } else {
        Complex::new(zero, F::copysign(zero, y))
    }
}

/// `2**z`.
#[inline]
pub fn cexp2<F: Float>(z: Complex<F>) -> Complex<F> {
    cexp(scale(z, F::LN_2))
}

/// `e**z - 1`, accurate near 0.
#[inline]
pub fn cexpm1<F: Float>(z: Complex<F>) -> Complex<F> {
    let two = F::from(2.0);
    let a = F::c_sin(z.im / two);
    let (minuend, im) =
        multiply_both((F::c_expm1(z.re), F::c_exp(z.re)), (F::c_cos(z.im), F::c_sin(z.im)));
    Complex::new(minuend - two * a * a, im)
}

/// Natural logarithm; the imaginary part is in `[-pi, pi]`. DIVIDE for 0.
pub fn clog<F: Float>(z: Complex<F>) -> Complex<F> {
    Complex::new(log_abs(z), carg(z))
}

/// Logarithm of the magnitude.
fn log_abs<F: Float>(z: Complex<F>) -> F {
    let (zero, half, one) = (F::from(0.0), F::from(0.5), F::from(1.0));
    let (mut large, mut small) = (z.re.fabs(), z.im.fabs());
    if large == zero && small == zero {
        fpe::raise(FpFlags::DIVIDE);
        return -F::INFINITY;
    }
    if !F::isfinite(large) || !F::isfinite(small) {
        let infinite = F::isinf(large) || F::isinf(small);
        return if infinite { F::INFINITY } else { F::NAN };
    }
    if large < small {
        (large, small) = (small, large);
    }
    if large > F::MAX * half {
        // The magnitude might overflow.
        let small =
            if small >= F::MIN_POSITIVE * F::from(2.0) { guarded(small) * half } else { zero };
        return F::c_log(F::c_hypot(large * half, small)) + F::LN_2;
    }
    if large < F::MIN_POSITIVE {
        // A subnormal magnitude would be inaccurate.
        let d = F::c_hypot(large.c_ldexp(F::MANT_DIG), small.c_ldexp(F::MANT_DIG));
        return F::c_log(d) - F::from(F::MANT_DIG as f32) * F::LN_2;
    }
    // Near the unit circle the logarithm of the rounded magnitude is inaccurate: compute
    // the square of the magnitude less one instead.
    if large == one {
        // Halving may give a subnormal number without an error.
        let re = F::c_log1p(guarded(small) * small) * half;
        return check_underflow(Complex::new(re, zero)).re;
    }
    if large > one && large < F::from(2.0) && small < one {
        let mut square = (large - one) * (large + one);
        if small >= F::EPSILON {
            square += guarded(small) * small;
        }
        return F::c_log1p(square) * half;
    }
    if large < one && large >= half {
        if small < F::EPSILON * half {
            return F::c_log1p((large - one) * (large + one)) * half;
        }
        if large * large + guarded(small) * small >= half {
            return F::c_log1p(norm_less_one(large, small)) * half;
        }
    }
    F::c_log(F::c_hypot(large, small))
}

/// `x*x + y*y - 1` without cancellation, for numbers up to 1 in magnitude.
fn norm_less_one<F: Float>(x: F, y: F) -> F {
    let (x, y) = (x.to_f64(), y.to_f64());
    if F::MANT_DIG == f32::MANT_DIG {
        return F::from_f64((x - 1.0) * (x + 1.0) + y * y);
    }
    /// Sum and its rounding error.
    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let sum = a + b;
        let b_part = sum - a;
        (sum, (a - (sum - b_part)) + (b - b_part))
    }
    /// Square and its rounding error.
    fn two_square(a: f64) -> (f64, f64) {
        // Splits the significand in two halves.
        let c = 134217729.0 * a;
        let high = c - (c - a);
        let low = a - high;
        let square = a * a;
        (square, ((high * high - square) + 2.0 * high * low) + low * low)
    }
    let (x2, x_error) = two_square(x);
    let (y2, y_error) = two_square(y);
    let mut terms = [y_error, x_error, y2, x2, -1.0f64];
    let sort = |terms: &mut [f64]| terms.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    sort(&mut terms);
    // Adds the terms from the smallest on, leaving behind the rounding errors.
    for i in 1..terms.len() {
        (terms[i], terms[i - 1]) = two_sum(terms[i], terms[i - 1]);
        sort(&mut terms[i..]);
    }
    F::from_f64(terms.iter().rev().copied().reduce(|a, b| a + b).unwrap_or(0.0))
}

/// Base 2 logarithm, computed from [`clog`].
#[inline]
pub fn clog2<F: Float>(z: Complex<F>) -> Complex<F> {
    scale(clog(z), F::LOG2_E)
}

/// Base 10 logarithm, computed from [`clog`].
#[inline]
pub fn clog10<F: Float>(z: Complex<F>) -> Complex<F> {
    scale(clog(z), F::LOG10_E)
}

/// `log(1 + z)`. NumPy's formula is not accurate for the real part near 0.
#[inline]
pub fn clog1p<F: Float>(z: Complex<F>) -> Complex<F> {
    let re = z.re + F::from(1.0);
    let magnitude = F::c_hypot(re, z.im);
    Complex::new(F::c_log(magnitude), F::c_atan2(z.im, re))
}

/// Square root in the right half plane; the imaginary part has the sign of that of `z`.
pub fn csqrt<F: Float>(z: Complex<F>) -> Complex<F> {
    let (zero, half, two) = (F::from(0.0), F::from(0.5), F::from(2.0));
    let (mut x, mut y) = (z.re, z.im);
    if F::isinf(y) {
        return Complex::new(F::INFINITY, y);
    }
    if F::isinf(x) {
        // The part that is not infinite: 0 or NaN.
        let other = if F::isnan(y) { F::NAN } else { zero };
        return if x < zero {
            Complex::new(other, F::copysign(F::INFINITY, y))
        } else {
            Complex::new(x, F::copysign(other, y))
        };
    }
    if F::isnan(x) || F::isnan(y) {
        return Complex::new(F::NAN, F::NAN);
    }
    if y == zero {
        return if x < zero {
            Complex::new(zero, F::copysign((-x).c_sqrt(), y))
        } else {
            Complex::new(x.c_sqrt().fabs(), y)
        };
    }
    if x == zero {
        let magnitude = y.fabs();
        let root = if magnitude >= two * F::MIN_POSITIVE {
            (half * magnitude).c_sqrt()
        } else {
            half * (two * magnitude).c_sqrt()
        };
        return check_underflow(Complex::new(root, F::copysign(root, y)));
    }
    // Scale by a power of four if the magnitude might overflow, or if both parts are so
    // small that they would lose precision.
    let quarter = F::from(0.25);
    let mut scale = 0;
    if x.fabs() > F::MAX * quarter || y.fabs() > F::MAX * quarter {
        scale = 1;
        let shrink = |v: F| {
            if v.fabs() >= F::from(4.0) * F::MIN_POSITIVE { guarded(v) * quarter } else { zero }
        };
        (x, y) = (shrink(x), if x.fabs() > F::MAX * quarter { y.c_ldexp(-2) } else { y * quarter });
    } else if x.fabs() < two * F::MIN_POSITIVE && y.fabs() < two * F::MIN_POSITIVE {
        scale = -((F::MANT_DIG + 1) / 2);
        (x, y) = (x.c_ldexp(-2 * scale), y.c_ldexp(-2 * scale));
    }
    let magnitude = F::c_hypot(x, y);
    let (mut re, mut im);
    if x > zero {
        re = (half * (magnitude + x)).c_sqrt();
        if scale == 1 && y.fabs() < two {
            // The quotient might be subnormal before it is scaled back.
            im = (y / re).c_ldexp(scale - 1);
            re = re.c_ldexp(scale);
            scale = 0;
        } else {
            im = half * (y / re);
        }
    } else {
        im = (half * (magnitude - x)).c_sqrt();
        if scale == 1 && y.fabs() < two {
            re = (y / im).c_ldexp(scale - 1).fabs();
            im = im.c_ldexp(scale);
            scale = 0;
        } else {
            re = (half * (y / im)).fabs();
        }
    }
    if scale != 0 {
        re = re.c_ldexp(scale);
        im = im.c_ldexp(scale);
    }
    check_underflow(Complex::new(re, F::copysign(im, y)))
}

/// `a**b`. Any power 0 is 1; 0 to another power is 0 if the real part of `b` is positive,
/// otherwise NaN with INVALID. Integers between -100 and 100 are computed by multiplication.
pub fn cpow<F: Float>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    let (zero, one) = (F::from(0.0), F::from(1.0));
    if b.re == zero && b.im == zero {
        return Complex::new(one, zero);
    }
    if a.re == zero && a.im == zero {
        if b.re > zero {
            return Complex::new(zero, zero);
        }
        fpe::raise(FpFlags::INVALID);
        return Complex::new(F::NAN, F::NAN);
    }
    if b.im == zero {
        if F::isnan(b.re) {
            // NumPy compares it with the limits by order.
            fpe::raise(FpFlags::INVALID);
        } else if b.re.fabs() < F::from(100.0) && b.re.c_trunc() == b.re {
            return integer_power(a, b.re.to_f64() as i32);
        }
    }
    cexp(c99_multiply(b, clog(a)))
}

fn integer_power<F: Float>(a: Complex<F>, n: i32) -> Complex<F> {
    // Without the multiplications by one of the general case, which turn infinities into NaN.
    match n {
        1 => return a,
        2 => return multiply(a, a),
        3 => return multiply(a, multiply(a, a)),
        _ => {}
    }
    let one = Complex::new(F::from(1.0), F::from(0.0));
    let (mut result, mut power) = (one, a);
    let mut rest = n.unsigned_abs();
    loop {
        if rest & 1 != 0 {
            result = multiply(result, power);
        }
        rest >>= 1;
        if rest == 0 {
            break;
        }
        power = multiply(power, power);
    }
    if n < 0 { divide(one, result) } else { result }
}

/// Product as C99 defines it: infinite if a factor is, even if the formula gives NaN.
fn c99_multiply<F: Float>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    let product = multiply(a, b);
    if !(F::isnan(product.re) && F::isnan(product.im)) {
        return product;
    }
    let (zero, one) = (F::from(0.0), F::from(1.0));
    let infinite = |z: Complex<F>| F::isinf(z.re) || F::isinf(z.im);
    // Reduces a number to its direction.
    let boxed = |z: Complex<F>| {
        let part = |v: F| F::copysign(if F::isinf(v) { one } else { zero }, v);
        Complex::new(part(z.re), part(z.im))
    };
    let no_nan = |z: Complex<F>| {
        let part = |v: F| if F::isnan(v) { F::copysign(zero, v) } else { v };
        Complex::new(part(z.re), part(z.im))
    };
    let (mut u, mut v) = (a, b);
    let mut recalculate = false;
    if infinite(u) {
        (u, v) = (boxed(u), no_nan(v));
        recalculate = true;
    }
    if infinite(v) {
        (u, v) = (no_nan(u), boxed(v));
        recalculate = true;
    }
    if !recalculate {
        let overflowed = [a.re * b.re, a.im * b.im, a.re * b.im, a.im * b.re];
        if overflowed.into_iter().any(F::isinf) {
            (u, v) = (no_nan(u), no_nan(v));
            recalculate = true;
        }
    }
    if !recalculate {
        return product;
    }
    let direction = multiply(u, v);
    scale(direction, F::INFINITY)
}

/// Hyperbolic cosine.
pub fn ccosh<F: Float>(z: Complex<F>) -> Complex<F> {
    let zero = F::from(0.0);
    let (x, y) = (z.re, z.im);
    if F::isfinite(x) && F::isfinite(y) {
        let (sin, cos) = sin_cos(y);
        if x.fabs() > exp_limit() {
            let (one, half) = (F::from(1.0), F::from(0.5));
            let (re, im) = times_exp(x.fabs(), half, cos, F::copysign(one, x) * sin);
            return check_underflow(Complex::new(re, im));
        }
        let (re, im) = multiply_both((F::c_cosh(x), F::c_sinh(x)), (cos, sin));
        return check_underflow(Complex::new(re, im));
    }
    if F::isfinite(y) {
        // The real part is infinite or NaN.
        if y == zero {
            let im = if F::isnan(x) { y } else { y * F::copysign(F::from(1.0), x) };
            return Complex::new(x.fabs(), im);
        }
        if F::isnan(x) {
            return Complex::new(F::NAN, F::NAN);
        }
        let (sin, cos) = sin_cos(y);
        let im = F::copysign(F::INFINITY, sin) * F::copysign(F::from(1.0), x);
        return Complex::new(F::copysign(F::INFINITY, cos), im);
    }
    if F::isinf(y) && !F::isnan(x) {
        fpe::raise(FpFlags::INVALID);
    }
    let re = if F::isinf(x) { F::INFINITY } else { F::NAN };
    Complex::new(re, if x == zero { zero } else { F::NAN })
}

/// Hyperbolic sine.
pub fn csinh<F: Float>(z: Complex<F>) -> Complex<F> {
    let zero = F::from(0.0);
    let (x, y) = (z.re, z.im);
    if F::isfinite(x) && F::isfinite(y) {
        let (sin, cos) = sin_cos(y);
        if x.fabs() > exp_limit() {
            let (one, half) = (F::from(1.0), F::from(0.5));
            let (re, im) = times_exp(x.fabs(), half, F::copysign(one, x) * cos, sin);
            return check_underflow(Complex::new(re, im));
        }
        let (re, im) = multiply_both((F::c_sinh(x), F::c_cosh(x)), (cos, sin));
        return check_underflow(Complex::new(re, im));
    }
    if F::isfinite(y) {
        if y == zero {
            return z;
        }
        if F::isnan(x) {
            return Complex::new(F::NAN, F::NAN);
        }
        let (sin, cos) = sin_cos(y);
        let re = F::copysign(F::INFINITY, cos) * F::copysign(F::from(1.0), x);
        return Complex::new(re, F::copysign(F::INFINITY, sin));
    }
    if F::isinf(y) && !F::isnan(x) || F::isfinite(x) && x != zero {
        fpe::raise(FpFlags::INVALID);
    }
    let re = if F::isinf(x) { F::INFINITY } else { F::NAN };
    Complex::new(if x == zero { x } else { re }, F::NAN)
}

/// Hyperbolic tangent.
pub fn ctanh<F: Float>(z: Complex<F>) -> Complex<F> {
    let (zero, one, two) = (F::from(0.0), F::from(1.0), F::from(2.0));
    let (x, y) = (z.re, z.im);
    if F::isinf(x) {
        let sign = if F::isfinite(y) && y.fabs() > one {
            let (sin, cos) = sin_cos(y);
            sin * cos
        } else {
            y
        };
        return Complex::new(F::copysign(one, x), F::copysign(zero, sign));
    }
    if y == zero && F::isnan(x) {
        return z;
    }
    if !F::isfinite(x) || !F::isfinite(y) {
        if F::isinf(y) {
            fpe::raise(FpFlags::INVALID);
        }
        return Complex::new(if x == zero { x } else { F::NAN }, F::NAN);
    }
    let (sin, cos) = sin_cos(y);
    // From here on the square of the hyperbolic cosine might overflow.
    let limit = (F::from((F::MAX_EXP - 1) as f32) * F::LN_2 / two).c_trunc();
    if x.fabs() > limit {
        let exp = F::c_exp(two * limit);
        let rest = x.fabs() - limit;
        let im = F::from(4.0) * sin * cos / exp;
        let divisor = if rest > limit { exp } else { F::c_exp(two * rest) };
        return check_underflow(Complex::new(F::copysign(one, x), im / divisor));
    }
    let (sinh, cosh) =
        if x.fabs() > F::MIN_POSITIVE { (F::c_sinh(x), F::c_cosh(x)) } else { (x, one) };
    let mut denominator = cos * cos;
    if sinh.fabs() > cos.fabs() * F::EPSILON {
        denominator = guarded(sinh) * sinh + denominator;
    }
    let (re, im) = divide_both(sinh * cosh, sin * cos, denominator);
    check_underflow(Complex::new(re, im))
}

/// Cosine.
#[inline]
pub fn ccos<F: Float>(z: Complex<F>) -> Complex<F> {
    ccosh(Complex::new(-z.im, z.re))
}

/// Sine.
#[inline]
pub fn csin<F: Float>(z: Complex<F>) -> Complex<F> {
    let w = csinh(Complex::new(-z.im, z.re));
    // Here the sign of the infinity is unspecified and always positive.
    let im = if F::isnan(w.im) && F::isinf(w.re) { F::INFINITY } else { -w.re };
    Complex::new(w.im, im)
}

/// Tangent.
#[inline]
pub fn ctan<F: Float>(z: Complex<F>) -> Complex<F> {
    let w = ctanh(Complex::new(-z.im, z.re));
    Complex::new(w.im, -w.re)
}

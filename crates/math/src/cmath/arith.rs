//! Arithmetic, comparison and selection of complex numbers as the ufunc loops define
//! them (`umath/loops.c.src`, `umath/loops_unary_complex.dispatch.c.src`).

use num_complex::Complex;

use crate::fpe::{self, FpFlags, guarded};
use crate::real::Float;

/// Sum.
#[inline(always)]
pub fn add<F: Float>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    Complex::new(a.re + b.re, a.im + b.im)
}

/// Difference.
#[inline(always)]
pub fn subtract<F: Float>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    Complex::new(a.re - b.re, a.im - b.im)
}

/// Product by the textbook formula; infinities can become NaN.
///
/// The compiler does not vectorise this, neither here nor in a loop: with the parts of one
/// number in a vector it would also multiply zero by infinity in unused lanes, or add products
/// that have to be subtracted, and report errors that the formula does not have.
#[inline(always)]
pub fn multiply<F: Float>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    let (x, y) = multiply_both((a.re, a.im), (b.re, b.im));
    let re = x - y;
    let (x, y) = multiply_both((a.re.pin_after(re), a.im), (b.im, b.re));
    Complex::new(re, x + y)
}

/// The algorithms for quotients start by comparing the parts of the divisor, which is an
/// invalid operation in C if one is NaN.
#[inline(always)]
fn check_divisor<F: Float>(z: Complex<F>) {
    if isnan(z) {
        fpe::raise(FpFlags::INVALID);
    }
}

/// `(a / d, b / d)` with two instructions.
///
/// Given two divisions of `f32`, the compiler may use a vector of four and divide zero by
/// zero in the unused half, which raises INVALID. See also [`multiply`].
#[inline(always)]
pub(super) fn divide_both<F: Float>(a: F, b: F, d: F) -> (F, F) {
    let first = a / d;
    (first, b / d.pin_after(first))
}

/// `(a * x, b * y)` with two instructions, for the same reason: the unused lanes of a vector
/// hold whatever the registers contained before.
#[inline(always)]
pub(super) fn multiply_both<F: Float>((a, b): (F, F), (x, y): (F, F)) -> (F, F) {
    let first = a * x;
    (first, b.pin_after(first) * y)
}

/// Quotient by Smith's algorithm. DIVIDE or INVALID if `b` is 0.
#[inline]
pub fn divide<F: Float>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    check_divisor(b);
    let one = F::from(1.0);
    let (re, im) = (b.re.fabs(), b.im.fabs());
    if re >= im {
        if re == F::from(0.0) && im == F::from(0.0) {
            let zero = guarded(re);
            let (re, im) = divide_both(a.re, a.im, zero);
            return Complex::new(re, im);
        }
        let ratio = b.im / guarded(b.re);
        let scale = one / (b.re + b.im * ratio);
        let re = (a.re + a.im * ratio) * scale;
        Complex::new(re, (a.im - a.re * ratio.pin_after(re)) * scale)
    } else {
        let ratio = b.re / guarded(b.im);
        let scale = one / (b.im + b.re * ratio);
        let re = (a.re * ratio + a.im) * scale;
        Complex::new(re, (a.im * ratio.pin_after(re) - a.re) * scale)
    }
}

/// `1 / z`.
#[inline]
pub fn reciprocal<F: Float>(z: Complex<F>) -> Complex<F> {
    check_divisor(z);
    let one = F::from(1.0);
    if z.im.fabs() <= z.re.fabs() {
        let ratio = z.im / guarded(z.re);
        let d = z.re + z.im * ratio;
        let (re, im) = divide_both(one, -ratio, d);
        Complex::new(re, im)
    } else {
        let ratio = z.re / guarded(z.im);
        let d = z.re * ratio + z.im;
        let (re, im) = divide_both(ratio, -one, d);
        Complex::new(re, im)
    }
}

/// `z * z`.
#[inline(always)]
pub fn square<F: Float>(z: Complex<F>) -> Complex<F> {
    multiply(z, z)
}

/// Changes the sign of both parts.
#[inline(always)]
pub fn negative<F: Float>(z: Complex<F>) -> Complex<F> {
    Complex::new(-z.re, -z.im)
}

/// Changes the sign of the imaginary part.
#[inline(always)]
pub fn conjugate<F: Float>(z: Complex<F>) -> Complex<F> {
    Complex::new(z.re, -z.im)
}

/// Both parts rounded to the nearest integer, ties to even.
#[inline(always)]
pub fn rint<F: Float>(z: Complex<F>) -> Complex<F> {
    Complex::new(z.re.c_rint(), z.im.c_rint())
}

/// Magnitude as the ufunc `absolute` computes it for arrays: faster than
/// [`cabs`](super::cabs), which it matches up to rounding. The loop clears the flags.
///
/// NumPy fuses the addition and multiplication on CPUs with AVX2; this is the portable
/// version.
#[inline(always)]
pub fn absolute<F: Float>(z: Complex<F>) -> F {
    let (re, im) = (z.re.fabs(), z.im.fabs());
    let larger = if re > im { re } else { im };
    let smaller = if re > im { im } else { re };
    if F::isinf(re) || F::isinf(im) {
        F::INFINITY
    } else if F::isnan(re) || F::isnan(im) {
        F::NAN
    } else if larger == F::from(0.0) {
        larger
    } else {
        let ratio = smaller / larger;
        (ratio * ratio + F::from(1.0)).c_sqrt() * larger
    }
}

/// `z / abs(z)`; 0 for 0. An infinite part counts as 1 unless both are infinite.
pub fn sign<F: Float>(z: Complex<F>) -> Complex<F> {
    let (zero, one) = (F::from(0.0), F::from(1.0));
    let magnitude = F::c_hypot(z.re, z.im);
    if F::isnan(magnitude) || F::isinf(z.re) && F::isinf(z.im) {
        Complex::new(F::NAN, F::NAN)
    } else if F::isinf(magnitude) {
        if F::isinf(z.re) {
            Complex::new(F::copysign(one, z.re), zero)
        } else {
            // Also for finite numbers whose magnitude overflows.
            Complex::new(zero, F::copysign(one, z.im))
        }
    } else if magnitude == zero {
        Complex::new(zero, zero)
    } else {
        let (re, im) = divide_both(z.re, z.im, magnitude);
        Complex::new(re, im)
    }
}

/// True if a part is NaN.
#[inline(always)]
pub fn isnan<F: Float>(z: Complex<F>) -> bool {
    F::isnan(z.re) || F::isnan(z.im)
}

/// True if a part is infinite.
#[inline(always)]
pub fn isinf<F: Float>(z: Complex<F>) -> bool {
    F::isinf(z.re) || F::isinf(z.im)
}

/// True if both parts are finite.
#[inline(always)]
pub fn isfinite<F: Float>(z: Complex<F>) -> bool {
    F::isfinite(z.re) && F::isfinite(z.im)
}

/// True unless both parts are zero.
#[inline(always)]
pub fn is_true<F: Float>(z: Complex<F>) -> bool {
    z.re != F::from(0.0) || z.im != F::from(0.0)
}

/// `a == b`: both parts are equal.
#[inline(always)]
pub fn eq<F: Float>(a: Complex<F>, b: Complex<F>) -> bool {
    a.re == b.re && a.im == b.im
}

/// `a != b`; true if a part is NaN.
#[inline(always)]
pub fn ne<F: Float>(a: Complex<F>, b: Complex<F>) -> bool {
    !eq(a, b)
}

/// Lexicographic order, real parts first. Unequal real parts decide only if no imaginary
/// part is NaN.
#[inline(always)]
fn quiet_lt<F: Float>(a: Complex<F>, b: Complex<F>) -> bool {
    a.re < b.re && !F::isnan(a.im) && !F::isnan(b.im) || a.re == b.re && a.im < b.im
}

#[inline(always)]
fn quiet_le<F: Float>(a: Complex<F>, b: Complex<F>) -> bool {
    a.re < b.re && !F::isnan(a.im) && !F::isnan(b.im) || a.re == b.re && a.im <= b.im
}

/// The comparison operators of C are invalid for NaN, and NumPy's complex loops report it.
#[inline(always)]
fn check_order<F: Float>(a: Complex<F>, b: Complex<F>) {
    let unordered =
        F::isnan(a.re) || F::isnan(b.re) || a.re == b.re && (F::isnan(a.im) || F::isnan(b.im));
    if unordered {
        fpe::raise(FpFlags::INVALID);
    }
}

/// `a < b` in lexicographic order, real parts first; false if a part that counts is NaN,
/// with INVALID.
#[inline]
pub fn lt<F: Float>(a: Complex<F>, b: Complex<F>) -> bool {
    check_order(a, b);
    quiet_lt(a, b)
}

/// `a <= b`, see [`lt`].
#[inline]
pub fn le<F: Float>(a: Complex<F>, b: Complex<F>) -> bool {
    check_order(a, b);
    quiet_le(a, b)
}

/// `a > b`, see [`lt`].
#[inline]
pub fn gt<F: Float>(a: Complex<F>, b: Complex<F>) -> bool {
    lt(b, a)
}

/// `a >= b`, see [`lt`].
#[inline]
pub fn ge<F: Float>(a: Complex<F>, b: Complex<F>) -> bool {
    le(b, a)
}

/// The larger number in lexicographic order; the first one with a NaN if there is one.
///
/// The loops of this function and the next three clear the flags, as NumPy's do: for NaNs
/// vectorised comparisons raise INVALID.
#[inline]
pub fn maximum<F: Float>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    if isnan(a) || quiet_le(b, a) { a } else { b }
}

/// The smaller number in lexicographic order; the first one with a NaN if there is one.
#[inline]
pub fn minimum<F: Float>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    if isnan(a) || quiet_le(a, b) { a } else { b }
}

/// The larger number in lexicographic order, ignoring one with a NaN if possible.
#[inline]
pub fn fmax<F: Float>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    if isnan(b) || quiet_le(b, a) { a } else { b }
}

/// The smaller number in lexicographic order, ignoring one with a NaN if possible.
#[inline]
pub fn fmin<F: Float>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    if isnan(b) || quiet_le(a, b) { a } else { b }
}

//! Element operations behind NumPy's ufuncs for `complex64` and `complex128`.
//!
//! Ported from the complex sections of `umath/loops.c.src`, `umath/funcs.inc.src`,
//! `umath/clip.cpp` and `npymath/npy_math_complex.c.src`. Functions are named after
//! the ufuncs, like those for real numbers in [`crate::real`].
//!
//! `exp`, `log`, `sqrt`, the trigonometric and hyperbolic functions and their
//! inverses come from the C library where NumPy takes them from there (Linux with
//! glibc, macOS). Everywhere else they come from [`msun`]. Branch cuts, signed zeros
//! and special values follow C99 Annex G either way.
//!
//! # Ordering
//!
//! Complex numbers are compared lexicographically, real part first. A NaN in either
//! part of either argument makes `less`, `greater` and `equal` false, with one
//! exception that NumPy shares: if the real parts are equal, only the imaginary parts
//! are looked at.
//!
//! # Floating point flags
//!
//! These follow the rules in [`crate::real`], with one difference to watch out for:
//! NumPy's loops for `less`, `less_equal`, `greater`, `greater_equal` and `sign` do not
//! clear the flags when the numbers are complex. Comparing with NaN is reported as
//! `invalid`, and so it is here. Loops that have to discard the flags are those of
//! `maximum`, `minimum`, `fmax`, `fmin`, `clip`, `absolute`, `isnan`, `isinf` and
//! `isfinite`.
//!
//! The operators of [`Complex`] give the same results as [`multiply`] and [`divide`],
//! but the compiler may evaluate them with vector instructions whose unused lanes
//! raise flags of their own. The functions here raise what NumPy does.
//!
//! # Arrays
//!
//! NumPy computes products, squares and magnitudes of whole arrays with formulas that
//! round differently. These are [`crate::simd::multiply_c64`] and its neighbours. The
//! functions here are the ones for scalars, for reductions, and for the few arrangements
//! of arrays that the functions in [`crate::simd`] use them for.

pub mod msun;

use crate::complex::Complex;
use crate::float::Float;
use crate::fpstatus;

/// `(a * b, c * d)`, one after the other.
///
/// Compilers like to do such pairs of operations at once, in a single register, and that
/// raises flags for the garbage in the lanes they do not need. The statements behind
/// `opaque` keep their order, so an operation between two of them cannot be merged with
/// one that comes later.
#[inline]
fn products<T: Float>((a, b): (T, T), (c, d): (T, T)) -> Complex<T> {
    let re = (a * b).opaque();
    Complex::new(re, c.opaque() * d)
}

/// `(z.re * k, z.im * k)`, one after the other as in [`products`].
#[inline]
fn scale<T: Float>(z: Complex<T>, k: T) -> Complex<T> {
    products((z.re, k), (z.im, k))
}

/// `np.add`.
#[inline]
pub fn add<T: Float>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    a + b
}

/// `np.subtract`.
#[inline]
pub fn subtract<T: Float>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    a - b
}

/// `np.multiply`: the textbook formula, without C99's special treatment of
/// infinities.
#[inline]
pub fn multiply<T: Float>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    // For `opaque` see `products`.
    let re = (a.re.opaque() * b.re - a.im * b.im).opaque();
    let (ar, ai) = (a.re.opaque(), a.im.opaque());
    Complex::new(re, ar * b.im + ai * b.re)
}

/// `np.divide`: Smith's algorithm.
///
/// Dividing by zero divides both parts by zero, giving infinities or NaN. Raises
/// `invalid` if `b` has a NaN.
///
/// The numerators are a sum and a difference. GCC compiles NumPy to compute both the sum
/// and the difference for both of them, and to pick the ones it needs. If one of the
/// others overflows, NumPy reports `overflow` for a quotient that is correct and finite.
/// This does the same.
#[inline]
pub fn divide<T: Float>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    if isnan(b) {
        // C raises it by comparing the magnitudes.
        fpstatus::raise_invalid();
    }
    let (re_abs, im_abs) = (b.re.abs(), b.im.abs());
    // For `opaque` see `products`. Here it also ties the operations to their branch.
    if re_abs >= im_abs {
        if re_abs == T::ZERO && im_abs == T::ZERO {
            // Divide by zero yields a complex inf or nan.
            let re = (a.re.opaque() / re_abs).opaque();
            return Complex::new(re, a.im.opaque() / im_abs);
        }
        let rat = (b.im.opaque() / b.re).opaque();
        let scl = (T::ONE / (b.re + b.im * rat)).opaque();
        let (x, y) = (
            (a.im.opaque() * rat).opaque(),
            (a.re.opaque() * rat).opaque(),
        );
        let _ = ((a.re.opaque() - x).opaque(), (a.im.opaque() + y).opaque());
        let re = ((a.re.opaque() + x) * scl).opaque();
        Complex::new(re, (a.im.opaque() - y) * scl)
    } else {
        let rat = (b.re.opaque() / b.im).opaque();
        let scl = (T::ONE / (b.im + b.re * rat)).opaque();
        let (x, y) = (
            (a.re.opaque() * rat).opaque(),
            (a.im.opaque() * rat).opaque(),
        );
        let _ = ((x - a.im.opaque()).opaque(), (y + a.re.opaque()).opaque());
        let re = ((x + a.im.opaque()) * scl).opaque();
        Complex::new(re, (y - a.re.opaque()) * scl)
    }
}

/// `np.negative`.
#[inline]
pub fn negative<T: Float>(z: Complex<T>) -> Complex<T> {
    -z
}

/// `np.conjugate`.
#[inline]
pub fn conjugate<T: Float>(z: Complex<T>) -> Complex<T> {
    z.conj()
}

/// `np.square`: `z * z`.
#[inline]
pub fn square<T: Float>(z: Complex<T>) -> Complex<T> {
    // Not `2 * re * im`, which overflows earlier.
    multiply(z, z)
}

/// `np.reciprocal`: `1 / z` with a variant of Smith's algorithm.
///
/// Unlike [`divide`] this has no special case for zero, whose reciprocal is NaN. Raises
/// `invalid` for NaN as well.
#[inline]
pub fn reciprocal<T: Float>(z: Complex<T>) -> Complex<T> {
    if isnan(z) {
        // C raises it by comparing the magnitudes.
        fpstatus::raise_invalid();
    }
    let (re, im) = (z.re, z.im);
    // For `opaque` see `divide`.
    if im.abs() <= re.abs() {
        let r = (im.opaque() / re).opaque();
        let d = (re + im * r).opaque();
        Complex::new((T::ONE / d).opaque(), -r.opaque() / d)
    } else {
        let r = (re.opaque() / im).opaque();
        let d = (re * r + im).opaque();
        Complex::new((r / d).opaque(), (-T::ONE).opaque() / d)
    }
}

/// `np.absolute`: the magnitude, without undue overflow or underflow.
#[inline]
pub fn absolute<T: Float>(z: Complex<T>) -> T {
    z.re.c_hypot(z.im)
}

/// The angle in radians, in `[-pi, pi]` (`np.angle`, the ufunc `_arg`).
#[inline]
pub fn arg<T: Float>(z: Complex<T>) -> T {
    z.im.c_atan2(z.re)
}

/// `np.sign`: `z / abs(z)`, or zero for zero.
///
/// If only one part is infinite the result is that part's direction. NaN in either
/// part, and infinity in both, give NaN in both. The magnitude may raise `overflow` and
/// the division `underflow`.
#[inline]
pub fn sign<T: Float>(z: Complex<T>) -> Complex<T> {
    let nan = Complex::new(T::NAN, T::NAN);
    let unit = |x: T| if x > T::ZERO { T::ONE } else { -T::ONE };
    let abs = absolute(z);
    if abs.is_nan() {
        nan
    } else if abs.is_infinite() {
        match (z.re.is_infinite(), z.im.is_infinite()) {
            (true, true) => nan,
            (true, false) => Complex::new(unit(z.re), T::ZERO),
            // Also taken if both are finite and only hypot overflowed.
            (false, _) => Complex::new(T::ZERO, unit(z.im)),
        }
    } else if abs == T::ZERO {
        Complex::ZERO
    } else {
        // For `opaque` see `products`.
        Complex::new((z.re.opaque() / abs).opaque(), z.im.opaque() / abs)
    }
}

/// `np.rint`: rounds both parts to the nearest integer, ties to even.
#[inline]
pub fn rint<T: Float>(z: Complex<T>) -> Complex<T> {
    Complex::new(crate::real::rint(z.re), crate::real::rint(z.im))
}

/// `np.isnan`: true if either part is NaN.
#[inline]
pub fn isnan<T: Float>(z: Complex<T>) -> bool {
    z.re.is_nan() | z.im.is_nan()
}

/// `np.isinf`: true if either part is infinite, even if the other is NaN.
#[inline]
pub fn isinf<T: Float>(z: Complex<T>) -> bool {
    z.re.is_infinite() | z.im.is_infinite()
}

/// `np.isfinite`: true if both parts are finite.
#[inline]
pub fn isfinite<T: Float>(z: Complex<T>) -> bool {
    z.re.is_finite() & z.im.is_finite()
}

/// `np.equal`.
#[inline]
pub fn equal<T: Float>(a: Complex<T>, b: Complex<T>) -> bool {
    (a.re == b.re) & (a.im == b.im)
}

/// `np.not_equal`: true if either argument has a NaN.
#[inline]
pub fn not_equal<T: Float>(a: Complex<T>, b: Complex<T>) -> bool {
    (a.re != b.re) | (a.im != b.im)
}

/// Whether C's evaluation of `a < b`, `a <= b`, `a > b` or `a >= b` compares a NaN. All
/// four are false then.
#[inline]
fn unordered<T: Float>(a: Complex<T>, b: Complex<T>) -> bool {
    a.re.is_nan() | b.re.is_nan() || a.re == b.re && either_is_nan(a.im, b.im)
}

/// Whether one of two parts is NaN. The compiler must not look at them before it is
/// necessary, because that reports signalling NaNs.
#[inline]
fn either_is_nan<T: Float>(a: T, b: T) -> bool {
    a.opaque().is_nan() | b.opaque().is_nan()
}

/// [`less_equal`] for loops that discard the flags, without branches.
#[inline]
fn quiet_less_equal<T: Float>(a: Complex<T>, b: Complex<T>) -> bool {
    ((a.re < b.re) & !a.im.is_nan() & !b.im.is_nan()) | ((a.re == b.re) & (a.im <= b.im))
}

/// `np.less` in lexicographic order. Raises `invalid` if a NaN had to be compared.
#[inline]
pub fn less<T: Float>(a: Complex<T>, b: Complex<T>) -> bool {
    if unordered(a, b) {
        fpstatus::raise_invalid();
        return false;
    }
    if a.re == b.re {
        // `opaque` prevents a comparison of both parts at once.
        a.im.opaque() < b.im
    } else {
        a.re < b.re && !either_is_nan(a.im, b.im)
    }
}

/// `np.less_equal` in lexicographic order. Raises `invalid` if a NaN had to be
/// compared.
#[inline]
pub fn less_equal<T: Float>(a: Complex<T>, b: Complex<T>) -> bool {
    if unordered(a, b) {
        fpstatus::raise_invalid();
        return false;
    }
    if a.re == b.re {
        a.im.opaque() <= b.im
    } else {
        a.re < b.re && !either_is_nan(a.im, b.im)
    }
}

/// `np.greater` in lexicographic order. Raises `invalid` if a NaN had to be compared.
#[inline]
pub fn greater<T: Float>(a: Complex<T>, b: Complex<T>) -> bool {
    less(b, a)
}

/// `np.greater_equal` in lexicographic order. Raises `invalid` if a NaN had to be
/// compared.
#[inline]
pub fn greater_equal<T: Float>(a: Complex<T>, b: Complex<T>) -> bool {
    less_equal(b, a)
}

/// `np.maximum`: the later value in lexicographic order. An argument with a NaN wins,
/// `a` before `b`. Equal values give `a`.
#[inline]
pub fn maximum<T: Float>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    if isnan(a) || quiet_less_equal(b, a) {
        a
    } else {
        b
    }
}

/// `np.minimum`: the earlier value in lexicographic order. An argument with a NaN
/// wins, `a` before `b`. Equal values give `a`.
#[inline]
pub fn minimum<T: Float>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    if isnan(a) || quiet_less_equal(a, b) {
        a
    } else {
        b
    }
}

/// `np.fmax`: the later value in lexicographic order, ignoring an argument with a NaN.
/// Equal values, and two NaN, give `a`.
#[inline]
pub fn fmax<T: Float>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    if isnan(b) || quiet_less_equal(b, a) {
        a
    } else {
        b
    }
}

/// `np.fmin`: the earlier value in lexicographic order, ignoring an argument with a
/// NaN. Equal values, and two NaN, give `a`.
#[inline]
pub fn fmin<T: Float>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    if isnan(b) || quiet_less_equal(a, b) {
        a
    } else {
        b
    }
}

/// `np.clip`: `min` first, then `max`, in lexicographic order.
///
/// Equal values give the bound. This differs from [`maximum`] and [`minimum`] in the
/// NaN rules as well: `clip.cpp` compares without looking for NaN in the parts that do
/// not decide.
#[inline]
pub fn clip<T: Float>(z: Complex<T>, min: Complex<T>, max: Complex<T>) -> Complex<T> {
    let less = |a: Complex<T>, b: Complex<T>| {
        if a.re == b.re {
            a.im < b.im
        } else {
            a.re < b.re
        }
    };
    let z = if isnan(z) || less(min, z) { z } else { min };
    if isnan(z) || less(z, max) { z } else { max }
}

/// Truth value in the sense of `bool(z)`: true if either part is not zero.
#[inline]
pub fn is_nonzero<T: Float>(z: Complex<T>) -> bool {
    (z.re != T::ZERO) | (z.im != T::ZERO)
}

/// `np.logical_and`.
///
/// Like NumPy's compiled code, this looks at the imaginary part of `a` first, and at the
/// next number only if it matters. The others look at both. This makes a difference for
/// signalling NaNs, which are reported.
#[inline]
pub fn logical_and<T: Float>(a: Complex<T>, b: Complex<T>) -> bool {
    if a.im == T::ZERO && a.re.opaque() == T::ZERO {
        return false;
    }
    (b.re.opaque() != T::ZERO) | (b.im.opaque() != T::ZERO)
}

/// `np.logical_or`.
#[inline]
pub fn logical_or<T: Float>(a: Complex<T>, b: Complex<T>) -> bool {
    is_nonzero(a) | is_nonzero(b)
}

/// `np.logical_xor`.
#[inline]
pub fn logical_xor<T: Float>(a: Complex<T>, b: Complex<T>) -> bool {
    is_nonzero(a) ^ is_nonzero(b)
}

/// `np.logical_not`.
#[inline]
pub fn logical_not<T: Float>(z: Complex<T>) -> bool {
    !is_nonzero(z)
}

/// `np.log2`.
#[inline]
pub fn log2<T: Float>(z: Complex<T>) -> Complex<T> {
    scale(log(z), T::from_f64(core::f64::consts::LOG2_E))
}

/// `np.log10`.
#[inline]
pub fn log10<T: Float>(z: Complex<T>) -> Complex<T> {
    scale(log(z), T::from_f64(core::f64::consts::LOG10_E))
}

/// `np.log1p`: `log(1 + z)`.
///
/// NumPy evaluates this as `log(hypot(re + 1, im))`, so despite its name the function
/// is not accurate for small `z`.
#[inline]
pub fn log1p<T: Float>(z: Complex<T>) -> Complex<T> {
    let re = z.re + T::ONE;
    Complex::new(re.c_hypot(z.im).c_log(), z.im.c_atan2(re))
}

/// `np.exp2`: `2 ** z`.
#[inline]
pub fn exp2<T: Float>(z: Complex<T>) -> Complex<T> {
    exp(scale(z, T::LN_2))
}

/// `np.expm1`: `exp(z) - 1`.
#[inline]
pub fn expm1<T: Float>(z: Complex<T>) -> Complex<T> {
    let a = (z.im / T::TWO).c_sin();
    // For `opaque` see `products`. The calls keep their place as well.
    let re = (z.re.c_expm1() * z.im.c_cos() - T::TWO * a * a).opaque();
    Complex::new(re, z.re.c_exp() * z.im.c_sin())
}

/// `np.power` (`npy_cpow`).
///
/// `z ** 0` is 1 and `0 ** w` is 0 if the real part of `w` is positive; otherwise it is
/// NaN and raises `invalid`. Integer exponents between -100 and 100 are evaluated by
/// repeated multiplication, everything else by the C library.
///
/// Arrays and scalars share this function; there are no shortcuts for a constant
/// exponent as in [`crate::real::PowerKernel`].
#[inline]
pub fn power<T: Float>(z: Complex<T>, w: Complex<T>) -> Complex<T> {
    power_with(z, w, T::c_cpow)
}

// NumPy handles zeros and small integer powers before calling either
// the C library or its replacement. Keep both paths in lockstep.
#[inline]
fn power_with<T: Float>(
    z: Complex<T>,
    w: Complex<T>,
    general: impl FnOnce(Complex<T>, Complex<T>) -> Complex<T>,
) -> Complex<T> {
    if w.re == T::ZERO && w.im == T::ZERO {
        return Complex::ONE;
    }
    if z.re == T::ZERO && z.im == T::ZERO {
        if w.re > T::ZERO {
            return Complex::ZERO;
        }
        fpstatus::raise_invalid();
        return Complex::new(T::NAN, T::NAN);
    }
    if w.im == T::ZERO {
        if w.re.is_nan() {
            // C raises it by comparing with the limits below.
            fpstatus::raise_invalid();
        } else if w.re.abs() < T::from_f64(100.0) && w.re.trunc() == w.re {
            return power_small_int(z, w.re.to_f64() as i32);
        }
    }
    general(z, w)
}

/// `z ** n` by repeated multiplication, for `0 < |n| < 100`.
#[inline]
fn power_small_int<T: Float>(z: Complex<T>, n: i32) -> Complex<T> {
    // The first few are unrolled to handle infinities better.
    match n {
        1 => return z,
        2 => return multiply(z, z),
        3 => return multiply(z, multiply(z, z)),
        _ => {}
    }
    let mut result = Complex::ONE;
    let mut p = z;
    let count = n.unsigned_abs();
    let mut mask = 1;
    loop {
        if count & mask != 0 {
            result = multiply(result, p);
        }
        mask <<= 1;
        if count < mask {
            break;
        }
        p = multiply(p, p);
    }
    if n < 0 {
        divide(Complex::ONE, result)
    } else {
        result
    }
}

macro_rules! libm_functions {
    ($($(#[$doc:meta])* $name:ident => $method:ident;)*) => {$(
        $(#[$doc])*
        #[inline]
        pub fn $name<T: Float>(z: Complex<T>) -> Complex<T> {
            T::$method(z)
        }
    )*};
}

libm_functions! {
    /// `np.exp`.
    exp => c_cexp;
    /// `np.log`: the principal value, with the branch cut along the negative real axis.
    log => c_clog;
    /// `np.sqrt`: the root with a non-negative real part.
    sqrt => c_csqrt;
    /// `np.sin`.
    sin => c_csin;
    /// `np.cos`.
    cos => c_ccos;
    /// `np.tan`.
    tan => c_ctan;
    /// `np.sinh`.
    sinh => c_csinh;
    /// `np.cosh`.
    cosh => c_ccosh;
    /// `np.tanh`.
    tanh => c_ctanh;
    /// `np.arcsin`, with branch cuts along the real axis outside of `[-1, 1]`.
    arcsin => c_casin;
    /// `np.arccos`, with branch cuts along the real axis outside of `[-1, 1]`.
    arccos => c_cacos;
    /// `np.arctan`, with branch cuts along the imaginary axis outside of `[-i, i]`.
    arctan => c_catan;
    /// `np.arcsinh`, with branch cuts along the imaginary axis outside of `[-i, i]`.
    arcsinh => c_casinh;
    /// `np.arccosh`, with the branch cut along the real axis below 1.
    arccosh => c_cacosh;
    /// `np.arctanh`, with branch cuts along the real axis outside of `[-1, 1]`.
    arctanh => c_catanh;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::c64;
    use crate::fpstatus::FpFlags;

    #[test]
    fn fallback_power_uses_numpy_rules_before_the_logarithm() {
        let zero = c64::new(-0.0, 0.0);
        for (z, w, expected) in [
            (zero, zero, c64::ONE),
            (zero, c64::new(1.0, 2.0), c64::ZERO),
            (c64::new(3.0, 4.0), c64::new(2.0, 0.0), c64::new(-7.0, 24.0)),
            (
                c64::new(2.0, 0.0),
                c64::new(-3.0, 0.0),
                c64::new(0.125, 0.0),
            ),
        ] {
            let (value, flags) = fpstatus::capture(|| msun::power(z, w));
            assert_eq!(value, expected);
            assert_eq!(flags, FpFlags::NONE);
        }
        let (value, flags) = fpstatus::capture(|| msun::power(zero, c64::new(-1.0, 0.0)));
        assert!(value.re.is_nan() && value.im.is_nan());
        assert_eq!(flags, FpFlags::INVALID);
    }

    /// Signalling NaNs are reported if NumPy's compiled code looks at them.
    #[test]
    fn parts_that_are_compared() {
        const S: f32 = f32::from_bits(0x7fa0_0000);
        const ZERO: c64 = c64::new(0.0, 0.0);
        let [less, less_equal, logical_and]: [fn(c64, c64) -> bool; 3] =
            [less, less_equal, logical_and];
        for (f, a, b, is_reported) in [
            (less, c64::new(1.0, S), ZERO, false),
            (less, c64::new(-1.0, S), ZERO, true),
            (less_equal, ZERO, c64::new(-1.0, S), false),
            (less_equal, ZERO, c64::new(0.0, S), true),
            (logical_and, ZERO, c64::new(S, S), false),
            (logical_and, c64::new(S, 1.0), ZERO, false),
            (logical_and, c64::new(1.0, S), ZERO, true),
        ] {
            let (result, flags) = fpstatus::capture(|| f(a, b));
            assert!(!result, "{a:?} {b:?}");
            assert_eq!(flags.contains(FpFlags::INVALID), is_reported, "{a:?} {b:?}");
        }
    }

    /// See [`divide`]. The numbers come from NumPy.
    #[test]
    fn quotients_near_the_limit_report_overflow() {
        let (a, b) = (
            c64::new(-1.985524e38, -1.5780771e38),
            c64::new(-3.4899557, -3.867007),
        );
        let (quotient, flags) = fpstatus::capture(|| divide(a, b));
        assert_eq!(
            (quotient, flags),
            (c64::new(4.8028487e37, -7.9997525e36), FpFlags::OVERFLOW)
        );
        let half = c64::new(a.re / 2.0, a.im / 2.0);
        let (quotient, flags) = fpstatus::capture(|| divide(half, b));
        assert_eq!(
            (quotient, flags),
            (c64::new(2.4014244e37, -3.9998763e36), FpFlags::NONE)
        );
    }
}

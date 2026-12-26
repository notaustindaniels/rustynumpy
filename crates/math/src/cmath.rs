//! Complex functions (`npymath/npy_math_complex.c.src`, the `nc_*` functions of
//! `umath/funcs.inc.src` and the scalar operations of the complex loops in `umath/loops.c.src`).
//!
//! The functions of C99 keep their C names (`cexp`, `csqrt`, `cacosh`, ...) and are generic
//! over [`Float`], that is for `c64` and `c128`. Like NumPy this module calls those of the C
//! library where it has good ones, so that with the same library the results and errors are the
//! same bit for bit. Elsewhere it uses a port of NumPy's own versions, which differ from
//! common C libraries in the last bits, in some special values and in some error flags.
//!
//! ```
//! use rustynumpy_math::{c128, cmath};
//!
//! assert_eq!(cmath::csqrt(c128::new(-4.0, 0.0)), c128::new(0.0, 2.0));
//! assert_eq!(cmath::cpow(c128::new(0.0, 1.0), c128::new(2.0, 0.0)), c128::new(-1.0, 0.0));
//! ```

use num_complex::Complex;

use crate::fpe::{self, FpFlags};
use crate::real::Float;

mod arith;
mod clib;
#[doc(hidden)]
pub mod fallback;
mod inverse;

pub use arith::*;
pub(crate) use clib::Library;

macro_rules! library_functions {
    ($($(#[$doc:meta])* $name:ident;)*) => {$(
        $(#[$doc])*
        #[inline(always)]
        pub fn $name<F: Float>(z: Complex<F>) -> Complex<F> {
            F::$name(z)
        }
    )*};
}

library_functions! {
    /// `e**z`.
    cexp;
    /// Natural logarithm; the imaginary part is in `[-pi, pi]`. DIVIDE for 0.
    clog;
    /// Square root in the right half plane; the imaginary part has the sign of that of `z`.
    csqrt;
    /// Cosine.
    ccos;
    /// Sine.
    csin;
    /// Tangent.
    ctan;
    /// Hyperbolic cosine.
    ccosh;
    /// Hyperbolic sine.
    csinh;
    /// Hyperbolic tangent.
    ctanh;
    /// Inverse cosine, with the real part in `[0, pi]`.
    cacos;
    /// Inverse sine, with the real part in `[-pi/2, pi/2]`.
    casin;
    /// Inverse tangent, with the real part in `[-pi/2, pi/2]`.
    catan;
    /// Inverse hyperbolic cosine, with a real part of at least 0.
    cacosh;
    /// Inverse hyperbolic sine, with the imaginary part in `[-pi/2, pi/2]`.
    casinh;
    /// Inverse hyperbolic tangent, with the imaginary part in `[-pi/2, pi/2]`.
    catanh;
}

/// `(z.re * factor, z.im * factor)`.
#[inline(always)]
fn scale<F: Float>(z: Complex<F>, factor: F) -> Complex<F> {
    let (re, im) = multiply_both((z.re, z.im), (factor, factor));
    Complex::new(re, im)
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

/// `a**b`. Any power 0 is 1; 0 to another power is 0 if the real part of `b` is positive,
/// otherwise NaN with INVALID. Integers between -100 and 100 are computed by multiplication.
#[inline]
pub fn cpow<F: Float>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    power(a, b, F::cpow)
}

/// [`cpow`], given the function for everything that is not a special case.
#[inline(always)]
fn power<F: Float>(
    a: Complex<F>,
    b: Complex<F>,
    general: impl Fn(Complex<F>, Complex<F>) -> Complex<F>,
) -> Complex<F> {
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
    general(a, b)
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

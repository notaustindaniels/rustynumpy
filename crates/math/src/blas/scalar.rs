//! The scalar types BLAS and LAPACK are generic over: `f32`, `f64`, `c64`,
//! `c128` (the `s`, `d`, `c` and `z` variants of `f2c_blas.c`).

use std::fmt::{Debug, Display};
use std::iter::Sum;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use num_complex::Complex;

use super::kernel::Dispatch;

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for num_complex::Complex<f32> {}
    impl Sealed for num_complex::Complex<f64> {}
}

/// A matrix element: `f32`, `f64`, `c64` or `c128`.
///
/// `*` and `/` are the plain formulas; use [`BlasScalar::safe_div`] where
/// LAPACK divides complex numbers.
pub trait BlasScalar:
    sealed::Sealed
    + Dispatch
    + Copy
    + Send
    + Sync
    + Debug
    + Display
    + Default
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + Sum
    + 'static
{
    /// `f32` or `f64`.
    type Real: RealScalar;

    /// The number 0.
    const ZERO: Self;
    /// The number 1.
    const ONE: Self;
    /// True for `c64` and `c128`.
    const IS_COMPLEX: bool;

    /// [`BlasScalar::ZERO`]
    #[inline(always)]
    fn zero() -> Self {
        Self::ZERO
    }
    /// [`BlasScalar::ONE`]
    #[inline(always)]
    fn one() -> Self {
        Self::ONE
    }
    /// Spacing of the real type at 1 (`2^-23` or `2^-52`).
    #[inline(always)]
    fn epsilon() -> Self::Real {
        Self::Real::EPSILON
    }

    /// The number `re + 0i`.
    fn from_real(re: Self::Real) -> Self;
    /// The number `re + im i`; real types drop `im`.
    fn from_parts(re: Self::Real, im: Self::Real) -> Self;
    /// Nearest number to `v`.
    fn from_f64(v: f64) -> Self {
        Self::from_real(Self::Real::from_f64_real(v))
    }
    /// Real part; the number itself for real types.
    fn real(self) -> Self::Real;
    /// Imaginary part; zero for real types.
    fn imag(self) -> Self::Real;
    /// Complex conjugate; the number itself for real types.
    fn conj(self) -> Self;
    /// `conj()` if `yes`.
    #[inline(always)]
    fn conj_if(self, yes: bool) -> Self {
        if Self::IS_COMPLEX && yes { self.conj() } else { self }
    }
    /// Modulus, computed without intermediate overflow.
    fn abs(self) -> Self::Real;
    /// `|re| + |im|`, the magnitude BLAS uses for pivoting.
    fn abs1(self) -> Self::Real;
    /// `re^2 + im^2`.
    fn abs_sqr(self) -> Self::Real;
    /// Multiply by a real number.
    fn scale(self, by: Self::Real) -> Self;
    /// Divide by a real number.
    fn unscale(self, by: Self::Real) -> Self;
    /// Quotient without intermediate overflow: Smith's algorithm, as in
    /// f2c's `z_div`. Plain division for real types.
    fn safe_div(self, by: Self) -> Self;
    /// `1 / self` through [`BlasScalar::safe_div`].
    fn recip(self) -> Self {
        Self::ONE.safe_div(self)
    }
    /// True if a component is NaN.
    fn is_nan(self) -> bool;
    /// True if all components are finite.
    fn is_finite(self) -> bool;
}

/// `f32` or `f64`, with the functions LAPACK needs.
///
/// Has its own method names instead of extending `num_traits::Float`, so that
/// calls stay unambiguous in code generic over [`BlasScalar`].
pub trait RealScalar: BlasScalar<Real = Self> + PartialOrd {
    /// Spacing at 1 (`2^-23` or `2^-52`).
    const EPSILON: Self;
    /// Smallest normal number.
    const MIN_POSITIVE: Self;
    /// Largest finite number.
    const MAX: Self;
    /// Positive infinity.
    const INFINITY: Self;
    /// A quiet NaN.
    const NAN: Self;
    /// The nearest number to pi.
    const PI: Self;
    /// Bits of the significand, including the hidden one.
    const DIGITS: i32;
    /// `MIN_POSITIVE` is `2^(MIN_EXP - 1)`.
    const MIN_EXP: i32;
    /// `MAX` is just below `2^MAX_EXP`.
    const MAX_EXP: i32;

    /// Nearest number to `v`.
    fn from_f64_real(v: f64) -> Self;
    /// Nearest number to `v`.
    fn from_usize(v: usize) -> Self;
    /// The same number in double precision.
    fn to_f64(self) -> f64;
    /// Square root, correctly rounded.
    fn sqrt(self) -> Self;
    /// `sqrt(self^2 + other^2)` without intermediate overflow.
    fn hypot(self, other: Self) -> Self;
    /// Magnitude of `self`, sign of `sign`: Fortran's `SIGN`.
    fn copysign(self, sign: Self) -> Self;
    /// `if self >= other { self } else { other }`, as f2c translates `MAX`.
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        if self >= other { self } else { other }
    }
    /// `if self <= other { self } else { other }`, as f2c translates `MIN`.
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        if self <= other { self } else { other }
    }
    /// `self` to an integer power.
    fn powi(self, n: i32) -> Self;
    /// `self` to the power `p`.
    fn powf(self, p: Self) -> Self;
    /// `e` to the power `self`.
    fn exp(self) -> Self;
    /// Natural logarithm.
    fn ln(self) -> Self;
    /// Logarithm to base 2.
    fn log2(self) -> Self;
    /// Sine of an angle in radians.
    fn sin(self) -> Self;
    /// Cosine of an angle in radians.
    fn cos(self) -> Self;
    /// Angle of the point `(x, self)`, in radians.
    fn atan2(self, x: Self) -> Self;
    /// Largest integer that is not above `self`.
    fn floor(self) -> Self;
    /// Smallest integer that is not below `self`.
    fn ceil(self) -> Self;
    /// Nearest integer, halfway cases away from zero: Fortran's `NINT`.
    fn round(self) -> Self;
    /// `self` without its fraction.
    fn trunc(self) -> Self;
    /// True for both infinities.
    fn is_infinite(self) -> bool;
    /// `self * a + b` with one rounding.
    fn mul_add(self, a: Self, b: Self) -> Self;
}

macro_rules! real_scalar {
    ($t:ident) => {
        impl BlasScalar for $t {
            type Real = $t;
            const ZERO: $t = 0.0;
            const ONE: $t = 1.0;
            const IS_COMPLEX: bool = false;

            #[inline(always)]
            fn from_real(re: $t) -> $t {
                re
            }
            #[inline(always)]
            fn from_parts(re: $t, _im: $t) -> $t {
                re
            }
            #[inline(always)]
            fn real(self) -> $t {
                self
            }
            #[inline(always)]
            fn imag(self) -> $t {
                0.0
            }
            #[inline(always)]
            fn conj(self) -> $t {
                self
            }
            #[inline(always)]
            fn abs(self) -> $t {
                $t::abs(self)
            }
            #[inline(always)]
            fn abs1(self) -> $t {
                $t::abs(self)
            }
            #[inline(always)]
            fn abs_sqr(self) -> $t {
                self * self
            }
            #[inline(always)]
            fn scale(self, by: $t) -> $t {
                self * by
            }
            #[inline(always)]
            fn unscale(self, by: $t) -> $t {
                self / by
            }
            #[inline(always)]
            fn safe_div(self, by: $t) -> $t {
                self / by
            }
            #[inline(always)]
            fn is_nan(self) -> bool {
                $t::is_nan(self)
            }
            #[inline(always)]
            fn is_finite(self) -> bool {
                $t::is_finite(self)
            }
        }

        impl RealScalar for $t {
            const EPSILON: $t = $t::EPSILON;
            const MIN_POSITIVE: $t = $t::MIN_POSITIVE;
            const MAX: $t = $t::MAX;
            const INFINITY: $t = $t::INFINITY;
            const NAN: $t = $t::NAN;
            const PI: $t = std::$t::consts::PI;
            const DIGITS: i32 = $t::MANTISSA_DIGITS as i32;
            const MIN_EXP: i32 = $t::MIN_EXP;
            const MAX_EXP: i32 = $t::MAX_EXP;

            #[inline(always)]
            fn from_f64_real(v: f64) -> $t {
                v as $t
            }
            #[inline(always)]
            fn from_usize(v: usize) -> $t {
                v as $t
            }
            #[inline(always)]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline(always)]
            fn sqrt(self) -> $t {
                $t::sqrt(self)
            }
            #[inline]
            fn hypot(self, other: $t) -> $t {
                $t::hypot(self, other)
            }
            #[inline(always)]
            fn copysign(self, sign: $t) -> $t {
                $t::copysign(self, sign)
            }
            #[inline]
            fn powi(self, n: i32) -> $t {
                $t::powi(self, n)
            }
            #[inline]
            fn powf(self, p: $t) -> $t {
                $t::powf(self, p)
            }
            #[inline]
            fn exp(self) -> $t {
                $t::exp(self)
            }
            #[inline]
            fn ln(self) -> $t {
                $t::ln(self)
            }
            #[inline]
            fn log2(self) -> $t {
                $t::log2(self)
            }
            #[inline]
            fn sin(self) -> $t {
                $t::sin(self)
            }
            #[inline]
            fn cos(self) -> $t {
                $t::cos(self)
            }
            #[inline]
            fn atan2(self, x: $t) -> $t {
                $t::atan2(self, x)
            }
            #[inline]
            fn floor(self) -> $t {
                $t::floor(self)
            }
            #[inline]
            fn ceil(self) -> $t {
                $t::ceil(self)
            }
            #[inline]
            fn round(self) -> $t {
                $t::round(self)
            }
            #[inline]
            fn trunc(self) -> $t {
                $t::trunc(self)
            }
            #[inline(always)]
            fn is_infinite(self) -> bool {
                $t::is_infinite(self)
            }
            #[inline(always)]
            fn mul_add(self, a: $t, b: $t) -> $t {
                $t::mul_add(self, a, b)
            }
        }

        impl BlasScalar for Complex<$t> {
            type Real = $t;
            const ZERO: Self = Complex { re: 0.0, im: 0.0 };
            const ONE: Self = Complex { re: 1.0, im: 0.0 };
            const IS_COMPLEX: bool = true;

            #[inline(always)]
            fn from_real(re: $t) -> Self {
                Complex { re, im: 0.0 }
            }
            #[inline(always)]
            fn from_parts(re: $t, im: $t) -> Self {
                Complex { re, im }
            }
            #[inline(always)]
            fn real(self) -> $t {
                self.re
            }
            #[inline(always)]
            fn imag(self) -> $t {
                self.im
            }
            #[inline(always)]
            fn conj(self) -> Self {
                Complex { re: self.re, im: -self.im }
            }
            #[inline]
            fn abs(self) -> $t {
                self.re.hypot(self.im)
            }
            #[inline(always)]
            fn abs1(self) -> $t {
                self.re.abs() + self.im.abs()
            }
            #[inline(always)]
            fn abs_sqr(self) -> $t {
                self.re * self.re + self.im * self.im
            }
            #[inline(always)]
            fn scale(self, by: $t) -> Self {
                Complex { re: self.re * by, im: self.im * by }
            }
            #[inline(always)]
            fn unscale(self, by: $t) -> Self {
                Complex { re: self.re / by, im: self.im / by }
            }
            #[inline]
            fn safe_div(self, by: Self) -> Self {
                if by.re.abs() <= by.im.abs() {
                    let ratio = by.re / by.im;
                    let den = by.im * (1.0 + ratio * ratio);
                    Complex {
                        re: (self.re * ratio + self.im) / den,
                        im: (self.im * ratio - self.re) / den,
                    }
                } else {
                    let ratio = by.im / by.re;
                    let den = by.re * (1.0 + ratio * ratio);
                    Complex {
                        re: (self.re + self.im * ratio) / den,
                        im: (self.im - self.re * ratio) / den,
                    }
                }
            }
            #[inline(always)]
            fn is_nan(self) -> bool {
                self.re.is_nan() || self.im.is_nan()
            }
            #[inline(always)]
            fn is_finite(self) -> bool {
                self.re.is_finite() && self.im.is_finite()
            }
        }
    };
}
real_scalar!(f32);
real_scalar!(f64);

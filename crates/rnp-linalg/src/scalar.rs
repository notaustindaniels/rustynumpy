//! The element types of linear algebra: `f32`, `f64`, `c64` and `c128`.
//!
//! LAPACK ships every routine four times (the `s`, `d`, `c` and `z` variants in
//! `numpy/linalg/lapack_lite/f2c_*.c`). Here each algorithm is written once over
//! [`Scalar`], or over [`Real`] when it only ever sees real numbers, with
//! conjugation turning into a no-op for the real types.

use crate::blas::simd::SimdReal;
use core::fmt::Debug;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use rnp_math::{Complex, Float};

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for rnp_math::c64 {}
    impl Sealed for rnp_math::c128 {}
}

/// A real or complex floating point element.
///
/// Sealed: implemented for `f32`, `f64`, [`c64`](rnp_math::c64) and
/// [`c128`](rnp_math::c128) only, all of which are stored as [`Self::PARTS`]
/// consecutive values of [`Self::Real`].
pub trait Scalar:
    sealed::Sealed
    + Copy
    + Default
    + PartialEq
    + Debug
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
{
    /// The type of the real and imaginary parts.
    type Real: Real;
    /// Whether the type has an imaginary part.
    const COMPLEX: bool;
    /// Number of `Real` values that make up one element: 1 or 2.
    const PARTS: usize;

    /// Builds an element from its parts; real types ignore `im`.
    fn new(re: Self::Real, im: Self::Real) -> Self;
    /// Real part.
    fn re(self) -> Self::Real;
    /// Imaginary part, zero for real types.
    fn im(self) -> Self::Real;
    /// Complex conjugate, the identity for real types.
    fn conj(self) -> Self;
    /// Product with a real number.
    fn mul_real(self, k: Self::Real) -> Self;
    /// Magnitude, computed without undue overflow (`ABS` in LAPACK).
    fn modulus(self) -> Self::Real;
    /// `|re| + |im|`, the cheap magnitude LAPACK calls `CABS1`.
    fn abs1(self) -> Self::Real;
    /// Whether any part is NaN.
    fn has_nan(self) -> bool;

    /// Additive identity.
    #[inline(always)]
    fn zero() -> Self {
        Self::from_real(Self::Real::ZERO)
    }
    /// Multiplicative identity.
    #[inline(always)]
    fn one() -> Self {
        Self::from_real(Self::Real::ONE)
    }
    /// Converts a real number.
    #[inline(always)]
    fn from_real(re: Self::Real) -> Self {
        Self::new(re, Self::Real::ZERO)
    }
    /// Quotient by a real number.
    #[inline(always)]
    fn div_real(self, k: Self::Real) -> Self {
        Self::new(self.re() / k, self.im() / k)
    }
    /// Squared magnitude.
    #[inline(always)]
    fn norm_sqr(self) -> Self::Real {
        if Self::COMPLEX {
            self.re() * self.re() + self.im() * self.im()
        } else {
            self.re() * self.re()
        }
    }
    /// `conj(self)` if `yes`, else `self`.
    #[inline(always)]
    fn conj_if(self, yes: bool) -> Self {
        if yes { self.conj() } else { self }
    }
}

/// A real element: `f32` or `f64`, with LAPACK's machine constants.
pub trait Real: Float + Scalar<Real = Self> + SimdReal {
    /// Relative rounding error, `DLAMCH('Epsilon')`: half of `Float::EPSILON`.
    const EPS: Self;
    /// `DLAMCH('Precision')`: `EPS` times the base.
    const PREC: Self;
    /// Smallest number whose reciprocal does not overflow, `DLAMCH('Safe minimum')`.
    const SAFE_MIN: Self;
}

macro_rules! impl_real {
    ($t:ident) => {
        impl Scalar for $t {
            type Real = $t;
            const COMPLEX: bool = false;
            const PARTS: usize = 1;

            #[inline(always)]
            fn new(re: $t, _im: $t) -> $t {
                re
            }
            #[inline(always)]
            fn re(self) -> $t {
                self
            }
            #[inline(always)]
            fn im(self) -> $t {
                0.0
            }
            #[inline(always)]
            fn conj(self) -> $t {
                self
            }
            #[inline(always)]
            fn mul_real(self, k: $t) -> $t {
                self * k
            }
            #[inline(always)]
            fn modulus(self) -> $t {
                $t::abs(self)
            }
            #[inline(always)]
            fn abs1(self) -> $t {
                $t::abs(self)
            }
            #[inline(always)]
            fn has_nan(self) -> bool {
                $t::is_nan(self)
            }
        }

        impl Real for $t {
            const EPS: $t = $t::EPSILON * 0.5;
            const PREC: $t = $t::EPSILON;
            const SAFE_MIN: $t = $t::MIN_POSITIVE;
        }

        impl Scalar for Complex<$t> {
            type Real = $t;
            const COMPLEX: bool = true;
            const PARTS: usize = 2;

            #[inline(always)]
            fn new(re: $t, im: $t) -> Self {
                Complex { re, im }
            }
            #[inline(always)]
            fn re(self) -> $t {
                self.re
            }
            #[inline(always)]
            fn im(self) -> $t {
                self.im
            }
            #[inline(always)]
            fn conj(self) -> Self {
                Complex {
                    re: self.re,
                    im: -self.im,
                }
            }
            #[inline(always)]
            fn mul_real(self, k: $t) -> Self {
                Complex {
                    re: self.re * k,
                    im: self.im * k,
                }
            }
            #[inline]
            fn modulus(self) -> $t {
                $t::hypot(self.re, self.im)
            }
            #[inline(always)]
            fn abs1(self) -> $t {
                $t::abs(self.re) + $t::abs(self.im)
            }
            #[inline(always)]
            fn has_nan(self) -> bool {
                $t::is_nan(self.re) || $t::is_nan(self.im)
            }
        }
    };
}

impl_real!(f32);
impl_real!(f64);

/// Fortran's `SIGN(a, b)`: the magnitude of `a` with the sign of `b`.
#[inline(always)]
pub(crate) fn sign<R: Real>(a: R, b: R) -> R {
    Float::copysign(Float::abs(a), b)
}

/// Fortran's `MAX(a, b)` the way gfortran compiles it: `b` unless `a > b`. That
/// decides what becomes of NaN, on which some of LAPACK's branches depend.
#[inline(always)]
pub(crate) fn fmax<R: Real>(a: R, b: R) -> R {
    if a > b { a } else { b }
}

/// Fortran's `MIN(a, b)`: `b` unless `a < b`. See [`fmax`].
#[inline(always)]
pub(crate) fn fmin<R: Real>(a: R, b: R) -> R {
    if a < b { a } else { b }
}

/// Shorthand for a literal in generic code.
#[inline(always)]
pub(crate) fn lit<R: Real>(x: f64) -> R {
    R::from_f64(x)
}

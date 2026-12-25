//! A trait over `f32` and `f64` for generic numeric kernels.

use crate::libm::CMath;
use core::fmt::{Debug, Display, LowerExp};
use core::iter::{Product, Sum};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Rem, Sub, SubAssign};

/// Operations shared by `f32` and `f64`.
///
/// Elementary functions come from the platform's math library, which is also what
/// NumPy falls back to when it has no SIMD version.
pub trait Float:
    CMath
    + Copy
    + Default
    + PartialEq
    + PartialOrd
    + Debug
    + Display
    + LowerExp
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Rem<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + Sum
    + Product
{
    const ZERO: Self;
    const ONE: Self;
    const TWO: Self;
    const HALF: Self;
    const EPSILON: Self;
    const MIN_POSITIVE: Self;
    const MAX: Self;
    const INFINITY: Self;
    const NEG_INFINITY: Self;
    const NAN: Self;
    const PI: Self;
    const LN_2: Self;
    const LN_10: Self;
    const MANTISSA_DIGITS: u32;

    fn from_f64(x: f64) -> Self;
    fn to_f64(self) -> f64;
    fn from_f32(x: f32) -> Self;
    fn to_f32(self) -> f32;
    fn from_usize(x: usize) -> Self;
    fn from_i64(x: i64) -> Self;

    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn cbrt(self) -> Self;
    fn hypot(self, other: Self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn sin_cos(self) -> (Self, Self);
    fn tan(self) -> Self;
    fn asin(self) -> Self;
    fn acos(self) -> Self;
    fn atan(self) -> Self;
    fn atan2(self, other: Self) -> Self;
    fn sinh(self) -> Self;
    fn cosh(self) -> Self;
    fn tanh(self) -> Self;
    fn asinh(self) -> Self;
    fn acosh(self) -> Self;
    fn atanh(self) -> Self;
    fn exp(self) -> Self;
    fn exp2(self) -> Self;
    fn exp_m1(self) -> Self;
    fn ln(self) -> Self;
    fn ln_1p(self) -> Self;
    fn log2(self) -> Self;
    fn log10(self) -> Self;
    fn powf(self, e: Self) -> Self;
    fn powi(self, e: i32) -> Self;
    fn floor(self) -> Self;
    fn ceil(self) -> Self;
    fn trunc(self) -> Self;
    /// Rounds to the nearest integer, ties to even (C's `rint`).
    fn rint(self) -> Self;
    fn copysign(self, sign: Self) -> Self;
    fn max(self, other: Self) -> Self;
    fn min(self, other: Self) -> Self;
    /// `self * a + b` with a single rounding. Slow without hardware FMA.
    fn mul_add(self, a: Self, b: Self) -> Self;
    fn is_nan(self) -> bool;
    fn is_infinite(self) -> bool;
    fn is_finite(self) -> bool;
    fn is_sign_negative(self) -> bool;
}

macro_rules! impl_float {
    ($t:ident) => {
        impl Float for $t {
            const ZERO: $t = 0.0;
            const ONE: $t = 1.0;
            const TWO: $t = 2.0;
            const HALF: $t = 0.5;
            const EPSILON: $t = $t::EPSILON;
            const MIN_POSITIVE: $t = $t::MIN_POSITIVE;
            const MAX: $t = $t::MAX;
            const INFINITY: $t = $t::INFINITY;
            const NEG_INFINITY: $t = $t::NEG_INFINITY;
            const NAN: $t = $t::NAN;
            const PI: $t = core::f64::consts::PI as $t;
            const LN_2: $t = core::f64::consts::LN_2 as $t;
            const LN_10: $t = core::f64::consts::LN_10 as $t;
            const MANTISSA_DIGITS: u32 = $t::MANTISSA_DIGITS;

            #[inline]
            fn from_f64(x: f64) -> $t {
                x as $t
            }
            #[inline]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline]
            fn from_f32(x: f32) -> $t {
                x as $t
            }
            #[inline]
            fn to_f32(self) -> f32 {
                self as f32
            }
            #[inline]
            fn from_usize(x: usize) -> $t {
                x as $t
            }
            #[inline]
            fn from_i64(x: i64) -> $t {
                x as $t
            }
            #[inline]
            fn sin_cos(self) -> ($t, $t) {
                $t::sin_cos(self)
            }
            #[inline]
            fn powi(self, e: i32) -> $t {
                $t::powi(self, e)
            }
            #[inline]
            fn rint(self) -> $t {
                $t::round_ties_even(self)
            }
            #[inline]
            fn mul_add(self, a: $t, b: $t) -> $t {
                $t::mul_add(self, a, b)
            }
            #[inline]
            fn is_nan(self) -> bool {
                $t::is_nan(self)
            }
            #[inline]
            fn is_infinite(self) -> bool {
                $t::is_infinite(self)
            }
            #[inline]
            fn is_finite(self) -> bool {
                $t::is_finite(self)
            }
            #[inline]
            fn is_sign_negative(self) -> bool {
                $t::is_sign_negative(self)
            }
            impl_float!(@unary $t: abs sqrt floor ceil trunc);
            impl_float!(@libm $t: sin c_sin, cos c_cos, tan c_tan, asin c_asin,
                acos c_acos, atan c_atan, sinh c_sinh, cosh c_cosh, tanh c_tanh,
                asinh c_asinh, acosh c_acosh, atanh c_atanh, exp c_exp, exp2 c_exp2,
                exp_m1 c_expm1, ln c_log, ln_1p c_log1p, log2 c_log2, log10 c_log10,
                cbrt c_cbrt);
            #[inline]
            fn hypot(self, y: $t) -> $t {
                self.c_hypot(y)
            }
            #[inline]
            fn atan2(self, x: $t) -> $t {
                self.c_atan2(x)
            }
            #[inline]
            fn powf(self, y: $t) -> $t {
                self.c_pow(y)
            }
            impl_float!(@binary $t: copysign max min);
        }
    };
    (@libm $t:ident: $($f:ident $c:ident),*) => {$(
        #[inline]
        fn $f(self) -> $t {
            self.$c()
        }
    )*};
    (@unary $t:ident: $($f:ident)*) => {$(
        #[inline]
        fn $f(self) -> $t {
            $t::$f(self)
        }
    )*};
    (@binary $t:ident: $($f:ident)*) => {$(
        #[inline]
        fn $f(self, other: $t) -> $t {
            $t::$f(self, other)
        }
    )*};
}

impl_float!(f32);
impl_float!(f64);

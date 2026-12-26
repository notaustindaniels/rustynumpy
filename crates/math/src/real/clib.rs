//! The C99 mathematical functions of the platform, which NumPy calls as well: on Linux
//! glibc, whose results are reproduced bit for bit this way.
//!
//! They are declared here instead of using the methods of `f64` because std computes some
//! of them differently (`asinh`, `acosh`, `atanh`), and because the compiler treats its own
//! intrinsics as free of side effects: it may drop or move a call that sets an exception
//! flag. Miri and targets without a C library use the `libm` crate.

use std::ffi::c_int;

use super::Real;

macro_rules! float_trait {
    ($($name:ident = $f64:ident, $f32:ident ($($arg:ident),*);)*) => {
        /// `f32` and `f64`: the types NumPy computes in. Has the constants generic numerical
        /// code needs and the functions of the C library, all prefixed with `c_`.
        ///
        /// Exact small constants are written `T::from(0.5)`.
        pub trait Float:
            Real<Wide = Self>
            + crate::fpe::Pin
            + crate::cmath::Library
            + From<f32>
            + std::ops::Neg<Output = Self>
            + std::ops::Add<Output = Self>
            + std::ops::Sub<Output = Self>
            + std::ops::Mul<Output = Self>
            + std::ops::Div<Output = Self>
            + std::ops::AddAssign
            + std::ops::SubAssign
            + std::ops::MulAssign
            + std::ops::DivAssign
        {
            /// Not a number, quiet and positive.
            const NAN: Self;
            /// Positive infinity.
            const INFINITY: Self;
            /// Distance from 1 to the next larger number.
            const EPSILON: Self;
            /// Smallest positive normal number.
            const MIN_POSITIVE: Self;
            /// Largest finite number.
            const MAX: Self;
            /// Bits of the significand, including the implicit one.
            const MANT_DIG: i32;
            /// One more than the largest exponent of two that is finite.
            const MAX_EXP: i32;
            /// Pi.
            const PI: Self;
            /// Pi / 2.
            const FRAC_PI_2: Self;
            /// Euler's number.
            const E: Self;
            /// Natural logarithm of 2.
            const LN_2: Self;
            /// Base 2 logarithm of e.
            const LOG2_E: Self;
            /// Base 10 logarithm of e.
            const LOG10_E: Self;

            /// Rounds a `f64` to this type.
            fn from_f64(x: f64) -> Self;
            /// This number as `f64`, exactly.
            fn to_f64(self) -> f64;
            /// Magnitude.
            fn fabs(self) -> Self;
            /// Square root, by the CPU.
            fn c_sqrt(self) -> Self;
            /// Largest integer not above `self`.
            fn c_floor(self) -> Self;
            /// Smallest integer not below `self`.
            fn c_ceil(self) -> Self;
            /// Integer part.
            fn c_trunc(self) -> Self;
            /// Nearest integer, ties to even.
            fn c_rint(self) -> Self;
            /// Mantissa in `[0.5, 1)` and exponent of two; the exponent of zeros, infinities
            /// and NaNs is 0.
            fn c_frexp(self) -> (Self, i32);
            /// `self * 2**exp`.
            fn c_ldexp(self, exp: i32) -> Self;
            /// Fractional and integer part, both with the sign of `self`.
            fn c_modf(self) -> (Self, Self);
            /// Length of the hypotenuse, without overflow in between.
            fn c_hypot(x: Self, y: Self) -> Self;
            /// Cube root.
            fn c_cbrt(x: Self) -> Self;
            /// Remainder of the division truncated towards zero.
            fn c_fmod(x: Self, y: Self) -> Self;
            $(
                #[doc = concat!("`", stringify!($f64), "` of the C library.")]
                fn $name($($arg: Self),*) -> Self;
            )*
        }

        #[cfg(all(any(unix, windows), not(miri)))]
        mod c {
            use std::ffi::c_int;

            pub mod f64 {
                use super::c_int;
                // SAFETY: standard C functions with these signatures; the ones marked
                // `safe` accept every argument.
                unsafe extern "C" {
                    $(pub safe fn $f64($($arg: f64),*) -> f64;)*
                    pub safe fn hypot(x: f64, y: f64) -> f64;
                    pub safe fn cbrt(x: f64) -> f64;
                    pub safe fn fmod(x: f64, y: f64) -> f64;
                    pub safe fn ldexp(x: f64, exp: c_int) -> f64;
                    pub fn frexp(x: f64, exp: *mut c_int) -> f64;
                    pub fn modf(x: f64, integer: *mut f64) -> f64;
                }
            }

            pub mod f32 {
                #[cfg(unix)]
                use super::c_int;
                // SAFETY: as above.
                unsafe extern "C" {
                    $(pub safe fn $f32($($arg: f32),*) -> f32;)*
                    #[cfg_attr(target_env = "msvc", link_name = "_hypotf")]
                    pub safe fn hypotf(x: f32, y: f32) -> f32;
                    pub safe fn cbrtf(x: f32) -> f32;
                    pub safe fn fmodf(x: f32, y: f32) -> f32;
                    #[cfg(unix)]
                    pub safe fn ldexpf(x: f32, exp: c_int) -> f32;
                    #[cfg(unix)]
                    pub fn frexpf(x: f32, exp: *mut c_int) -> f32;
                    pub fn modff(x: f32, integer: *mut f32) -> f32;
                }

                // Windows has these two only as inline functions in a header. Going through
                // `f64` is exact until the final rounding.
                #[cfg(windows)]
                pub fn ldexpf(x: f32, exp: i32) -> f32 {
                    super::f64::ldexp(x as f64, exp) as f32
                }
                #[cfg(windows)]
                pub unsafe fn frexpf(x: f32, exp: *mut i32) -> f32 {
                    super::f64::frexp(x as f64, exp) as f32
                }
            }
        }

        #[cfg(any(miri, not(any(unix, windows))))]
        mod c {
            pub mod f64 {
                pub use libm::*;

                #[cfg(miri)]
                without_assembly! { f64:
                    hypot(x, y) = hypot;
                    pow(x, y) = powf;
                    cbrt(x) = cbrt;
                    asin(x) = asin;
                    acos(x) = acos;
                    asinh(x) = asinh;
                    acosh(x) = acosh;
                }

                pub unsafe fn frexp(x: f64, exp: *mut i32) -> f64 {
                    let (mantissa, e) = libm::frexp(x);
                    // The crate leaves the exponent of special values unspecified.
                    *exp = if x == 0.0 || !x.is_finite() { 0 } else { e };
                    mantissa
                }
                pub unsafe fn modf(x: f64, integer: *mut f64) -> f64 {
                    let (fraction, i) = libm::modf(x);
                    *integer = i;
                    fraction
                }
            }

            pub mod f32 {
                pub use libm::*;

                #[cfg(miri)]
                without_assembly! { f32:
                    hypotf(x, y) = hypot;
                    powf(x, y) = powf;
                    cbrtf(x) = cbrt;
                    asinf(x) = asin;
                    acosf(x) = acos;
                    asinhf(x) = asinh;
                    acoshf(x) = acosh;
                }

                /// The function of the crate returns numbers for some arguments below 1.
                #[cfg(not(miri))]
                pub fn acoshf(x: f32) -> f32 {
                    if x < 1.0 { f32::NAN } else { libm::acoshf(x) }
                }

                pub unsafe fn frexpf(x: f32, exp: *mut i32) -> f32 {
                    let (mantissa, e) = libm::frexpf(x);
                    *exp = if x == 0.0 || !x.is_finite() { 0 } else { e };
                    mantissa
                }
                pub unsafe fn modff(x: f32, integer: *mut f32) -> f32 {
                    let (fraction, i) = libm::modff(x);
                    *integer = i;
                    fraction
                }
            }
        }

        float_impl!(f64, frexp, ldexp, modf, hypot, cbrt, fmod, $($name = $f64($($arg),*);)*);
        float_impl!(f32, frexpf, ldexpf, modff, hypotf, cbrtf, fmodf, $($name = $f32($($arg),*);)*);
    };
}

/// Methods of std in place of functions of the `libm` crate that take square roots or fuse
/// multiplications with inline assembly, which Miri does not run.
#[cfg(miri)]
macro_rules! without_assembly {
    ($t:ident: $($name:ident($x:ident $(, $y:ident)?) = $method:ident;)*) => {$(
        pub fn $name($x: $t $(, $y: $t)?) -> $t {
            $x.$method($($y)?)
        }
    )*};
}

/// Calls a function of the C library whose name `compiler_builtins`, the support crate that
/// rustc links into every program, defines as well: there a normal call ends up in the
/// wrong version. `cbrt` has other results there, and `fmod` is slow.
#[cfg(all(target_os = "linux", not(target_feature = "crt-static"), not(miri)))]
macro_rules! shadowed {
    (fn $name:ident($($x:ident: $t:ident),*) -> $r:ident) => {{
        use std::sync::atomic::{AtomicPtr, Ordering};

        static ADDRESS: AtomicPtr<std::ffi::c_void> = AtomicPtr::new(std::ptr::null_mut());

        #[cold]
        fn find() -> *mut std::ffi::c_void {
            unsafe extern "C" {
                fn dlsym(handle: *mut std::ffi::c_void, name: *const std::ffi::c_char)
                -> *mut std::ffi::c_void;
            }
            let name = concat!(stringify!($name), "\0");
            // SAFETY: a null handle means the default search order; the name ends with a zero.
            // Symbols of the program itself are only found if it exports them.
            let mut address = unsafe { dlsym(std::ptr::null_mut(), name.as_ptr().cast()) };
            if address.is_null() {
                address = c::$r::$name as extern "C" fn($($t),*) -> $r as *mut std::ffi::c_void;
            }
            ADDRESS.store(address, Ordering::Relaxed);
            address
        }

        let mut address = ADDRESS.load(Ordering::Relaxed);
        if address.is_null() {
            address = find();
        }
        // SAFETY: the address of the C function with this name and signature.
        let f: extern "C" fn($($t),*) -> $r = unsafe { std::mem::transmute(address) };
        f($($x),*)
    }};
}
#[cfg(not(all(target_os = "linux", not(target_feature = "crt-static"), not(miri))))]
macro_rules! shadowed {
    (fn $name:ident($($x:ident: $t:ident),*) -> $r:ident) => {
        c::$r::$name($($x),*)
    };
}

macro_rules! float_impl {
    ($t:ident, $frexp:ident, $ldexp:ident, $modf:ident, $hypot:ident,
     $cbrt:ident, $fmod:ident,
     $($name:ident = $c:ident ($($arg:ident),*);)*) => {
        impl Float for $t {
            const NAN: $t = $t::NAN;
            const INFINITY: $t = $t::INFINITY;
            const EPSILON: $t = $t::EPSILON;
            const MIN_POSITIVE: $t = $t::MIN_POSITIVE;
            const MAX: $t = $t::MAX;
            const MANT_DIG: i32 = $t::MANTISSA_DIGITS as i32;
            const MAX_EXP: i32 = $t::MAX_EXP;
            const PI: $t = std::$t::consts::PI;
            const FRAC_PI_2: $t = std::$t::consts::FRAC_PI_2;
            const E: $t = std::$t::consts::E;
            const LN_2: $t = std::$t::consts::LN_2;
            const LOG2_E: $t = std::$t::consts::LOG2_E;
            const LOG10_E: $t = std::$t::consts::LOG10_E;

            #[inline(always)]
            fn from_f64(x: f64) -> $t {
                x as $t
            }
            #[inline(always)]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline(always)]
            fn fabs(self) -> $t {
                self.abs()
            }
            #[inline(always)]
            fn c_sqrt(self) -> $t {
                self.sqrt()
            }
            // Baseline x86-64 has no instruction for rounding to integers. These formulas
            // are faster than a function call and can be vectorised. The numbers are
            // compared for equality or by their bits, because `<` raises INVALID for NaN
            // in vectorised code.
            #[inline(always)]
            fn c_floor(self) -> $t {
                let integer = self.c_trunc();
                if self.is_sign_negative() && integer != self { integer - 1.0 } else { integer }
            }
            #[inline(always)]
            fn c_ceil(self) -> $t {
                let integer = self.c_trunc();
                if self.is_sign_positive() && integer != self { integer + 1.0 } else { integer }
            }
            #[inline(always)]
            fn c_trunc(self) -> $t {
                let nearest = self.c_rint();
                let integer = if nearest.abs().to_bits() > self.abs().to_bits() {
                    nearest - (1.0 as $t).copysign(self)
                } else {
                    nearest
                };
                // The sign is lost for zero.
                integer.copysign(self)
            }
            #[inline(always)]
            fn c_rint(self) -> $t {
                // Numbers from here on are integers; adding this rounds smaller ones.
                const LARGE: $t = 1.0 / $t::EPSILON;
                if self.abs().to_bits() < LARGE.to_bits() {
                    let large = LARGE.copysign(self);
                    ((self + large) - large).copysign(self)
                } else {
                    // Makes signalling NaNs quiet, as the instruction does.
                    self + 0.0
                }
            }
            #[inline]
            fn c_frexp(self) -> ($t, i32) {
                let mut exp: c_int = 0;
                // SAFETY: writes one integer.
                let mantissa = unsafe { c::$t::$frexp(self, &mut exp) };
                (mantissa, exp)
            }
            #[inline]
            fn c_ldexp(self, exp: i32) -> $t {
                c::$t::$ldexp(self, exp)
            }
            #[inline]
            fn c_modf(self) -> ($t, $t) {
                let mut integer = 0.0;
                // SAFETY: writes one number.
                let fraction = unsafe { c::$t::$modf(self, &mut integer) };
                (fraction, integer)
            }
            #[inline(always)]
            fn c_hypot(x: $t, y: $t) -> $t {
                c::$t::$hypot(x, y)
            }
            #[inline]
            fn c_cbrt(x: $t) -> $t {
                shadowed!(fn $cbrt(x: $t) -> $t)
            }
            #[inline]
            fn c_fmod(x: $t, y: $t) -> $t {
                shadowed!(fn $fmod(x: $t, y: $t) -> $t)
            }
            $(
                #[inline(always)]
                fn $name($($arg: $t),*) -> $t {
                    c::$t::$c($($arg),*)
                }
            )*
        }
    };
}

float_trait! {
    c_sin = sin, sinf(x);
    c_cos = cos, cosf(x);
    c_tan = tan, tanf(x);
    c_asin = asin, asinf(x);
    c_acos = acos, acosf(x);
    c_atan = atan, atanf(x);
    c_sinh = sinh, sinhf(x);
    c_cosh = cosh, coshf(x);
    c_tanh = tanh, tanhf(x);
    c_asinh = asinh, asinhf(x);
    c_acosh = acosh, acoshf(x);
    c_atanh = atanh, atanhf(x);
    c_exp = exp, expf(x);
    c_exp2 = exp2, exp2f(x);
    c_expm1 = expm1, expm1f(x);
    c_log = log, logf(x);
    c_log2 = log2, log2f(x);
    c_log10 = log10, log10f(x);
    c_log1p = log1p, log1pf(x);
    c_atan2 = atan2, atan2f(y, x);
    c_pow = pow, powf(x, y);
    c_nextafter = nextafter, nextafterf(x, y);
}

//! The platform's C99 math library, called the way npymath calls it.
//!
//! `npy_math.h` forwards `npy_sin`, `npy_pow` and the rest to libm, so results
//! agree with NumPy bit for bit when both run on the same C library. Going
//! through `std` instead would not give that:
//!
//! * std computes `asinh`, `acosh` and `atanh` with its own formulas;
//! * std reaches `exp`, `log`, `pow`, ... through LLVM intrinsics, which the
//!   optimiser may evaluate speculatively. That raises floating point flags for
//!   arguments NumPy never passes to the function. A call to a foreign function
//!   only happens when the program makes it.
//!
//! A few functions need extra care. Asking for a symbol by its glibc version makes sure
//! that it is the one NumPy uses:
//!
//! * Rust's `compiler_builtins` defines `cbrt` and `fmod`, and the linker prefers those
//!   over the shared libm. For `fmod` that makes no difference to results, only to
//!   speed, but its `cbrt` rounds differently.
//! * glibc 2.29 introduced a second version of `log` and `log2`, which returns a NaN with
//!   the other sign for negative numbers. NumPy's wheels are linked to the first.
//!
//! On some systems, three functions set other flags than elsewhere, so that users would get
//! needless warnings, or none where NumPy's tests want one. That is corrected here: for
//! `exp2` on Windows, and for `tan` and `fmod` on macOS.
//!
//! NumPy's `HAVE_CEXP`-style configuration is reproduced as well: with glibc and
//! on macOS the complex functions are the C library's, elsewhere they are the
//! ports of FreeBSD's msun in [`crate::cmath::msun`].

use crate::complex::Complex;
use crate::fpstatus::{self, FpFlags};

/// Declares libm functions by glibc version, on x86-64 and on AArch64. Elsewhere, and in
/// static executables, the plain name has to do.
macro_rules! glibc_versioned {
    ($($name:ident $x86:literal $arm:literal ($($arg:ident: $t:ty),*) -> $ret:ty;)*) => {
        unsafe extern "C" {$(
            #[cfg_attr(
                all(
                    target_os = "linux",
                    target_env = "gnu",
                    target_arch = "x86_64",
                    not(target_feature = "crt-static")
                ),
                link_name = $x86
            )]
            #[cfg_attr(
                all(
                    target_os = "linux",
                    target_env = "gnu",
                    target_arch = "aarch64",
                    not(target_feature = "crt-static")
                ),
                link_name = $arm
            )]
            pub safe fn $name($($arg: $t),*) -> $ret;
        )*}
    };
}

/// Generates [`CMath`] and its implementations from one list of functions.
macro_rules! c_math {
    (
        unary { $($unary:ident: $u64:ident $u32:ident;)* }
        versioned { $($versioned:ident: $v64:ident $v32:ident;)* }
        binary { $($binary:ident: $b64:ident $b32:ident;)* }
        complex { $($complex:ident: $c64:ident $c32:ident, $msun:ident;)* }
    ) => {
        /// The C library's math functions, plus an optimisation barrier.
        ///
        /// This is a supertrait of [`crate::Float`]; the free functions in
        /// [`crate::real`] and [`crate::cmath`] are its public face. Methods are
        /// prefixed so that they cannot clash with those of other traits.
        pub trait CMath: Copy {
            /// Returns `self` unchanged while hiding it from the optimiser.
            ///
            /// An operand that went through here cannot be used to evaluate an
            /// operation ahead of time, and a result that goes through here is
            /// computed even if nobody looks at it. Both matter only for the
            /// exception flags. Compiles to no instructions.
            fn opaque(self) -> Self;

            /// Bits stored for the significand, without the implicit one.
            const SIGNIFICAND_BITS: u32;
            /// The largest exponent of a finite value, which is also the bias.
            const EXPONENT_BIAS: i32;
            /// The bit pattern, zero extended.
            fn raw_bits(self) -> u128;
            /// The value with the given bit pattern; excess bits are ignored.
            fn from_raw_bits(bits: u128) -> Self;

            $(fn $unary(self) -> Self;)*
            $(fn $versioned(self) -> Self;)*
            $(fn $binary(self, y: Self) -> Self;)*
            fn c_tan(self) -> Self;
            fn c_exp2(self) -> Self;
            fn c_fmod(self, y: Self) -> Self;
            fn c_hypot(self, y: Self) -> Self;
            $(fn $complex(z: Complex<Self>) -> Complex<Self>;)*
            fn c_cpow(z: Complex<Self>, w: Complex<Self>) -> Complex<Self>;
        }

        mod ffi {
            // musl has these functions in its libc. Asking for a libm would bring in that of
            // the machine that compiles this.
            #[cfg_attr(all(unix, not(target_env = "musl")), link(name = "m"))]
            unsafe extern "C" {
                $(pub safe fn $u64(x: f64) -> f64;)*
                $(pub safe fn $u32(x: f32) -> f32;)*
                $(pub safe fn $b64(x: f64, y: f64) -> f64;)*
                $(pub safe fn $b32(x: f32, y: f32) -> f32;)*
                pub safe fn tan(x: f64) -> f64;
                pub safe fn tanf(x: f32) -> f32;
                pub safe fn exp2(x: f64) -> f64;
                pub safe fn exp2f(x: f32) -> f32;
                pub safe fn logf(x: f32) -> f32;
                pub safe fn log2f(x: f32) -> f32;
                pub safe fn hypot(x: f64, y: f64) -> f64;
                #[cfg_attr(target_env = "msvc", link_name = "_hypotf")]
                pub safe fn hypotf(x: f32, y: f32) -> f32;
            }
            glibc_versioned! {
                cbrt "cbrt@GLIBC_2.2.5" "cbrt@GLIBC_2.17" (x: f64) -> f64;
                cbrtf "cbrtf@GLIBC_2.2.5" "cbrtf@GLIBC_2.17" (x: f32) -> f32;
                log "log@GLIBC_2.2.5" "log@GLIBC_2.17" (x: f64) -> f64;
                log2 "log2@GLIBC_2.2.5" "log2@GLIBC_2.17" (x: f64) -> f64;
                fmod "fmod@GLIBC_2.2.5" "fmod@GLIBC_2.17" (x: f64, y: f64) -> f64;
                fmodf "fmodf@GLIBC_2.2.5" "fmodf@GLIBC_2.17" (x: f32, y: f32) -> f32;
            }
        }

        /// C99 complex functions.
        ///
        /// Only declared where the calling convention passes `_Complex T` like
        /// a struct of two `T`, which is what `Complex<T>` is.
        #[cfg(all(
            any(all(target_os = "linux", target_env = "gnu"), target_vendor = "apple"),
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        mod cffi {
            use crate::complex::{c64, c128};
            #[link(name = "m")]
            unsafe extern "C" {
                $(pub safe fn $c64(z: c128) -> c128;)*
                $(pub safe fn $c32(z: c64) -> c64;)*
                pub safe fn cpow(z: c128, w: c128) -> c128;
                pub safe fn cpowf(z: c64, w: c64) -> c64;
            }
        }

        /// The same names, bound to the portable versions.
        #[cfg(not(all(
            any(all(target_os = "linux", target_env = "gnu"), target_vendor = "apple"),
            any(target_arch = "x86_64", target_arch = "aarch64")
        )))]
        mod cffi {
            use crate::cmath::msun;
            use crate::complex::{c64, c128};
            $(pub fn $c64(z: c128) -> c128 { msun::$msun(z) })*
            $(pub fn $c32(z: c64) -> c64 { msun::$msun(z) })*
            pub fn cpow(z: c128, w: c128) -> c128 { msun::cpow(z, w) }
            pub fn cpowf(z: c64, w: c64) -> c64 { msun::cpow(z, w) }
        }

        impl CMath for f64 {
            #[inline(always)]
            fn opaque(self) -> f64 { opaque!(self) }
            const SIGNIFICAND_BITS: u32 = 52;
            const EXPONENT_BIAS: i32 = 1023;
            #[inline] fn raw_bits(self) -> u128 { u128::from(self.to_bits()) }
            #[inline] fn from_raw_bits(bits: u128) -> f64 { f64::from_bits(bits as u64) }
            $(#[inline] fn $unary(self) -> f64 { ffi::$u64(self) })*
            $(#[inline] fn $versioned(self) -> f64 { ffi::$v64(self) })*
            $(#[inline] fn $binary(self, y: f64) -> f64 { ffi::$b64(self, y) })*
            #[inline] fn c_tan(self) -> f64 { quiet_for_nan!(self, ffi::tan(self)) }
            #[inline] fn c_exp2(self) -> f64 { report_underflow!(self, ffi::exp2(self)) }
            #[inline] fn c_fmod(self, y: f64) -> f64 { report_invalid!(self, y, ffi::fmod(self, y)) }
            #[inline] fn c_hypot(self, y: f64) -> f64 { ffi::hypot(self, y) }
            $(#[inline] fn $complex(z: Complex<f64>) -> Complex<f64> { cffi::$c64(z) })*
            #[inline] fn c_cpow(z: Complex<f64>, w: Complex<f64>) -> Complex<f64> { cffi::cpow(z, w) }
        }

        impl CMath for f32 {
            #[inline(always)]
            fn opaque(self) -> f32 { opaque!(self) }
            const SIGNIFICAND_BITS: u32 = 23;
            const EXPONENT_BIAS: i32 = 127;
            #[inline] fn raw_bits(self) -> u128 { u128::from(self.to_bits()) }
            #[inline] fn from_raw_bits(bits: u128) -> f32 { f32::from_bits(bits as u32) }
            $(#[inline] fn $unary(self) -> f32 { ffi::$u32(self) })*
            $(#[inline] fn $versioned(self) -> f32 { ffi::$v32(self) })*
            $(#[inline] fn $binary(self, y: f32) -> f32 { ffi::$b32(self, y) })*
            #[inline] fn c_tan(self) -> f32 { quiet_for_nan!(self, ffi::tanf(self)) }
            #[inline] fn c_exp2(self) -> f32 { report_underflow!(self, ffi::exp2f(self)) }
            #[inline] fn c_fmod(self, y: f32) -> f32 { report_invalid!(self, y, ffi::fmodf(self, y)) }
            #[inline] fn c_hypot(self, y: f32) -> f32 { ffi::hypotf(self, y) }
            $(#[inline] fn $complex(z: Complex<f32>) -> Complex<f32> { cffi::$c32(z) })*
            #[inline] fn c_cpow(z: Complex<f32>, w: Complex<f32>) -> Complex<f32> { cffi::cpowf(z, w) }
        }
    };
}

/// The result of `exp2`. Newer versions of Windows do not raise `underflow` if it is zero.
macro_rules! report_underflow {
    ($x:expr, $result:expr) => {{
        let result = $result;
        if cfg!(windows) && result == 0.0 && $x.is_finite() {
            fpstatus::raise(FpFlags::UNDERFLOW);
        }
        result
    }};
}

/// The result of `tan`. On macOS, it raises `invalid` for NaN.
macro_rules! quiet_for_nan {
    ($x:expr, $result:expr) => {
        if cfg!(target_vendor = "apple") && $x.is_nan() {
            $x
        } else {
            $result
        }
    };
}

/// The result of `fmod`. On macOS, it does not raise `invalid` if this is NaN.
macro_rules! report_invalid {
    ($x:expr, $y:expr, $result:expr) => {{
        let result = $result;
        if cfg!(target_vendor = "apple") && result.is_nan() && !$x.is_nan() && !$y.is_nan() {
            fpstatus::raise(FpFlags::INVALID);
        }
        result
    }};
}

/// Passes a floating point value through an empty `asm!` statement.
macro_rules! opaque {
    ($x:expr) => {{
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            let mut x = $x;
            // SAFETY: the template is a comment, so the block does nothing but
            // keep `x` in a register. Not being `pure` is what pins it down.
            unsafe {
                core::arch::asm!("/* {0} */", inout(xmm_reg) x,
                    options(nomem, nostack, preserves_flags))
            };
            x
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            let mut x = $x;
            // SAFETY: as above.
            unsafe {
                core::arch::asm!("/* {0:v} */", inout(vreg) x,
                    options(nomem, nostack, preserves_flags))
            };
            x
        }
        #[cfg(any(miri, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
        {
            core::hint::black_box($x)
        }
    }};
}

c_math! {
    unary {
        c_sin: sin sinf;
        c_cos: cos cosf;
        c_asin: asin asinf;
        c_acos: acos acosf;
        c_atan: atan atanf;
        c_sinh: sinh sinhf;
        c_cosh: cosh coshf;
        c_tanh: tanh tanhf;
        c_asinh: asinh asinhf;
        c_acosh: acosh acoshf;
        c_atanh: atanh atanhf;
        c_exp: exp expf;
        c_expm1: expm1 expm1f;
        c_log10: log10 log10f;
        c_log1p: log1p log1pf;
    }
    versioned {
        c_cbrt: cbrt cbrtf;
        c_log: log logf;
        c_log2: log2 log2f;
    }
    binary {
        c_atan2: atan2 atan2f;
        c_nextafter: nextafter nextafterf;
        c_pow: pow powf;
    }
    complex {
        c_cacos: cacos cacosf, cacos;
        c_cacosh: cacosh cacoshf, cacosh;
        c_casin: casin casinf, casin;
        c_casinh: casinh casinhf, casinh;
        c_catan: catan catanf, catan;
        c_catanh: catanh catanhf, catanh;
        c_ccos: ccos ccosf, ccos;
        c_ccosh: ccosh ccoshf, ccosh;
        c_cexp: cexp cexpf, cexp;
        c_clog: clog clogf, clog;
        c_csin: csin csinf, csin;
        c_csinh: csinh csinhf, csinh;
        c_csqrt: csqrt csqrtf, csqrt;
        c_ctan: ctan ctanf, ctan;
        c_ctanh: ctanh ctanhf, ctanh;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rust has some of these functions too, and glibc has several versions of others. They
    /// differ in the last digit of some results, and in the sign of a NaN.
    #[test]
    #[cfg(all(
        target_os = "linux",
        target_env = "gnu",
        target_arch = "x86_64",
        not(target_feature = "crt-static")
    ))]
    fn versions_of_functions() {
        use std::ffi::{CStr, c_char, c_void};
        unsafe extern "C" {
            fn dlvsym(
                library: *mut c_void,
                name: *const c_char,
                version: *const c_char,
            ) -> *mut c_void;
        }
        let same = |name: &CStr, f: fn(f64) -> f64, x: f64| {
            let version = c"GLIBC_2.2.5";
            // SAFETY: plain texts, and null stands for all libraries of the program.
            let function = unsafe { dlvsym(std::ptr::null_mut(), name.as_ptr(), version.as_ptr()) };
            assert!(!function.is_null(), "{name:?}");
            // SAFETY: the functions that are asked for have this type.
            let function: extern "C" fn(f64) -> f64 = unsafe { std::mem::transmute(function) };
            assert_eq!(f(x).to_bits(), function(x).to_bits(), "{name:?}");
        };
        same(c"cbrt", CMath::c_cbrt, 3.7);
        same(c"log", CMath::c_log, -1.0);
        same(c"log2", CMath::c_log2, -1.0);
    }

    #[test]
    fn opaque_is_the_identity() {
        for bits in [
            0u64,
            1,
            0x3ff0_0000_0000_0000,
            0x7ff0_0000_0000_0000,
            0xfff8_0000_0000_0001,
        ] {
            assert_eq!(f64::from_bits(bits).opaque().to_bits(), bits);
        }
        for bits in [0u32, 1, 0x3f80_0000, 0x7f80_0000, 0xffc0_0001] {
            assert_eq!(f32::from_bits(bits).opaque().to_bits(), bits);
        }
    }
}

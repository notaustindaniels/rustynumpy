//! The complex functions of the C library, which NumPy calls where they exist and work
//! (the end of `npymath/npy_math_complex.c.src`; `common/npy_config.h` lists the bad ones).
//!
//! | platform | functions of the C library | from [`fallback`](super::fallback) |
//! | --- | --- | --- |
//! | Linux with glibc, macOS, FreeBSD | all | none |
//! | Linux with musl | all others | `clog` and the inverse functions |
//! | everything else, and Miri | none | all |
//!
//! NumPy also avoids the inverse functions of glibc before 2.18 (2013), which cannot be known
//! at compile time.

use num_complex::Complex;

use crate::{c64, c128};

// SAFETY of the declarations below: these are the functions of C99 for `double _Complex` and
// `float _Complex`, and they accept every argument. `Complex<T>` is a `#[repr(C)]` struct of two
// `T`. The C standard gives a complex number the memory layout of such a pair, and the calling
// conventions treat both types alike:
// * x86-64 System V: both parts of a `c64` form one eightbyte of class SSE, passed and returned in
//   the lower half of one vector register; the parts of a `c128` are two eightbytes of class SSE,
//   in two registers.
// * AArch64 (AAPCS64 and Apple's variant): both types are homogeneous floating-point aggregates
//   with two members, each in a register of its own.
// Other conventions differ (Windows, 32-bit x86), so other targets must not get here.
macro_rules! library {
    ($module:ident if $available:meta: $($f64:ident $f32:ident($($z:ident),*);)*) => {
        #[cfg($available)]
        mod $module {
            use super::{c64, c128};

            unsafe extern "C" {
                $(
                    pub safe fn $f64($($z: c128),*) -> c128;
                    pub safe fn $f32($($z: c64),*) -> c64;
                )*
            }
        }
        #[cfg(not($available))]
        mod $module {
            use super::{super::fallback, c64, c128};

            $(
                pub fn $f64($($z: c128),*) -> c128 {
                    fallback::$f64($($z),*)
                }
                pub fn $f32($($z: c64),*) -> c64 {
                    fallback::$f64($($z),*)
                }
            )*
        }
    };
}

library! {
    common if all(
        any(target_arch = "x86_64", target_arch = "aarch64"),
        any(
            all(target_os = "linux", any(target_env = "gnu", target_env = "musl")),
            target_vendor = "apple",
            target_os = "freebsd",
        ),
        not(miri),
    ):
    cexp cexpf(z);
    csqrt csqrtf(z);
    cpow cpowf(a, b);
    ccos ccosf(z);
    csin csinf(z);
    ctan ctanf(z);
    ccosh ccoshf(z);
    csinh csinhf(z);
    ctanh ctanhf(z);
}

library! {
    delicate if all(
        any(target_arch = "x86_64", target_arch = "aarch64"),
        any(
            all(target_os = "linux", target_env = "gnu"),
            target_vendor = "apple",
            target_os = "freebsd",
        ),
        not(miri),
    ):
    clog clogf(z);
    cacos cacosf(z);
    casin casinf(z);
    catan catanf(z);
    cacosh cacoshf(z);
    casinh casinhf(z);
    catanh catanhf(z);
}

macro_rules! library_trait {
    ($($module:ident::$f64:ident, $f32:ident($($z:ident),*);)*) => {
        /// Leads from a generic function to the C function for the type. A supertrait of
        /// [`Float`](crate::real::Float) that cannot be named outside of this crate.
        pub trait Library: Copy {
            $(
                #[doc = concat!("`", stringify!($f64), "` of the C library or its replacement.")]
                fn $f64($($z: Complex<Self>),*) -> Complex<Self>;
            )*
        }
        impl Library for f64 {
            $(
                #[inline(always)]
                fn $f64($($z: c128),*) -> c128 {
                    $module::$f64($($z),*)
                }
            )*
        }
        impl Library for f32 {
            $(
                #[inline(always)]
                fn $f64($($z: c64),*) -> c64 {
                    $module::$f32($($z),*)
                }
            )*
        }
    };
}

library_trait! {
    common::cexp, cexpf(z);
    common::csqrt, csqrtf(z);
    common::cpow, cpowf(a, b);
    common::ccos, ccosf(z);
    common::csin, csinf(z);
    common::ctan, ctanf(z);
    common::ccosh, ccoshf(z);
    common::csinh, csinhf(z);
    common::ctanh, ctanhf(z);
    delicate::clog, clogf(z);
    delicate::cacos, cacosf(z);
    delicate::casin, casinf(z);
    delicate::catan, catanf(z);
    delicate::cacosh, cacoshf(z);
    delicate::casinh, casinhf(z);
    delicate::catanh, catanhf(z);
}

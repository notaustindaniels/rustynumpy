//! Standalone libnpymath.a. The public signatures are in numpy/npy_math.h
//! and numpy/halffloat.h. Keep the code independent of Python.

use crate::{Float, c64, c128, cmath, f16, fpstatus, half, half_ops, int, real};
use std::ffi::{c_char, c_long, c_ulong};

// C extension linkers do not read Cargo's dependency metadata. Include
// rustc's native-static-libs in the COFF object that exports the C functions.
// The build script selects one codegen unit for Windows archives.
#[cfg(target_env = "msvc")]
mod windows {
    const LIBS: &[u8] = b" /DEFAULTLIB:kernel32.lib /DEFAULTLIB:ntdll.lib /DEFAULTLIB:userenv.lib /DEFAULTLIB:ws2_32.lib /DEFAULTLIB:dbghelp.lib /DEFAULTLIB:synchronization.lib ";
    // SAFETY: this section contains only space-delimited linker options.
    #[used]
    #[unsafe(link_section = ".drectve")]
    static LINK: [u8; LIBS.len()] = *LIBS.first_chunk().unwrap();
}

#[unsafe(no_mangle)]
extern "C" fn npy_get_floatstatus() -> i32 {
    fpstatus::get().0 as i32
}
#[unsafe(no_mangle)]
extern "C" fn npy_clear_floatstatus() -> i32 {
    fpstatus::take().0 as i32
}
#[unsafe(no_mangle)]
extern "C" fn npy_get_floatstatus_barrier(barrier: *const c_char) -> i32 {
    fpstatus::get_barrier(&barrier).0 as i32
}
#[unsafe(no_mangle)]
extern "C" fn npy_clear_floatstatus_barrier(barrier: *const c_char) -> i32 {
    fpstatus::take_barrier(&barrier).0 as i32
}
#[unsafe(no_mangle)]
extern "C" fn npy_set_floatstatus_divbyzero() {
    fpstatus::raise_divide_by_zero();
}
#[unsafe(no_mangle)]
extern "C" fn npy_set_floatstatus_overflow() {
    fpstatus::raise_overflow();
}
#[unsafe(no_mangle)]
extern "C" fn npy_set_floatstatus_underflow() {
    fpstatus::raise_underflow();
}
#[unsafe(no_mangle)]
extern "C" fn npy_set_floatstatus_invalid() {
    fpstatus::raise_invalid();
}

macro_rules! unary {
    ($name:ident, $t:ty, $out:ty, $kernel:path) => {
        #[unsafe(no_mangle)]
        extern "C" fn $name(x: $t) -> $out {
            $kernel(x)
        }
    };
}

macro_rules! binary {
    ($name:ident, $t:ty, $kernel:path) => {
        #[unsafe(no_mangle)]
        extern "C" fn $name(x: $t, y: $t) -> $t {
            $kernel(x, y)
        }
    };
}

macro_rules! pair {
    ($name:ident, $t:ty, $kernel:path, $($arg:ident),+) => {
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $name($($arg: $t,)+ result: *mut $t) -> $t {
            let (a, b) = $kernel($($arg),+);
            // SAFETY: the caller passes space for the second return value.
            unsafe { result.write(b); }
            a
        }
    };
}

macro_rules! integers {
    ($($t:ty, $left:ident, $right:ident, $pop:ident $(, $parallel:ident)?;)*) => {$(
        binary!($left, $t, int::left_shift);
        binary!($right, $t, int::right_shift);
        unary!($pop, $t, u8, int::bitwise_count);
        $(unary!($parallel, $t, u8, int::bitwise_count);)?
    )*}
}

integers! {
    i8, npy_lshifthh, npy_rshifthh, npy_popcounthh;
    u8, npy_lshiftuhh, npy_rshiftuhh, npy_popcountuhh, npy_popcount_parallelhh;
    i16, npy_lshifth, npy_rshifth, npy_popcounth;
    u16, npy_lshiftuh, npy_rshiftuh, npy_popcountuh, npy_popcount_parallelh;
    i32, npy_lshift, npy_rshift, npy_popcount;
    u32, npy_lshiftu, npy_rshiftu, npy_popcountu, npy_popcount_parallel;
    c_long, npy_lshiftl, npy_rshiftl, npy_popcountl;
    c_ulong, npy_lshiftul, npy_rshiftul, npy_popcountul, npy_popcount_parallell;
    i64, npy_lshiftll, npy_rshiftll, npy_popcountll;
    u64, npy_lshiftull, npy_rshiftull, npy_popcountull, npy_popcount_parallelll;
}

binary!(npy_gcd, i32, int::gcd);
binary!(npy_gcdu, u32, int::gcd);
binary!(npy_gcdl, c_long, int::gcd);
binary!(npy_gcdul, c_ulong, int::gcd);
binary!(npy_gcdll, i64, int::gcd);
binary!(npy_gcdull, u64, int::gcd);
binary!(npy_lcm, i32, int::lcm);
binary!(npy_lcmu, u32, int::lcm);
binary!(npy_lcml, c_long, int::lcm);
binary!(npy_lcmul, c_ulong, int::lcm);
binary!(npy_lcmll, i64, int::lcm);
binary!(npy_lcmull, u64, int::lcm);

unary!(npy_float_to_half, f32, f16, f16::from_f32);
unary!(npy_double_to_half, f64, f16, f16::from_f64);
unary!(npy_half_to_float, f16, f32, f16::to_f32);
unary!(npy_half_to_double, f16, f64, f16::to_f64);
unary!(npy_floatbits_to_halfbits, u32, u16, half::f32_bits_to_half);
unary!(npy_doublebits_to_halfbits, u64, u16, half::f64_bits_to_half);
unary!(npy_halfbits_to_floatbits, u16, u32, half::half_to_f32_bits);
unary!(npy_halfbits_to_doublebits, u16, u64, half::half_to_f64_bits);
unary!(npy_half_spacing, f16, f16, f16::spacing);
binary!(npy_half_copysign, f16, f16::copysign);
binary!(npy_half_nextafter, f16, f16::nextafter);
pair!(npy_half_divmod, f16, half_ops::divmod, x, y);

macro_rules! test_half {
    ($($name:ident($($arg:ident),+) => $condition:expr;)*) => {$(
        #[unsafe(no_mangle)]
        extern "C" fn $name($($arg: f16),+) -> i32 {
            i32::from($condition)
        }
    )*}
}

test_half! {
    npy_half_iszero(x) => x.is_zero();
    npy_half_isnan(x) => x.is_nan();
    npy_half_isinf(x) => x.is_infinite();
    npy_half_isfinite(x) => x.is_finite();
    npy_half_signbit(x) => x.is_sign_negative();
    npy_half_eq(x, y) => x == y;
    npy_half_ne(x, y) => x != y;
    npy_half_lt(x, y) => x < y;
    npy_half_le(x, y) => x <= y;
    npy_half_gt(x, y) => x > y;
    npy_half_ge(x, y) => x >= y;
    npy_half_eq_nonan(x, y) => x.to_bits() == y.to_bits() || x.is_zero() && y.is_zero();
    npy_half_lt_nonan(x, y) => half_order(x) < half_order(y);
    npy_half_le_nonan(x, y) => half_order(x) <= half_order(y);
}

fn half_order(x: f16) -> i32 {
    let magnitude = i32::from(x.abs().to_bits());
    if x.is_sign_negative() {
        -magnitude
    } else {
        magnitude
    }
}

#[cfg(any(
    all(target_arch = "x86_64", not(windows)),
    all(target_os = "linux", target_arch = "aarch64")
))]
#[macro_use]
mod extended;

// On Windows and Apple Silicon the C type uses the ordinary double ABI.
#[cfg(not(any(
    all(target_arch = "x86_64", not(windows)),
    all(target_os = "linux", target_arch = "aarch64")
)))]
macro_rules! long {
    ($name:ident, $kind:ident, $kernel:path) => {
        entry!($name, f64, c128, $kind, $kernel);
    };
}

macro_rules! entry {
    ($n:ident, $r:ty, $c:ty, real, $op:path) => {
        unary!($n, $r, $r, $op);
    };
    ($n:ident, $r:ty, $c:ty, complex, $op:path) => {
        unary!($n, $c, $c, $op);
    };
    ($n:ident, $r:ty, $c:ty, magnitude, $op:path) => {
        unary!($n, $c, $r, $op);
    };
    ($n:ident, $r:ty, $c:ty, real2, $op:path) => {
        binary!($n, $r, $op);
    };
    ($n:ident, $r:ty, $c:ty, complex2, $op:path) => {
        binary!($n, $c, $op);
    };
    ($n:ident, $r:ty, $c:ty, split, $op:path) => {
        pair!($n, $r, $op, x);
    };
    ($n:ident, $r:ty, $c:ty, divmod, $op:path) => {
        pair!($n, $r, $op, x, y);
    };
}

macro_rules! precision {
    ($($single:ident $(, $double:ident)? => $long:ident: $kind:ident => $kernel:path;)*) => {$(
        entry!($single, f32, c64, $kind, $kernel);
        $(entry!($double, f64, c128, $kind, $kernel);)?
        long!($long, $kind, $kernel);
    )*}
}

precision! {
    npy_sinf, npy_sin => npy_sinl: real => Float::sin;
    npy_cosf, npy_cos => npy_cosl: real => Float::cos;
    npy_tanf, npy_tan => npy_tanl: real => Float::tan;
    npy_log2f, npy_log2 => npy_log2l: real => Float::log2;
    npy_log2_1pf, npy_log2_1p => npy_log2_1pl: real => real::log2_1p;
    npy_exp2_m1f, npy_exp2_m1 => npy_exp2_m1l: real => real::exp2_m1;
    npy_logaddexpf, npy_logaddexp => npy_logaddexpl: real2 => real::logaddexp;
    npy_logaddexp2f, npy_logaddexp2 => npy_logaddexp2l: real2 => real::logaddexp2;
    npy_hypotf, npy_hypot => npy_hypotl: real2 => real::hypot;
    npy_atan2f, npy_atan2 => npy_atan2l: real2 => real::arctan2;
    npy_deg2radf, npy_deg2rad => npy_deg2radl: real => real::deg2rad;
    npy_rad2degf, npy_rad2deg => npy_rad2degl: real => real::rad2deg;
    npy_heavisidef, npy_heaviside => npy_heavisidel: real2 => real::heaviside;
    npy_spacingf, npy_spacing => npy_spacingl: real => real::spacing;
    npy_remainderf, npy_remainder => npy_remainderl: real2 => real::remainder;
    npy_floor_dividef, npy_floor_divide => npy_floor_dividel: real2 => real::floor_divide;
    npy_divmodf, npy_divmod => npy_divmodl: divmod => real::divmod;
    npy_expf => npy_expl: real => Float::exp;
    npy_sqrtf => npy_sqrtl: real => Float::sqrt;
    npy_powf => npy_powl: real2 => Float::powf;
    npy_modff => npy_modfl: split => real::modf;
    npy_cabsf, npy_cabs => npy_cabsl: magnitude => cmath::absolute;
    npy_cargf, npy_carg => npy_cargl: magnitude => cmath::arg;
    npy_cpowf, npy_cpow => npy_cpowl: complex2 => cmath::power;
    npy_cexpf, npy_cexp => npy_cexpl: complex => cmath::exp;
    npy_clogf, npy_clog => npy_clogl: complex => cmath::log;
    npy_csqrtf, npy_csqrt => npy_csqrtl: complex => cmath::sqrt;
    npy_csinf, npy_csin => npy_csinl: complex => cmath::sin;
    npy_ccosf, npy_ccos => npy_ccosl: complex => cmath::cos;
    npy_ctanf, npy_ctan => npy_ctanl: complex => cmath::tan;
    npy_csinhf, npy_csinh => npy_csinhl: complex => cmath::sinh;
    npy_ccoshf, npy_ccosh => npy_ccoshl: complex => cmath::cosh;
    npy_ctanhf, npy_ctanh => npy_ctanhl: complex => cmath::tanh;
    npy_casinf, npy_casin => npy_casinl: complex => cmath::arcsin;
    npy_cacosf, npy_cacos => npy_cacosl: complex => cmath::arccos;
    npy_catanf, npy_catan => npy_catanl: complex => cmath::arctan;
    npy_casinhf, npy_casinh => npy_casinhl: complex => cmath::arcsinh;
    npy_cacoshf, npy_cacosh => npy_cacoshl: complex => cmath::arccosh;
    npy_catanhf, npy_catanh => npy_catanhl: complex => cmath::arctanh;
}

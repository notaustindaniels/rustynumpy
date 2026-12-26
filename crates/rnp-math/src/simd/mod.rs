//! Elementary functions and complex arithmetic for whole arrays.
//!
//! These are the functions for which NumPy ships vectorised code of its own instead of
//! calling the C library once per element: `exp`, `log`, `sin`, `cos` and `tanh`, the
//! product, the square and the magnitude of complex numbers. Ported from
//! `umath/loops_exponent_log.dispatch.c.src`, `umath/loops_trigonometric.dispatch.cpp`,
//! `umath/loops_hyperbolic.dispatch.cpp.src`, `umath/loops_unary_complex.dispatch.c.src`
//! and `umath/loops_arithm_fp.dispatch.c.src`.
//!
//! # Results
//!
//! The best instructions the CPU has are chosen at run time, see [`Level`]. As in NumPy,
//! the results depend on that choice:
//!
//! | function                   | `X86V4`            | `X86V3`   | `Baseline` |
//! |----------------------------|--------------------|-----------|------------|
//! | `exp`, `log` for `f32`     | own (4 ULP)        | same      | C library  |
//! | `exp`, `log` for `f64`     | own (1 ULP)        | C library | C library  |
//! | `sin`, `cos` for `f32`     | own (2 ULP)        | same      | C library  |
//! | `sin`, `cos` for `f64`     | C library          | C library | C library  |
//! | `tanh`                     | own (1 ULP)        | same      | C library  |
//! | complex product and square | fused multiply-add | same      | plain      |
//! | complex magnitude          | fused multiply-add | same      | plain      |
//!
//! NumPy gives the same results bit for bit, with one exception: if it finds AVX-512 it
//! uses Intel's SVML for `exp` and `log` of `f64`, among other functions that are not in
//! this module. SVML is only available as assembly for the GNU assembler. On AArch64
//! `sin` and `cos` for `f32`, `tanh` and the complex functions use fused multiply-add,
//! like NumPy, and everything else is the C library's.
//!
//! The results of the functions of real numbers do not depend on the position of an
//! element or on the stride. For complex numbers NumPy computes some arrangements of the
//! arrays with other formulas, which round differently. The strided functions do the
//! same and say when.
//!
//! # Floating point flags
//!
//! `overflow`, `underflow`, `invalid` and `divide by zero` are raised for the same
//! arguments as by NumPy's loops. `tanh` raises nothing, nor does the magnitude of a
//! complex number unless it is computed with the formula for scalars.
//!
//! # Strided versions
//!
//! Every function also exists for arrays with arbitrary strides, in bytes like those of
//! NumPy's inner loops. The addresses need not be aligned. Source and destination may be
//! the same array with the same stride; other overlaps are only permitted where it says
//! so.

mod complex;
// Other architectures than x86-64 use only part of these.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
mod kernels;
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
mod tables;
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
mod vector;

pub use complex::{
    absolute_c64, absolute_c64_strided, absolute_c128, absolute_c128_strided, multiply_c64,
    multiply_c64_strided, multiply_c128, multiply_c128_strided, square_c64, square_c64_strided,
    square_c128, square_c128_strided,
};

use crate::libm::CMath;
use core::sync::atomic::{AtomicU8, Ordering};
#[cfg(target_arch = "aarch64")]
use kernels::{Cos, Sin, Tanh, apply};
#[cfg(target_arch = "x86_64")]
use {
    core::arch::x86_64::{__m256, __m256d, __m512, __m512d},
    kernels::avx512::{ExpF64, LogF64},
    kernels::{Cos, Exp, Log, Sin, Tanh, apply},
};

/// Instruction sets that this crate has special code for, from the least to the most
/// capable one.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
#[repr(u8)]
pub enum Level {
    /// Those that the compiler was allowed to use for the whole program.
    Baseline = 1,
    /// AVX2 and FMA. NumPy calls the level `X86_V3`.
    X86V3 = 2,
    /// AVX-512 with the F, BW, CD, DQ and VL extensions. NumPy calls it `X86_V4`.
    X86V4 = 3,
}

/// The current level, or 0 before the first use.
static LEVEL: AtomicU8 = AtomicU8::new(0);

/// The instruction set that the functions of this crate use.
///
/// This is the best one the CPU offers, unless [`limit_level`] forbade that.
#[inline]
pub fn level() -> Level {
    match LEVEL.load(Ordering::Relaxed) {
        1 => Level::Baseline,
        2 => Level::X86V3,
        3 => Level::X86V4,
        _ => initial_level(),
    }
}

/// Finds out about the CPU on the first use.
#[cold]
fn initial_level() -> Level {
    // Fails if another thread was faster. It may have set a limit, which has to stay.
    let best = detect_level() as u8;
    let _ = LEVEL.compare_exchange(0, best, Ordering::Relaxed, Ordering::Relaxed);
    level()
}

/// Forbids the use of instruction sets above `max` for the whole process.
///
/// Meant for the environment variable `NPY_DISABLE_CPU_FEATURES`, and for tests. A
/// second call replaces the limit of the first.
pub fn limit_level(max: Level) {
    LEVEL.store(detect_level().min(max) as u8, Ordering::Relaxed);
}

/// The best level that the CPU supports.
fn detect_level() -> Level {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512cd")
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vl")
        {
            return Level::X86V4;
        }
        return Level::X86V3;
    }
    Level::Baseline
}

/// A function that is applied to contiguous elements.
///
/// The pointers must be valid for reading and writing the given number of elements, and
/// either the same or not overlapping. They need not be aligned.
type UnaryFn<T> = unsafe fn(*const T, *mut T, usize);

/// Calls `f` for arrays with any strides, by copying pieces of them to the stack.
///
/// # Safety
///
/// `src` and `dst` must be valid for reading and writing `len` elements that are
/// `src_stride` and `dst_stride` bytes apart. If they overlap, it must be the same array
/// with the same stride. The CPU must have the instructions that `f` uses.
unsafe fn apply_strided<T: crate::Float>(
    f: UnaryFn<T>,
    src: *const T,
    src_stride: isize,
    dst: *mut T,
    dst_stride: isize,
    len: usize,
) {
    const PIECE: usize = 128;
    let contiguous = size_of::<T>() as isize;
    // SAFETY: the offsets stay below `len` elements, or `PIECE` for the buffer.
    unsafe {
        if src_stride == contiguous && dst_stride == contiguous {
            return f(src, dst, len);
        }
        let mut buffer = [T::ZERO; PIECE];
        for start in (0..len).step_by(PIECE) {
            let n = PIECE.min(len - start);
            let src = src.wrapping_byte_offset(start as isize * src_stride);
            let dst = dst.wrapping_byte_offset(start as isize * dst_stride);
            let from = if src_stride == contiguous {
                src
            } else {
                for i in 0..n {
                    buffer[i] = src
                        .wrapping_byte_offset(i as isize * src_stride)
                        .read_unaligned();
                }
                buffer.as_ptr()
            };
            if dst_stride == contiguous {
                f(from, dst, n);
            } else {
                f(from, buffer.as_mut_ptr(), n);
                for i in 0..n {
                    dst.wrapping_byte_offset(i as isize * dst_stride)
                        .write_unaligned(buffer[i]);
                }
            }
        }
    }
}

/// Defines the public functions of one variable.
///
/// `$select` chooses the implementation for the [`Level`].
macro_rules! unary_functions {
    ($(
        $(#[$doc:meta])*
        $name:ident, $strided:ident($scalar:ident) => $select:ident;
    )*) => {$(
        $(#[$doc])*
        ///
        /// # Panics
        ///
        /// If the lengths differ.
        pub fn $name(src: &[$scalar], dst: &mut [$scalar]) {
            assert_eq!(src.len(), dst.len(), "the arrays differ in length");
            // SAFETY: slices are valid for their length, and a mutable one does not
            // overlap any other. The implementation suits the CPU.
            unsafe { $select()(src.as_ptr(), dst.as_mut_ptr(), src.len()) }
        }

        #[doc = concat!("[`", stringify!($name), "`] for arrays with strides, in bytes.")]
        ///
        /// # Safety
        ///
        /// `src` and `dst` must be valid for reading and writing `len` elements that are
        /// `src_stride` and `dst_stride` bytes apart. If they overlap, it must be the
        /// same array with the same stride.
        pub unsafe fn $strided(
            src: *const $scalar,
            src_stride: isize,
            dst: *mut $scalar,
            dst_stride: isize,
            len: usize,
        ) {
            // SAFETY: guaranteed by the caller. The implementation suits the CPU.
            unsafe { apply_strided($select(), src, src_stride, dst, dst_stride, len) }
        }
    )*};
}

unary_functions! {
    /// `np.exp` for `float32`.
    exp_f32, exp_f32_strided(f32) => select_exp_f32;
    /// `np.exp` for `float64`.
    exp_f64, exp_f64_strided(f64) => select_exp_f64;
    /// `np.log` for `float32`. Negative numbers give NaN and raise `invalid`, zero gives
    /// negative infinity and raises `divide by zero`.
    log_f32, log_f32_strided(f32) => select_log_f32;
    /// `np.log` for `float64`. Negative numbers give NaN and raise `invalid`, zero gives
    /// negative infinity and raises `divide by zero`.
    log_f64, log_f64_strided(f64) => select_log_f64;
    /// `np.sin` for `float32`. Infinities give NaN and raise `invalid`.
    sin_f32, sin_f32_strided(f32) => select_sin_f32;
    /// `np.sin` for `float64`. Infinities give NaN and raise `invalid`.
    sin_f64, sin_f64_strided(f64) => select_sin_f64;
    /// `np.cos` for `float32`. Infinities give NaN and raise `invalid`.
    cos_f32, cos_f32_strided(f32) => select_cos_f32;
    /// `np.cos` for `float64`. Infinities give NaN and raise `invalid`.
    cos_f64, cos_f64_strided(f64) => select_cos_f64;
    /// `np.tanh` for `float32`.
    tanh_f32, tanh_f32_strided(f32) => select_tanh_f32;
    /// `np.tanh` for `float64`.
    tanh_f64, tanh_f64_strided(f64) => select_tanh_f64;
}

/// Defines a function that returns the implementation for the current [`Level`].
///
/// For each level that has one, the vector type and the kernel are given. Other levels
/// use what the next lower one uses, and the last resort is the function of the C
/// library. The flags of a `quiet` function are discarded.
macro_rules! select {
    ($(
        $select:ident($scalar:ident), $flags:ident
        $(, x86_v4: $vector4:ident with $kernel4:ty)?
        $(, x86_v3: $vector3:ident with $kernel3:ty)?
        $(, aarch64: $lanes:literal lanes with $kernel_arm:ty)?
        , else: $libm:ident;
    )*) => {$(
        #[inline]
        fn $select() -> UnaryFn<$scalar> {
            unsafe fn libm(src: *const $scalar, dst: *mut $scalar, len: usize) {
                for i in 0..len {
                    // SAFETY: guaranteed by the caller.
                    unsafe { dst.add(i).write_unaligned(src.add(i).read_unaligned().$libm()) }
                }
            }
            #[cfg(target_arch = "x86_64")]
            match level() {
                $(Level::X86V4 => {
                    #[target_feature(enable = "avx512f,avx512bw,avx512cd,avx512dq,avx512vl")]
                    unsafe fn v4(src: *const $scalar, dst: *mut $scalar, len: usize) {
                        // SAFETY: guaranteed by the caller.
                        select!($flags, unsafe { apply::<$vector4, $kernel4>(src, dst, len) })
                    }
                    v4
                })?
                $(Level::X86V3 => {
                    #[target_feature(enable = "avx2,fma")]
                    unsafe fn v3(src: *const $scalar, dst: *mut $scalar, len: usize) {
                        // SAFETY: guaranteed by the caller.
                        select!($flags, unsafe { apply::<$vector3, $kernel3>(src, dst, len) })
                    }
                    v3
                })?
                _ => libm,
            }
            $(
                #[cfg(target_arch = "aarch64")]
                {
                    let _ = libm;
                    unsafe fn neon(src: *const $scalar, dst: *mut $scalar, len: usize) {
                        type V = vector::portable::Lanes<$scalar, $lanes>;
                        // SAFETY: guaranteed by the caller, and V works on any CPU.
                        select!($flags, unsafe { apply::<V, $kernel_arm>(src, dst, len) })
                    }
                    neon
                }
                #[cfg(not(target_arch = "aarch64"))]
            )?
            #[cfg(not(target_arch = "x86_64"))]
            libm
        }
    )*};
    (raises, $apply:expr) => {
        $apply
    };
    (quiet, $apply:expr) => {{
        let before = crate::fpstatus::get();
        $apply;
        crate::fpstatus::restore(before);
    }};
}

select! {
    select_exp_f32(f32), raises, x86_v4: __m512 with Exp<__m512>,
        x86_v3: __m256 with Exp<__m256>, else: c_exp;
    select_exp_f64(f64), raises, x86_v4: __m512d with ExpF64, else: c_exp;
    select_log_f32(f32), raises, x86_v4: __m512 with Log<__m512>,
        x86_v3: __m256 with Log<__m256>, else: c_log;
    select_log_f64(f64), raises, x86_v4: __m512d with LogF64, else: c_log;
    select_sin_f32(f32), raises, x86_v4: __m512 with Sin, x86_v3: __m256 with Sin,
        aarch64: 4 lanes with Sin, else: c_sin;
    select_sin_f64(f64), raises, else: c_sin;
    select_cos_f32(f32), raises, x86_v4: __m512 with Cos, x86_v3: __m256 with Cos,
        aarch64: 4 lanes with Cos, else: c_cos;
    select_cos_f64(f64), raises, else: c_cos;
    select_tanh_f32(f32), quiet, x86_v4: __m512 with Tanh, x86_v3: __m256 with Tanh,
        aarch64: 4 lanes with Tanh, else: c_tanh;
    select_tanh_f64(f64), quiet, x86_v4: __m512d with Tanh, x86_v3: __m256d with Tanh,
        aarch64: 2 lanes with Tanh, else: c_tanh;
}

//! The innermost loops, compiled once per instruction set and collected in one
//! table of function pointers per scalar type and level.

use num_complex::Complex;

use super::cpu::Level;
use super::scalar::BlasScalar;

/// Repeat a block with a constant counting through a list, so that the compiler
/// sees straight-line code whatever its unrolling heuristics.
macro_rules! each {
    ($i:ident in [$($v:literal)*] $body:block) => {
        $({
            const $i: usize = $v;
            $body
        })*
    };
}

mod gemm;
mod level1;
mod simd;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod sse2;
mod tri;

/// The vectors of the lowest level.
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod baseline {
    pub type Base32 = super::sse2::Sse2<f32>;
    pub type Base64 = super::sse2::Sse2<f64>;
}
#[cfg(any(not(target_arch = "x86_64"), miri))]
mod baseline {
    pub type Base32 = super::simd::Portable<f32, 4>;
    pub type Base64 = super::simd::Portable<f64, 2>;
}

/// Flag of a micro-kernel: do not read `C`, take it as zero.
pub const OVERWRITE: u8 = 1;
/// Flag of a complex micro-kernel: conjugate the sum of products.
pub const NEGATE_IMAG: u8 = 2;

/// `(k, alpha, a, inca, b, rsb, csb, c, csc, rows, flags)`; see `gemm.rs`.
pub type MicroKernel<T> =
    unsafe fn(usize, T, *const T, isize, *const T, isize, isize, *mut T, isize, usize, u8);

/// `(n, unit, a, x)`; see `tri.rs`.
pub type TriKernel<T> = unsafe fn(usize, bool, *const T, *mut T);

/// See [`Kernels::symv4`].
pub type SymvKernel<T> =
    unsafe fn(usize, *const *const T, *const T, bool, *mut T, *const T, bool, *mut T);

/// Everything the drivers need for one scalar type at one level.
pub struct Kernels<T: BlasScalar> {
    /// Elements per vector; for complex types, per pair of vectors.
    pub lanes: usize,
    /// Vectors of rows in the largest micro-kernel.
    pub vr: usize,
    /// Columns in the largest micro-kernel.
    pub nr: usize,
    /// Micro-kernels for `v <= vr` vectors and `n <= nr` columns, at
    /// `(n - 1) * vr + v - 1`.
    pub micro: &'static [MicroKernel<T>],
    /// `(height, rows, k, a, rsa, csa, conj, dst)`
    pub pack_a: unsafe fn(usize, usize, usize, *const T, isize, isize, bool, *mut T),
    /// `(cols, k, b, rsb, csb, dst)`
    pub pack_b: unsafe fn(usize, usize, *const T, isize, isize, *mut T),
    /// `(n, factors, conj, columns, y)`, for 1, 2 and 4 columns
    pub axpy: [unsafe fn(usize, *const T, bool, *const *const T, *mut T); 3],
    /// `(n, rows, conj_rows, x, conj_x, out)`, for 1 and 4 rows
    pub dots: [unsafe fn(usize, *const *const T, bool, *const T, bool, *mut T); 2],
    /// Like `dots[0]` with more accumulators: faster, other rounding.
    pub dot: unsafe fn(usize, *const *const T, bool, *const T, bool, *mut T),
    /// `(n, columns, factors, conj_axpy, y, x, conj_dot, out)`, for 4 columns
    pub symv4: SymvKernel<T>,
    /// `(n, alpha, x)`
    pub scal: unsafe fn(usize, T, *mut T),
    /// `(n, alpha, x)`, over real numbers
    pub scal_real: unsafe fn(usize, T::Real, *mut T::Real),
    /// `(n, x, y, c, s)`, over real numbers
    pub rot: unsafe fn(usize, *mut T::Real, *mut T::Real, T::Real, T::Real),
    /// `(n, x)`, over real numbers
    pub asum: unsafe fn(usize, *const T::Real) -> T::Real,
    /// `(n, x, start)`
    pub max_abs1: unsafe fn(usize, *const T, T::Real) -> T::Real,
    /// Triangular products for `1 << i` vectors.
    pub tri_mul: &'static [TriKernel<T>],
    /// Triangular solves for `1 << i` vectors.
    pub tri_solve: &'static [TriKernel<T>],
}

/// Gives each scalar type its kernels.
pub trait Dispatch: Sized {
    fn kernels(level: Level) -> &'static Kernels<Self>
    where
        Self: BlasScalar;
}

/// The kernels of the current thread's level.
#[inline]
pub fn current<T: BlasScalar>() -> &'static Kernels<T> {
    T::kernels(super::cpu::current())
}

/// Instantiate the kernels of one instruction set, with its target features
/// enabled on every entry point; the generic bodies are inlined into these.
macro_rules! instruction_set {
    (
        $name:ident, $features:literal, f32: $s32:ty, f64: $s64:ty,
        real: $real_rows:tt x [$($real_cols:literal)*],
        complex: $complex_rows:tt x [$($complex_cols:literal)*]
    ) => {
        mod $name {
            use num_complex::Complex;

            use super::simd::*;
            use super::{BlasScalar, Kernels, gemm, level1, tri};

            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            unsafe fn micro_real<S: Simd, const VR: usize, const NR: usize>(
                k: usize,
                alpha: S::E,
                a: *const S::E,
                inca: isize,
                b: *const S::E,
                rsb: isize,
                csb: isize,
                c: *mut S::E,
                csc: isize,
                rows: usize,
                flags: u8,
            ) {
                gemm::ukr_real::<S, VR, NR>(k, alpha, a, inca, b, rsb, csb, c, csc, rows, flags)
            }

            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            unsafe fn micro_complex<S: Simd, const VR: usize, const NR: usize>(
                k: usize,
                alpha: Complex<S::E>,
                a: *const Complex<S::E>,
                inca: isize,
                b: *const Complex<S::E>,
                rsb: isize,
                csb: isize,
                c: *mut Complex<S::E>,
                csc: isize,
                rows: usize,
                flags: u8,
            ) {
                gemm::ukr_complex::<S, VR, NR>(k, alpha, a, inca, b, rsb, csb, c, csc, rows, flags)
            }

            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            unsafe fn pack_a_real<S: Simd>(
                height: usize,
                rows: usize,
                k: usize,
                a: *const S::E,
                rsa: isize,
                csa: isize,
                conj: bool,
                dst: *mut S::E,
            ) {
                gemm::pack_a_real::<S>(height, rows, k, a, rsa, csa, conj, dst)
            }

            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            unsafe fn pack_a_complex<S: Simd>(
                height: usize,
                rows: usize,
                k: usize,
                a: *const Complex<S::E>,
                rsa: isize,
                csa: isize,
                conj: bool,
                dst: *mut Complex<S::E>,
            ) {
                gemm::pack_a_complex::<S>(height, rows, k, a, rsa, csa, conj, dst)
            }

            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            unsafe fn pack_b<T: BlasScalar>(
                cols: usize,
                k: usize,
                b: *const T,
                rsb: isize,
                csb: isize,
                dst: *mut T,
            ) {
                gemm::pack_b(cols, k, b, rsb, csb, dst)
            }

            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            unsafe fn axpy_real<S: Simd, const K: usize>(
                n: usize,
                factors: *const S::E,
                conj: bool,
                cols: *const *const S::E,
                y: *mut S::E,
            ) {
                level1::axpy_real::<S, K>(n, factors, conj, cols, y)
            }

            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            unsafe fn axpy_complex<S: Simd, const K: usize>(
                n: usize,
                factors: *const Complex<S::E>,
                conj: bool,
                cols: *const *const Complex<S::E>,
                y: *mut Complex<S::E>,
            ) {
                level1::axpy_complex::<S, K>(n, factors, conj, cols, y)
            }

            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            unsafe fn dot_real<S: Simd, const K: usize, const U: usize>(
                n: usize,
                rows: *const *const S::E,
                conj_rows: bool,
                x: *const S::E,
                conj_x: bool,
                out: *mut S::E,
            ) {
                level1::dot_real::<S, K, U>(n, rows, conj_rows, x, conj_x, out)
            }

            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            unsafe fn dot_complex<S: Simd, const K: usize, const U: usize>(
                n: usize,
                rows: *const *const Complex<S::E>,
                conj_rows: bool,
                x: *const Complex<S::E>,
                conj_x: bool,
                out: *mut Complex<S::E>,
            ) {
                level1::dot_complex::<S, K, U>(n, rows, conj_rows, x, conj_x, out)
            }

            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            unsafe fn symv4_real<S: Simd>(
                n: usize,
                cols: *const *const S::E,
                factors: *const S::E,
                conj_axpy: bool,
                y: *mut S::E,
                x: *const S::E,
                conj_dot: bool,
                out: *mut S::E,
            ) {
                level1::symv4_real::<S>(n, cols, factors, conj_axpy, y, x, conj_dot, out)
            }

            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            unsafe fn symv4_complex<S: Simd>(
                n: usize,
                cols: *const *const Complex<S::E>,
                factors: *const Complex<S::E>,
                conj_axpy: bool,
                y: *mut Complex<S::E>,
                x: *const Complex<S::E>,
                conj_dot: bool,
                out: *mut Complex<S::E>,
            ) {
                level1::symv4_complex::<S>(n, cols, factors, conj_axpy, y, x, conj_dot, out)
            }

            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            unsafe fn scal_real<S: Simd>(n: usize, alpha: S::E, x: *mut S::E) {
                level1::scal_real::<S>(n, alpha, x)
            }

            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            unsafe fn scal_complex<S: Simd>(
                n: usize,
                alpha: Complex<S::E>,
                x: *mut Complex<S::E>,
            ) {
                level1::scal_complex::<S>(n, alpha, x)
            }

            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            unsafe fn rot<S: Simd>(n: usize, x: *mut S::E, y: *mut S::E, c: S::E, s: S::E) {
                level1::rot::<S>(n, x, y, c, s)
            }

            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            unsafe fn asum<S: Simd>(n: usize, x: *const S::E) -> S::E {
                level1::asum::<S>(n, x)
            }

            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            unsafe fn max_abs1<S: Simd, T: BlasScalar<Real = S::E>>(
                n: usize,
                x: *const T,
                start: S::E,
            ) -> S::E {
                level1::max_abs1::<S, T>(n, x, start)
            }

            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            unsafe fn tri_real<S: Simd, const W: usize, const MUL: bool>(
                n: usize,
                unit: bool,
                a: *const S::E,
                x: *mut S::E,
            ) {
                tri::tri_real::<S, W, MUL>(n, unit, a, x)
            }

            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            unsafe fn tri_complex<S: Simd, const W: usize, const MUL: bool>(
                n: usize,
                unit: bool,
                a: *const Complex<S::E>,
                x: *mut Complex<S::E>,
            ) {
                tri::tri_complex::<S, W, MUL>(n, unit, a, x)
            }

            const fn real<S: Simd>() -> Kernels<S::E> {
                Kernels {
                    lanes: S::LANES,
                    vr: $real_rows,
                    nr: [$($real_cols),*].len(),
                    micro: micro_table!(micro_real, S, $real_rows, [$($real_cols)*]),
                    pack_a: pack_a_real::<S>,
                    pack_b: pack_b::<S::E>,
                    axpy: [axpy_real::<S, 1>, axpy_real::<S, 2>, axpy_real::<S, 4>],
                    dots: [dot_real::<S, 1, 2>, dot_real::<S, 4, 2>],
                    dot: dot_real::<S, 1, 4>,
                    symv4: symv4_real::<S>,
                    scal: scal_real::<S>,
                    scal_real: scal_real::<S>,
                    rot: rot::<S>,
                    asum: asum::<S>,
                    max_abs1: max_abs1::<S, S::E>,
                    tri_mul: &[
                        tri_real::<S, 1, true>,
                        tri_real::<S, 2, true>,
                        tri_real::<S, 4, true>,
                        tri_real::<S, 8, true>,
                    ],
                    tri_solve: &[
                        tri_real::<S, 1, false>,
                        tri_real::<S, 2, false>,
                        tri_real::<S, 4, false>,
                        tri_real::<S, 8, false>,
                    ],
                }
            }

            const fn complex<S: Simd>() -> Kernels<Complex<S::E>>
            where
                Complex<S::E>: BlasScalar<Real = S::E>,
            {
                Kernels {
                    lanes: S::LANES,
                    vr: $complex_rows,
                    nr: [$($complex_cols),*].len(),
                    micro: micro_table!(micro_complex, S, $complex_rows, [$($complex_cols)*]),
                    pack_a: pack_a_complex::<S>,
                    pack_b: pack_b::<Complex<S::E>>,
                    axpy: [axpy_complex::<S, 1>, axpy_complex::<S, 2>, axpy_complex::<S, 4>],
                    dots: [dot_complex::<S, 1, 2>, dot_complex::<S, 4, 2>],
                    dot: dot_complex::<S, 1, 4>,
                    symv4: symv4_complex::<S>,
                    scal: scal_complex::<S>,
                    scal_real: scal_real::<S>,
                    rot: rot::<S>,
                    asum: asum::<S>,
                    max_abs1: max_abs1::<S, Complex<S::E>>,
                    tri_mul: &[
                        tri_complex::<S, 1, true>,
                        tri_complex::<S, 2, true>,
                        tri_complex::<S, 4, true>,
                    ],
                    tri_solve: &[
                        tri_complex::<S, 1, false>,
                        tri_complex::<S, 2, false>,
                        tri_complex::<S, 4, false>,
                    ],
                }
            }

            pub static F32: Kernels<f32> = real::<$s32>();
            pub static F64: Kernels<f64> = real::<$s64>();
            pub static C64: Kernels<Complex<f32>> = complex::<$s32>();
            pub static C128: Kernels<Complex<f64>> = complex::<$s64>();
        }
    };
}

/// All micro-kernels up to `$rows` vectors, for each number of columns.
macro_rules! micro_table {
    ($f:ident, $s:ident, 1, [$($n:literal)*]) => {
        &[$($f::<$s, 1, $n>),*]
    };
    ($f:ident, $s:ident, 2, [$($n:literal)*]) => {
        &[$($f::<$s, 1, $n>, $f::<$s, 2, $n>),*]
    };
    ($f:ident, $s:ident, 3, [$($n:literal)*]) => {
        &[$($f::<$s, 1, $n>, $f::<$s, 2, $n>, $f::<$s, 3, $n>),*]
    };
}

instruction_set!(
    base, "sse2", f32: super::baseline::Base32, f64: super::baseline::Base64,
    real: 2 x [1 2 3 4], complex: 1 x [1 2 3 4]
);
#[cfg(target_arch = "x86_64")]
instruction_set!(
    // 3 x 4 would fill all 16 registers, and LLVM then spills one.
    v3, "avx2,fma", f32: Avx2<f32>, f64: Avx2<f64>,
    real: 2 x [1 2 3 4 5 6], complex: 1 x [1 2 3 4 5 6]
);
#[cfg(target_arch = "x86_64")]
instruction_set!(
    v4, "avx512f,avx512bw,avx512cd,avx512dq,avx512vl,avx2,fma",
    f32: Avx512<f32>, f64: Avx512<f64>,
    real: 3 x [1 2 3 4 5 6 7 8], complex: 2 x [1 2 3 4 5 6]
);

macro_rules! dispatch {
    ($($t:ty: $table:ident),*) => {$(
        impl Dispatch for $t {
            #[inline]
            fn kernels(level: Level) -> &'static Kernels<$t> {
                match level {
                    #[cfg(target_arch = "x86_64")]
                    Level::V4 => &v4::$table,
                    #[cfg(target_arch = "x86_64")]
                    Level::V3 => &v3::$table,
                    _ => &base::$table,
                }
            }
        }
    )*};
}
dispatch!(f32: F32, f64: F64, Complex<f32>: C64, Complex<f64>: C128);

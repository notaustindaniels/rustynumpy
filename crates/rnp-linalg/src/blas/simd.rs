//! A small abstraction over vector instruction sets.
//!
//! Kernels are written once over [`Simd`] and compiled for AVX-512, AVX2 with
//! FMA, and plain arrays that LLVM turns into SSE2 or NEON code. The instruction
//! set is picked at run time, like OpenBLAS's `DYNAMIC_ARCH` builds do.
//!
//! Everything here is `#[inline(always)]` so that it ends up inside a function
//! carrying the right `#[target_feature]`; [`SimdReal::dispatch`] provides one.

use crate::scalar::{Real, Scalar};
use core::marker::PhantomData;
use core::sync::atomic::{AtomicU8, Ordering};
use rnp_math::Float;

/// Vector instruction sets the kernels are compiled for.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
#[repr(u8)]
pub enum SimdLevel {
    /// Whatever the compilation target guarantees, for example SSE2 or NEON.
    Portable = 1,
    /// AVX2 and FMA.
    Avx2 = 2,
    /// AVX-512 F, VL, DQ and BW.
    Avx512 = 3,
}

/// The selected [`SimdLevel`], 0 while undecided.
static LEVEL: AtomicU8 = AtomicU8::new(0);

/// The best level this CPU supports.
fn detect() -> SimdLevel {
    #[cfg(target_arch = "x86_64")]
    {
        let avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        if avx2
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512bw")
        {
            return SimdLevel::Avx512;
        }
        if avx2 {
            return SimdLevel::Avx2;
        }
    }
    SimdLevel::Portable
}

/// The instruction set the kernels currently use.
#[inline]
pub fn simd_level() -> SimdLevel {
    match LEVEL.load(Ordering::Relaxed) {
        1 => SimdLevel::Portable,
        2 => SimdLevel::Avx2,
        3 => SimdLevel::Avx512,
        _ => {
            let level = detect();
            LEVEL.store(level as u8, Ordering::Relaxed);
            level
        }
    }
}

/// Selects the instruction set for all threads, for tests and benchmarks.
///
/// A level the CPU does not support is lowered to the best one it does. Returns
/// the level now in effect.
pub fn set_simd_level(level: SimdLevel) -> SimdLevel {
    let level = level.min(detect());
    LEVEL.store(level as u8, Ordering::Relaxed);
    level
}

/// A kernel that can be compiled for any instruction set.
pub trait Kernel<E: Real> {
    type Out;
    /// Runs the kernel. Implementations must be `#[inline(always)]`.
    ///
    /// # Safety
    /// The CPU must support the instructions `S` uses, and whatever the kernel
    /// itself requires of its operands must hold.
    unsafe fn run<S: Simd<E = E>>(self) -> Self::Out;
}

/// `a * b + c` with fused operations if the instruction set has them, in the way in which
/// GCC contracts OpenBLAS's C code: for complex numbers only the products with the real part
/// of `a` are fused, with those with its imaginary part.
#[inline(always)]
pub(crate) unsafe fn fused<S: Simd, T: Scalar<Real = S::E>>(a: T, b: T, c: T) -> T {
    // SAFETY: the caller runs on a CPU that supports `S`.
    unsafe {
        if T::COMPLEX {
            let re = S::mul_add_scalar(a.re(), b.re(), -(a.im() * b.im()));
            let im = S::mul_add_scalar(a.re(), b.im(), a.im() * b.re());
            T::new(c.re() + re, c.im() + im)
        } else {
            T::from_real(S::mul_add_scalar(a.re(), b.re(), c.re()))
        }
    }
}

/// Run-time selection of an instruction set for a real type.
pub trait SimdReal: Sized {
    /// Runs `k` compiled for the instruction set [`simd_level`] names.
    ///
    /// Another thread may change the level at any time. Kernels that work together on
    /// data whose layout depends on it need [`SimdReal::dispatch_at`].
    ///
    /// # Safety
    /// Whatever the kernel requires of its operands must hold.
    #[inline]
    unsafe fn dispatch<K: Kernel<Self>>(k: K) -> K::Out
    where
        Self: Real,
    {
        // SAFETY: `simd_level` never exceeds what the CPU supports; the rest is forwarded.
        unsafe { Self::dispatch_at(simd_level(), k) }
    }

    /// Runs `k` with vectors of at most 256 bits, like OpenBLAS's kernels for processors
    /// with AVX2, for sums whose order depends on the number of lanes.
    ///
    /// # Safety
    /// Whatever the kernel requires of its operands must hold.
    #[inline]
    unsafe fn dispatch_256<K: Kernel<Self>>(k: K) -> K::Out
    where
        Self: Real,
    {
        // SAFETY: as in `dispatch`; a processor with AVX-512 has AVX2, too.
        unsafe { Self::dispatch_at(simd_level().min(SimdLevel::Avx2), k) }
    }

    /// Runs `k` compiled for the given instruction set.
    ///
    /// # Safety
    /// The CPU must support the instruction set, which is the case for whatever
    /// [`simd_level`] returned, and whatever the kernel requires of its operands must hold.
    unsafe fn dispatch_at<K: Kernel<Self>>(level: SimdLevel, k: K) -> K::Out
    where
        Self: Real;
}

/// One call of the matrix product micro-kernel, `C += alpha * A * B`, or
/// `C = 0 + alpha * A * B`.
///
/// `A` is a packed panel (see `gemm.rs` for the layout) or, for real types, a
/// block of a column-major matrix. `B` is addressed with strides so that it can
/// be used with or without packing. Distances are in units of the real type,
/// except `ldc`.
#[derive(Clone, Copy)]
pub struct Tile<T: Scalar> {
    /// Inner dimension.
    pub k: usize,
    pub a: *const T::Real,
    /// Distance between two columns of `A`.
    pub a_col: isize,
    /// Whether the last vector of rows of `A` may be read as a whole. Panels are
    /// padded, matrices are not.
    pub padded: bool,
    pub b: *const T::Real,
    /// Distance between `B[p, j]` and `B[p + 1, j]`.
    pub b_row: isize,
    /// Distance between `B[p, j]` and `B[p, j + 1]`.
    pub b_col: isize,
    pub alpha: T,
    pub c: *mut T,
    pub ldc: isize,
    /// How many elements of the last vector of rows exist in `C`.
    pub last: usize,
    /// Whether to replace `C` instead of adding to it.
    pub fresh: bool,
}

/// A micro-kernel for a fixed number of rows and columns.
pub type TileFn<T> = unsafe fn(&Tile<T>);

/// The micro-kernels of one instruction set for one element type.
pub struct TileSet<T: Scalar> {
    /// Elements per vector.
    pub lanes: usize,
    /// Vectors of rows the largest kernel handles.
    pub mv: usize,
    /// Columns the largest kernel handles.
    pub nr: usize,
    /// Kernel for `v` vectors and `n` columns at `(v - 1) * nr + n - 1`.
    pub table: &'static [TileFn<T>],
}

impl<T: Scalar> TileSet<T> {
    /// How many vectors `rows` elements take.
    #[inline(always)]
    pub fn vectors(&self, rows: usize) -> usize {
        // Much faster than the division it stands for.
        (rows + self.lanes - 1) >> self.lanes.trailing_zeros()
    }
}

impl<T: Scalar> Clone for TileSet<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: Scalar> Copy for TileSet<T> {}

/// A vector of [`Simd::N`] real numbers.
///
/// # Safety
/// All methods require that the CPU supports the instruction set; pointers must
/// be valid for the lanes accessed but need no alignment.
pub trait Simd: Copy + 'static {
    type E: Real;
    type V: Copy;
    /// The same instruction set with half as many lanes, or `Self` for one lane.
    type Half: Simd<E = Self::E>;
    /// Number of lanes.
    const N: usize;

    unsafe fn zero() -> Self::V;
    unsafe fn splat(x: Self::E) -> Self::V;
    /// Lanes `a, b, a, b, ...`.
    unsafe fn alternate(a: Self::E, b: Self::E) -> Self::V;
    unsafe fn load(p: *const Self::E) -> Self::V;
    unsafe fn store(p: *mut Self::E, v: Self::V);
    /// Loads `n < N` lanes and zeroes the rest.
    unsafe fn load_partial(p: *const Self::E, n: usize) -> Self::V;
    /// Loads `0 < n <= N` lanes and repeats the last one in the rest.
    unsafe fn load_clamped(p: *const Self::E, n: usize) -> Self::V;
    /// Stores the first `n < N` lanes.
    unsafe fn store_partial(p: *mut Self::E, n: usize, v: Self::V);
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn mul(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn div(a: Self::V, b: Self::V) -> Self::V;
    /// `a * b + c`, fused if the instruction set can.
    unsafe fn mul_add(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    /// `c - a * b`, fused if the instruction set can.
    unsafe fn neg_mul_add(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    /// `a * b + c` for single numbers, rounded like [`Simd::mul_add`].
    unsafe fn mul_add_scalar(a: Self::E, b: Self::E, c: Self::E) -> Self::E;
    /// Exchanges lanes 0 and 1, 2 and 3, and so on.
    unsafe fn swap_pairs(a: Self::V) -> Self::V;
    /// Adds the upper half of the lanes to the lower half.
    unsafe fn fold(a: Self::V) -> <Self::Half as Simd>::V;
    /// Sum of all lanes. The order is that of OpenBLAS's kernels: halves are added until
    /// 128 bits are left, and then neighbours.
    #[inline(always)]
    unsafe fn sum(a: Self::V) -> Self::E {
        // SAFETY: the caller runs on a CPU that supports `Self`, and with it `Half`.
        unsafe { Self::Half::sum(Self::fold(a)) }
    }
    /// Sums of the even and of the odd lanes, by adding halves.
    #[inline(always)]
    unsafe fn sum_pairs(a: Self::V) -> (Self::E, Self::E) {
        // SAFETY: as in `sum`.
        unsafe { Self::Half::sum_pairs(Self::fold(a)) }
    }
    /// Lane-wise `|a|`.
    unsafe fn abs(a: Self::V) -> Self::V;
    /// Lane-wise `if b > a { b } else { a }`, so NaN in `b` is ignored.
    unsafe fn max_of(a: Self::V, b: Self::V) -> Self::V;
    /// Largest lane.
    unsafe fn max_lane(a: Self::V) -> Self::E;
    /// Splits `r0 i0 r1 i1 ...` stored in two vectors into `r0 r1 ...` and
    /// `i0 i1 ...`.
    unsafe fn deinterleave(a: Self::V, b: Self::V) -> (Self::V, Self::V);
    /// Inverse of [`Simd::deinterleave`].
    unsafe fn interleave(re: Self::V, im: Self::V) -> (Self::V, Self::V);
    /// Micro-kernels compiled for this instruction set.
    fn tiles<T: Scalar<Real = Self::E>>() -> TileSet<T>;
}

/// Lists the micro-kernels `$f::<Self, T, v, n>` for a [`TileSet`].
macro_rules! tiles {
    ($f:ident, $mv:literal x $nr:literal; $($v:literal: $($n:literal)*);*) => {
        TileSet {
            lanes: Self::N,
            mv: $mv,
            nr: $nr,
            table: const { &[$($($f::<Self, T, $v, $n> as TileFn<T>),*),*] },
        }
    };
}

/// The matrix product micro-kernel for `MV` vectors of rows and `NR` columns.
///
/// Each step loads one column of the packed panel, multiplies it by one row of
/// `B` and adds to `MV * NR` accumulators that stay in registers. Complex
/// numbers are kept as separate real and imaginary vectors, so only the final
/// update has to shuffle.
#[inline(always)]
unsafe fn tile_body<S: Simd, T: Scalar<Real = S::E>, const MV: usize, const NR: usize>(
    t: &Tile<T>,
) {
    // SAFETY: the caller guarantees that the panel, `B` and `C` cover the tile.
    unsafe {
        let z = S::zero();
        let mut re = [[z; MV]; NR];
        let mut im = [[z; MV]; NR];
        let (mut a, mut b) = (t.a, t.b);
        let (b_row, b_col) = (t.b_row, t.b_col);
        let clamp = !t.padded && t.last < S::N;
        for _ in 0..t.k {
            if T::COMPLEX {
                let mut ar = [z; MV];
                let mut ai = [z; MV];
                for v in 0..MV {
                    ar[v] = S::load(a.add(2 * v * S::N));
                    ai[v] = S::load(a.add((2 * v + 1) * S::N));
                }
                for j in 0..NR {
                    let bp = b.offset(j as isize * b_col);
                    let br = S::splat(*bp);
                    let bi = S::splat(*bp.add(1));
                    for v in 0..MV {
                        re[j][v] = S::mul_add(ar[v], br, re[j][v]);
                        im[j][v] = S::mul_add(ar[v], bi, im[j][v]);
                        re[j][v] = S::neg_mul_add(ai[v], bi, re[j][v]);
                        im[j][v] = S::mul_add(ai[v], br, im[j][v]);
                    }
                }
            } else {
                let mut ar = [z; MV];
                for v in 0..MV - 1 {
                    ar[v] = S::load(a.add(v * S::N));
                }
                let end = a.add((MV - 1) * S::N);
                ar[MV - 1] = if clamp {
                    S::load_clamped(end, t.last)
                } else {
                    S::load(end)
                };
                for j in 0..NR {
                    let br = S::splat(*b.offset(j as isize * b_col));
                    for v in 0..MV {
                        re[j][v] = S::mul_add(ar[v], br, re[j][v]);
                    }
                }
            }
            a = a.offset(t.a_col);
            b = b.offset(b_row);
        }

        let (alr, ali) = (S::splat(t.alpha.re()), S::splat(t.alpha.im()));
        for j in 0..NR {
            let c = t.c.offset(j as isize * t.ldc) as *mut S::E;
            for v in 0..MV {
                let c = c.add(v * S::N * T::PARTS);
                let whole = v + 1 < MV || t.last == S::N;
                if T::COMPLEX {
                    let (x, y) = (re[j][v], im[j][v]);
                    let xr = S::neg_mul_add(ali, y, S::mul(alr, x));
                    let xi = S::mul_add(ali, x, S::mul(alr, y));
                    let (lo, hi) = S::interleave(xr, xi);
                    let d = c.wrapping_add(S::N);
                    let (first, second) = if whole {
                        (S::N, S::N)
                    } else {
                        ((2 * t.last).min(S::N), (2 * t.last).saturating_sub(S::N))
                    };
                    write::<S>(c, first, S::add(read::<S>(c, first, t.fresh), lo));
                    write::<S>(d, second, S::add(read::<S>(d, second, t.fresh), hi));
                } else {
                    let len = if whole { S::N } else { t.last };
                    let old = read::<S>(c, len, t.fresh);
                    write::<S>(c, len, S::mul_add(alr, re[j][v], old));
                }
            }
        }
    }
}

/// Transposes the `S::N` x `S::N` matrix whose rows are the first `S::N` vectors
/// of `v`, by repeated perfect shuffles.
#[inline(always)]
pub unsafe fn transpose<S: Simd>(v: &mut [S::V; 16]) {
    let half = S::N / 2;
    let mut left = S::N;
    while left > 1 {
        let old = *v;
        for i in 0..half {
            // SAFETY: the caller runs on a CPU that supports `S`.
            (v[2 * i], v[2 * i + 1]) = unsafe { S::interleave(old[i], old[i + half]) };
        }
        left /= 2;
    }
}

/// The first `n <= S::N` elements at `p`, zeros if `fresh`.
#[inline(always)]
unsafe fn read<S: Simd>(p: *const S::E, n: usize, fresh: bool) -> S::V {
    // SAFETY: the caller vouches for `n` elements at `p`.
    unsafe {
        if fresh || n == 0 {
            S::zero()
        } else if n == S::N {
            S::load(p)
        } else {
            S::load_partial(p, n)
        }
    }
}

/// Stores the first `n <= S::N` lanes of `x`.
#[inline(always)]
unsafe fn write<S: Simd>(p: *mut S::E, n: usize, x: S::V) {
    // SAFETY: the caller vouches for `n` elements at `p`.
    unsafe {
        if n == S::N {
            S::store(p, x);
        } else if n > 0 {
            S::store_partial(p, n, x);
        }
    }
}

/// A [`Simd`] implementation that works on arrays, one lane at a time.
///
/// LLVM's vectorisers map it to whatever registers the target has. `FUSED` says
/// whether to use fused multiply-add, which is only sensible where that is a
/// single instruction.
#[derive(Clone, Copy)]
pub struct Array<E, const N: usize, const FUSED: bool>(PhantomData<E>);

/// Whether scalar `mul_add` is a single instruction on the compilation target.
pub const NATIVE_FMA: bool = cfg!(any(
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_feature = "fma"
));

/// Evaluates an expression for every lane.
macro_rules! lanes {
    ($n:expr, $i:ident => $e:expr) => {{
        let mut out = [Self::E::ZERO; $n];
        let mut $i = 0;
        while $i < $n {
            out[$i] = $e;
            $i += 1;
        }
        out
    }};
}

unsafe fn tile_array<S: Simd, T: Scalar<Real = S::E>, const MV: usize, const NR: usize>(
    t: &Tile<T>,
) {
    // SAFETY: same contract.
    unsafe { tile_body::<S, T, MV, NR>(t) }
}

macro_rules! impl_array {
    ($n:literal, $half:literal) => {
        impl<E: Real, const FUSED: bool> Simd for Array<E, $n, FUSED> {
            type E = E;
            type V = [E; $n];
            type Half = Array<E, $half, FUSED>;
            const N: usize = $n;

            #[inline(always)]
            unsafe fn zero() -> Self::V {
                [E::ZERO; $n]
            }
            #[inline(always)]
            unsafe fn splat(x: E) -> Self::V {
                [x; $n]
            }
            #[inline(always)]
            unsafe fn alternate(a: E, b: E) -> Self::V {
                lanes!($n, i => if i % 2 == 0 { a } else { b })
            }
            #[inline(always)]
            unsafe fn load(p: *const E) -> Self::V {
                // SAFETY: the caller vouches for all lanes.
                unsafe { (p as *const Self::V).read_unaligned() }
            }
            #[inline(always)]
            unsafe fn store(p: *mut E, v: Self::V) {
                // SAFETY: the caller vouches for all lanes.
                unsafe { (p as *mut Self::V).write_unaligned(v) }
            }
            #[inline(always)]
            unsafe fn load_partial(p: *const E, n: usize) -> Self::V {
                let mut out = [E::ZERO; $n];
                for i in 0..n.min($n) {
                    // SAFETY: the caller vouches for `n` lanes.
                    out[i] = unsafe { *p.add(i) };
                }
                out
            }
            #[inline(always)]
            unsafe fn load_clamped(p: *const E, n: usize) -> Self::V {
                // SAFETY: the caller vouches for `n > 0` lanes.
                lanes!($n, i => unsafe { *p.add(if i < n { i } else { n - 1 }) })
            }
            #[inline(always)]
            unsafe fn store_partial(p: *mut E, n: usize, v: Self::V) {
                for i in 0..n.min($n) {
                    // SAFETY: the caller vouches for `n` lanes.
                    unsafe { *p.add(i) = v[i] };
                }
            }
            #[inline(always)]
            unsafe fn add(a: Self::V, b: Self::V) -> Self::V {
                lanes!($n, i => a[i] + b[i])
            }
            #[inline(always)]
            unsafe fn sub(a: Self::V, b: Self::V) -> Self::V {
                lanes!($n, i => a[i] - b[i])
            }
            #[inline(always)]
            unsafe fn mul(a: Self::V, b: Self::V) -> Self::V {
                lanes!($n, i => a[i] * b[i])
            }
            #[inline(always)]
            unsafe fn div(a: Self::V, b: Self::V) -> Self::V {
                lanes!($n, i => a[i] / b[i])
            }
            #[inline(always)]
            unsafe fn mul_add(a: Self::V, b: Self::V, c: Self::V) -> Self::V {
                if FUSED {
                    lanes!($n, i => Float::mul_add(a[i], b[i], c[i]))
                } else {
                    lanes!($n, i => a[i] * b[i] + c[i])
                }
            }
            #[inline(always)]
            unsafe fn neg_mul_add(a: Self::V, b: Self::V, c: Self::V) -> Self::V {
                if FUSED {
                    lanes!($n, i => Float::mul_add(-a[i], b[i], c[i]))
                } else {
                    lanes!($n, i => c[i] - a[i] * b[i])
                }
            }
            #[inline(always)]
            unsafe fn mul_add_scalar(a: E, b: E, c: E) -> E {
                if FUSED { Float::mul_add(a, b, c) } else { a * b + c }
            }
            #[inline(always)]
            unsafe fn swap_pairs(a: Self::V) -> Self::V {
                lanes!($n, i => a[(i ^ 1).min($n - 1)])
            }
            #[inline(always)]
            unsafe fn fold(a: Self::V) -> [E; $half] {
                lanes!($half, i => if $n > 1 { a[i] + a[(i + $half).min($n - 1)] } else { a[i] })
            }
            #[inline(always)]
            unsafe fn sum(mut a: Self::V) -> E {
                let mut n = $n;
                while n > 1 {
                    n /= 2;
                    let is_wide = 2 * n * size_of::<E>() > 16;
                    for i in 0..n {
                        a[i] = if is_wide { a[i] + a[i + n] } else { a[2 * i] + a[2 * i + 1] };
                    }
                }
                a[0]
            }
            #[inline(always)]
            unsafe fn sum_pairs(mut a: Self::V) -> (E, E) {
                let mut n = $n;
                while n > 2 {
                    n /= 2;
                    for i in 0..n {
                        a[i] += a[i + n];
                    }
                }
                (a[0], a.get(1).copied().unwrap_or(E::ZERO))
            }
            #[inline(always)]
            unsafe fn abs(a: Self::V) -> Self::V {
                lanes!($n, i => Float::abs(a[i]))
            }
            #[inline(always)]
            unsafe fn max_of(a: Self::V, b: Self::V) -> Self::V {
                lanes!($n, i => if b[i] > a[i] { b[i] } else { a[i] })
            }
            #[inline(always)]
            unsafe fn max_lane(a: Self::V) -> E {
                let mut m = a[0];
                for &x in &a[1..] {
                    if x > m {
                        m = x;
                    }
                }
                m
            }
            #[inline(always)]
            unsafe fn deinterleave(a: Self::V, b: Self::V) -> (Self::V, Self::V) {
                let pick = |i: usize| if i < $n { a[i] } else { b[i - $n] };
                (lanes!($n, i => pick(2 * i)), lanes!($n, i => pick(2 * i + 1)))
            }
            #[inline(always)]
            unsafe fn interleave(re: Self::V, im: Self::V) -> (Self::V, Self::V) {
                let pick = |i: usize| if i % 2 == 0 { re[i / 2] } else { im[i / 2] };
                (lanes!($n, i => pick(i)), lanes!($n, i => pick(i + $n)))
            }
            fn tiles<T: Scalar<Real = E>>() -> TileSet<T> {
                if cfg!(target_arch = "aarch64") {
                    // 32 vector registers.
                    if T::COMPLEX {
                        tiles!(tile_array, 1 x 6; 1: 1 2 3 4 5 6)
                    } else {
                        tiles!(tile_array, 2 x 6; 1: 1 2 3 4 5 6; 2: 1 2 3 4 5 6)
                    }
                } else if T::COMPLEX {
                    tiles!(tile_array, 1 x 2; 1: 1 2)
                } else {
                    tiles!(tile_array, 1 x 4; 1: 1 2 3 4)
                }
            }
        }
    };
}

impl_array!(8, 4);
impl_array!(4, 2);
impl_array!(2, 1);
impl_array!(1, 1);

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use core::arch::x86_64::*;

    /// Lane masks for AVX2 partial loads: `MASK[8 - n..]` starts with `n` ones.
    static MASK32: [i32; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];
    static MASK64: [i64; 8] = [-1, -1, -1, -1, 0, 0, 0, 0];

    /// Row `n` holds the lane numbers `min(i, n - 1)`.
    const fn clamped<const L: usize, const ROWS: usize>() -> [[i32; L]; ROWS] {
        let mut out = [[0; L]; ROWS];
        let mut n = 1;
        while n < ROWS {
            let mut i = 0;
            while i < L {
                out[n][i] = if i < n { i as i32 } else { n as i32 - 1 };
                i += 1;
            }
            n += 1;
        }
        out
    }
    /// Lanes for `load_clamped` with up to 16 lanes.
    static CLAMP16: [[i32; 16]; 17] = clamped();
    /// Lanes for `load_clamped` with up to 8 lanes.
    static CLAMP8: [[i32; 8]; 9] = clamped();
    /// The same for 4 lanes made of two 32 bit halves.
    static CLAMP4: [[i32; 8]; 5] = {
        let mut out = [[0; 8]; 5];
        let four: [[i32; 4]; 5] = clamped();
        let mut n = 0;
        while n < 5 {
            let mut i = 0;
            while i < 8 {
                out[n][i] = 2 * four[n][i / 2] + (i % 2) as i32;
                i += 1;
            }
            n += 1;
        }
        out
    };

    /// Eight `f64` in a ZMM register.
    #[derive(Clone, Copy)]
    pub struct F64x8;
    /// Sixteen `f32` in a ZMM register.
    #[derive(Clone, Copy)]
    pub struct F32x16;
    /// Four `f64` in a YMM register.
    #[derive(Clone, Copy)]
    pub struct F64x4;
    /// Eight `f32` in a YMM register.
    #[derive(Clone, Copy)]
    pub struct F32x8;

    #[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw,avx2,fma")]
    unsafe fn tile_avx512<S: Simd, T: Scalar<Real = S::E>, const MV: usize, const NR: usize>(
        t: &Tile<T>,
    ) {
        // SAFETY: same contract.
        unsafe { tile_body::<S, T, MV, NR>(t) }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn tile_avx2<S: Simd, T: Scalar<Real = S::E>, const MV: usize, const NR: usize>(
        t: &Tile<T>,
    ) {
        // SAFETY: same contract.
        unsafe { tile_body::<S, T, MV, NR>(t) }
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw,avx2,fma")]
    unsafe fn run_avx512<S: Simd, K: Kernel<S::E>>(k: K) -> K::Out {
        // SAFETY: the caller checked the CPU and upholds the kernel's contract.
        unsafe { k.run::<S>() }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn run_avx2<S: Simd, K: Kernel<S::E>>(k: K) -> K::Out {
        // SAFETY: the caller checked the CPU and upholds the kernel's contract.
        unsafe { k.run::<S>() }
    }

    macro_rules! impl_dispatch {
        ($e:ident, $wide:ident, $narrow:ident, $portable:literal) => {
            impl SimdReal for $e {
                #[inline]
                unsafe fn dispatch_at<K: Kernel<$e>>(level: SimdLevel, k: K) -> K::Out {
                    // SAFETY: forwarded.
                    unsafe {
                        match level {
                            SimdLevel::Avx512 => run_avx512::<$wide, K>(k),
                            SimdLevel::Avx2 => run_avx2::<$narrow, K>(k),
                            SimdLevel::Portable => k.run::<Array<$e, $portable, NATIVE_FMA>>(),
                        }
                    }
                }
            }
        };
    }
    impl_dispatch!(f64, F64x8, F64x4, 4);
    impl_dispatch!(f32, F32x16, F32x8, 8);

    /// Methods whose intrinsics only differ in their names.
    macro_rules! common {
        ($e:ident, $v:ident, $zero:ident, $set1:ident, $loadu:ident, $storeu:ident, $add:ident,
         $sub:ident, $mul:ident, $div:ident, $fmadd:ident, $fnmadd:ident, $max:ident) => {
            type E = $e;
            type V = $v;

            #[inline(always)]
            unsafe fn zero() -> $v {
                // SAFETY: the CPU supports the instruction, here and below.
                unsafe { $zero() }
            }
            #[inline(always)]
            unsafe fn splat(x: $e) -> $v {
                unsafe { $set1(x) }
            }
            #[inline(always)]
            unsafe fn load(p: *const $e) -> $v {
                // SAFETY: the caller vouches for all lanes.
                unsafe { $loadu(p) }
            }
            #[inline(always)]
            unsafe fn store(p: *mut $e, v: $v) {
                // SAFETY: the caller vouches for all lanes.
                unsafe { $storeu(p, v) }
            }
            #[inline(always)]
            unsafe fn add(a: $v, b: $v) -> $v {
                unsafe { $add(a, b) }
            }
            #[inline(always)]
            unsafe fn sub(a: $v, b: $v) -> $v {
                unsafe { $sub(a, b) }
            }
            #[inline(always)]
            unsafe fn mul(a: $v, b: $v) -> $v {
                unsafe { $mul(a, b) }
            }
            #[inline(always)]
            unsafe fn div(a: $v, b: $v) -> $v {
                unsafe { $div(a, b) }
            }
            #[inline(always)]
            unsafe fn mul_add(a: $v, b: $v, c: $v) -> $v {
                unsafe { $fmadd(a, b, c) }
            }
            #[inline(always)]
            unsafe fn neg_mul_add(a: $v, b: $v, c: $v) -> $v {
                unsafe { $fnmadd(a, b, c) }
            }
            #[inline(always)]
            unsafe fn mul_add_scalar(a: $e, b: $e, c: $e) -> $e {
                Float::mul_add(a, b, c)
            }
            #[inline(always)]
            unsafe fn max_of(a: $v, b: $v) -> $v {
                // The instruction returns its second operand unless the first is
                // greater, also when either is NaN.
                unsafe { $max(b, a) }
            }
            #[inline(always)]
            unsafe fn max_lane(a: $v) -> $e {
                let mut lanes = [0.0; Self::N];
                // SAFETY: the array holds all lanes.
                unsafe { $storeu(lanes.as_mut_ptr(), a) };
                lanes.iter().fold(lanes[0], |m, &x| if x > m { x } else { m })
            }
        };
    }

    impl Simd for F64x8 {
        type Half = F64x4;
        const N: usize = 8;
        common!(
            f64,
            __m512d,
            _mm512_setzero_pd,
            _mm512_set1_pd,
            _mm512_loadu_pd,
            _mm512_storeu_pd,
            _mm512_add_pd,
            _mm512_sub_pd,
            _mm512_mul_pd,
            _mm512_div_pd,
            _mm512_fmadd_pd,
            _mm512_fnmadd_pd,
            _mm512_max_pd
        );

        #[inline(always)]
        unsafe fn alternate(a: f64, b: f64) -> __m512d {
            unsafe { _mm512_set_pd(b, a, b, a, b, a, b, a) }
        }
        #[inline(always)]
        unsafe fn load_partial(p: *const f64, n: usize) -> __m512d {
            // SAFETY: masked lanes are not accessed.
            unsafe { _mm512_maskz_loadu_pd((1u32 << n).wrapping_sub(1) as __mmask8, p) }
        }
        #[inline(always)]
        unsafe fn load_clamped(p: *const f64, n: usize) -> __m512d {
            // SAFETY: masked lanes are not accessed, and `n <= 8`.
            unsafe {
                let lanes = _mm256_loadu_si256(CLAMP8[n].as_ptr() as *const __m256i);
                let x = _mm512_maskz_loadu_pd((1u32 << n).wrapping_sub(1) as __mmask8, p);
                _mm512_permutexvar_pd(_mm512_cvtepi32_epi64(lanes), x)
            }
        }
        #[inline(always)]
        unsafe fn store_partial(p: *mut f64, n: usize, v: __m512d) {
            // SAFETY: masked lanes are not accessed.
            unsafe { _mm512_mask_storeu_pd(p, (1u32 << n).wrapping_sub(1) as __mmask8, v) }
        }
        #[inline(always)]
        unsafe fn swap_pairs(a: __m512d) -> __m512d {
            unsafe { _mm512_permute_pd::<0b01010101>(a) }
        }
        #[inline(always)]
        unsafe fn fold(a: __m512d) -> __m256d {
            unsafe { _mm256_add_pd(_mm512_castpd512_pd256(a), _mm512_extractf64x4_pd::<1>(a)) }
        }
        #[inline(always)]
        unsafe fn abs(a: __m512d) -> __m512d {
            unsafe { _mm512_abs_pd(a) }
        }
        #[inline(always)]
        unsafe fn deinterleave(a: __m512d, b: __m512d) -> (__m512d, __m512d) {
            unsafe {
                let even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
                let odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
                (
                    _mm512_permutex2var_pd(a, even, b),
                    _mm512_permutex2var_pd(a, odd, b),
                )
            }
        }
        #[inline(always)]
        unsafe fn interleave(re: __m512d, im: __m512d) -> (__m512d, __m512d) {
            unsafe {
                let lo = _mm512_set_epi64(11, 3, 10, 2, 9, 1, 8, 0);
                let hi = _mm512_set_epi64(15, 7, 14, 6, 13, 5, 12, 4);
                (
                    _mm512_permutex2var_pd(re, lo, im),
                    _mm512_permutex2var_pd(re, hi, im),
                )
            }
        }
        fn tiles<T: Scalar<Real = f64>>() -> TileSet<T> {
            if T::COMPLEX {
                tiles!(tile_avx512, 2 x 6; 1: 1 2 3 4 5 6; 2: 1 2 3 4 5 6)
            } else {
                tiles!(tile_avx512, 3 x 8; 1: 1 2 3 4 5 6 7 8; 2: 1 2 3 4 5 6 7 8;
                       3: 1 2 3 4 5 6 7 8)
            }
        }
    }

    impl Simd for F32x16 {
        type Half = F32x8;
        const N: usize = 16;
        common!(
            f32,
            __m512,
            _mm512_setzero_ps,
            _mm512_set1_ps,
            _mm512_loadu_ps,
            _mm512_storeu_ps,
            _mm512_add_ps,
            _mm512_sub_ps,
            _mm512_mul_ps,
            _mm512_div_ps,
            _mm512_fmadd_ps,
            _mm512_fnmadd_ps,
            _mm512_max_ps
        );

        #[inline(always)]
        unsafe fn alternate(a: f32, b: f32) -> __m512 {
            unsafe { _mm512_set_ps(b, a, b, a, b, a, b, a, b, a, b, a, b, a, b, a) }
        }
        #[inline(always)]
        unsafe fn load_partial(p: *const f32, n: usize) -> __m512 {
            // SAFETY: masked lanes are not accessed.
            unsafe { _mm512_maskz_loadu_ps((1u32 << n).wrapping_sub(1) as __mmask16, p) }
        }
        #[inline(always)]
        unsafe fn load_clamped(p: *const f32, n: usize) -> __m512 {
            // SAFETY: masked lanes are not accessed, and `n <= 16`.
            unsafe {
                let lanes = _mm512_loadu_si512(CLAMP16[n].as_ptr() as *const __m512i);
                let x = _mm512_maskz_loadu_ps((1u32 << n).wrapping_sub(1) as __mmask16, p);
                _mm512_permutexvar_ps(lanes, x)
            }
        }
        #[inline(always)]
        unsafe fn store_partial(p: *mut f32, n: usize, v: __m512) {
            // SAFETY: masked lanes are not accessed.
            unsafe { _mm512_mask_storeu_ps(p, (1u32 << n).wrapping_sub(1) as __mmask16, v) }
        }
        #[inline(always)]
        unsafe fn swap_pairs(a: __m512) -> __m512 {
            unsafe { _mm512_permute_ps::<0b10110001>(a) }
        }
        #[inline(always)]
        unsafe fn fold(a: __m512) -> __m256 {
            unsafe { _mm256_add_ps(_mm512_castps512_ps256(a), _mm512_extractf32x8_ps::<1>(a)) }
        }
        #[inline(always)]
        unsafe fn abs(a: __m512) -> __m512 {
            unsafe { _mm512_abs_ps(a) }
        }
        #[inline(always)]
        unsafe fn deinterleave(a: __m512, b: __m512) -> (__m512, __m512) {
            unsafe {
                let even =
                    _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
                let odd =
                    _mm512_set_epi32(31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
                (
                    _mm512_permutex2var_ps(a, even, b),
                    _mm512_permutex2var_ps(a, odd, b),
                )
            }
        }
        #[inline(always)]
        unsafe fn interleave(re: __m512, im: __m512) -> (__m512, __m512) {
            unsafe {
                let lo = _mm512_set_epi32(23, 7, 22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);
                let hi =
                    _mm512_set_epi32(31, 15, 30, 14, 29, 13, 28, 12, 27, 11, 26, 10, 25, 9, 24, 8);
                (
                    _mm512_permutex2var_ps(re, lo, im),
                    _mm512_permutex2var_ps(re, hi, im),
                )
            }
        }
        fn tiles<T: Scalar<Real = f32>>() -> TileSet<T> {
            if T::COMPLEX {
                tiles!(tile_avx512, 2 x 6; 1: 1 2 3 4 5 6; 2: 1 2 3 4 5 6)
            } else {
                tiles!(tile_avx512, 3 x 8; 1: 1 2 3 4 5 6 7 8; 2: 1 2 3 4 5 6 7 8;
                       3: 1 2 3 4 5 6 7 8)
            }
        }
    }

    impl Simd for F64x4 {
        type Half = Array<f64, 2, true>;
        const N: usize = 4;
        common!(
            f64,
            __m256d,
            _mm256_setzero_pd,
            _mm256_set1_pd,
            _mm256_loadu_pd,
            _mm256_storeu_pd,
            _mm256_add_pd,
            _mm256_sub_pd,
            _mm256_mul_pd,
            _mm256_div_pd,
            _mm256_fmadd_pd,
            _mm256_fnmadd_pd,
            _mm256_max_pd
        );

        #[inline(always)]
        unsafe fn alternate(a: f64, b: f64) -> __m256d {
            unsafe { _mm256_set_pd(b, a, b, a) }
        }
        #[inline(always)]
        unsafe fn load_partial(p: *const f64, n: usize) -> __m256d {
            // SAFETY: masked lanes are not accessed; the table has 4 entries from
            // index 4 - n on because n <= 4.
            unsafe {
                let mask = _mm256_loadu_si256(MASK64.as_ptr().add(4 - n) as *const __m256i);
                _mm256_maskload_pd(p, mask)
            }
        }
        #[inline(always)]
        unsafe fn load_clamped(p: *const f64, n: usize) -> __m256d {
            // SAFETY: as in `load_partial`.
            unsafe {
                let lanes = _mm256_loadu_si256(CLAMP4[n].as_ptr() as *const __m256i);
                let x = _mm256_castpd_ps(Self::load_partial(p, n));
                _mm256_castps_pd(_mm256_permutevar8x32_ps(x, lanes))
            }
        }
        #[inline(always)]
        unsafe fn store_partial(p: *mut f64, n: usize, v: __m256d) {
            // SAFETY: as in `load_partial`.
            unsafe {
                let mask = _mm256_loadu_si256(MASK64.as_ptr().add(4 - n) as *const __m256i);
                _mm256_maskstore_pd(p, mask, v)
            }
        }
        #[inline(always)]
        unsafe fn swap_pairs(a: __m256d) -> __m256d {
            unsafe { _mm256_permute_pd::<0b0101>(a) }
        }
        #[inline(always)]
        unsafe fn fold(a: __m256d) -> [f64; 2] {
            // SAFETY: the vector and the array consist of the same numbers.
            unsafe {
                let half = _mm_add_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd::<1>(a));
                core::mem::transmute::<__m128d, [f64; 2]>(half)
            }
        }
        #[inline(always)]
        unsafe fn abs(a: __m256d) -> __m256d {
            unsafe { _mm256_andnot_pd(_mm256_set1_pd(-0.0), a) }
        }
        #[inline(always)]
        unsafe fn deinterleave(a: __m256d, b: __m256d) -> (__m256d, __m256d) {
            unsafe {
                let (lo, hi) = (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b));
                (
                    _mm256_permute4x64_pd::<0b11011000>(lo),
                    _mm256_permute4x64_pd::<0b11011000>(hi),
                )
            }
        }
        #[inline(always)]
        unsafe fn interleave(re: __m256d, im: __m256d) -> (__m256d, __m256d) {
            unsafe {
                let (lo, hi) = (_mm256_unpacklo_pd(re, im), _mm256_unpackhi_pd(re, im));
                (
                    _mm256_permute2f128_pd::<0x20>(lo, hi),
                    _mm256_permute2f128_pd::<0x31>(lo, hi),
                )
            }
        }
        fn tiles<T: Scalar<Real = f64>>() -> TileSet<T> {
            if T::COMPLEX {
                tiles!(tile_avx2, 1 x 5; 1: 1 2 3 4 5)
            } else {
                tiles!(tile_avx2, 3 x 4; 1: 1 2 3 4; 2: 1 2 3 4; 3: 1 2 3 4)
            }
        }
    }

    impl Simd for F32x8 {
        type Half = Array<f32, 4, true>;
        const N: usize = 8;
        common!(
            f32,
            __m256,
            _mm256_setzero_ps,
            _mm256_set1_ps,
            _mm256_loadu_ps,
            _mm256_storeu_ps,
            _mm256_add_ps,
            _mm256_sub_ps,
            _mm256_mul_ps,
            _mm256_div_ps,
            _mm256_fmadd_ps,
            _mm256_fnmadd_ps,
            _mm256_max_ps
        );

        #[inline(always)]
        unsafe fn alternate(a: f32, b: f32) -> __m256 {
            unsafe { _mm256_set_ps(b, a, b, a, b, a, b, a) }
        }
        #[inline(always)]
        unsafe fn load_partial(p: *const f32, n: usize) -> __m256 {
            // SAFETY: masked lanes are not accessed; the table has 8 entries from
            // index 8 - n on because n <= 8.
            unsafe {
                let mask = _mm256_loadu_si256(MASK32.as_ptr().add(8 - n) as *const __m256i);
                _mm256_maskload_ps(p, mask)
            }
        }
        #[inline(always)]
        unsafe fn load_clamped(p: *const f32, n: usize) -> __m256 {
            // SAFETY: as in `load_partial`.
            unsafe {
                let lanes = _mm256_loadu_si256(CLAMP8[n].as_ptr() as *const __m256i);
                _mm256_permutevar8x32_ps(Self::load_partial(p, n), lanes)
            }
        }
        #[inline(always)]
        unsafe fn store_partial(p: *mut f32, n: usize, v: __m256) {
            // SAFETY: as in `load_partial`.
            unsafe {
                let mask = _mm256_loadu_si256(MASK32.as_ptr().add(8 - n) as *const __m256i);
                _mm256_maskstore_ps(p, mask, v)
            }
        }
        #[inline(always)]
        unsafe fn swap_pairs(a: __m256) -> __m256 {
            unsafe { _mm256_permute_ps::<0b10110001>(a) }
        }
        #[inline(always)]
        unsafe fn fold(a: __m256) -> [f32; 4] {
            // SAFETY: the vector and the array consist of the same numbers.
            unsafe {
                let half = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
                core::mem::transmute::<__m128, [f32; 4]>(half)
            }
        }
        #[inline(always)]
        unsafe fn abs(a: __m256) -> __m256 {
            unsafe { _mm256_andnot_ps(_mm256_set1_ps(-0.0), a) }
        }
        #[inline(always)]
        unsafe fn deinterleave(a: __m256, b: __m256) -> (__m256, __m256) {
            unsafe {
                let re = _mm256_castps_pd(_mm256_shuffle_ps::<0b10001000>(a, b));
                let im = _mm256_castps_pd(_mm256_shuffle_ps::<0b11011101>(a, b));
                (
                    _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11011000>(re)),
                    _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11011000>(im)),
                )
            }
        }
        #[inline(always)]
        unsafe fn interleave(re: __m256, im: __m256) -> (__m256, __m256) {
            unsafe {
                let (lo, hi) = (_mm256_unpacklo_ps(re, im), _mm256_unpackhi_ps(re, im));
                (
                    _mm256_permute2f128_ps::<0x20>(lo, hi),
                    _mm256_permute2f128_ps::<0x31>(lo, hi),
                )
            }
        }
        fn tiles<T: Scalar<Real = f32>>() -> TileSet<T> {
            if T::COMPLEX {
                tiles!(tile_avx2, 1 x 5; 1: 1 2 3 4 5)
            } else {
                tiles!(tile_avx2, 3 x 4; 1: 1 2 3 4; 2: 1 2 3 4; 3: 1 2 3 4)
            }
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod other {
    use super::*;

    macro_rules! impl_dispatch {
        ($e:ident, $portable:literal) => {
            impl SimdReal for $e {
                #[inline]
                unsafe fn dispatch_at<K: Kernel<$e>>(_: SimdLevel, k: K) -> K::Out {
                    // SAFETY: forwarded from the caller; arrays work on any CPU.
                    unsafe { k.run::<Array<$e, $portable, NATIVE_FMA>>() }
                }
            }
        };
    }
    impl_dispatch!(f64, 4);
    impl_dispatch!(f32, 8);
}

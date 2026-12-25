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

/// Run-time selection of an instruction set for a real type.
pub trait SimdReal: Sized {
    /// Runs `k` compiled for the instruction set [`simd_level`] names.
    ///
    /// # Safety
    /// Whatever the kernel requires of its operands must hold.
    unsafe fn dispatch<K: Kernel<Self>>(k: K) -> K::Out
    where
        Self: Real;
}

/// One call of the matrix product micro-kernel, `C += alpha * A * B`.
///
/// `A` is a packed panel (see `gemm.rs` for the layout); `B` is addressed with
/// strides so that it can be used with or without packing. Distances are in
/// units of the real type, except `ldc`.
#[derive(Clone, Copy)]
pub struct Tile<T: Scalar> {
    /// Inner dimension.
    pub k: usize,
    pub a: *const T::Real,
    pub b: *const T::Real,
    /// Distance between `B[p, j]` and `B[p + 1, j]`.
    pub b_row: isize,
    /// Distance between `B[p, j]` and `B[p, j + 1]`.
    pub b_col: isize,
    pub alpha: T,
    pub c: *mut T,
    pub ldc: usize,
    /// How many elements of the last vector of rows exist in `C`.
    pub last: usize,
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
    /// Stores the first `n < N` lanes.
    unsafe fn store_partial(p: *mut Self::E, n: usize, v: Self::V);
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn mul(a: Self::V, b: Self::V) -> Self::V;
    /// `a * b + c`, fused if the instruction set can.
    unsafe fn mul_add(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    /// `c - a * b`, fused if the instruction set can.
    unsafe fn neg_mul_add(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    /// Exchanges lanes 0 and 1, 2 and 3, and so on.
    unsafe fn swap_pairs(a: Self::V) -> Self::V;
    /// Sum of all lanes.
    unsafe fn sum(a: Self::V) -> Self::E;
    /// Sums of the even and of the odd lanes.
    unsafe fn sum_pairs(a: Self::V) -> (Self::E, Self::E);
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

/// Builds the `table` of a [`TileSet`]: all sizes up to `$mv` x `$nr`.
macro_rules! tile_table {
    ($call:ident, $s:ty, $t:ty, [$($v:literal)*], $ns:tt) => {
        &[$(tile_table!(@row $call, $s, $t, $v, $ns)),*]
    };
}

/// A [`Simd`] implementation that works on arrays, one lane at a time.
///
/// LLVM's vectorisers map it to whatever registers the target has. `FUSED` says
/// whether the target has cheap fused multiply-add instructions.
#[derive(Clone, Copy)]
pub struct Array<E, const N: usize, const FUSED: bool>(PhantomData<E>);

/// Whether scalar `mul_add` is a single instruction on the compilation target.
pub const NATIVE_FMA: bool =
    cfg!(any(target_arch = "aarch64", target_feature = "fma", target_arch = "riscv64"));

macro_rules! map {
    ($n:expr, |$i:ident| $e:expr) => {{
        let mut out = [Real::ZERO_LANE; $n];
        let mut $i = 0;
        while $i < $n {
            out[$i] = $e;
            $i += 1;
        }
        out
    }};
}

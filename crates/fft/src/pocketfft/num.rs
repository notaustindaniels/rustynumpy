//! Number types of the transforms: `cmplx`, the vector types and the small helpers of
//! `fft/pocketfft/pocketfft_hdronly.h`.

use std::fmt::Debug;
use std::ops::{Add, Div, Mul, Neg, Sub};

use super::plan::Cached;
#[cfg(target_arch = "x86_64")]
use super::simd::x86::{F32x4, F32x8, F64x2, F64x4};
#[cfg(not(target_arch = "x86_64"))]
type F32x4 = Lanes<f32, 4>;
#[cfg(not(target_arch = "x86_64"))]
type F32x8 = Lanes<f32, 8>;
#[cfg(not(target_arch = "x86_64"))]
type F64x2 = Lanes<f64, 2>;
#[cfg(not(target_arch = "x86_64"))]
type F64x4 = Lanes<f64, 4>;

/// Floating point types that can be transformed: `f32` and `f64`.
pub trait Real:
    Value<Self> + Cached + Div<Output = Self> + PartialEq + Debug + Send + Sync + 'static
{
    /// Positive zero.
    const ZERO: Self;
    /// One.
    const ONE: Self;
    /// Number of transforms NumPy's build for x86-64 runs at once. It is visible only in
    /// which of its two code paths reports a zero-length transform.
    const NUMPY_VLEN: usize;
    /// Several numbers that are processed together, for any CPU.
    type Portable: Value<Self>;
    /// The same for CPUs with AVX2.
    type Wide: Value<Self>;
    /// Half as many, for any CPU.
    type Half: Value<Self>;
    /// Nearest value of this type.
    fn of(x: f64) -> Self;
}

impl Real for f32 {
    const ZERO: f32 = 0.0;
    const ONE: f32 = 1.0;
    const NUMPY_VLEN: usize = 4;
    type Portable = Lanes<f32, 8>;
    type Wide = F32x8;
    type Half = F32x4;
    #[inline(always)]
    fn of(x: f64) -> f32 {
        x as f32
    }
}

impl Real for f64 {
    const ZERO: f64 = 0.0;
    const ONE: f64 = 1.0;
    const NUMPY_VLEN: usize = 2;
    type Portable = Lanes<f64, 4>;
    type Wide = F64x4;
    type Half = F64x2;
    #[inline(always)]
    fn of(x: f64) -> f64 {
        x
    }
}

/// What the butterflies compute with: one number, or several numbers that belong to
/// different transforms. All-zero bytes must be a valid value.
pub trait Value<T>:
    Copy + Add<Output = Self> + Sub<Output = Self> + Neg<Output = Self> + Mul<T, Output = Self>
{
    /// Numbers per value.
    const LANES: usize;
    /// Several neighbouring values, for transforms that are done one at a time on a CPU with
    /// AVX2. `Self` if the vector registers are already in use.
    type Columns: Columns<T, Self>;
    fn from_lanes(f: impl FnMut(usize) -> T) -> Self;
    fn lane(self, j: usize) -> T;
}

/// What a butterfly computes with when it handles `COUNT` columns at once. In memory a column
/// consists of a real and an imaginary part of type `V`, and columns follow each other.
///
/// All methods need pointers that are valid for all the columns.
pub trait Columns<T, V>: Value<T> {
    const COUNT: usize;
    /// Twiddle factors of the columns.
    type Factor: Copy;
    unsafe fn load(first: *const V) -> (Self, Self);
    unsafe fn store(first: *mut V, r: Self, i: Self);
    /// Like `load` for the columns before `first` in descending order.
    unsafe fn load_reversed(first: *const V) -> (Self, Self);
    unsafe fn store_reversed(first: *mut V, r: Self, i: Self);
    unsafe fn load_factor(first: *const T) -> (Self::Factor, Self::Factor);
    fn times(self, factor: Self::Factor) -> Self;
}

impl<T: Real, V: Value<T>> Columns<T, V> for V {
    const COUNT: usize = 1;
    type Factor = T;
    #[inline(always)]
    unsafe fn load(first: *const V) -> (V, V) {
        (*first, *first.add(1))
    }
    #[inline(always)]
    unsafe fn store(first: *mut V, r: V, i: V) {
        *first = r;
        *first.add(1) = i;
    }
    #[inline(always)]
    unsafe fn load_reversed(first: *const V) -> (V, V) {
        (*first, *first.add(1))
    }
    #[inline(always)]
    unsafe fn store_reversed(first: *mut V, r: V, i: V) {
        *first = r;
        *first.add(1) = i;
    }
    #[inline(always)]
    unsafe fn load_factor(first: *const T) -> (T, T) {
        (*first, *first.add(1))
    }
    #[inline(always)]
    fn times(self, factor: T) -> V {
        self * factor
    }
}

macro_rules! scalar_value {
    ($($t:ty, $columns:ty);*) => {$(
        impl Value<$t> for $t {
            const LANES: usize = 1;
            type Columns = $columns;
            #[inline(always)]
            fn from_lanes(mut f: impl FnMut(usize) -> $t) -> $t {
                f(0)
            }
            #[inline(always)]
            fn lane(self, _: usize) -> $t {
                self
            }
        }
    )*};
}
#[cfg(target_arch = "x86_64")]
scalar_value!(f32, F32x8; f64, F64x4);
#[cfg(not(target_arch = "x86_64"))]
scalar_value!(f32, f32; f64, f64);

/// `N` numbers that are processed together. LLVM turns the element loops into vector
/// instructions.
#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct Lanes<T, const N: usize>([T; N]);

impl<T: Real, const N: usize> Add for Lanes<T, N> {
    type Output = Self;
    #[inline(always)]
    fn add(mut self, other: Self) -> Self {
        for j in 0..N {
            self.0[j] = self.0[j] + other.0[j];
        }
        self
    }
}

impl<T: Real, const N: usize> Sub for Lanes<T, N> {
    type Output = Self;
    #[inline(always)]
    fn sub(mut self, other: Self) -> Self {
        for j in 0..N {
            self.0[j] = self.0[j] - other.0[j];
        }
        self
    }
}

impl<T: Real, const N: usize> Neg for Lanes<T, N> {
    type Output = Self;
    #[inline(always)]
    fn neg(mut self) -> Self {
        for j in 0..N {
            self.0[j] = -self.0[j];
        }
        self
    }
}

impl<T: Real, const N: usize> Mul<T> for Lanes<T, N> {
    type Output = Self;
    #[inline(always)]
    fn mul(mut self, factor: T) -> Self {
        for j in 0..N {
            self.0[j] = self.0[j] * factor;
        }
        self
    }
}

impl<T: Real, const N: usize> Value<T> for Lanes<T, N> {
    const LANES: usize = N;
    type Columns = Self;
    #[inline(always)]
    fn from_lanes(f: impl FnMut(usize) -> T) -> Self {
        Lanes(std::array::from_fn(f))
    }
    #[inline(always)]
    fn lane(self, j: usize) -> T {
        self.0[j]
    }
}

/// Complex number over any [`Value`]. For `f32` and `f64` its layout is that of
/// `num_complex::Complex`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Cmplx<V> {
    pub r: V,
    pub i: V,
}

impl<V: Add<Output = V>> Add for Cmplx<V> {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Cmplx { r: self.r + other.r, i: self.i + other.i }
    }
}

impl<V: Sub<Output = V>> Sub for Cmplx<V> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        Cmplx { r: self.r - other.r, i: self.i - other.i }
    }
}

impl<V> Cmplx<V> {
    #[inline(always)]
    pub fn new(r: V, i: V) -> Self {
        Cmplx { r, i }
    }

    /// Both parts times a real factor.
    #[inline(always)]
    pub fn scale<T: Real>(self, factor: T) -> Self
    where
        V: Value<T>,
    {
        Cmplx { r: self.r * factor, i: self.i * factor }
    }

    /// Times `w`, or times its conjugate if `CONJ` (`special_mul`).
    #[inline(always)]
    pub fn twiddle<const CONJ: bool, T: Real>(self, w: Cmplx<T>) -> Self
    where
        V: Value<T>,
    {
        if CONJ {
            Cmplx { r: self.r * w.r + self.i * w.i, i: self.i * w.r - self.r * w.i }
        } else {
            Cmplx { r: self.r * w.r - self.i * w.i, i: self.r * w.i + self.i * w.r }
        }
    }

    /// As [`Cmplx::twiddle`] with one factor per column.
    #[inline(always)]
    pub fn twiddle_columns<const CONJ: bool, T, E>(self, w: (V::Factor, V::Factor)) -> Self
    where
        V: Columns<T, E>,
    {
        let Cmplx { r, i } = self;
        if CONJ {
            Cmplx { r: r.times(w.0) + i.times(w.1), i: i.times(w.0) - r.times(w.1) }
        } else {
            Cmplx { r: r.times(w.0) - i.times(w.1), i: r.times(w.1) + i.times(w.0) }
        }
    }

    /// Quarter turn: times `-i` going forward, times `i` going backward (`ROTX90`).
    #[inline(always)]
    pub fn rot90<const FWD: bool>(self) -> Self
    where
        V: Neg<Output = V>,
    {
        if FWD { Cmplx { r: self.i, i: -self.r } } else { Cmplx { r: -self.i, i: self.r } }
    }
}

/// Sum and difference (`PM`).
#[inline(always)]
pub(super) fn pm<V: Copy + Add<Output = V> + Sub<Output = V>>(a: V, b: V) -> (V, V) {
    (a + b, a - b)
}

/// View `n` complex numbers as `2 * n` parts.
pub(super) fn parts<V>(c: &[Cmplx<V>]) -> &[V] {
    // SAFETY: `Cmplx<V>` is `repr(C)` with two fields of type `V`, so it has their
    // alignment, twice their size and no padding.
    unsafe { std::slice::from_raw_parts(c.as_ptr().cast(), 2 * c.len()) }
}

/// As [`parts`].
pub(super) fn parts_mut<V>(c: &mut [Cmplx<V>]) -> &mut [V] {
    // SAFETY: as in `parts`.
    unsafe { std::slice::from_raw_parts_mut(c.as_mut_ptr().cast(), 2 * c.len()) }
}

/// View pairs of parts as complex numbers; an odd last element is left out.
pub(super) fn pairs_mut<V>(v: &mut [V]) -> &mut [Cmplx<V>] {
    // SAFETY: as in `parts`.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), v.len() / 2) }
}

//! The vector operations the kernels are written with, and their portable,
//! AVX2+FMA and AVX-512 versions; see `sse2.rs` for the x86-64 baseline.

use crate::blas::{BlasScalar, RealScalar};

/// Upper bound of [`Simd::LANES`].
pub const MAX_LANES: usize = 16;

/// One vector instruction set for one real type.
///
/// All methods are `inline(always)`: they become instructions only inside a
/// function compiled for the right target features, and calling them on a CPU
/// without those features is undefined behaviour.
///
/// Pointers need the alignment of `E` only.
pub trait Simd: Copy + 'static {
    type E: RealScalar;
    type V: Copy;
    /// Numbers per vector; even.
    const LANES: usize;

    unsafe fn splat(v: Self::E) -> Self::V;
    /// `[a, b, a, b, ..]`
    unsafe fn alternate(a: Self::E, b: Self::E) -> Self::V;
    unsafe fn load(p: *const Self::E) -> Self::V;
    unsafe fn store(p: *mut Self::E, v: Self::V);
    /// Load the first `n <= LANES` numbers, zeros elsewhere.
    unsafe fn load_n(p: *const Self::E, n: usize) -> Self::V;
    /// Store the first `n <= LANES` numbers.
    unsafe fn store_n(p: *mut Self::E, v: Self::V, n: usize);
    /// Zero all but the first `n <= LANES` numbers.
    unsafe fn keep(v: Self::V, n: usize) -> Self::V;
    /// The first `n <= LANES` numbers of `v`, the others from `rest`.
    unsafe fn merge(v: Self::V, n: usize, rest: Self::V) -> Self::V;
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn mul(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn div(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn neg(a: Self::V) -> Self::V;
    unsafe fn abs(a: Self::V) -> Self::V;
    /// `if a > b { a } else { b }`
    unsafe fn max(a: Self::V, b: Self::V) -> Self::V;
    /// `a * b + c`, fused where the instruction set can.
    unsafe fn fma(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    /// `c - a * b`, fused where the instruction set can.
    unsafe fn fnma(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    /// Exchange the numbers of each pair: `[1, 0, 3, 2, ..]`.
    unsafe fn swap(a: Self::V) -> Self::V;
    /// Even and odd numbers of `lo` followed by `hi`.
    unsafe fn unzip(lo: Self::V, hi: Self::V) -> (Self::V, Self::V);
    /// Inverse of `unzip`.
    unsafe fn zip(even: Self::V, odd: Self::V) -> (Self::V, Self::V);
    unsafe fn sum(a: Self::V) -> Self::E;

    #[inline(always)]
    unsafe fn zero() -> Self::V {
        Self::splat(Self::E::ZERO)
    }
}

/// Arrays that LLVM keeps in vector registers, for targets without intrinsics.
#[cfg(any(not(target_arch = "x86_64"), miri))]
#[derive(Clone, Copy)]
pub struct Portable<E, const N: usize>(std::marker::PhantomData<E>);

#[cfg(any(not(target_arch = "x86_64"), miri))]
impl<E: RealScalar, const N: usize> Simd for Portable<E, N> {
    type E = E;
    type V = [E; N];
    const LANES: usize = N;

    #[inline(always)]
    unsafe fn splat(v: E) -> [E; N] {
        [v; N]
    }
    #[inline(always)]
    unsafe fn alternate(a: E, b: E) -> [E; N] {
        std::array::from_fn(|i| if i % 2 == 0 { a } else { b })
    }
    #[inline(always)]
    unsafe fn load(p: *const E) -> [E; N] {
        p.cast::<[E; N]>().read()
    }
    #[inline(always)]
    unsafe fn store(p: *mut E, v: [E; N]) {
        p.cast::<[E; N]>().write(v)
    }
    #[inline(always)]
    unsafe fn load_n(p: *const E, n: usize) -> [E; N] {
        std::array::from_fn(|i| if i < n { p.add(i).read() } else { E::ZERO })
    }
    #[inline(always)]
    unsafe fn store_n(p: *mut E, v: [E; N], n: usize) {
        for (i, x) in v.into_iter().enumerate().take(n) {
            p.add(i).write(x);
        }
    }
    #[inline(always)]
    unsafe fn keep(v: [E; N], n: usize) -> [E; N] {
        std::array::from_fn(|i| if i < n { v[i] } else { E::ZERO })
    }
    #[inline(always)]
    unsafe fn merge(v: [E; N], n: usize, rest: [E; N]) -> [E; N] {
        std::array::from_fn(|i| if i < n { v[i] } else { rest[i] })
    }
    #[inline(always)]
    unsafe fn add(a: [E; N], b: [E; N]) -> [E; N] {
        std::array::from_fn(|i| a[i] + b[i])
    }
    #[inline(always)]
    unsafe fn mul(a: [E; N], b: [E; N]) -> [E; N] {
        std::array::from_fn(|i| a[i] * b[i])
    }
    #[inline(always)]
    unsafe fn div(a: [E; N], b: [E; N]) -> [E; N] {
        std::array::from_fn(|i| a[i] / b[i])
    }
    #[inline(always)]
    unsafe fn neg(a: [E; N]) -> [E; N] {
        a.map(|x| -x)
    }
    #[inline(always)]
    unsafe fn abs(a: [E; N]) -> [E; N] {
        a.map(|x| x.abs())
    }
    #[inline(always)]
    unsafe fn max(a: [E; N], b: [E; N]) -> [E; N] {
        std::array::from_fn(|i| if a[i] > b[i] { a[i] } else { b[i] })
    }
    #[inline(always)]
    unsafe fn fma(a: [E; N], b: [E; N], c: [E; N]) -> [E; N] {
        std::array::from_fn(|i| c[i] + a[i] * b[i])
    }
    #[inline(always)]
    unsafe fn fnma(a: [E; N], b: [E; N], c: [E; N]) -> [E; N] {
        std::array::from_fn(|i| c[i] - a[i] * b[i])
    }
    #[inline(always)]
    unsafe fn swap(a: [E; N]) -> [E; N] {
        std::array::from_fn(|i| a[i ^ 1])
    }
    #[inline(always)]
    unsafe fn unzip(lo: [E; N], hi: [E; N]) -> ([E; N], [E; N]) {
        let at = |i: usize| if i < N { lo[i] } else { hi[i - N] };
        (std::array::from_fn(|i| at(2 * i)), std::array::from_fn(|i| at(2 * i + 1)))
    }
    #[inline(always)]
    unsafe fn zip(even: [E; N], odd: [E; N]) -> ([E; N], [E; N]) {
        let at = |i: usize| if i.is_multiple_of(2) { even[i / 2] } else { odd[i / 2] };
        (std::array::from_fn(at), std::array::from_fn(|i| at(i + N)))
    }
    #[inline(always)]
    unsafe fn sum(a: [E; N]) -> E {
        let mut s = a[0];
        for &x in &a[1..] {
            s += x;
        }
        s
    }
}

#[cfg(target_arch = "x86_64")]
pub use x86::{Avx2, Avx512};

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::marker::PhantomData;

    use super::Simd;

    /// 256-bit vectors with fused multiply-add.
    #[derive(Clone, Copy)]
    pub struct Avx2<E>(PhantomData<E>);
    /// 512-bit vectors.
    #[derive(Clone, Copy)]
    pub struct Avx512<E>(PhantomData<E>);

    /// Masks for `_mm256_maskload_*`: `N` ones followed by `N` zeros.
    static MASK64: [i64; 8] = [-1, -1, -1, -1, 0, 0, 0, 0];
    static MASK32: [i32; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];

    #[inline(always)]
    unsafe fn mask64(n: usize) -> __m256i {
        _mm256_loadu_si256(MASK64.as_ptr().add(4 - n).cast())
    }
    #[inline(always)]
    unsafe fn mask32(n: usize) -> __m256i {
        _mm256_loadu_si256(MASK32.as_ptr().add(8 - n).cast())
    }

    impl Simd for Avx2<f64> {
        type E = f64;
        type V = __m256d;
        const LANES: usize = 4;

        #[inline(always)]
        unsafe fn splat(v: f64) -> __m256d {
            _mm256_set1_pd(v)
        }
        #[inline(always)]
        unsafe fn alternate(a: f64, b: f64) -> __m256d {
            _mm256_setr_pd(a, b, a, b)
        }
        #[inline(always)]
        unsafe fn load(p: *const f64) -> __m256d {
            _mm256_loadu_pd(p)
        }
        #[inline(always)]
        unsafe fn store(p: *mut f64, v: __m256d) {
            _mm256_storeu_pd(p, v)
        }
        #[inline(always)]
        unsafe fn load_n(p: *const f64, n: usize) -> __m256d {
            _mm256_maskload_pd(p, mask64(n))
        }
        #[inline(always)]
        unsafe fn store_n(p: *mut f64, v: __m256d, n: usize) {
            _mm256_maskstore_pd(p, mask64(n), v)
        }
        #[inline(always)]
        unsafe fn keep(v: __m256d, n: usize) -> __m256d {
            _mm256_and_pd(v, _mm256_castsi256_pd(mask64(n)))
        }
        #[inline(always)]
        unsafe fn merge(v: __m256d, n: usize, rest: __m256d) -> __m256d {
            _mm256_blendv_pd(rest, v, _mm256_castsi256_pd(mask64(n)))
        }
        #[inline(always)]
        unsafe fn add(a: __m256d, b: __m256d) -> __m256d {
            _mm256_add_pd(a, b)
        }
        #[inline(always)]
        unsafe fn mul(a: __m256d, b: __m256d) -> __m256d {
            _mm256_mul_pd(a, b)
        }
        #[inline(always)]
        unsafe fn div(a: __m256d, b: __m256d) -> __m256d {
            _mm256_div_pd(a, b)
        }
        #[inline(always)]
        unsafe fn neg(a: __m256d) -> __m256d {
            _mm256_xor_pd(a, _mm256_set1_pd(-0.0))
        }
        #[inline(always)]
        unsafe fn abs(a: __m256d) -> __m256d {
            _mm256_andnot_pd(_mm256_set1_pd(-0.0), a)
        }
        #[inline(always)]
        unsafe fn max(a: __m256d, b: __m256d) -> __m256d {
            _mm256_max_pd(a, b)
        }
        #[inline(always)]
        unsafe fn fma(a: __m256d, b: __m256d, c: __m256d) -> __m256d {
            _mm256_fmadd_pd(a, b, c)
        }
        #[inline(always)]
        unsafe fn fnma(a: __m256d, b: __m256d, c: __m256d) -> __m256d {
            _mm256_fnmadd_pd(a, b, c)
        }
        #[inline(always)]
        unsafe fn swap(a: __m256d) -> __m256d {
            _mm256_permute_pd::<0b0101>(a)
        }
        #[inline(always)]
        unsafe fn unzip(lo: __m256d, hi: __m256d) -> (__m256d, __m256d) {
            let a = _mm256_permute2f128_pd::<0x20>(lo, hi);
            let b = _mm256_permute2f128_pd::<0x31>(lo, hi);
            (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b))
        }
        #[inline(always)]
        unsafe fn zip(even: __m256d, odd: __m256d) -> (__m256d, __m256d) {
            let a = _mm256_unpacklo_pd(even, odd);
            let b = _mm256_unpackhi_pd(even, odd);
            (_mm256_permute2f128_pd::<0x20>(a, b), _mm256_permute2f128_pd::<0x31>(a, b))
        }
        #[inline(always)]
        unsafe fn sum(a: __m256d) -> f64 {
            let half = _mm_add_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd::<1>(a));
            _mm_cvtsd_f64(_mm_add_sd(half, _mm_unpackhi_pd(half, half)))
        }
    }

    impl Simd for Avx2<f32> {
        type E = f32;
        type V = __m256;
        const LANES: usize = 8;

        #[inline(always)]
        unsafe fn splat(v: f32) -> __m256 {
            _mm256_set1_ps(v)
        }
        #[inline(always)]
        unsafe fn alternate(a: f32, b: f32) -> __m256 {
            _mm256_setr_ps(a, b, a, b, a, b, a, b)
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> __m256 {
            _mm256_loadu_ps(p)
        }
        #[inline(always)]
        unsafe fn store(p: *mut f32, v: __m256) {
            _mm256_storeu_ps(p, v)
        }
        #[inline(always)]
        unsafe fn load_n(p: *const f32, n: usize) -> __m256 {
            _mm256_maskload_ps(p, mask32(n))
        }
        #[inline(always)]
        unsafe fn store_n(p: *mut f32, v: __m256, n: usize) {
            _mm256_maskstore_ps(p, mask32(n), v)
        }
        #[inline(always)]
        unsafe fn keep(v: __m256, n: usize) -> __m256 {
            _mm256_and_ps(v, _mm256_castsi256_ps(mask32(n)))
        }
        #[inline(always)]
        unsafe fn merge(v: __m256, n: usize, rest: __m256) -> __m256 {
            _mm256_blendv_ps(rest, v, _mm256_castsi256_ps(mask32(n)))
        }
        #[inline(always)]
        unsafe fn add(a: __m256, b: __m256) -> __m256 {
            _mm256_add_ps(a, b)
        }
        #[inline(always)]
        unsafe fn mul(a: __m256, b: __m256) -> __m256 {
            _mm256_mul_ps(a, b)
        }
        #[inline(always)]
        unsafe fn div(a: __m256, b: __m256) -> __m256 {
            _mm256_div_ps(a, b)
        }
        #[inline(always)]
        unsafe fn neg(a: __m256) -> __m256 {
            _mm256_xor_ps(a, _mm256_set1_ps(-0.0))
        }
        #[inline(always)]
        unsafe fn abs(a: __m256) -> __m256 {
            _mm256_andnot_ps(_mm256_set1_ps(-0.0), a)
        }
        #[inline(always)]
        unsafe fn max(a: __m256, b: __m256) -> __m256 {
            _mm256_max_ps(a, b)
        }
        #[inline(always)]
        unsafe fn fma(a: __m256, b: __m256, c: __m256) -> __m256 {
            _mm256_fmadd_ps(a, b, c)
        }
        #[inline(always)]
        unsafe fn fnma(a: __m256, b: __m256, c: __m256) -> __m256 {
            _mm256_fnmadd_ps(a, b, c)
        }
        #[inline(always)]
        unsafe fn swap(a: __m256) -> __m256 {
            _mm256_permute_ps::<0b10_11_00_01>(a)
        }
        #[inline(always)]
        unsafe fn unzip(lo: __m256, hi: __m256) -> (__m256, __m256) {
            let a = _mm256_permute2f128_ps::<0x20>(lo, hi);
            let b = _mm256_permute2f128_ps::<0x31>(lo, hi);
            (_mm256_shuffle_ps::<0x88>(a, b), _mm256_shuffle_ps::<0xdd>(a, b))
        }
        #[inline(always)]
        unsafe fn zip(even: __m256, odd: __m256) -> (__m256, __m256) {
            let a = _mm256_unpacklo_ps(even, odd);
            let b = _mm256_unpackhi_ps(even, odd);
            (_mm256_permute2f128_ps::<0x20>(a, b), _mm256_permute2f128_ps::<0x31>(a, b))
        }
        #[inline(always)]
        unsafe fn sum(a: __m256) -> f32 {
            let q = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
            let h = _mm_add_ps(q, _mm_movehl_ps(q, q));
            _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps::<1>(h, h)))
        }
    }

    impl Simd for Avx512<f64> {
        type E = f64;
        type V = __m512d;
        const LANES: usize = 8;

        #[inline(always)]
        unsafe fn splat(v: f64) -> __m512d {
            _mm512_set1_pd(v)
        }
        #[inline(always)]
        unsafe fn alternate(a: f64, b: f64) -> __m512d {
            _mm512_setr_pd(a, b, a, b, a, b, a, b)
        }
        #[inline(always)]
        unsafe fn load(p: *const f64) -> __m512d {
            _mm512_loadu_pd(p)
        }
        #[inline(always)]
        unsafe fn store(p: *mut f64, v: __m512d) {
            _mm512_storeu_pd(p, v)
        }
        #[inline(always)]
        unsafe fn load_n(p: *const f64, n: usize) -> __m512d {
            _mm512_maskz_loadu_pd(((1u32 << n) - 1) as __mmask8, p)
        }
        #[inline(always)]
        unsafe fn store_n(p: *mut f64, v: __m512d, n: usize) {
            _mm512_mask_storeu_pd(p, ((1u32 << n) - 1) as __mmask8, v)
        }
        #[inline(always)]
        unsafe fn keep(v: __m512d, n: usize) -> __m512d {
            _mm512_maskz_mov_pd(((1u32 << n) - 1) as __mmask8, v)
        }
        #[inline(always)]
        unsafe fn merge(v: __m512d, n: usize, rest: __m512d) -> __m512d {
            _mm512_mask_mov_pd(rest, ((1u32 << n) - 1) as __mmask8, v)
        }
        #[inline(always)]
        unsafe fn add(a: __m512d, b: __m512d) -> __m512d {
            _mm512_add_pd(a, b)
        }
        #[inline(always)]
        unsafe fn mul(a: __m512d, b: __m512d) -> __m512d {
            _mm512_mul_pd(a, b)
        }
        #[inline(always)]
        unsafe fn div(a: __m512d, b: __m512d) -> __m512d {
            _mm512_div_pd(a, b)
        }
        #[inline(always)]
        unsafe fn neg(a: __m512d) -> __m512d {
            _mm512_castsi512_pd(_mm512_xor_si512(
                _mm512_castpd_si512(a),
                _mm512_set1_epi64(i64::MIN),
            ))
        }
        #[inline(always)]
        unsafe fn abs(a: __m512d) -> __m512d {
            _mm512_abs_pd(a)
        }
        #[inline(always)]
        unsafe fn max(a: __m512d, b: __m512d) -> __m512d {
            _mm512_max_pd(a, b)
        }
        #[inline(always)]
        unsafe fn fma(a: __m512d, b: __m512d, c: __m512d) -> __m512d {
            _mm512_fmadd_pd(a, b, c)
        }
        #[inline(always)]
        unsafe fn fnma(a: __m512d, b: __m512d, c: __m512d) -> __m512d {
            _mm512_fnmadd_pd(a, b, c)
        }
        #[inline(always)]
        unsafe fn swap(a: __m512d) -> __m512d {
            _mm512_permute_pd::<0b0101_0101>(a)
        }
        #[inline(always)]
        unsafe fn unzip(lo: __m512d, hi: __m512d) -> (__m512d, __m512d) {
            let even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            let odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
            (_mm512_permutex2var_pd(lo, even, hi), _mm512_permutex2var_pd(lo, odd, hi))
        }
        #[inline(always)]
        unsafe fn zip(even: __m512d, odd: __m512d) -> (__m512d, __m512d) {
            let lo = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
            let hi = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
            (_mm512_permutex2var_pd(even, lo, odd), _mm512_permutex2var_pd(even, hi, odd))
        }
        #[inline(always)]
        unsafe fn sum(a: __m512d) -> f64 {
            <Avx2<f64> as Simd>::sum(_mm256_add_pd(
                _mm512_castpd512_pd256(a),
                _mm512_extractf64x4_pd::<1>(a),
            ))
        }
    }

    impl Simd for Avx512<f32> {
        type E = f32;
        type V = __m512;
        const LANES: usize = 16;

        #[inline(always)]
        unsafe fn splat(v: f32) -> __m512 {
            _mm512_set1_ps(v)
        }
        #[inline(always)]
        unsafe fn alternate(a: f32, b: f32) -> __m512 {
            _mm512_setr_ps(a, b, a, b, a, b, a, b, a, b, a, b, a, b, a, b)
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> __m512 {
            _mm512_loadu_ps(p)
        }
        #[inline(always)]
        unsafe fn store(p: *mut f32, v: __m512) {
            _mm512_storeu_ps(p, v)
        }
        #[inline(always)]
        unsafe fn load_n(p: *const f32, n: usize) -> __m512 {
            _mm512_maskz_loadu_ps(((1u32 << n) - 1) as __mmask16, p)
        }
        #[inline(always)]
        unsafe fn store_n(p: *mut f32, v: __m512, n: usize) {
            _mm512_mask_storeu_ps(p, ((1u32 << n) - 1) as __mmask16, v)
        }
        #[inline(always)]
        unsafe fn keep(v: __m512, n: usize) -> __m512 {
            _mm512_maskz_mov_ps(((1u32 << n) - 1) as __mmask16, v)
        }
        #[inline(always)]
        unsafe fn merge(v: __m512, n: usize, rest: __m512) -> __m512 {
            _mm512_mask_mov_ps(rest, ((1u32 << n) - 1) as __mmask16, v)
        }
        #[inline(always)]
        unsafe fn add(a: __m512, b: __m512) -> __m512 {
            _mm512_add_ps(a, b)
        }
        #[inline(always)]
        unsafe fn mul(a: __m512, b: __m512) -> __m512 {
            _mm512_mul_ps(a, b)
        }
        #[inline(always)]
        unsafe fn div(a: __m512, b: __m512) -> __m512 {
            _mm512_div_ps(a, b)
        }
        #[inline(always)]
        unsafe fn neg(a: __m512) -> __m512 {
            _mm512_castsi512_ps(_mm512_xor_si512(
                _mm512_castps_si512(a),
                _mm512_set1_epi32(i32::MIN),
            ))
        }
        #[inline(always)]
        unsafe fn abs(a: __m512) -> __m512 {
            _mm512_abs_ps(a)
        }
        #[inline(always)]
        unsafe fn max(a: __m512, b: __m512) -> __m512 {
            _mm512_max_ps(a, b)
        }
        #[inline(always)]
        unsafe fn fma(a: __m512, b: __m512, c: __m512) -> __m512 {
            _mm512_fmadd_ps(a, b, c)
        }
        #[inline(always)]
        unsafe fn fnma(a: __m512, b: __m512, c: __m512) -> __m512 {
            _mm512_fnmadd_ps(a, b, c)
        }
        #[inline(always)]
        unsafe fn swap(a: __m512) -> __m512 {
            _mm512_permute_ps::<0b10_11_00_01>(a)
        }
        #[inline(always)]
        unsafe fn unzip(lo: __m512, hi: __m512) -> (__m512, __m512) {
            let even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
            let odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
            (_mm512_permutex2var_ps(lo, even, hi), _mm512_permutex2var_ps(lo, odd, hi))
        }
        #[inline(always)]
        unsafe fn zip(even: __m512, odd: __m512) -> (__m512, __m512) {
            let lo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            let hi =
                _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
            (_mm512_permutex2var_ps(even, lo, odd), _mm512_permutex2var_ps(even, hi, odd))
        }
        #[inline(always)]
        unsafe fn sum(a: __m512) -> f32 {
            <Avx2<f32> as Simd>::sum(_mm256_add_ps(
                _mm512_castps512_ps256(a),
                _mm512_extractf32x8_ps::<1>(a),
            ))
        }
    }
}

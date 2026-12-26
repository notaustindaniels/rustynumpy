//! x86-64 registers: SSE2, which every CPU has, and AVX2.
//!
//! # Safety
//!
//! The methods below may only be called on CPUs with the instruction set the type
//! is made for, even the ones that are not marked unsafe. That holds because
//! these types are not reachable from outside the crate, and inside it only
//! through [`Isa::call`], whose callers check the CPU first. This is what the
//! unsafe blocks without a comment of their own rely on. Memory accesses are
//! covered by the contracts of the trait methods.

use core::arch::x86_64::*;

use super::{Baseline, CVec, Elem, Isa, Kernel, Many, Mode, One, Split, mode};

/// 256-bit vectors without fused multiply-add, which would change results.
pub struct Avx2;

impl Isa for Avx2 {
    #[inline]
    unsafe fn call<K: Kernel>(kernel: K) -> K::Out {
        #[target_feature(enable = "avx2")]
        unsafe fn go<K: Kernel>(kernel: K) -> K::Out {
            // SAFETY: guaranteed by the caller.
            unsafe { kernel.run() }
        }
        // SAFETY: guaranteed by the caller.
        unsafe { go(kernel) }
    }
}

mode!(One<Baseline>, f32, Baseline, f32, C32x2, C32x1, C32x1);
mode!(One<Baseline>, f64, Baseline, f64, C64x1, C64x1, C64x1);
mode!(Many<Baseline>, f32, Baseline, __m128);
mode!(Many<Baseline>, f64, Baseline, __m128d);
mode!(One<Avx2>, f32, Avx2, f32, C32x4, C32x2, C32x1);
mode!(One<Avx2>, f64, Avx2, f64, C64x2, C64x1, C64x1);
mode!(Many<Avx2>, f32, Avx2, __m256);
mode!(Many<Avx2>, f64, Avx2, __m256d);

/// The arithmetic half of [`Elem`].
macro_rules! elem_ops {
    ($f:ty, $lanes:expr, $set1:ident, $add:ident, $sub:ident, $mul:ident, $xor:ident) => {
        const LANES: usize = $lanes;
        #[inline(always)]
        fn splat(k: $f) -> Self {
            unsafe { $set1(k) }
        }
        #[inline(always)]
        fn add(self, b: Self) -> Self {
            unsafe { $add(self, b) }
        }
        #[inline(always)]
        fn sub(self, b: Self) -> Self {
            unsafe { $sub(self, b) }
        }
        #[inline(always)]
        fn mul(self, b: Self) -> Self {
            unsafe { $mul(self, b) }
        }
        #[inline(always)]
        fn neg(self) -> Self {
            unsafe { $xor(self, $set1(-0.0)) }
        }
    };
}

/// Defines the longer transposing loads and stores by means of the shorter ones.
macro_rules! gather4_by_2 {
    ($f:ty) => {
        #[inline(always)]
        unsafe fn gather4(p: impl Fn(usize) -> *const $f) -> [Self; 4] {
            unsafe {
                let ([a, b], [c, d]) = (Self::gather2(&p), Self::gather2(|j| p(j).add(2)));
                [a, b, c, d]
            }
        }
        #[inline(always)]
        unsafe fn scatter4([a, b, c, d]: [Self; 4], p: impl Fn(usize) -> *mut $f) {
            unsafe {
                Self::scatter2([a, b], &p);
                Self::scatter2([c, d], |j| p(j).add(2));
            }
        }
    };
}
impl Elem<f64> for __m128d {
    elem_ops!(
        f64,
        2,
        _mm_set1_pd,
        _mm_add_pd,
        _mm_sub_pd,
        _mm_mul_pd,
        _mm_xor_pd
    );
    gather4_by_2!(f64);

    #[inline(always)]
    unsafe fn gather1(p: impl Fn(usize) -> *const f64) -> Self {
        unsafe { _mm_setr_pd(*p(0), *p(1)) }
    }
    #[inline(always)]
    unsafe fn gather2(p: impl Fn(usize) -> *const f64) -> [Self; 2] {
        unsafe {
            let (a, b) = (_mm_loadu_pd(p(0)), _mm_loadu_pd(p(1)));
            [_mm_unpacklo_pd(a, b), _mm_unpackhi_pd(a, b)]
        }
    }
    #[inline(always)]
    unsafe fn read_pairs(p: *const f64) -> [Self; 2] {
        unsafe { Self::gather2(|j| p.add(2 * j)) }
    }
    #[inline(always)]
    unsafe fn scatter1(self, p: impl Fn(usize) -> *mut f64) {
        unsafe {
            _mm_storel_pd(p(0), self);
            _mm_storeh_pd(p(1), self);
        }
    }
    #[inline(always)]
    unsafe fn scatter2([a, b]: [Self; 2], p: impl Fn(usize) -> *mut f64) {
        unsafe {
            _mm_storeu_pd(p(0), _mm_unpacklo_pd(a, b));
            _mm_storeu_pd(p(1), _mm_unpackhi_pd(a, b));
        }
    }
    #[inline(always)]
    unsafe fn write_pairs(x: [Self; 2], p: *mut f64) {
        unsafe { Self::scatter2(x, |j| p.add(2 * j)) }
    }
}

impl Elem<f32> for __m128 {
    elem_ops!(
        f32,
        4,
        _mm_set1_ps,
        _mm_add_ps,
        _mm_sub_ps,
        _mm_mul_ps,
        _mm_xor_ps
    );

    #[inline(always)]
    unsafe fn gather1(p: impl Fn(usize) -> *const f32) -> Self {
        unsafe { _mm_setr_ps(*p(0), *p(1), *p(2), *p(3)) }
    }
    #[inline(always)]
    unsafe fn gather2(p: impl Fn(usize) -> *const f32) -> [Self; 2] {
        unsafe {
            let (a, b) = (load_two_c32(p(0), p(1)), load_two_c32(p(2), p(3)));
            [
                _mm_shuffle_ps::<0b10_00_10_00>(a, b),
                _mm_shuffle_ps::<0b11_01_11_01>(a, b),
            ]
        }
    }
    #[inline(always)]
    unsafe fn gather4(p: impl Fn(usize) -> *const f32) -> [Self; 4] {
        unsafe {
            let mut x = [
                _mm_loadu_ps(p(0)),
                _mm_loadu_ps(p(1)),
                _mm_loadu_ps(p(2)),
                _mm_loadu_ps(p(3)),
            ];
            let [a, b, c, d] = &mut x;
            _MM_TRANSPOSE4_PS(a, b, c, d);
            x
        }
    }
    #[inline(always)]
    unsafe fn read_pairs(p: *const f32) -> [Self; 2] {
        unsafe {
            let (a, b) = (_mm_loadu_ps(p), _mm_loadu_ps(p.add(4)));
            [
                _mm_shuffle_ps::<0b10_00_10_00>(a, b),
                _mm_shuffle_ps::<0b11_01_11_01>(a, b),
            ]
        }
    }
    #[inline(always)]
    unsafe fn scatter1(self, p: impl Fn(usize) -> *mut f32) {
        unsafe {
            let x: [f32; 4] = core::mem::transmute(self);
            for (j, x) in x.into_iter().enumerate() {
                *p(j) = x;
            }
        }
    }
    #[inline(always)]
    unsafe fn scatter2([a, b]: [Self; 2], p: impl Fn(usize) -> *mut f32) {
        unsafe {
            store_two_c32(_mm_unpacklo_ps(a, b), p(0), p(1));
            store_two_c32(_mm_unpackhi_ps(a, b), p(2), p(3));
        }
    }
    #[inline(always)]
    unsafe fn scatter4(x: [Self; 4], p: impl Fn(usize) -> *mut f32) {
        unsafe {
            let [mut a, mut b, mut c, mut d] = x;
            _MM_TRANSPOSE4_PS(&mut a, &mut b, &mut c, &mut d);
            _mm_storeu_ps(p(0), a);
            _mm_storeu_ps(p(1), b);
            _mm_storeu_ps(p(2), c);
            _mm_storeu_ps(p(3), d);
        }
    }
    #[inline(always)]
    unsafe fn write_pairs([a, b]: [Self; 2], p: *mut f32) {
        unsafe {
            _mm_storeu_ps(p, _mm_unpacklo_ps(a, b));
            _mm_storeu_ps(p.add(4), _mm_unpackhi_ps(a, b));
        }
    }
}

impl Elem<f64> for __m256d {
    elem_ops!(
        f64,
        4,
        _mm256_set1_pd,
        _mm256_add_pd,
        _mm256_sub_pd,
        _mm256_mul_pd,
        _mm256_xor_pd
    );
    gather4_by_2!(f64);

    #[inline(always)]
    unsafe fn gather1(p: impl Fn(usize) -> *const f64) -> Self {
        unsafe { _mm256_setr_pd(*p(0), *p(1), *p(2), *p(3)) }
    }
    #[inline(always)]
    unsafe fn gather2(p: impl Fn(usize) -> *const f64) -> [Self; 2] {
        unsafe {
            let a = _mm256_loadu2_m128d(p(2), p(0));
            let b = _mm256_loadu2_m128d(p(3), p(1));
            [_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b)]
        }
    }
    #[inline(always)]
    unsafe fn read_pairs(p: *const f64) -> [Self; 2] {
        unsafe {
            let a = _mm256_loadu2_m128d(p.add(4), p);
            let b = _mm256_loadu2_m128d(p.add(6), p.add(2));
            [_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b)]
        }
    }
    #[inline(always)]
    unsafe fn scatter1(self, p: impl Fn(usize) -> *mut f64) {
        unsafe {
            let (lo, hi) = (
                _mm256_castpd256_pd128(self),
                _mm256_extractf128_pd::<1>(self),
            );
            _mm_storel_pd(p(0), lo);
            _mm_storeh_pd(p(1), lo);
            _mm_storel_pd(p(2), hi);
            _mm_storeh_pd(p(3), hi);
        }
    }
    #[inline(always)]
    unsafe fn scatter2([a, b]: [Self; 2], p: impl Fn(usize) -> *mut f64) {
        unsafe {
            _mm256_storeu2_m128d(p(2), p(0), _mm256_unpacklo_pd(a, b));
            _mm256_storeu2_m128d(p(3), p(1), _mm256_unpackhi_pd(a, b));
        }
    }
    #[inline(always)]
    unsafe fn write_pairs([a, b]: [Self; 2], p: *mut f64) {
        unsafe {
            let (x, y) = (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b));
            _mm256_storeu_pd(p, _mm256_permute2f128_pd::<0x20>(x, y));
            _mm256_storeu_pd(p.add(4), _mm256_permute2f128_pd::<0x31>(x, y));
        }
    }
}

impl Elem<f32> for __m256 {
    elem_ops!(
        f32,
        8,
        _mm256_set1_ps,
        _mm256_add_ps,
        _mm256_sub_ps,
        _mm256_mul_ps,
        _mm256_xor_ps
    );

    #[inline(always)]
    unsafe fn gather1(p: impl Fn(usize) -> *const f32) -> Self {
        unsafe {
            let lo = _mm_setr_ps(*p(0), *p(1), *p(2), *p(3));
            let hi = _mm_setr_ps(*p(4), *p(5), *p(6), *p(7));
            _mm256_set_m128(hi, lo)
        }
    }
    #[inline(always)]
    unsafe fn gather2(p: impl Fn(usize) -> *const f32) -> [Self; 2] {
        unsafe {
            let a = _mm256_set_m128(load_two_c32(p(4), p(5)), load_two_c32(p(0), p(1)));
            let b = _mm256_set_m128(load_two_c32(p(6), p(7)), load_two_c32(p(2), p(3)));
            [
                _mm256_shuffle_ps::<0b10_00_10_00>(a, b),
                _mm256_shuffle_ps::<0b11_01_11_01>(a, b),
            ]
        }
    }
    #[inline(always)]
    unsafe fn gather4(p: impl Fn(usize) -> *const f32) -> [Self; 4] {
        unsafe {
            let a = _mm256_loadu2_m128(p(4), p(0));
            let b = _mm256_loadu2_m128(p(5), p(1));
            let c = _mm256_loadu2_m128(p(6), p(2));
            let d = _mm256_loadu2_m128(p(7), p(3));
            transpose4(a, b, c, d)
        }
    }
    #[inline(always)]
    unsafe fn read_pairs(p: *const f32) -> [Self; 2] {
        unsafe {
            let a = _mm256_loadu2_m128(p.add(8), p);
            let b = _mm256_loadu2_m128(p.add(12), p.add(4));
            [
                _mm256_shuffle_ps::<0b10_00_10_00>(a, b),
                _mm256_shuffle_ps::<0b11_01_11_01>(a, b),
            ]
        }
    }
    #[inline(always)]
    unsafe fn scatter1(self, p: impl Fn(usize) -> *mut f32) {
        unsafe {
            let x: [f32; 8] = core::mem::transmute(self);
            for (j, x) in x.into_iter().enumerate() {
                *p(j) = x;
            }
        }
    }
    #[inline(always)]
    unsafe fn scatter2([a, b]: [Self; 2], p: impl Fn(usize) -> *mut f32) {
        unsafe {
            let (x, y) = (_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
            store_two_c32(_mm256_castps256_ps128(x), p(0), p(1));
            store_two_c32(_mm256_castps256_ps128(y), p(2), p(3));
            store_two_c32(_mm256_extractf128_ps::<1>(x), p(4), p(5));
            store_two_c32(_mm256_extractf128_ps::<1>(y), p(6), p(7));
        }
    }
    #[inline(always)]
    unsafe fn scatter4([a, b, c, d]: [Self; 4], p: impl Fn(usize) -> *mut f32) {
        unsafe {
            let [a, b, c, d] = transpose4(a, b, c, d);
            _mm256_storeu2_m128(p(4), p(0), a);
            _mm256_storeu2_m128(p(5), p(1), b);
            _mm256_storeu2_m128(p(6), p(2), c);
            _mm256_storeu2_m128(p(7), p(3), d);
        }
    }
    #[inline(always)]
    unsafe fn write_pairs([a, b]: [Self; 2], p: *mut f32) {
        unsafe {
            let (x, y) = (_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
            _mm256_storeu_ps(p, _mm256_permute2f128_ps::<0x20>(x, y));
            _mm256_storeu_ps(p.add(8), _mm256_permute2f128_ps::<0x31>(x, y));
        }
    }
}

/// Transposes both 128-bit halves.
///
/// # Safety
/// Needs AVX2.
#[inline(always)]
unsafe fn transpose4(a: __m256, b: __m256, c: __m256, d: __m256) -> [__m256; 4] {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let ab = (_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
        let cd = (_mm256_unpacklo_ps(c, d), _mm256_unpackhi_ps(c, d));
        [
            _mm256_shuffle_ps::<0b01_00_01_00>(ab.0, cd.0),
            _mm256_shuffle_ps::<0b11_10_11_10>(ab.0, cd.0),
            _mm256_shuffle_ps::<0b01_00_01_00>(ab.1, cd.1),
            _mm256_shuffle_ps::<0b11_10_11_10>(ab.1, cd.1),
        ]
    }
}

/// Loads two `complex64` from different places.
///
/// # Safety
/// Two floats must be readable at both.
#[inline(always)]
unsafe fn load_two_c32(p: *const f32, q: *const f32) -> __m128 {
    // SAFETY: guaranteed by the caller.
    unsafe { _mm_castsi128_ps(_mm_set_epi64x(load_c32(q), load_c32(p))) }
}

/// Counterpart of [`load_two_c32`].
///
/// # Safety
/// Two floats must be writable at both.
#[inline(always)]
unsafe fn store_two_c32(x: __m128, p: *mut f32, q: *mut f32) {
    // SAFETY: guaranteed by the caller. The intrinsics accept any alignment.
    unsafe {
        let x = _mm_castps_si128(x);
        _mm_storel_epi64(p.cast(), x);
        _mm_storel_epi64(q.cast(), _mm_unpackhi_epi64(x, x));
    }
}

/// `_mm_addsub_pd` without SSE3.
///
/// # Safety
/// Needs SSE2.
#[inline(always)]
unsafe fn addsub_pd(a: __m128d, b: __m128d) -> __m128d {
    // SAFETY: guaranteed by the caller.
    unsafe { _mm_add_pd(a, _mm_xor_pd(b, _mm_setr_pd(-0.0, 0.0))) }
}

/// `_mm_addsub_ps` without SSE3.
///
/// # Safety
/// Needs SSE2.
#[inline(always)]
unsafe fn addsub_ps(a: __m128, b: __m128) -> __m128 {
    // SAFETY: guaranteed by the caller.
    unsafe { _mm_add_ps(a, _mm_xor_ps(b, _mm_setr_ps(-0.0, 0.0, -0.0, 0.0))) }
}

/// The arithmetic half of [`CVec`] for interleaved registers.
macro_rules! packed_ops {
    ($f:ty, $set1:ident, $add:ident, $sub:ident, $mul:ident, $xor:ident, $addsub:ident,
     $swap:expr, $neg_re:expr, $neg_im:expr) => {
        #[inline(always)]
        fn add(self, b: Self) -> Self {
            Self(unsafe { $add(self.0, b.0) })
        }
        #[inline(always)]
        fn sub(self, b: Self) -> Self {
            Self(unsafe { $sub(self.0, b.0) })
        }
        #[inline(always)]
        fn scale(self, k: $f) -> Self {
            Self(unsafe { $mul(self.0, $set1(k)) })
        }
        #[inline(always)]
        fn swap(self) -> Self {
            Self(unsafe { $swap(self.0) })
        }
        #[inline(always)]
        fn neg_re(self) -> Self {
            Self(unsafe { $xor(self.0, $neg_re) })
        }
        #[inline(always)]
        fn neg_im(self) -> Self {
            Self(unsafe { $xor(self.0, $neg_im) })
        }
        #[inline(always)]
        fn addsub(self, b: Self) -> Self {
            Self(unsafe { $addsub(self.0, b.0) })
        }
        #[inline(always)]
        fn mul_tw<const FWD: bool>(self, (wr, wi): Self::Tw) -> Self {
            // x = (r * wr, i * wr), y = (i * wi, r * wi)
            let x = Self(unsafe { $mul(self.0, wr) });
            let y = Self(unsafe { $mul(self.swap().0, wi) });
            if FWD { x.add(y.neg_im()) } else { x.addsub(y) }
        }
    };
}

/// One `complex128`.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct C64x1(__m128d);

impl CVec<f64> for C64x1 {
    type E = f64;
    type Tw = (__m128d, __m128d);
    const SLOTS: usize = 1;

    #[inline(always)]
    unsafe fn load(p: *const f64) -> Self {
        Self(unsafe { _mm_loadu_pd(p) })
    }
    #[inline(always)]
    unsafe fn load_rev(p: *const f64) -> Self {
        unsafe { Self::load(p) }
    }
    #[inline(always)]
    unsafe fn load_step(p: *const f64, _step: usize) -> Self {
        unsafe { Self::load(p) }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f64) {
        unsafe { _mm_storeu_pd(p, self.0) }
    }
    #[inline(always)]
    unsafe fn store_rev(self, p: *mut f64) {
        unsafe { self.store(p) }
    }
    #[inline(always)]
    unsafe fn store_step(self, p: *mut f64, _step: usize) {
        unsafe { self.store(p) }
    }
    #[inline(always)]
    unsafe fn load_tw(p: *const f64) -> Self::Tw {
        unsafe { Self::splat_tw(p) }
    }
    #[inline(always)]
    unsafe fn splat_tw(p: *const f64) -> Self::Tw {
        unsafe { (_mm_set1_pd(*p), _mm_set1_pd(*p.add(1))) }
    }

    packed_ops!(
        f64,
        _mm_set1_pd,
        _mm_add_pd,
        _mm_sub_pd,
        _mm_mul_pd,
        _mm_xor_pd,
        addsub_pd,
        |x| _mm_shuffle_pd::<0b01>(x, x),
        _mm_setr_pd(-0.0, 0.0),
        _mm_setr_pd(0.0, -0.0)
    );
}

/// Two `complex128`.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct C64x2(__m256d);

impl CVec<f64> for C64x2 {
    type E = f64;
    type Tw = (__m256d, __m256d);
    const SLOTS: usize = 2;

    #[inline(always)]
    unsafe fn load(p: *const f64) -> Self {
        Self(unsafe { _mm256_loadu_pd(p) })
    }
    #[inline(always)]
    unsafe fn load_rev(p: *const f64) -> Self {
        unsafe {
            let x = _mm256_loadu_pd(p.sub(2));
            Self(_mm256_permute2f128_pd::<0x01>(x, x))
        }
    }
    #[inline(always)]
    unsafe fn load_step(p: *const f64, step: usize) -> Self {
        unsafe {
            let lo = _mm256_castpd128_pd256(_mm_loadu_pd(p));
            Self(_mm256_insertf128_pd::<1>(lo, _mm_loadu_pd(p.add(step))))
        }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f64) {
        unsafe { _mm256_storeu_pd(p, self.0) }
    }
    #[inline(always)]
    unsafe fn store_rev(self, p: *mut f64) {
        unsafe { _mm256_storeu_pd(p.sub(2), _mm256_permute2f128_pd::<0x01>(self.0, self.0)) }
    }
    #[inline(always)]
    unsafe fn store_step(self, p: *mut f64, step: usize) {
        unsafe {
            _mm_storeu_pd(p, _mm256_castpd256_pd128(self.0));
            _mm_storeu_pd(p.add(step), _mm256_extractf128_pd::<1>(self.0));
        }
    }
    #[inline(always)]
    unsafe fn load_tw(p: *const f64) -> Self::Tw {
        unsafe {
            let w = _mm256_loadu_pd(p);
            (_mm256_movedup_pd(w), _mm256_permute_pd::<0b1111>(w))
        }
    }
    #[inline(always)]
    unsafe fn splat_tw(p: *const f64) -> Self::Tw {
        unsafe { (_mm256_set1_pd(*p), _mm256_set1_pd(*p.add(1))) }
    }

    packed_ops!(
        f64,
        _mm256_set1_pd,
        _mm256_add_pd,
        _mm256_sub_pd,
        _mm256_mul_pd,
        _mm256_xor_pd,
        _mm256_addsub_pd,
        |x| _mm256_permute_pd::<0b0101>(x),
        _mm256_setr_pd(-0.0, 0.0, -0.0, 0.0),
        _mm256_setr_pd(0.0, -0.0, 0.0, -0.0)
    );
}

/// Loads one `complex64` as 64 bits, without asking for 8-byte alignment.
///
/// # Safety
/// Two floats must be readable at `p`.
#[inline(always)]
unsafe fn load_c32(p: *const f32) -> i64 {
    // SAFETY: guaranteed by the caller.
    unsafe { p.cast::<i64>().read_unaligned() }
}

/// One `complex64` in the low half of a register whose high half is zero.
///
/// The unused lanes hold zeros of either sign, so arithmetic on them raises no
/// floating point exceptions as long as factors are finite.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct C32x1(__m128);

impl CVec<f32> for C32x1 {
    type E = f32;
    type Tw = (__m128, __m128);
    const SLOTS: usize = 1;

    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        Self(unsafe { _mm_castsi128_ps(_mm_loadl_epi64(p.cast())) })
    }
    #[inline(always)]
    unsafe fn load_rev(p: *const f32) -> Self {
        unsafe { Self::load(p) }
    }
    #[inline(always)]
    unsafe fn load_step(p: *const f32, _step: usize) -> Self {
        unsafe { Self::load(p) }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        unsafe { _mm_storel_epi64(p.cast(), _mm_castps_si128(self.0)) }
    }
    #[inline(always)]
    unsafe fn store_rev(self, p: *mut f32) {
        unsafe { self.store(p) }
    }
    #[inline(always)]
    unsafe fn store_step(self, p: *mut f32, _step: usize) {
        unsafe { self.store(p) }
    }
    #[inline(always)]
    unsafe fn load_tw(p: *const f32) -> Self::Tw {
        unsafe { Self::splat_tw(p) }
    }
    #[inline(always)]
    unsafe fn splat_tw(p: *const f32) -> Self::Tw {
        unsafe { (_mm_set1_ps(*p), _mm_set1_ps(*p.add(1))) }
    }

    packed_ops!(
        f32,
        _mm_set1_ps,
        _mm_add_ps,
        _mm_sub_ps,
        _mm_mul_ps,
        _mm_xor_ps,
        addsub_ps,
        |x| _mm_shuffle_ps::<0b10_11_00_01>(x, x),
        _mm_setr_ps(-0.0, 0.0, -0.0, 0.0),
        _mm_setr_ps(0.0, -0.0, 0.0, -0.0)
    );
}

/// Two `complex64`.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct C32x2(__m128);

impl CVec<f32> for C32x2 {
    type E = f32;
    type Tw = (__m128, __m128);
    const SLOTS: usize = 2;

    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        Self(unsafe { _mm_loadu_ps(p) })
    }
    #[inline(always)]
    unsafe fn load_rev(p: *const f32) -> Self {
        unsafe {
            let x = _mm_loadu_ps(p.sub(2));
            Self(_mm_shuffle_ps::<0b01_00_11_10>(x, x))
        }
    }
    #[inline(always)]
    unsafe fn load_step(p: *const f32, step: usize) -> Self {
        Self(unsafe { load_two_c32(p, p.add(step)) })
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        unsafe { _mm_storeu_ps(p, self.0) }
    }
    #[inline(always)]
    unsafe fn store_rev(self, p: *mut f32) {
        unsafe { _mm_storeu_ps(p.sub(2), _mm_shuffle_ps::<0b01_00_11_10>(self.0, self.0)) }
    }
    #[inline(always)]
    unsafe fn store_step(self, p: *mut f32, step: usize) {
        unsafe { store_two_c32(self.0, p, p.add(step)) }
    }
    #[inline(always)]
    unsafe fn load_tw(p: *const f32) -> Self::Tw {
        unsafe {
            let w = _mm_loadu_ps(p);
            (
                _mm_shuffle_ps::<0b10_10_00_00>(w, w),
                _mm_shuffle_ps::<0b11_11_01_01>(w, w),
            )
        }
    }
    #[inline(always)]
    unsafe fn splat_tw(p: *const f32) -> Self::Tw {
        unsafe { (_mm_set1_ps(*p), _mm_set1_ps(*p.add(1))) }
    }

    packed_ops!(
        f32,
        _mm_set1_ps,
        _mm_add_ps,
        _mm_sub_ps,
        _mm_mul_ps,
        _mm_xor_ps,
        addsub_ps,
        |x| _mm_shuffle_ps::<0b10_11_00_01>(x, x),
        _mm_setr_ps(-0.0, 0.0, -0.0, 0.0),
        _mm_setr_ps(0.0, -0.0, 0.0, -0.0)
    );
}

/// Four `complex64`.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct C32x4(__m256);

impl CVec<f32> for C32x4 {
    type E = f32;
    type Tw = (__m256, __m256);
    const SLOTS: usize = 4;

    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        Self(unsafe { _mm256_loadu_ps(p) })
    }
    #[inline(always)]
    unsafe fn load_rev(p: *const f32) -> Self {
        unsafe {
            let x = _mm256_castps_pd(_mm256_loadu_ps(p.sub(6)));
            Self(_mm256_castpd_ps(_mm256_permute4x64_pd::<0b00_01_10_11>(x)))
        }
    }
    #[inline(always)]
    unsafe fn load_step(p: *const f32, step: usize) -> Self {
        unsafe {
            let lo = load_two_c32(p, p.add(step));
            let hi = load_two_c32(p.add(2 * step), p.add(3 * step));
            Self(_mm256_set_m128(hi, lo))
        }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        unsafe { _mm256_storeu_ps(p, self.0) }
    }
    #[inline(always)]
    unsafe fn store_rev(self, p: *mut f32) {
        unsafe {
            let x = _mm256_permute4x64_pd::<0b00_01_10_11>(_mm256_castps_pd(self.0));
            _mm256_storeu_ps(p.sub(6), _mm256_castpd_ps(x));
        }
    }
    #[inline(always)]
    unsafe fn store_step(self, p: *mut f32, step: usize) {
        unsafe {
            store_two_c32(_mm256_castps256_ps128(self.0), p, p.add(step));
            let hi = _mm256_extractf128_ps::<1>(self.0);
            store_two_c32(hi, p.add(2 * step), p.add(3 * step));
        }
    }
    #[inline(always)]
    unsafe fn load_tw(p: *const f32) -> Self::Tw {
        unsafe {
            let w = _mm256_loadu_ps(p);
            (_mm256_moveldup_ps(w), _mm256_movehdup_ps(w))
        }
    }
    #[inline(always)]
    unsafe fn splat_tw(p: *const f32) -> Self::Tw {
        unsafe { (_mm256_set1_ps(*p), _mm256_set1_ps(*p.add(1))) }
    }

    packed_ops!(
        f32,
        _mm256_set1_ps,
        _mm256_add_ps,
        _mm256_sub_ps,
        _mm256_mul_ps,
        _mm256_xor_ps,
        _mm256_addsub_ps,
        |x| _mm256_permute_ps::<0b10_11_00_01>(x),
        _mm256_setr_ps(-0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0),
        _mm256_setr_ps(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0)
    );
}

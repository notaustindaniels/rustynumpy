//! x86-64 registers: SSE2 for batches, AVX2 for batches and single transforms.
//!
//! # Safety
//!
//! The methods below are safe to call only on CPUs with the instruction set the
//! type is made for. That holds because these types are crate-private and only
//! reached through [`Isa::call`], whose callers check the CPU first.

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

mode!(Many<Baseline>, f32, Baseline, __m128);
mode!(Many<Baseline>, f64, Baseline, __m128d);
mode!(One<Avx2>, f32, Avx2, f32, C32x4, C32x2, C32x1);
mode!(One<Avx2>, f64, Avx2, f64, C64x2, C64x1, C64x1);
mode!(Many<Avx2>, f32, Avx2, __m256);
mode!(Many<Avx2>, f64, Avx2, __m256d);

macro_rules! impl_elem {
    ($v:ty, $f:ty, $lanes:expr, $set1:ident, $add:ident, $sub:ident, $mul:ident, $xor:ident) => {
        // SAFETY (all blocks): see the module documentation.
        impl Elem<$f> for $v {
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
        }
    };
}
impl_elem!(__m128, f32, 4, _mm_set1_ps, _mm_add_ps, _mm_sub_ps, _mm_mul_ps, _mm_xor_ps);
impl_elem!(__m128d, f64, 2, _mm_set1_pd, _mm_add_pd, _mm_sub_pd, _mm_mul_pd, _mm_xor_pd);
impl_elem!(
    __m256, f32, 8, _mm256_set1_ps, _mm256_add_ps, _mm256_sub_ps, _mm256_mul_ps, _mm256_xor_ps
);
impl_elem!(
    __m256d, f64, 4, _mm256_set1_pd, _mm256_add_pd, _mm256_sub_pd, _mm256_mul_pd, _mm256_xor_pd
);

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

// SAFETY (all blocks): see the module documentation; memory accesses are
// covered by the contracts of the trait methods.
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
        f64, _mm_set1_pd, _mm_add_pd, _mm_sub_pd, _mm_mul_pd, _mm_xor_pd, _mm_addsub_pd,
        |x| _mm_shuffle_pd::<0b01>(x, x),
        _mm_setr_pd(-0.0, 0.0),
        _mm_setr_pd(0.0, -0.0)
    );
}

/// Two `complex128`.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct C64x2(__m256d);

// SAFETY (all blocks): as for `C64x1`.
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
        f64, _mm256_set1_pd, _mm256_add_pd, _mm256_sub_pd, _mm256_mul_pd, _mm256_xor_pd,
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

// SAFETY (all blocks): as for `C64x1`.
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
        f32, _mm_set1_ps, _mm_add_ps, _mm_sub_ps, _mm_mul_ps, _mm_xor_ps, _mm_addsub_ps,
        |x| _mm_shuffle_ps::<0b10_11_00_01>(x, x),
        _mm_setr_ps(-0.0, 0.0, -0.0, 0.0),
        _mm_setr_ps(0.0, -0.0, 0.0, -0.0)
    );
}

/// Two `complex64`.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct C32x2(__m128);

// SAFETY (all blocks): as for `C64x1`.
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
        unsafe { Self(_mm_castsi128_ps(_mm_set_epi64x(load_c32(p.add(step)), load_c32(p)))) }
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
        unsafe {
            let x = _mm_castps_si128(self.0);
            _mm_storel_epi64(p.cast(), x);
            _mm_storel_epi64(p.add(step).cast(), _mm_unpackhi_epi64(x, x));
        }
    }
    #[inline(always)]
    unsafe fn load_tw(p: *const f32) -> Self::Tw {
        unsafe {
            let w = _mm_loadu_ps(p);
            (_mm_moveldup_ps(w), _mm_movehdup_ps(w))
        }
    }
    #[inline(always)]
    unsafe fn splat_tw(p: *const f32) -> Self::Tw {
        unsafe { (_mm_set1_ps(*p), _mm_set1_ps(*p.add(1))) }
    }

    packed_ops!(
        f32, _mm_set1_ps, _mm_add_ps, _mm_sub_ps, _mm_mul_ps, _mm_xor_ps, _mm_addsub_ps,
        |x| _mm_shuffle_ps::<0b10_11_00_01>(x, x),
        _mm_setr_ps(-0.0, 0.0, -0.0, 0.0),
        _mm_setr_ps(0.0, -0.0, 0.0, -0.0)
    );
}

/// Four `complex64`.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct C32x4(__m256);

// SAFETY (all blocks): as for `C64x1`.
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
            let lo = _mm_set_epi64x(load_c32(p.add(step)), load_c32(p));
            let hi = _mm_set_epi64x(load_c32(p.add(3 * step)), load_c32(p.add(2 * step)));
            Self(_mm256_castsi256_ps(_mm256_set_m128i(hi, lo)))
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
            C32x2(_mm256_castps256_ps128(self.0)).store_step(p, step);
            C32x2(_mm256_extractf128_ps::<1>(self.0)).store_step(p.add(2 * step), step);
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
        f32, _mm256_set1_ps, _mm256_add_ps, _mm256_sub_ps, _mm256_mul_ps, _mm256_xor_ps,
        _mm256_addsub_ps,
        |x| _mm256_permute_ps::<0b10_11_00_01>(x),
        _mm256_setr_ps(-0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0),
        _mm256_setr_ps(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0)
    );
}

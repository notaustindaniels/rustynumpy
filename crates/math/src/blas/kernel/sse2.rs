//! The baseline of x86-64.
//!
//! The portable vectors would do, but LLVM computes with half-empty registers
//! for them, and what happens to be in the other half can raise floating point
//! flags.

use std::arch::x86_64::*;
use std::marker::PhantomData;

use super::simd::Simd;

/// 128-bit vectors; multiplication and addition round separately.
#[derive(Clone, Copy)]
pub struct Sse2<E>(PhantomData<E>);

macro_rules! sse2 {
    (
        $e:ty, $v:ty, $lanes:literal, [$($index:literal)*], $splat:ident, $load:ident, $store:ident,
        $add:ident, $sub:ident, $mul:ident, $div:ident, $max:ident, $and:ident, $andnot:ident,
        $or:ident, $xor:ident, $lt:ident
    ) => {
        impl Sse2<$e> {
            /// Ones in the first `n` lanes.
            #[inline(always)]
            unsafe fn mask(n: usize) -> $v {
                $lt($load([$($index as $e),*].as_ptr()), $splat(n as $e))
            }
        }

        impl Simd for Sse2<$e> {
            type E = $e;
            type V = $v;
            const LANES: usize = $lanes;

            #[inline(always)]
            unsafe fn splat(v: $e) -> $v {
                $splat(v)
            }
            #[inline(always)]
            unsafe fn alternate(a: $e, b: $e) -> $v {
                $load([$(if $index % 2 == 0 { a } else { b }),*].as_ptr())
            }
            #[inline(always)]
            unsafe fn load(p: *const $e) -> $v {
                $load(p)
            }
            #[inline(always)]
            unsafe fn store(p: *mut $e, v: $v) {
                $store(p, v)
            }
            #[inline(always)]
            unsafe fn load_n(p: *const $e, n: usize) -> $v {
                let mut all = [0.0; $lanes];
                for (i, x) in all.iter_mut().enumerate().take(n) {
                    *x = *p.add(i);
                }
                $load(all.as_ptr())
            }
            #[inline(always)]
            unsafe fn store_n(p: *mut $e, v: $v, n: usize) {
                let mut all = [0.0; $lanes];
                $store(all.as_mut_ptr(), v);
                for (i, &x) in all.iter().enumerate().take(n) {
                    *p.add(i) = x;
                }
            }
            #[inline(always)]
            unsafe fn keep(v: $v, n: usize) -> $v {
                $and(v, Self::mask(n))
            }
            #[inline(always)]
            unsafe fn merge(v: $v, n: usize, rest: $v) -> $v {
                let mask = Self::mask(n);
                $or($and(mask, v), $andnot(mask, rest))
            }
            #[inline(always)]
            unsafe fn add(a: $v, b: $v) -> $v {
                $add(a, b)
            }
            #[inline(always)]
            unsafe fn mul(a: $v, b: $v) -> $v {
                $mul(a, b)
            }
            #[inline(always)]
            unsafe fn div(a: $v, b: $v) -> $v {
                $div(a, b)
            }
            #[inline(always)]
            unsafe fn neg(a: $v) -> $v {
                $xor(a, $splat(-0.0))
            }
            #[inline(always)]
            unsafe fn abs(a: $v) -> $v {
                $andnot($splat(-0.0), a)
            }
            #[inline(always)]
            unsafe fn max(a: $v, b: $v) -> $v {
                $max(a, b)
            }
            #[inline(always)]
            unsafe fn fma(a: $v, b: $v, c: $v) -> $v {
                $add(c, $mul(a, b))
            }
            #[inline(always)]
            unsafe fn fnma(a: $v, b: $v, c: $v) -> $v {
                $sub(c, $mul(a, b))
            }
            #[inline(always)]
            unsafe fn swap(a: $v) -> $v {
                Self::swap_pairs(a)
            }
            #[inline(always)]
            unsafe fn unzip(lo: $v, hi: $v) -> ($v, $v) {
                Self::split_pairs(lo, hi)
            }
            #[inline(always)]
            unsafe fn zip(even: $v, odd: $v) -> ($v, $v) {
                Self::join_pairs(even, odd)
            }
            #[inline(always)]
            unsafe fn sum(a: $v) -> $e {
                Self::total(a)
            }
        }
    };
}

sse2!(
    f64, __m128d, 2, [0 1], _mm_set1_pd, _mm_loadu_pd, _mm_storeu_pd, _mm_add_pd, _mm_sub_pd,
    _mm_mul_pd, _mm_div_pd, _mm_max_pd, _mm_and_pd, _mm_andnot_pd, _mm_or_pd, _mm_xor_pd,
    _mm_cmplt_pd
);
sse2!(
    f32, __m128, 4, [0 1 2 3], _mm_set1_ps, _mm_loadu_ps, _mm_storeu_ps, _mm_add_ps, _mm_sub_ps,
    _mm_mul_ps, _mm_div_ps, _mm_max_ps, _mm_and_ps, _mm_andnot_ps, _mm_or_ps, _mm_xor_ps,
    _mm_cmplt_ps
);

impl Sse2<f64> {
    #[inline(always)]
    unsafe fn swap_pairs(a: __m128d) -> __m128d {
        _mm_shuffle_pd::<0b01>(a, a)
    }
    #[inline(always)]
    unsafe fn split_pairs(lo: __m128d, hi: __m128d) -> (__m128d, __m128d) {
        (_mm_unpacklo_pd(lo, hi), _mm_unpackhi_pd(lo, hi))
    }
    #[inline(always)]
    unsafe fn join_pairs(even: __m128d, odd: __m128d) -> (__m128d, __m128d) {
        (_mm_unpacklo_pd(even, odd), _mm_unpackhi_pd(even, odd))
    }
    #[inline(always)]
    unsafe fn total(a: __m128d) -> f64 {
        _mm_cvtsd_f64(_mm_add_sd(a, _mm_unpackhi_pd(a, a)))
    }
}

impl Sse2<f32> {
    #[inline(always)]
    unsafe fn swap_pairs(a: __m128) -> __m128 {
        _mm_shuffle_ps::<0b10_11_00_01>(a, a)
    }
    #[inline(always)]
    unsafe fn split_pairs(lo: __m128, hi: __m128) -> (__m128, __m128) {
        (_mm_shuffle_ps::<0x88>(lo, hi), _mm_shuffle_ps::<0xdd>(lo, hi))
    }
    #[inline(always)]
    unsafe fn join_pairs(even: __m128, odd: __m128) -> (__m128, __m128) {
        (_mm_unpacklo_ps(even, odd), _mm_unpackhi_ps(even, odd))
    }
    #[inline(always)]
    unsafe fn total(a: __m128) -> f32 {
        // (a0 + a2) + (a1 + a3); the upper lanes repeat numbers already added.
        let h = _mm_add_ps(a, _mm_shuffle_ps::<0b01_00_11_10>(a, a));
        _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps::<1>(h, h)))
    }
}

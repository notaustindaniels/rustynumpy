//! Runtime choice between compilations for different vector instruction sets.
//!
//! All versions execute the same operations in the same order, so results do not depend on
//! the choice. No version uses fused multiply-add.

use std::sync::atomic::{AtomicBool, Ordering};

/// Code to compile for several instruction sets. `run` and all it calls in inner loops must be
/// `#[inline(always)]`.
pub(super) trait Job {
    fn run(self);
}

static PORTABLE_ONLY: AtomicBool = AtomicBool::new(false);

/// Do not use optional CPU features in this process. Only for testing that this does not
/// change results.
#[doc(hidden)]
pub fn set_portable_only(on: bool) {
    PORTABLE_ONLY.store(on, Ordering::Relaxed);
}

/// Whether [`vectorized`] uses AVX2.
#[inline]
pub(super) fn use_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("avx2") && !PORTABLE_ONLY.load(Ordering::Relaxed);
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Run the version for AVX2.
///
/// # Safety
/// [`use_avx2`] must have returned true.
#[inline]
pub(super) unsafe fn with_avx2<J: Job>(job: J) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        fn avx2<J: Job>(job: J) {
            job.run()
        }
        avx2(job)
    }
    #[cfg(not(target_arch = "x86_64"))]
    job.run()
}

/// Run the best version for this CPU.
#[inline]
pub(super) fn vectorized<J: Job>(job: J) {
    if use_avx2() {
        // SAFETY: just checked.
        unsafe { with_avx2(job) }
    } else {
        job.run()
    }
}

/// Vectors in registers of x86-64.
///
/// Every CPU has the 16-byte ones. The operations of `F32x8` and `F64x4` are only used after
/// [`use_avx2`] returned true: they are undefined on older CPUs.
#[cfg(target_arch = "x86_64")]
pub(super) mod x86 {
    use std::arch::x86_64::*;
    use std::ops::{Add, Mul, Neg, Sub};

    use super::super::num::{Columns, Value};

    macro_rules! vector {
        ($name:ident, $t:ty, $n:literal, $reg:ty,
         $add:ident, $sub:ident, $mul:ident, $xor:ident, $set1:ident) => {
            #[derive(Clone, Copy, Debug)]
            #[repr(transparent)]
            pub struct $name($reg);

            impl Add for $name {
                type Output = Self;
                #[inline(always)]
                fn add(self, other: Self) -> Self {
                    // SAFETY: the CPU has the instruction, see the module documentation.
                    unsafe { $name($add(self.0, other.0)) }
                }
            }
            impl Sub for $name {
                type Output = Self;
                #[inline(always)]
                fn sub(self, other: Self) -> Self {
                    // SAFETY: as above.
                    unsafe { $name($sub(self.0, other.0)) }
                }
            }
            impl Neg for $name {
                type Output = Self;
                #[inline(always)]
                fn neg(self) -> Self {
                    // SAFETY: as above.
                    unsafe { $name($xor(self.0, $set1(-0.0))) }
                }
            }
            impl Mul<$t> for $name {
                type Output = Self;
                #[inline(always)]
                fn mul(self, factor: $t) -> Self {
                    // SAFETY: as above.
                    unsafe { $name($mul(self.0, $set1(factor))) }
                }
            }
            impl Value<$t> for $name {
                const LANES: usize = $n;
                type Columns = Self;
                #[inline(always)]
                fn from_lanes(f: impl FnMut(usize) -> $t) -> Self {
                    let lanes: [$t; $n] = std::array::from_fn(f);
                    // SAFETY: the types have the same size and no invalid values.
                    unsafe { std::mem::transmute(lanes) }
                }
                #[inline(always)]
                fn lane(self, j: usize) -> $t {
                    // SAFETY: as above.
                    let lanes: [$t; $n] = unsafe { std::mem::transmute(self) };
                    lanes[j]
                }
            }
        };
    }
    vector!(F32x4, f32, 4, __m128, _mm_add_ps, _mm_sub_ps, _mm_mul_ps, _mm_xor_ps, _mm_set1_ps);
    vector!(F64x2, f64, 2, __m128d, _mm_add_pd, _mm_sub_pd, _mm_mul_pd, _mm_xor_pd, _mm_set1_pd);
    vector!(
        F32x8,
        f32,
        8,
        __m256,
        _mm256_add_ps,
        _mm256_sub_ps,
        _mm256_mul_ps,
        _mm256_xor_ps,
        _mm256_set1_ps
    );
    vector!(
        F64x4,
        f64,
        4,
        __m256d,
        _mm256_add_pd,
        _mm256_sub_pd,
        _mm256_mul_pd,
        _mm256_xor_pd,
        _mm256_set1_pd
    );

    macro_rules! vector_of_columns {
        ($name:ident, $t:ty, $n:literal, $mul:ident, $load:ident, $store:ident) => {
            // The order of the columns in a register is not ascending, but the same everywhere.
            impl Columns<$t, $t> for $name {
                const COUNT: usize = $n;
                type Factor = Self;
                #[inline(always)]
                unsafe fn load(first: *const $t) -> (Self, Self) {
                    Self::split($load(first), $load(first.add($n)))
                }
                #[inline(always)]
                unsafe fn store(first: *mut $t, r: Self, i: Self) {
                    let (a, b) = Self::join(r, i);
                    $store(first, a);
                    $store(first.add($n), b);
                }
                #[inline(always)]
                unsafe fn load_reversed(first: *const $t) -> (Self, Self) {
                    // `first` is the last of the columns in memory.
                    let (a, b) = ($load(first.sub($n - 2)), $load(first.sub(2 * $n - 2)));
                    Self::split(Self::reversed(a), Self::reversed(b))
                }
                #[inline(always)]
                unsafe fn store_reversed(first: *mut $t, r: Self, i: Self) {
                    let (a, b) = Self::join(r, i);
                    $store(first.sub($n - 2), Self::reversed(a));
                    $store(first.sub(2 * $n - 2), Self::reversed(b));
                }
                #[inline(always)]
                unsafe fn load_factor(first: *const $t) -> (Self, Self) {
                    <Self as Columns<$t, $t>>::load(first)
                }
                #[inline(always)]
                fn times(self, factor: Self) -> Self {
                    // SAFETY: the CPU has AVX, see the module documentation.
                    unsafe { $name($mul(self.0, factor.0)) }
                }
            }
        };
    }
    vector_of_columns!(F64x4, f64, 4, _mm256_mul_pd, _mm256_loadu_pd, _mm256_storeu_pd);
    vector_of_columns!(F32x8, f32, 8, _mm256_mul_ps, _mm256_loadu_ps, _mm256_storeu_ps);

    impl F64x4 {
        /// Real and imaginary parts of two registers full of complex numbers.
        #[inline(always)]
        unsafe fn split(a: __m256d, b: __m256d) -> (Self, Self) {
            (F64x4(_mm256_unpacklo_pd(a, b)), F64x4(_mm256_unpackhi_pd(a, b)))
        }
        /// Inverse of `split`.
        #[inline(always)]
        unsafe fn join(r: Self, i: Self) -> (__m256d, __m256d) {
            (_mm256_unpacklo_pd(r.0, i.0), _mm256_unpackhi_pd(r.0, i.0))
        }
        /// Complex numbers in opposite order.
        #[inline(always)]
        unsafe fn reversed(a: __m256d) -> __m256d {
            _mm256_permute2f128_pd::<1>(a, a)
        }
    }

    impl F32x8 {
        /// Real and imaginary parts of two registers full of complex numbers.
        #[inline(always)]
        unsafe fn split(a: __m256, b: __m256) -> (Self, Self) {
            (F32x8(_mm256_shuffle_ps::<0x88>(a, b)), F32x8(_mm256_shuffle_ps::<0xDD>(a, b)))
        }
        /// Inverse of `split`.
        #[inline(always)]
        unsafe fn join(r: Self, i: Self) -> (__m256, __m256) {
            (_mm256_unpacklo_ps(r.0, i.0), _mm256_unpackhi_ps(r.0, i.0))
        }
        /// Complex numbers in opposite order.
        #[inline(always)]
        unsafe fn reversed(a: __m256) -> __m256 {
            _mm256_castpd_ps(_mm256_permute4x64_pd::<0x1B>(_mm256_castps_pd(a)))
        }
    }
}

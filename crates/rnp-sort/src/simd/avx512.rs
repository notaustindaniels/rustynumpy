//! AVX-512 registers.
//!
//! Ported from `avx512-64bit-common.h`, `avx512-32bit-qsort.hpp`,
//! `avx512-16bit-common.h`, `avx512-16bit-qsort.hpp` and
//! `avx512fp16-16bit-qsort.hpp`.
//!
//! All registers are handled as integers. Reinterpreting them costs nothing and
//! keeps the swizzles, which only move bits, independent of the key type.

use super::vector::{KeyVector, Vector};
use core::arch::asm;
use core::arch::x86_64::*;
use rnp_math::f16;

/// Swizzles of 64-bit lanes (`avx512_64bit_swizzle_ops`).
macro_rules! swizzles_64 {
    () => {
        #[inline(always)]
        unsafe fn swap<const N: usize>(r: __m512i) -> __m512i {
            unsafe {
                match N {
                    2 => _mm512_shuffle_epi32::<0b01_00_11_10>(r),
                    4 => _mm512_shuffle_i64x2::<0b10_11_00_01>(r, r),
                    8 => _mm512_shuffle_i64x2::<0b01_00_11_10>(r, r),
                    _ => unreachable!(),
                }
            }
        }
        #[inline(always)]
        unsafe fn reverse<const N: usize>(r: __m512i) -> __m512i {
            unsafe {
                match N {
                    2 => _mm512_shuffle_epi32::<0b01_00_11_10>(r),
                    4 => _mm512_permutex_epi64::<0b00_01_10_11>(r),
                    8 => _mm512_permutexvar_epi64(_mm512_set_epi64(0, 1, 2, 3, 4, 5, 6, 7), r),
                    _ => unreachable!(),
                }
            }
        }
        #[inline(always)]
        unsafe fn blend<const N: usize>(low: __m512i, high: __m512i) -> __m512i {
            unsafe {
                match N {
                    2 => _mm512_mask_blend_epi64(0b1010_1010, low, high),
                    4 => _mm512_mask_blend_epi64(0b1100_1100, low, high),
                    8 => _mm512_mask_blend_epi64(0b1111_0000, low, high),
                    _ => unreachable!(),
                }
            }
        }
    };
}

/// Swizzles of 32-bit lanes (`avx512_32bit_swizzle_ops`).
macro_rules! swizzles_32 {
    () => {
        #[inline(always)]
        unsafe fn swap<const N: usize>(r: __m512i) -> __m512i {
            unsafe {
                match N {
                    2 => _mm512_shuffle_epi32::<0b10_11_00_01>(r),
                    4 => _mm512_shuffle_epi32::<0b01_00_11_10>(r),
                    8 => _mm512_shuffle_i64x2::<0b10_11_00_01>(r, r),
                    16 => _mm512_shuffle_i64x2::<0b01_00_11_10>(r, r),
                    _ => unreachable!(),
                }
            }
        }
        #[inline(always)]
        unsafe fn reverse<const N: usize>(r: __m512i) -> __m512i {
            unsafe {
                match N {
                    2 => _mm512_shuffle_epi32::<0b10_11_00_01>(r),
                    4 => _mm512_shuffle_epi32::<0b00_01_10_11>(r),
                    8 => {
                        let index =
                            _mm512_set_epi32(8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7);
                        _mm512_permutexvar_epi32(index, r)
                    }
                    16 => {
                        let index =
                            _mm512_set_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
                        _mm512_permutexvar_epi32(index, r)
                    }
                    _ => unreachable!(),
                }
            }
        }
        #[inline(always)]
        unsafe fn blend<const N: usize>(low: __m512i, high: __m512i) -> __m512i {
            unsafe {
                match N {
                    2 => _mm512_mask_blend_epi32(0xaaaa, low, high),
                    4 => _mm512_mask_blend_epi32(0xcccc, low, high),
                    8 => _mm512_mask_blend_epi32(0xf0f0, low, high),
                    16 => _mm512_mask_blend_epi32(0xff00, low, high),
                    _ => unreachable!(),
                }
            }
        }
    };
}

/// The permutation that reverses blocks of `size` lanes.
const fn reversed(size: usize) -> [u16; 32] {
    let mut index = [0; 32];
    let mut i = 0;
    while i < 32 {
        index[i] = (i ^ (size - 1)) as u16;
        i += 1;
    }
    index
}
static REVERSE_2: [u16; 32] = reversed(2);
static REVERSE_4: [u16; 32] = reversed(4);
static REVERSE_8: [u16; 32] = reversed(8);
static REVERSE_16: [u16; 32] = reversed(16);
static REVERSE_32: [u16; 32] = reversed(32);

/// Swizzles of 16-bit lanes (`avx512_16bit_swizzle_ops`).
macro_rules! swizzles_16 {
    () => {
        #[inline(always)]
        unsafe fn swap<const N: usize>(r: __m512i) -> __m512i {
            unsafe {
                match N {
                    2 => Self::reverse::<2>(r),
                    4 => _mm512_shuffle_epi32::<0b10_11_00_01>(r),
                    8 => _mm512_shuffle_epi32::<0b01_00_11_10>(r),
                    16 => _mm512_shuffle_i64x2::<0b10_11_00_01>(r, r),
                    32 => _mm512_shuffle_i64x2::<0b01_00_11_10>(r, r),
                    _ => unreachable!(),
                }
            }
        }
        #[inline(always)]
        unsafe fn reverse<const N: usize>(r: __m512i) -> __m512i {
            let index = match N {
                2 => &REVERSE_2,
                4 => &REVERSE_4,
                8 => &REVERSE_8,
                16 => &REVERSE_16,
                32 => &REVERSE_32,
                _ => unreachable!(),
            };
            unsafe { _mm512_permutexvar_epi16(_mm512_loadu_si512(index.as_ptr().cast()), r) }
        }
        #[inline(always)]
        unsafe fn blend<const N: usize>(low: __m512i, high: __m512i) -> __m512i {
            unsafe {
                match N {
                    2 => _mm512_mask_blend_epi16(0xaaaa_aaaa, low, high),
                    4 => _mm512_mask_blend_epi16(0xcccc_cccc, low, high),
                    8 => _mm512_mask_blend_epi16(0xf0f0_f0f0, low, high),
                    16 => _mm512_mask_blend_epi16(0xff00_ff00, low, high),
                    32 => _mm512_mask_blend_epi16(0xffff_0000, low, high),
                    _ => unreachable!(),
                }
            }
        }
    };
}

/// Memory operations and masks, which depend only on the width of the lanes.
macro_rules! lanes {
    ($mask:ty, $int:ty, $load:ident, $store:ident, $select:ident) => {
        #[inline(always)]
        unsafe fn load(p: *const Self::Key) -> __m512i {
            unsafe { _mm512_loadu_si512(p.cast()) }
        }
        #[inline(always)]
        unsafe fn store(p: *mut Self::Key, r: __m512i) {
            unsafe { _mm512_storeu_si512(p.cast(), r) }
        }
        #[inline(always)]
        unsafe fn first(n: usize) -> $mask {
            ((1u64 << n) - 1) as $mask
        }
        #[inline(always)]
        unsafe fn load_masked(mask: $mask, p: *const Self::Key) -> __m512i {
            unsafe { $load(Self::splat(Self::MAX), mask, p.cast::<$int>()) }
        }
        #[inline(always)]
        unsafe fn store_masked(mask: $mask, p: *mut Self::Key, r: __m512i) {
            unsafe { $store(p.cast::<$int>(), mask, r) }
        }
        #[inline(always)]
        unsafe fn is_full(mask: $mask) -> bool {
            mask == <$mask>::MAX
        }
        #[inline(always)]
        unsafe fn select(mask: $mask, a: __m512i, b: __m512i) -> __m512i {
            unsafe { $select(mask, b, a) }
        }
    };
}

/// `avx512_double_compressstore`. Compressing into a register first is as fast as
/// the instructions that compress to memory, except on AMD's Zen 4, where those are
/// more than ten times slower.
macro_rules! compress_store {
    ($mask:ty, $compress:ident) => {
        #[inline(always)]
        unsafe fn split_store(
            left: *mut Self::Key,
            right: *mut Self::Key,
            ge: $mask,
            r: __m512i,
        ) -> usize {
            let above = ge.count_ones() as usize;
            unsafe {
                Self::store(left, $compress(!ge, r));
                let right = right.add(Self::LANES - above);
                Self::store_masked(Self::first(above), right, $compress(ge, r));
            }
            above
        }
    };
}

/// Permutations that move the lanes outside a mask to the front and those inside to
/// the back, both in order.
static SPLIT_8X64: [[u8; 8]; 256] = {
    let mut table = [[0; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut below = 0;
        let mut above = 8 - mask.count_ones() as usize;
        let mut lane = 0;
        while lane < 8 {
            if mask >> lane & 1 == 1 {
                table[mask][above] = lane as u8;
                above += 1;
            } else {
                table[mask][below] = lane as u8;
                below += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    table
};

macro_rules! lanes_64 {
    () => {
        lanes!(
            __mmask8,
            i64,
            _mm512_mask_loadu_epi64,
            _mm512_mask_storeu_epi64,
            _mm512_mask_blend_epi64
        );
        #[inline(always)]
        unsafe fn split_store(
            left: *mut Self::Key,
            right: *mut Self::Key,
            ge: __mmask8,
            r: __m512i,
        ) -> usize {
            unsafe {
                let index = _mm_loadl_epi64(SPLIT_8X64.as_ptr().add(ge as usize).cast());
                let r = _mm512_permutexvar_epi64(_mm512_cvtepu8_epi64(index), r);
                Self::store(left, r);
                Self::store(right, r);
            }
            ge.count_ones() as usize
        }
    };
}

macro_rules! lanes_32 {
    () => {
        lanes!(
            __mmask16,
            i32,
            _mm512_mask_loadu_epi32,
            _mm512_mask_storeu_epi32,
            _mm512_mask_blend_epi32
        );
        compress_store!(__mmask16, _mm512_maskz_compress_epi32);
    };
}

macro_rules! lanes_16 {
    () => {
        lanes!(
            __mmask32,
            i16,
            _mm512_mask_loadu_epi16,
            _mm512_mask_storeu_epi16,
            _mm512_mask_blend_epi16
        );
        compress_store!(__mmask32, _mm512_maskz_compress_epi16);
    };
}

/// Implements [`Vector`] for a register of integers.
macro_rules! integer_vector {
    (
        $(#[$doc:meta])*
        $name:ident: $key:ty, $lanes:ident, $swizzles:ident, $n:literal lanes, $network:literal registers,
        $splat:ident($int:ty), $min:ident, $max:ident, $ge:ident, $eq:ident, $mask:ty,
        |$r:ident| $reduce_min:expr, $reduce_max:expr
    ) => {
        $(#[$doc])*
        #[derive(Clone, Copy)]
        pub(super) struct $name;

        impl Vector for $name {
            type Key = $key;
            type Reg = __m512i;
            type Mask = $mask;
            const LANES: usize = $n;
            const NETWORK: usize = $network;
            const UNROLL: usize = 8;
            const MAX: $key = <$key>::MAX;
            const MIN: $key = <$key>::MIN;

            #[inline(always)]
            fn next_above(key: $key) -> $key {
                key.saturating_add(1)
            }
            #[inline(always)]
            unsafe fn splat(key: $key) -> __m512i {
                unsafe { $splat(key as $int) }
            }
            #[inline(always)]
            unsafe fn min(a: __m512i, b: __m512i) -> __m512i {
                unsafe { $min(a, b) }
            }
            #[inline(always)]
            unsafe fn max(a: __m512i, b: __m512i) -> __m512i {
                unsafe { $max(a, b) }
            }
            #[inline(always)]
            unsafe fn ge(a: __m512i, b: __m512i) -> $mask {
                unsafe { $ge(a, b) }
            }
            #[inline(always)]
            unsafe fn eq(a: __m512i, b: __m512i) -> $mask {
                unsafe { $eq(a, b) }
            }
            #[inline(always)]
            unsafe fn reduce_min($r: __m512i) -> $key {
                unsafe { $reduce_min }
            }
            #[inline(always)]
            unsafe fn reduce_max($r: __m512i) -> $key {
                unsafe { $reduce_max }
            }
            $lanes!();
            $swizzles!();
        }
    };
}

integer_vector! {
    /// `zmm_vector<int64_t>`
    I64: i64, lanes_64, swizzles_64, 8 lanes, 32 registers,
    _mm512_set1_epi64(i64), _mm512_min_epi64, _mm512_max_epi64,
    _mm512_cmpge_epi64_mask, _mm512_cmpeq_epi64_mask, __mmask8,
    |r| _mm512_reduce_min_epi64(r), _mm512_reduce_max_epi64(r)
}
integer_vector! {
    /// `zmm_vector<uint64_t>`
    U64: u64, lanes_64, swizzles_64, 8 lanes, 32 registers,
    _mm512_set1_epi64(i64), _mm512_min_epu64, _mm512_max_epu64,
    _mm512_cmpge_epu64_mask, _mm512_cmpeq_epu64_mask, __mmask8,
    |r| _mm512_reduce_min_epu64(r), _mm512_reduce_max_epu64(r)
}
integer_vector! {
    /// `zmm_vector<int32_t>`
    I32: i32, lanes_32, swizzles_32, 16 lanes, 32 registers,
    _mm512_set1_epi32(i32), _mm512_min_epi32, _mm512_max_epi32,
    _mm512_cmpge_epi32_mask, _mm512_cmpeq_epi32_mask, __mmask16,
    |r| _mm512_reduce_min_epi32(r), _mm512_reduce_max_epi32(r)
}
integer_vector! {
    /// `zmm_vector<uint32_t>`
    U32: u32, lanes_32, swizzles_32, 16 lanes, 32 registers,
    _mm512_set1_epi32(i32), _mm512_min_epu32, _mm512_max_epu32,
    _mm512_cmpge_epu32_mask, _mm512_cmpeq_epu32_mask, __mmask16,
    |r| _mm512_reduce_min_epu32(r), _mm512_reduce_max_epu32(r)
}
integer_vector! {
    /// `zmm_vector<int16_t>`
    I16: i16, lanes_16, swizzles_16, 32 lanes, 16 registers,
    _mm512_set1_epi16(i16), _mm512_min_epi16, _mm512_max_epi16,
    _mm512_cmpge_epi16_mask, _mm512_cmpeq_epi16_mask, __mmask32,
    |r| {
        let (low, high) = widen_epi16(r);
        _mm512_reduce_min_epi32(_mm512_min_epi32(low, high)) as i16
    }, {
        let (low, high) = widen_epi16(r);
        _mm512_reduce_max_epi32(_mm512_max_epi32(low, high)) as i16
    }
}
integer_vector! {
    /// `zmm_vector<uint16_t>`
    U16: u16, lanes_16, swizzles_16, 32 lanes, 16 registers,
    _mm512_set1_epi16(i16), _mm512_min_epu16, _mm512_max_epu16,
    _mm512_cmpge_epu16_mask, _mm512_cmpeq_epu16_mask, __mmask32,
    |r| {
        let (low, high) = widen_epu16(r);
        _mm512_reduce_min_epi32(_mm512_min_epi32(low, high)) as u16
    }, {
        let (low, high) = widen_epu16(r);
        _mm512_reduce_max_epi32(_mm512_max_epi32(low, high)) as u16
    }
}

#[inline(always)]
unsafe fn widen_epi16(r: __m512i) -> (__m512i, __m512i) {
    unsafe {
        (
            _mm512_cvtepi16_epi32(_mm512_castsi512_si256(r)),
            _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64::<1>(r)),
        )
    }
}

#[inline(always)]
unsafe fn widen_epu16(r: __m512i) -> (__m512i, __m512i) {
    unsafe {
        (
            _mm512_cvtepu16_epi32(_mm512_castsi512_si256(r)),
            _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(r)),
        )
    }
}

/// Implements [`Vector`] for a register of `f32` or `f64`.
macro_rules! float_vector {
    (
        $(#[$doc:meta])*
        $name:ident: $key:ty, $lanes:ident, $swizzles:ident, $n:literal lanes,
        $splat:ident($int:ty), $from:ident, $to:ident, $min:ident, $max:ident, $cmp:ident,
        $mask:ty, $reduce_min:ident, $reduce_max:ident
    ) => {
        $(#[$doc])*
        #[derive(Clone, Copy)]
        pub(super) struct $name;

        impl Vector for $name {
            type Key = $key;
            type Reg = __m512i;
            type Mask = $mask;
            const LANES: usize = $n;
            const NETWORK: usize = 32;
            const UNROLL: usize = 8;
            const MAX: $key = <$key>::INFINITY;
            const MIN: $key = <$key>::NEG_INFINITY;

            #[inline(always)]
            fn next_above(key: $key) -> $key {
                key.next_up()
            }
            #[inline(always)]
            unsafe fn splat(key: $key) -> __m512i {
                unsafe { $splat(key.to_bits() as $int) }
            }
            #[inline(always)]
            unsafe fn min(a: __m512i, b: __m512i) -> __m512i {
                unsafe { $to($min($from(a), $from(b))) }
            }
            #[inline(always)]
            unsafe fn max(a: __m512i, b: __m512i) -> __m512i {
                unsafe { $to($max($from(a), $from(b))) }
            }
            #[inline(always)]
            unsafe fn ge(a: __m512i, b: __m512i) -> $mask {
                unsafe { $cmp::<_CMP_GE_OQ>($from(a), $from(b)) }
            }
            #[inline(always)]
            unsafe fn eq(a: __m512i, b: __m512i) -> $mask {
                unsafe { $cmp::<_CMP_EQ_OQ>($from(a), $from(b)) }
            }
            #[inline(always)]
            unsafe fn reduce_min(r: __m512i) -> $key {
                unsafe { $reduce_min($from(r)) }
            }
            #[inline(always)]
            unsafe fn reduce_max(r: __m512i) -> $key {
                unsafe { $reduce_max($from(r)) }
            }
            $lanes!();
            $swizzles!();
        }
    };
}

float_vector! {
    /// `zmm_vector<double>`
    F64: f64, lanes_64, swizzles_64, 8 lanes,
    _mm512_set1_epi64(i64), _mm512_castsi512_pd, _mm512_castpd_si512,
    _mm512_min_pd, _mm512_max_pd, _mm512_cmp_pd_mask,
    __mmask8, _mm512_reduce_min_pd, _mm512_reduce_max_pd
}
float_vector! {
    /// `zmm_vector<float>`
    F32: f32, lanes_32, swizzles_32, 16 lanes,
    _mm512_set1_epi32(i32), _mm512_castsi512_ps, _mm512_castps_si512,
    _mm512_min_ps, _mm512_max_ps, _mm512_cmp_ps_mask,
    __mmask16, _mm512_reduce_min_ps, _mm512_reduce_max_ps
}

/// Half precision keys transformed by [`toggle_half_keys`], for machines without
/// arithmetic on halves (`zmm_vector<float16>`).
///
/// The original emulates comparisons of halves with nine instructions. They tell
/// the zeros apart, `-0 < +0`, and thereby order the bit patterns like the
/// transformed keys. The one exception is `ge`, which is false for two equal
/// negative numbers. A selection moves keys equal to the pivot to the other side
/// because of that. With `SELECT` this type does the same by adjusting the pivot.
///
/// In a sort the exception is a bug: an array of two different negative numbers
/// stays unsorted if it is large enough. This port sorts correctly instead.
#[derive(Clone, Copy)]
pub(super) struct HalfKeys<const SELECT: bool>;

impl<const SELECT: bool> Vector for HalfKeys<SELECT> {
    type Key = i16;
    type Reg = __m512i;
    type Mask = __mmask32;
    const LANES: usize = I16::LANES;
    const NETWORK: usize = I16::NETWORK;
    const UNROLL: usize = I16::UNROLL;
    const MAX: i16 = 0x7c00;
    const MIN: i16 = half_to_key(0xfc00);

    #[inline(always)]
    fn next_above(key: i16) -> i16 {
        key + 1
    }
    #[inline(always)]
    fn is_nan(key: i16) -> bool {
        !(Self::MIN..=Self::MAX).contains(&key)
    }
    #[inline(always)]
    unsafe fn any_nan(r: __m512i) -> bool {
        unsafe {
            let ordered = _mm512_mask_cmple_epi16_mask(
                _mm512_cmpge_epi16_mask(r, Self::splat(Self::MIN)),
                r,
                Self::splat(Self::MAX),
            );
            !Self::is_full(ordered)
        }
    }
    #[inline(always)]
    unsafe fn pivot(pivot: i16) -> __m512i {
        unsafe {
            Self::splat(if SELECT && pivot < 0 {
                pivot + 1
            } else {
                pivot
            })
        }
    }
    #[inline(always)]
    unsafe fn splat(key: i16) -> __m512i {
        unsafe { I16::splat(key) }
    }
    #[inline(always)]
    unsafe fn min(a: __m512i, b: __m512i) -> __m512i {
        unsafe { I16::min(a, b) }
    }
    #[inline(always)]
    unsafe fn max(a: __m512i, b: __m512i) -> __m512i {
        unsafe { I16::max(a, b) }
    }
    #[inline(always)]
    unsafe fn ge(a: __m512i, b: __m512i) -> __mmask32 {
        unsafe { I16::ge(a, b) }
    }
    #[inline(always)]
    unsafe fn eq(a: __m512i, b: __m512i) -> __mmask32 {
        unsafe { I16::eq(a, b) }
    }
    #[inline(always)]
    unsafe fn reduce_min(r: __m512i) -> i16 {
        unsafe { I16::reduce_min(r) }
    }
    #[inline(always)]
    unsafe fn reduce_max(r: __m512i) -> i16 {
        unsafe { I16::reduce_max(r) }
    }
    lanes_16!();
    swizzles_16!();
}

/// Maps the bits of a half to an integer that orders like it, with `-0 < +0`. The
/// function is its own inverse.
#[inline(always)]
const fn half_to_key(bits: u16) -> i16 {
    let bits = bits as i16;
    bits ^ ((bits >> 15) & 0x7fff)
}

/// Converts an array of halves to keys for [`HalfKeys`] or back.
pub(super) fn toggle_half_keys(v: &mut [i16]) {
    for x in v {
        *x = half_to_key(*x as u16);
    }
}

/// `zmm_vector<_Float16>`: half precision keys on machines with AVX512-FP16.
///
/// The instructions are written out because their intrinsics are newer than the
/// oldest compiler that the workspace supports.
#[derive(Clone, Copy)]
pub(super) struct F16;

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512fp16")]
unsafe fn min_ph(a: __m512i, b: __m512i) -> __m512i {
    let r;
    unsafe {
        asm!("vminph {r}, {a}, {b}", r = lateout(zmm_reg) r, a = in(zmm_reg) a,
            b = in(zmm_reg) b, options(pure, nomem, nostack));
    }
    r
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512fp16")]
unsafe fn max_ph(a: __m512i, b: __m512i) -> __m512i {
    let r;
    unsafe {
        asm!("vmaxph {r}, {a}, {b}", r = lateout(zmm_reg) r, a = in(zmm_reg) a,
            b = in(zmm_reg) b, options(pure, nomem, nostack));
    }
    r
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512fp16")]
unsafe fn cmp_ph<const OP: i32>(a: __m512i, b: __m512i) -> __mmask32 {
    let r;
    unsafe {
        asm!("vcmpph {r}, {a}, {b}, {op}", r = lateout(kreg) r, a = in(zmm_reg) a,
            b = in(zmm_reg) b, op = const OP, options(pure, nomem, nostack));
    }
    r
}

/// [`half_to_key`] on every lane.
#[inline(always)]
unsafe fn halves_to_keys(r: __m512i) -> __m512i {
    unsafe {
        let negative = _mm512_srai_epi16::<15>(r);
        _mm512_xor_si512(r, _mm512_and_si512(negative, _mm512_set1_epi16(0x7fff)))
    }
}

impl Vector for F16 {
    type Key = f16;
    type Reg = __m512i;
    type Mask = __mmask32;
    const LANES: usize = 32;
    const NETWORK: usize = 4;
    const UNROLL: usize = 8;
    const MAX: f16 = f16::from_bits(0x7c00);
    const MIN: f16 = f16::from_bits(0xfc00);

    /// The original does not recognise `_Float16` as a floating point type before
    /// C++23, and takes 0 for its largest value. Both have no influence on whether
    /// the array gets sorted, but the resulting pivots determine what happens to
    /// zeros.
    #[inline(always)]
    fn next_above(key: f16) -> f16 {
        if key < f16::from_bits(0) {
            f16::from_f64(key.to_f64() + 1.0)
        } else {
            key
        }
    }
    #[inline(always)]
    unsafe fn splat(key: f16) -> __m512i {
        unsafe { _mm512_set1_epi16(key.to_bits() as i16) }
    }
    #[inline(always)]
    unsafe fn min(a: __m512i, b: __m512i) -> __m512i {
        unsafe { min_ph(a, b) }
    }
    #[inline(always)]
    unsafe fn max(a: __m512i, b: __m512i) -> __m512i {
        unsafe { max_ph(a, b) }
    }
    #[inline(always)]
    unsafe fn ge(a: __m512i, b: __m512i) -> __mmask32 {
        unsafe { cmp_ph::<_CMP_GE_OQ>(a, b) }
    }
    #[inline(always)]
    unsafe fn eq(a: __m512i, b: __m512i) -> __mmask32 {
        unsafe { cmp_ph::<_CMP_EQ_OQ>(a, b) }
    }
    #[inline(always)]
    unsafe fn reduce_min(r: __m512i) -> f16 {
        unsafe { f16::from_bits(half_to_key(I16::reduce_min(halves_to_keys(r)) as u16) as u16) }
    }
    #[inline(always)]
    unsafe fn reduce_max(r: __m512i) -> f16 {
        unsafe { f16::from_bits(half_to_key(I16::reduce_max(halves_to_keys(r)) as u16) as u16) }
    }
    lanes_16!();
    swizzles_16!();
}

/// Loads eight keys through indices one by one, which is faster than the gather
/// instructions.
macro_rules! gather_8 {
    ($keys:ident, $index:ident, $set:ident($int:ty)) => {{
        let key = |i: usize| {
            $keys
                .cast::<$int>()
                .add(*$index.add(i) as usize)
                .read_unaligned()
        };
        $set(
            key(7),
            key(6),
            key(5),
            key(4),
            key(3),
            key(2),
            key(1),
            key(0),
        )
    }};
}

macro_rules! key_vector_64 {
    ($($name:ident)*) => {$(
        impl KeyVector for $name {
            type Index = U64;
            #[inline(always)]
            unsafe fn index_mask(mask: __mmask8) -> __mmask8 {
                mask
            }
            #[inline(always)]
            unsafe fn gather(keys: *const Self::Key, index: *const u64) -> __m512i {
                unsafe { gather_8!(keys, index, _mm512_set_epi64(i64)) }
            }
            #[inline(always)]
            unsafe fn gather_masked(
                mask: __mmask8,
                keys: *const Self::Key,
                index: __m512i,
            ) -> __m512i {
                unsafe {
                    let fill = Self::splat(Self::MAX);
                    _mm512_mask_i64gather_epi64::<8>(fill, mask, index, keys.cast())
                }
            }
        }
    )*};
}

key_vector_64!(I64 U64 F64);

/// Implements [`Vector`] and [`KeyVector`] for eight 32-bit keys, which pair up
/// with a full register of indices.
macro_rules! half_register {
    (
        $(#[$doc:meta])*
        $name:ident: $key:ty, $max_key:expr, $min_key:expr,
        |$k:ident| $bits:expr, |$a:ident, $b:ident| $min:expr, $max:expr, $ge:expr, $eq:expr
    ) => {
        $(#[$doc])*
        #[derive(Clone, Copy)]
        pub(super) struct $name;

        impl Vector for $name {
            type Key = $key;
            type Reg = __m256i;
            type Mask = __mmask8;
            const LANES: usize = 8;
            const NETWORK: usize = 0;
            const UNROLL: usize = 1;
            const MAX: $key = $max_key;
            const MIN: $key = $min_key;

            #[inline(always)]
            fn next_above(_: $key) -> $key {
                unreachable!("only used to sort values")
            }
            #[inline(always)]
            unsafe fn load(p: *const $key) -> __m256i {
                unsafe { _mm256_loadu_si256(p.cast()) }
            }
            #[inline(always)]
            unsafe fn store(p: *mut $key, r: __m256i) {
                unsafe { _mm256_storeu_si256(p.cast(), r) }
            }
            #[inline(always)]
            unsafe fn splat($k: $key) -> __m256i {
                unsafe { _mm256_set1_epi32($bits) }
            }
            #[inline(always)]
            unsafe fn first(n: usize) -> __mmask8 {
                ((1u32 << n) - 1) as u8
            }
            #[inline(always)]
            unsafe fn load_masked(mask: __mmask8, p: *const $key) -> __m256i {
                unsafe { _mm256_mask_loadu_epi32(Self::splat(Self::MAX), mask, p.cast()) }
            }
            #[inline(always)]
            unsafe fn store_masked(mask: __mmask8, p: *mut $key, r: __m256i) {
                unsafe { _mm256_mask_storeu_epi32(p.cast(), mask, r) }
            }
            #[inline(always)]
            unsafe fn min($a: __m256i, $b: __m256i) -> __m256i {
                unsafe { $min }
            }
            #[inline(always)]
            unsafe fn max($a: __m256i, $b: __m256i) -> __m256i {
                unsafe { $max }
            }
            #[inline(always)]
            unsafe fn ge($a: __m256i, $b: __m256i) -> __mmask8 {
                unsafe { $ge }
            }
            #[inline(always)]
            unsafe fn eq($a: __m256i, $b: __m256i) -> __mmask8 {
                unsafe { $eq }
            }
            #[inline(always)]
            unsafe fn is_full(mask: __mmask8) -> bool {
                mask == 0xff
            }
            #[inline(always)]
            unsafe fn select(mask: __mmask8, a: __m256i, b: __m256i) -> __m256i {
                unsafe { _mm256_mask_blend_epi32(mask, b, a) }
            }
            #[inline(always)]
            unsafe fn reduce_min(r: __m256i) -> $key {
                let mut keys = [Self::MAX; 8];
                unsafe { Self::store(keys.as_mut_ptr(), r) };
                keys.into_iter().fold(Self::MAX, |a, b| if b < a { b } else { a })
            }
            #[inline(always)]
            unsafe fn reduce_max(r: __m256i) -> $key {
                let mut keys = [Self::MIN; 8];
                unsafe { Self::store(keys.as_mut_ptr(), r) };
                keys.into_iter().fold(Self::MIN, |a, b| if a < b { b } else { a })
            }
            #[inline(always)]
            unsafe fn split_store(
                left: *mut $key,
                right: *mut $key,
                ge: __mmask8,
                r: __m256i,
            ) -> usize {
                let above = ge.count_ones() as usize;
                unsafe {
                    _mm256_mask_compressstoreu_epi32(left.cast(), !ge, r);
                    _mm256_mask_compressstoreu_epi32(right.add(8 - above).cast(), ge, r);
                }
                above
            }
            #[inline(always)]
            unsafe fn swap<const N: usize>(r: __m256i) -> __m256i {
                unsafe {
                    match N {
                        2 => _mm256_shuffle_epi32::<0b10_11_00_01>(r),
                        4 => _mm256_shuffle_epi32::<0b01_00_11_10>(r),
                        8 => _mm256_permute2x128_si256::<1>(r, r),
                        _ => unreachable!(),
                    }
                }
            }
            #[inline(always)]
            unsafe fn reverse<const N: usize>(r: __m256i) -> __m256i {
                unsafe {
                    match N {
                        2 => _mm256_shuffle_epi32::<0b10_11_00_01>(r),
                        4 => _mm256_shuffle_epi32::<0b00_01_10_11>(r),
                        8 => _mm256_permutevar8x32_epi32(
                            r,
                            _mm256_set_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                        ),
                        _ => unreachable!(),
                    }
                }
            }
            #[inline(always)]
            unsafe fn blend<const N: usize>(low: __m256i, high: __m256i) -> __m256i {
                unsafe {
                    match N {
                        2 => _mm256_blend_epi32::<0b1010_1010>(low, high),
                        4 => _mm256_blend_epi32::<0b1100_1100>(low, high),
                        8 => _mm256_blend_epi32::<0b1111_0000>(low, high),
                        _ => unreachable!(),
                    }
                }
            }
        }

        impl KeyVector for $name {
            type Index = U64;
            #[inline(always)]
            unsafe fn index_mask(mask: __mmask8) -> __mmask8 {
                mask
            }
            #[inline(always)]
            unsafe fn gather(keys: *const $key, index: *const u64) -> __m256i {
                unsafe { gather_8!(keys, index, _mm256_set_epi32(i32)) }
            }
            #[inline(always)]
            unsafe fn gather_masked(mask: __mmask8, keys: *const $key, index: __m512i) -> __m256i {
                unsafe {
                    let fill = Self::splat(Self::MAX);
                    _mm512_mask_i64gather_epi32::<4>(fill, mask, index, keys.cast())
                }
            }
        }
    };
}

half_register! {
    /// `ymm_vector<int32_t>`
    I32x8: i32, i32::MAX, i32::MIN,
    |k| k,
    |a, b| _mm256_min_epi32(a, b), _mm256_max_epi32(a, b),
    _mm256_cmpge_epi32_mask(a, b), _mm256_cmpeq_epi32_mask(a, b)
}
half_register! {
    /// `ymm_vector<uint32_t>`
    U32x8: u32, u32::MAX, u32::MIN,
    |k| k as i32,
    |a, b| _mm256_min_epu32(a, b), _mm256_max_epu32(a, b),
    _mm256_cmpge_epu32_mask(a, b), _mm256_cmpeq_epu32_mask(a, b)
}
half_register! {
    /// `ymm_vector<float>`
    F32x8: f32, f32::INFINITY, f32::NEG_INFINITY,
    |k| k.to_bits() as i32,
    |a, b| _mm256_castps_si256(_mm256_min_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b))),
    _mm256_castps_si256(_mm256_max_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b))),
    _mm256_cmp_ps_mask::<_CMP_GE_OQ>(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b)),
    _mm256_cmp_ps_mask::<_CMP_EQ_OQ>(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b))
}

/// The drivers for 32 and 64-bit keys, compiled for `X86_V4`.
pub(super) mod v4 {
    value_drivers!(
        "avx512f,avx512bw,avx512cd,avx512dq,avx512vl,avx2,fma,f16c,bmi1,bmi2,lzcnt,movbe,popcnt"
    );
    index_drivers!(
        "avx512f,avx512bw,avx512cd,avx512dq,avx512vl,avx2,fma,f16c,bmi1,bmi2,lzcnt,movbe,popcnt"
    );
}

/// The drivers for 16-bit keys, compiled for `AVX512_ICL`.
pub(super) mod icl {
    value_drivers!(
        "avx512f,avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx2,fma,f16c,bmi1,bmi2,lzcnt,movbe,popcnt"
    );
}

/// The drivers for half precision keys, compiled for `AVX512_SPR`.
pub(super) mod spr {
    value_drivers!(
        "avx512f,avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512fp16,avx2,fma,f16c,bmi1,bmi2,lzcnt,movbe,popcnt"
    );
}

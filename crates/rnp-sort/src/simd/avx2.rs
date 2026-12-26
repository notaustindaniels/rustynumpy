//! AVX2 registers.
//!
//! Ported from `avx2-emu-funcs.hpp`, `avx2-32bit-qsort.hpp`,
//! `avx2-64bit-qsort.hpp` and `avx2-32bit-half.hpp`.
//!
//! As with AVX-512, all registers are handled as integers. Masks are registers
//! whose lanes are either all ones or zero.

use super::vector::{KeyVector, Vector};
use core::arch::x86_64::*;

/// Permutations for [`Vector::split_store`]: entry `m` moves the lanes outside the
/// mask `m` to the front in order, and those inside to the back in reverse order.
/// A lane consists of `WORDS` consecutive elements.
const fn split_table<const LANES: usize, const WORDS: usize, const N: usize, const M: usize>()
-> [[u8; N]; M] {
    let mut table = [[0; N]; M];
    let mut mask = 0;
    while mask < M {
        let (mut left, mut right) = (0, LANES);
        let mut lane = 0;
        while lane < LANES {
            let slot = if mask >> lane & 1 == 1 {
                right -= 1;
                right
            } else {
                left += 1;
                left - 1
            };
            let mut word = 0;
            while word < WORDS {
                table[mask][WORDS * slot + word] = (WORDS * lane + word) as u8;
                word += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    table
}
/// `avx2_compressstore_lut32_perm`
static SPLIT_8X32: [[u8; 8]; 256] = split_table::<8, 1, 8, 256>();
/// `avx2_compressstore_lut64_perm`
static SPLIT_4X64: [[u8; 8]; 16] = split_table::<4, 2, 8, 16>();
/// `avx2_compressstore_lut32_half_perm`, as a permutation of bytes.
static SPLIT_4X32: [[u8; 16]; 16] = split_table::<4, 4, 16, 16>();

/// A window into this table is a mask of the first few lanes.
static FIRST: [i32; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];

/// Implements [`Vector`] for a register of 256 bits. `$a` and `$b` are the operands
/// of the comparisons.
macro_rules! vector_256 {
    (
        $(#[$doc:meta])*
        $name:ident: $key:ty, $n:literal lanes, $network:literal registers, unroll $unroll:literal,
        $max_key:expr, $min_key:expr, |$k:ident| $next:expr, $splat:expr,
        |$a:ident, $b:ident| $min:expr, $max:expr, $ge:expr, $eq:expr,
        $lanes:ident
    ) => {
        $(#[$doc])*
        #[derive(Clone, Copy)]
        pub(super) struct $name;

        impl Vector for $name {
            type Key = $key;
            type Reg = __m256i;
            type Mask = __m256i;
            const LANES: usize = $n;
            const NETWORK: usize = $network;
            const UNROLL: usize = $unroll;
            const MAX: $key = $max_key;
            const MIN: $key = $min_key;

            #[inline(always)]
            fn next_above($k: $key) -> $key {
                $next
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
                unsafe { $splat }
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
            unsafe fn ge($a: __m256i, $b: __m256i) -> __m256i {
                unsafe { $ge }
            }
            #[inline(always)]
            unsafe fn eq($a: __m256i, $b: __m256i) -> __m256i {
                unsafe { $eq }
            }
            #[inline(always)]
            unsafe fn select(mask: __m256i, a: __m256i, b: __m256i) -> __m256i {
                unsafe { _mm256_blendv_epi8(b, a, mask) }
            }
            #[inline(always)]
            unsafe fn reduce_min(r: __m256i) -> $key {
                let mut keys = [Self::MAX; $n];
                unsafe { Self::store(keys.as_mut_ptr(), r) };
                keys.into_iter().fold(Self::MAX, |a, b| if b < a { b } else { a })
            }
            #[inline(always)]
            unsafe fn reduce_max(r: __m256i) -> $key {
                let mut keys = [Self::MIN; $n];
                unsafe { Self::store(keys.as_mut_ptr(), r) };
                keys.into_iter().fold(Self::MIN, |a, b| if a < b { b } else { a })
            }
            $lanes!();
        }
    };
}

/// Memory operations and swizzles of eight 32-bit lanes (`avx2_32bit_swizzle_ops`).
macro_rules! lanes_8x32 {
    () => {
        #[inline(always)]
        unsafe fn first(n: usize) -> __m256i {
            unsafe { _mm256_loadu_si256(FIRST.as_ptr().add(8 - n).cast()) }
        }
        #[inline(always)]
        unsafe fn load_masked(mask: __m256i, p: *const Self::Key) -> __m256i {
            unsafe {
                Self::select(
                    mask,
                    _mm256_maskload_epi32(p.cast(), mask),
                    Self::splat(Self::MAX),
                )
            }
        }
        #[inline(always)]
        unsafe fn store_masked(mask: __m256i, p: *mut Self::Key, r: __m256i) {
            unsafe { _mm256_maskstore_epi32(p.cast(), mask, r) }
        }
        #[inline(always)]
        unsafe fn is_full(mask: __m256i) -> bool {
            unsafe { _mm256_movemask_epi8(mask) == -1 }
        }
        /// `avx2_double_compressstore32`
        #[inline(always)]
        unsafe fn split_store(
            left: *mut Self::Key,
            right: *mut Self::Key,
            ge: __m256i,
            r: __m256i,
        ) -> usize {
            unsafe {
                let ge = _mm256_movemask_ps(_mm256_castsi256_ps(ge)) as usize;
                let index = _mm_loadl_epi64(SPLIT_8X32.as_ptr().add(ge).cast());
                let r = _mm256_permutevar8x32_epi32(r, _mm256_cvtepu8_epi32(index));
                Self::store(left, r);
                Self::store(right, r);
                ge.count_ones() as usize
            }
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
                    8 => _mm256_permutevar8x32_epi32(r, _mm256_set_epi32(0, 1, 2, 3, 4, 5, 6, 7)),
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
    };
}

/// Memory operations and swizzles of four 64-bit lanes (`avx2_64bit_swizzle_ops`).
macro_rules! lanes_4x64 {
    () => {
        #[inline(always)]
        unsafe fn first(n: usize) -> __m256i {
            unsafe { _mm256_loadu_si256(FIRST.as_ptr().add(8 - 2 * n).cast()) }
        }
        #[inline(always)]
        unsafe fn load_masked(mask: __m256i, p: *const Self::Key) -> __m256i {
            unsafe {
                Self::select(
                    mask,
                    _mm256_maskload_epi64(p.cast(), mask),
                    Self::splat(Self::MAX),
                )
            }
        }
        #[inline(always)]
        unsafe fn store_masked(mask: __m256i, p: *mut Self::Key, r: __m256i) {
            unsafe { _mm256_maskstore_epi64(p.cast(), mask, r) }
        }
        #[inline(always)]
        unsafe fn is_full(mask: __m256i) -> bool {
            unsafe { _mm256_movemask_epi8(mask) == -1 }
        }
        /// `avx2_double_compressstore64`
        #[inline(always)]
        unsafe fn split_store(
            left: *mut Self::Key,
            right: *mut Self::Key,
            ge: __m256i,
            r: __m256i,
        ) -> usize {
            unsafe {
                let ge = _mm256_movemask_pd(_mm256_castsi256_pd(ge)) as usize;
                let index = _mm_loadl_epi64(SPLIT_4X64.as_ptr().add(ge).cast());
                let r = _mm256_permutevar8x32_epi32(r, _mm256_cvtepu8_epi32(index));
                Self::store(left, r);
                Self::store(right, r);
                ge.count_ones() as usize
            }
        }
        #[inline(always)]
        unsafe fn swap<const N: usize>(r: __m256i) -> __m256i {
            unsafe {
                match N {
                    2 => _mm256_shuffle_epi32::<0b01_00_11_10>(r),
                    4 => _mm256_permute2x128_si256::<1>(r, r),
                    _ => unreachable!(),
                }
            }
        }
        #[inline(always)]
        unsafe fn reverse<const N: usize>(r: __m256i) -> __m256i {
            unsafe {
                match N {
                    2 => _mm256_shuffle_epi32::<0b01_00_11_10>(r),
                    4 => _mm256_permute4x64_epi64::<0b00_01_10_11>(r),
                    _ => unreachable!(),
                }
            }
        }
        #[inline(always)]
        unsafe fn blend<const N: usize>(low: __m256i, high: __m256i) -> __m256i {
            unsafe {
                match N {
                    2 => _mm256_blend_epi32::<0b1100_1100>(low, high),
                    4 => _mm256_blend_epi32::<0b1111_0000>(low, high),
                    _ => unreachable!(),
                }
            }
        }
    };
}

#[inline(always)]
unsafe fn cmpgt_epu64(a: __m256i, b: __m256i) -> __m256i {
    unsafe {
        let sign = _mm256_set1_epi64x(i64::MIN);
        _mm256_cmpgt_epi64(_mm256_xor_si256(a, sign), _mm256_xor_si256(b, sign))
    }
}

vector_256! {
    /// `avx2_vector<int32_t>`
    I32: i32, 8 lanes, 32 registers, unroll 4, i32::MAX, i32::MIN,
    |k| k.saturating_add(1), _mm256_set1_epi32(k),
    |a, b| _mm256_min_epi32(a, b), _mm256_max_epi32(a, b),
    _mm256_cmpeq_epi32(_mm256_max_epi32(a, b), a), _mm256_cmpeq_epi32(a, b),
    lanes_8x32
}
vector_256! {
    /// `avx2_vector<uint32_t>`
    U32: u32, 8 lanes, 32 registers, unroll 4, u32::MAX, u32::MIN,
    |k| k.saturating_add(1), _mm256_set1_epi32(k as i32),
    |a, b| _mm256_min_epu32(a, b), _mm256_max_epu32(a, b),
    _mm256_cmpeq_epi32(_mm256_max_epu32(a, b), a), _mm256_cmpeq_epi32(a, b),
    lanes_8x32
}
vector_256! {
    /// `avx2_vector<float>`
    F32: f32, 8 lanes, 32 registers, unroll 4, f32::INFINITY, f32::NEG_INFINITY,
    |k| k.next_up(), _mm256_set1_epi32(k.to_bits() as i32),
    |a, b| _mm256_castps_si256(_mm256_min_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b))),
    _mm256_castps_si256(_mm256_max_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b))),
    _mm256_castps_si256(
        _mm256_cmp_ps::<_CMP_GE_OQ>(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b))
    ),
    _mm256_castps_si256(
        _mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b))
    ),
    lanes_8x32
}
vector_256! {
    /// `avx2_vector<int64_t>`
    I64: i64, 4 lanes, 16 registers, unroll 8, i64::MAX, i64::MIN,
    |k| k.saturating_add(1), _mm256_set1_epi64x(k),
    |a, b| Self::select(_mm256_cmpgt_epi64(a, b), b, a),
    Self::select(_mm256_cmpgt_epi64(a, b), a, b),
    _mm256_xor_si256(_mm256_cmpgt_epi64(b, a), _mm256_set1_epi64x(-1)),
    _mm256_cmpeq_epi64(a, b),
    lanes_4x64
}
vector_256! {
    /// `avx2_vector<uint64_t>`
    U64: u64, 4 lanes, 16 registers, unroll 8, u64::MAX, u64::MIN,
    |k| k.saturating_add(1), _mm256_set1_epi64x(k as i64),
    |a, b| Self::select(cmpgt_epu64(a, b), b, a), Self::select(cmpgt_epu64(a, b), a, b),
    _mm256_xor_si256(cmpgt_epu64(b, a), _mm256_set1_epi64x(-1)), _mm256_cmpeq_epi64(a, b),
    lanes_4x64
}
vector_256! {
    /// `avx2_vector<double>`
    F64: f64, 4 lanes, 16 registers, unroll 8, f64::INFINITY, f64::NEG_INFINITY,
    |k| k.next_up(), _mm256_set1_epi64x(k.to_bits() as i64),
    |a, b| _mm256_castpd_si256(_mm256_min_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b))),
    _mm256_castpd_si256(_mm256_max_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b))),
    _mm256_castpd_si256(
        _mm256_cmp_pd::<_CMP_GE_OQ>(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b))
    ),
    _mm256_castpd_si256(
        _mm256_cmp_pd::<_CMP_EQ_OQ>(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b))
    ),
    lanes_4x64
}

/// Loads four keys through indices.
macro_rules! gather_4 {
    ($keys:ident, $index:ident, $set:ident($int:ty)) => {{
        let key = |i: usize| {
            $keys
                .cast::<$int>()
                .add(*$index.add(i) as usize)
                .read_unaligned()
        };
        $set(key(3), key(2), key(1), key(0))
    }};
}

macro_rules! key_vector_64 {
    ($($name:ident)*) => {$(
        impl KeyVector for $name {
            type Index = U64;
            #[inline(always)]
            unsafe fn index_mask(mask: __m256i) -> __m256i {
                mask
            }
            #[inline(always)]
            unsafe fn gather(keys: *const Self::Key, index: *const u64) -> __m256i {
                unsafe { gather_4!(keys, index, _mm256_set_epi64x(i64)) }
            }
            #[inline(always)]
            unsafe fn gather_masked(
                mask: __m256i,
                keys: *const Self::Key,
                index: __m256i,
            ) -> __m256i {
                unsafe {
                    let fill = Self::splat(Self::MAX);
                    _mm256_mask_i64gather_epi64::<8>(fill, keys.cast(), index, mask)
                }
            }
        }
    )*};
}

key_vector_64!(I64 U64 F64);

/// Implements [`Vector`] and [`KeyVector`] for four 32-bit keys, which pair up with
/// a full register of indices.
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
            type Reg = __m128i;
            type Mask = __m128i;
            const LANES: usize = 4;
            const NETWORK: usize = 0;
            const UNROLL: usize = 1;
            const MAX: $key = $max_key;
            const MIN: $key = $min_key;

            #[inline(always)]
            fn next_above(_: $key) -> $key {
                unreachable!("only used to sort values")
            }
            #[inline(always)]
            unsafe fn load(p: *const $key) -> __m128i {
                unsafe { _mm_loadu_si128(p.cast()) }
            }
            #[inline(always)]
            unsafe fn store(p: *mut $key, r: __m128i) {
                unsafe { _mm_storeu_si128(p.cast(), r) }
            }
            #[inline(always)]
            unsafe fn splat($k: $key) -> __m128i {
                unsafe { _mm_set1_epi32($bits) }
            }
            #[inline(always)]
            unsafe fn first(n: usize) -> __m128i {
                unsafe { _mm_loadu_si128(FIRST.as_ptr().add(8 - n).cast()) }
            }
            #[inline(always)]
            unsafe fn load_masked(mask: __m128i, p: *const $key) -> __m128i {
                unsafe {
                    Self::select(mask, _mm_maskload_epi32(p.cast(), mask), Self::splat(Self::MAX))
                }
            }
            #[inline(always)]
            unsafe fn store_masked(mask: __m128i, p: *mut $key, r: __m128i) {
                unsafe { _mm_maskstore_epi32(p.cast(), mask, r) }
            }
            #[inline(always)]
            unsafe fn min($a: __m128i, $b: __m128i) -> __m128i {
                unsafe { $min }
            }
            #[inline(always)]
            unsafe fn max($a: __m128i, $b: __m128i) -> __m128i {
                unsafe { $max }
            }
            #[inline(always)]
            unsafe fn ge($a: __m128i, $b: __m128i) -> __m128i {
                unsafe { $ge }
            }
            #[inline(always)]
            unsafe fn eq($a: __m128i, $b: __m128i) -> __m128i {
                unsafe { $eq }
            }
            #[inline(always)]
            unsafe fn is_full(mask: __m128i) -> bool {
                unsafe { _mm_movemask_epi8(mask) == 0xffff }
            }
            #[inline(always)]
            unsafe fn select(mask: __m128i, a: __m128i, b: __m128i) -> __m128i {
                unsafe { _mm_blendv_epi8(b, a, mask) }
            }
            #[inline(always)]
            unsafe fn reduce_min(r: __m128i) -> $key {
                let mut keys = [Self::MAX; 4];
                unsafe { Self::store(keys.as_mut_ptr(), r) };
                keys.into_iter().fold(Self::MAX, |a, b| if b < a { b } else { a })
            }
            #[inline(always)]
            unsafe fn reduce_max(r: __m128i) -> $key {
                let mut keys = [Self::MIN; 4];
                unsafe { Self::store(keys.as_mut_ptr(), r) };
                keys.into_iter().fold(Self::MIN, |a, b| if a < b { b } else { a })
            }
            /// `avx2_double_compressstore32_half`
            #[inline(always)]
            unsafe fn split_store(
                left: *mut $key,
                right: *mut $key,
                ge: __m128i,
                r: __m128i,
            ) -> usize {
                unsafe {
                    let ge = _mm_movemask_ps(_mm_castsi128_ps(ge)) as usize;
                    let index = _mm_loadu_si128(SPLIT_4X32.as_ptr().add(ge).cast());
                    let r = _mm_shuffle_epi8(r, index);
                    Self::store(left, r);
                    Self::store(right, r);
                    ge.count_ones() as usize
                }
            }
            #[inline(always)]
            unsafe fn swap<const N: usize>(r: __m128i) -> __m128i {
                unsafe {
                    match N {
                        2 => _mm_shuffle_epi32::<0b10_11_00_01>(r),
                        4 => _mm_shuffle_epi32::<0b01_00_11_10>(r),
                        _ => unreachable!(),
                    }
                }
            }
            #[inline(always)]
            unsafe fn reverse<const N: usize>(r: __m128i) -> __m128i {
                unsafe {
                    match N {
                        2 => _mm_shuffle_epi32::<0b10_11_00_01>(r),
                        4 => _mm_shuffle_epi32::<0b00_01_10_11>(r),
                        _ => unreachable!(),
                    }
                }
            }
            #[inline(always)]
            unsafe fn blend<const N: usize>(low: __m128i, high: __m128i) -> __m128i {
                unsafe {
                    match N {
                        2 => _mm_blend_epi32::<0b1010>(low, high),
                        4 => _mm_blend_epi32::<0b1100>(low, high),
                        _ => unreachable!(),
                    }
                }
            }
        }

        impl KeyVector for $name {
            type Index = U64;
            #[inline(always)]
            unsafe fn index_mask(mask: __m128i) -> __m256i {
                unsafe { _mm256_cvtepi32_epi64(mask) }
            }
            #[inline(always)]
            unsafe fn gather(keys: *const $key, index: *const u64) -> __m128i {
                unsafe { gather_4!(keys, index, _mm_set_epi32(i32)) }
            }
            #[inline(always)]
            unsafe fn gather_masked(mask: __m128i, keys: *const $key, index: __m256i) -> __m128i {
                unsafe {
                    let fill = Self::splat(Self::MAX);
                    _mm256_mask_i64gather_epi32::<4>(fill, keys.cast(), index, mask)
                }
            }
        }
    };
}

half_register! {
    /// `avx2_half_vector<int32_t>`
    I32x4: i32, i32::MAX, i32::MIN,
    |k| k,
    |a, b| _mm_min_epi32(a, b), _mm_max_epi32(a, b),
    _mm_cmpeq_epi32(_mm_max_epi32(a, b), a), _mm_cmpeq_epi32(a, b)
}
half_register! {
    /// `avx2_half_vector<uint32_t>`
    U32x4: u32, u32::MAX, u32::MIN,
    |k| k as i32,
    |a, b| _mm_min_epu32(a, b), _mm_max_epu32(a, b),
    _mm_cmpeq_epi32(_mm_max_epu32(a, b), a), _mm_cmpeq_epi32(a, b)
}
half_register! {
    /// `avx2_half_vector<float>`
    F32x4: f32, f32::INFINITY, f32::NEG_INFINITY,
    |k| k.to_bits() as i32,
    |a, b| _mm_castps_si128(_mm_min_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b))),
    _mm_castps_si128(_mm_max_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b))),
    _mm_castps_si128(_mm_cmp_ps::<_CMP_GE_OQ>(_mm_castsi128_ps(a), _mm_castsi128_ps(b))),
    _mm_castps_si128(_mm_cmp_ps::<_CMP_EQ_OQ>(_mm_castsi128_ps(a), _mm_castsi128_ps(b)))
}

/// The drivers compiled for `X86_V3`.
pub(super) mod v3 {
    value_drivers!("avx2,fma,f16c,bmi1,bmi2,lzcnt,movbe,popcnt");
    index_drivers!("avx2,fma,f16c,bmi1,bmi2,lzcnt,movbe,popcnt");
}

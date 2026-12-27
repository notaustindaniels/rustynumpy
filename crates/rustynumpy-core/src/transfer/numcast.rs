//! Conversions between numeric elements, with the results a C cast gives.
//!
//! C leaves the conversion of floating point numbers to integers that cannot hold
//! them undefined, but programs do see what the hardware produces. On x86-64 that is
//! the "integer indefinite" value `0x80…0`, truncated for narrower targets; elsewhere
//! conversions saturate, as Rust's `as` does.
//!
//! Ported from the `_CONVERT_FN` definitions in
//! `multiarray/lowlevel_strided_loops.c.src`.

use crate::dtype::TypeNum;
use crate::element::Element;
#[cfg(target_arch = "x86_64")]
use rnp_math::simd;
use rnp_math::{c64, c128, f16};
use std::hint::black_box;

/// The elements of a bool array, which may be any byte: all but zero are true.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct Bool(pub u8);

// SAFETY: a byte, like NumPy's bool.
unsafe impl Element for Bool {
    const TYPE: TypeNum = TypeNum::Bool;
}

/// Long double narrows to half through a C float, even when it aliases double.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(super) struct LongDouble(pub(super) rnp_math::LongDouble);

// SAFETY: this is how the engine stores longdoubles.
unsafe impl Element for LongDouble {
    const TYPE: TypeNum = TypeNum::LongDouble;
}

impl CastTo<f16> for LongDouble {
    #[inline(always)]
    fn cast_to(self) -> f16 {
        f16::from_f32(rnp_math::Float::to_f32(self.0))
    }
}

/// A clongdouble, like [`LongDouble`].
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(super) struct CLongDouble(pub(super) rnp_math::CLongDouble);

// SAFETY: this is how the engine stores clongdoubles.
unsafe impl Element for CLongDouble {
    const TYPE: TypeNum = TypeNum::CLongDouble;
}

impl CastTo<f16> for CLongDouble {
    #[inline(always)]
    fn cast_to(self) -> f16 {
        LongDouble(self.0.re).cast_to()
    }
}

/// A complex number in a loop for unaligned data. Compilers do not vectorise these, which
/// makes a difference to numbers that are out of range and to signalling NaNs.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(super) struct Unaligned<Z>(Z);

macro_rules! unaligned {
    ($($complex:ty: $type:ident, $real:ty, $bits:ty;)*) => {$(
        // SAFETY: like the complex number.
        unsafe impl Element for Unaligned<$complex> {
            const TYPE: TypeNum = TypeNum::$type;
        }

        impl CastTo<u32> for Unaligned<$complex> {
            #[inline(always)]
            fn cast_to(self) -> u32 {
                self.0.re.cast_to()
            }
        }

        impl CastTo<Bool> for Unaligned<$complex> {
            /// Compares the imaginary part only if the real part is zero. Rust's compiler does
            /// not care about the invalid flag and would always compare both.
            #[inline(always)]
            fn cast_to(self) -> Bool {
                let re = self.0.re != 0.0;
                let mask = <$bits>::from(re).wrapping_sub(1);
                let im = black_box(<$real>::from_bits(self.0.im.to_bits() & mask));
                Bool((re || im != 0.0) as u8)
            }
        }
    )*};
}
unaligned! {
    c64: CFloat, f32, u32;
    c128: CDouble, f64, u64;
}

/// Conversion to elements of type `D` like by a C cast.
pub trait CastTo<D>: Copy {
    fn cast_to(self) -> D;

    /// Converts `n` adjacent elements, which need not be aligned.
    ///
    /// # Safety
    /// The elements must be readable and writable. They must not overlap, unless both types
    /// have the same size and `dst` does not start after `src`.
    #[inline(always)]
    unsafe fn cast_adjacent(src: *const Self, dst: *mut D, n: usize) {
        for i in 0..n {
            // SAFETY: guaranteed by the caller.
            unsafe {
                dst.add(i)
                    .write_unaligned(src.add(i).read_unaligned().cast_to())
            };
        }
    }
}

/// [`CastTo::cast_adjacent`] with the best instructions that this CPU has.
///
/// # Safety
/// The same as there.
#[inline]
pub(super) unsafe fn cast_adjacent<S: CastTo<D>, D>(src: *const S, dst: *mut D, n: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn with_avx2<S: CastTo<D>, D>(src: *const S, dst: *mut D, n: usize) {
            // SAFETY: forwarded.
            unsafe { S::cast_adjacent(src, dst, n) }
        }
        if n >= 16 && simd::level() >= simd::Level::X86V3 {
            // SAFETY: that level includes AVX2; the rest is up to the caller.
            return unsafe { with_avx2(src, dst, n) };
        }
    }
    // SAFETY: forwarded.
    unsafe { S::cast_adjacent(src, dst, n) }
}

/// Converts through another type, a block at a time, if there are fast loops for
/// both steps.
///
/// # Safety
/// As for [`CastTo::cast_adjacent`].
#[inline(always)]
unsafe fn cast_through<S: CastTo<M>, M: CastTo<D> + Default, D>(
    src: *const S,
    dst: *mut D,
    n: usize,
) {
    const BLOCK: usize = 64;
    let mut block = [M::default(); BLOCK];
    let mut done = 0;
    while done < n {
        let count = BLOCK.min(n - done);
        // SAFETY: both parts of the run are valid, and `block` has room for them.
        unsafe {
            S::cast_adjacent(src.add(done), block.as_mut_ptr(), count);
            M::cast_adjacent(block.as_ptr(), dst.add(done), count);
        }
        done += count;
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use rnp_math::{c64, c128};
    use std::arch::x86_64::*;

    // SAFETY of the functions below: SSE2 is part of x86-64.

    #[inline(always)]
    pub fn f64_to_i32(x: f64) -> i32 {
        unsafe { _mm_cvttsd_si32(_mm_set_sd(x)) }
    }

    #[inline(always)]
    pub fn f64_to_i64(x: f64) -> i64 {
        unsafe { _mm_cvttsd_si64(_mm_set_sd(x)) }
    }

    #[inline(always)]
    pub fn f32_to_i32(x: f32) -> i32 {
        unsafe { _mm_cvttss_si32(_mm_set_ss(x)) }
    }

    #[inline(always)]
    pub fn f32_to_i64(x: f32) -> i64 {
        unsafe { _mm_cvttss_si64(_mm_set_ss(x)) }
    }

    const TWO_63: f64 = 9_223_372_036_854_775_808.0;

    /// What compilers emit without AVX-512: the signed conversion, shifted down for
    /// the upper half.
    #[inline(always)]
    pub fn f64_to_u64(x: f64) -> u64 {
        if x >= TWO_63 {
            (f64_to_i64(x - TWO_63) as u64) ^ (1 << 63)
        } else {
            f64_to_i64(x) as u64
        }
    }

    #[inline(always)]
    pub fn f32_to_u64(x: f32) -> u64 {
        const LIMIT: f32 = TWO_63 as f32;
        if x >= LIMIT {
            (f32_to_i64(x - LIMIT) as u64) ^ (1 << 63)
        } else {
            f32_to_i64(x) as u64
        }
    }

    /// Loads the real parts of four numbers and rounds them toward zero.
    pub trait LoadTruncated: Copy {
        /// # Safety
        /// Four elements must be readable.
        unsafe fn load_truncated(src: *const Self) -> __m128i;
    }

    /// Integers that get the low bits of a conversion to 32 bits.
    pub trait StoreLow: Copy {
        /// How many of them fill a vector.
        const COUNT: usize = 16 / size_of::<Self>();

        /// Stores [`COUNT`](Self::COUNT) integers. `load` gives the `i`-th four of them.
        ///
        /// # Safety
        /// The integers must be writable.
        unsafe fn store_low(dst: *mut Self, load: impl Fn(usize) -> __m128i);
    }

    impl StoreLow for i32 {
        #[inline(always)]
        unsafe fn store_low(dst: *mut i32, load: impl Fn(usize) -> __m128i) {
            // SAFETY: guaranteed by the caller.
            unsafe { _mm_storeu_si128(dst.cast(), load(0)) }
        }
    }

    macro_rules! store_low {
        ($($int:ty: $pack:ident;)*) => {$(
            impl StoreLow for $int {
                #[inline(always)]
                unsafe fn store_low(dst: *mut $int, load: impl Fn(usize) -> __m128i) {
                    // SAFETY: guaranteed by the caller.
                    unsafe { _mm_storeu_si128(dst.cast(), $pack(load)) }
                }
            }
        )*};
    }
    store_low! {
        i16: pack_halves;
        u16: pack_halves;
        i8: pack_bytes;
        u8: pack_bytes;
    }

    /// The low halves of two groups of integers.
    #[inline(always)]
    fn pack_halves(load: impl Fn(usize) -> __m128i) -> __m128i {
        // SAFETY: SSE2 is part of x86-64.
        unsafe {
            // Extends the sign of the low half, so that nothing saturates.
            let low = |i| _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(load(i)));
            _mm_packs_epi32(low(0), low(1))
        }
    }

    /// The low bytes of four groups of integers.
    #[inline(always)]
    fn pack_bytes(load: impl Fn(usize) -> __m128i) -> __m128i {
        // SAFETY: SSE2 is part of x86-64.
        unsafe {
            let low = |i| _mm_and_si128(load(i), _mm_set1_epi32(0xff));
            _mm_packus_epi16(
                _mm_packs_epi32(low(0), low(1)),
                _mm_packs_epi32(low(2), low(3)),
            )
        }
    }

    /// Like [`LoadTruncated`], but for unsigned integers.
    pub trait LoadTruncatedUnsigned: Copy {
        /// # Safety
        /// Four elements must be readable.
        unsafe fn load_truncated(src: *const Self) -> __m128i;

        /// How many groups of a run NumPy converts like this. For the real parts of complex
        /// numbers, compilers leave the last elements out, which are followed by a gap.
        fn groups(n: usize) -> usize;
    }

    impl LoadTruncated for f32 {
        #[inline(always)]
        unsafe fn load_truncated(src: *const f32) -> __m128i {
            // SAFETY: guaranteed by the caller.
            unsafe { _mm_cvttps_epi32(_mm_loadu_ps(src)) }
        }
    }

    impl LoadTruncated for f64 {
        #[inline(always)]
        unsafe fn load_truncated(src: *const f64) -> __m128i {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let low = _mm_cvttpd_epi32(_mm_loadu_pd(src));
                let high = _mm_cvttpd_epi32(_mm_loadu_pd(src.add(2)));
                _mm_unpacklo_epi64(low, high)
            }
        }
    }

    impl LoadTruncated for c64 {
        #[inline(always)]
        unsafe fn load_truncated(src: *const c64) -> __m128i {
            // SAFETY: guaranteed by the caller.
            unsafe { _mm_cvttps_epi32(load_real_f32(src)) }
        }
    }

    impl LoadTruncated for c128 {
        #[inline(always)]
        unsafe fn load_truncated(src: *const c128) -> __m128i {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let (low, high) = load_real_f64(src);
                _mm_unpacklo_epi64(_mm_cvttpd_epi32(low), _mm_cvttpd_epi32(high))
            }
        }
    }

    /// # Safety
    /// Four elements must be readable.
    #[inline(always)]
    unsafe fn load_real_f32(src: *const c64) -> __m128 {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let (low, high) = (_mm_loadu_ps(src.cast()), _mm_loadu_ps(src.add(2).cast()));
            _mm_shuffle_ps::<0b10_00_10_00>(low, high)
        }
    }

    /// # Safety
    /// Four elements must be readable.
    #[inline(always)]
    unsafe fn load_real_f64(src: *const c128) -> (__m128d, __m128d) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let load = |i| _mm_loadu_pd(src.add(i).cast());
            (
                _mm_unpacklo_pd(load(0), load(1)),
                _mm_unpacklo_pd(load(2), load(3)),
            )
        }
    }

    #[inline(always)]
    fn truncate_f32(x: __m128) -> __m128i {
        // SAFETY: SSE2 is part of x86-64.
        unsafe {
            let limit = _mm_set1_ps(2_147_483_648.0);
            let is_large = _mm_cmple_ps(limit, x);
            let reduced = _mm_sub_ps(x, _mm_and_ps(is_large, limit));
            let high_bit = _mm_slli_epi32::<31>(_mm_castps_si128(is_large));
            _mm_xor_si128(_mm_cvttps_epi32(reduced), high_bit)
        }
    }

    #[inline(always)]
    fn truncate_f64(low: __m128d, high: __m128d) -> __m128i {
        // SAFETY: SSE2 is part of x86-64.
        unsafe {
            let limit = _mm_set1_pd(2_147_483_648.0);
            let half = |x: __m128d| {
                let is_large = _mm_cmple_pd(limit, x);
                let reduced = _mm_cvttpd_epi32(_mm_sub_pd(x, _mm_and_pd(is_large, limit)));
                let mask = _mm_shuffle_epi32::<0b1000>(_mm_castpd_si128(is_large));
                _mm_xor_si128(reduced, _mm_slli_epi32::<31>(mask))
            };
            _mm_unpacklo_epi64(half(low), half(high))
        }
    }

    impl LoadTruncatedUnsigned for f32 {
        #[inline(always)]
        unsafe fn load_truncated(src: *const f32) -> __m128i {
            // SAFETY: guaranteed by the caller.
            truncate_f32(unsafe { _mm_loadu_ps(src) })
        }

        fn groups(n: usize) -> usize {
            n / 4
        }
    }

    impl LoadTruncatedUnsigned for f64 {
        #[inline(always)]
        unsafe fn load_truncated(src: *const f64) -> __m128i {
            // SAFETY: guaranteed by the caller.
            unsafe { truncate_f64(_mm_loadu_pd(src), _mm_loadu_pd(src.add(2))) }
        }

        fn groups(n: usize) -> usize {
            n / 4
        }
    }

    impl LoadTruncatedUnsigned for c64 {
        #[inline(always)]
        unsafe fn load_truncated(src: *const c64) -> __m128i {
            // SAFETY: guaranteed by the caller.
            truncate_f32(unsafe { load_real_f32(src) })
        }

        fn groups(n: usize) -> usize {
            n.saturating_sub(1) / 4
        }
    }

    impl LoadTruncatedUnsigned for c128 {
        #[inline(always)]
        unsafe fn load_truncated(src: *const c128) -> __m128i {
            // SAFETY: guaranteed by the caller.
            let (low, high) = unsafe { load_real_f64(src) };
            truncate_f64(low, high)
        }

        fn groups(n: usize) -> usize {
            if n > 5 { (n - 1) / 4 } else { 0 }
        }
    }

    /// Conversions to signed integers of 32 bits, of which smaller ones get the low bits.
    ///
    /// # Safety
    /// See [`super::CastTo::cast_adjacent`].
    #[inline(always)]
    pub unsafe fn to_low_bits<S, D>(src: *const S, dst: *mut D, n: usize)
    where
        S: LoadTruncated + super::CastTo<D>,
        D: StoreLow,
    {
        let groups = n / D::COUNT;
        // SAFETY: there are no more than `n` elements in the groups.
        unsafe {
            for i in 0..groups {
                let src = src.add(i * D::COUNT);
                D::store_low(dst.add(i * D::COUNT), |j| S::load_truncated(src.add(4 * j)));
            }
            for i in groups * D::COUNT..n {
                dst.add(i)
                    .write_unaligned(src.add(i).read_unaligned().cast_to());
            }
        }
    }

    /// The vector instructions give other results for what is out of range than those
    /// for single elements. NumPy uses the former for groups of four elements, too.
    ///
    /// # Safety
    /// See [`super::CastTo::cast_adjacent`].
    #[inline(always)]
    pub unsafe fn to_u32<S: LoadTruncatedUnsigned + super::CastTo<u32>>(
        src: *const S,
        dst: *mut u32,
        n: usize,
    ) {
        let groups = S::groups(n);
        // SAFETY: there are no more than `n` elements in the groups.
        unsafe {
            for i in 0..groups {
                _mm_storeu_si128(dst.add(4 * i).cast(), S::load_truncated(src.add(4 * i)));
            }
            for i in 4 * groups..n {
                dst.add(i)
                    .write_unaligned(src.add(i).read_unaligned().cast_to());
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
use x86::{f32_to_i32, f32_to_i64, f32_to_u64, f64_to_i32, f64_to_i64, f64_to_u64};

#[cfg(not(target_arch = "x86_64"))]
mod portable {
    macro_rules! saturating {
        ($($name:ident: $from:ty => $to:ty,)*) => {$(
            #[inline(always)]
            pub fn $name(x: $from) -> $to {
                x as $to
            }
        )*};
    }
    saturating! {
        f32_to_i32: f32 => i32,
        f32_to_i64: f32 => i64,
        f32_to_u64: f32 => u64,
        f64_to_i32: f64 => i32,
        f64_to_i64: f64 => i64,
        f64_to_u64: f64 => u64,
    }
}

#[cfg(not(target_arch = "x86_64"))]
use portable::{f32_to_i32, f32_to_i64, f32_to_u64, f64_to_i32, f64_to_i64, f64_to_u64};

macro_rules! cast {
    ($($s:ty => $d:ty : |$x:ident| $body:expr $(, adjacent $adjacent:expr)?;)*) => {$(
        impl CastTo<$d> for $s {
            #[inline(always)]
            fn cast_to(self) -> $d {
                let $x = self;
                $body
            }

            $(#[inline(always)]
            unsafe fn cast_adjacent(src: *const $s, dst: *mut $d, n: usize) {
                // SAFETY: forwarded.
                unsafe { $adjacent(src, dst, n) }
            })?
        }
    )*};
}

/// Converts large unsigned integers one by one. That is faster than the code with vectors that
/// compilers emit for CPUs that have no instruction for this.
///
/// # Safety
/// As for [`CastTo::cast_adjacent`].
#[inline(never)]
unsafe fn cast_large<D>(src: *const u64, dst: *mut D, n: usize)
where
    u64: CastTo<D>,
{
    for i in 0..n {
        // SAFETY: guaranteed by the caller.
        unsafe {
            dst.add(i)
                .write_unaligned(src.add(i).read_unaligned().cast_to())
        };
    }
}

/// Integers to everything, given the integer types.
macro_rules! from_int {
    ($($s:ty)*) => {$(
        cast! {
            $s => Bool: |x| Bool((x != 0) as u8);
            $s => i8: |x| x as i8;
            $s => u8: |x| x as u8;
            $s => i16: |x| x as i16;
            $s => u16: |x| x as u16;
            $s => i32: |x| x as i32;
            $s => u32: |x| x as u32;
            $s => i64: |x| x as i64;
            $s => u64: |x| x as u64;
            // Through single precision, as NumPy does.
            $s => f16: |x| f16::from_f32(x as f32), adjacent cast_through::<$s, f32, f16>;
            $s => f64: |x| x as f64;
            $s => c128: |x| c128 { re: x as f64, im: 0.0 };
        }
    )*};
}
from_int!(i8 u8 i16 u16 i32 u32 i64 u64);

macro_rules! to_single {
    ($($s:ty)*) => {$(
        cast! {
            $s => f32: |x| x as f32;
            $s => c64: |x| c64 { re: x as f32, im: 0.0 };
        }
    )*};
}
to_single!(i8 u8 i16 u16 i32 u32 i64);

cast! {
    u64 => f32: |x| x as f32, adjacent cast_large;
    u64 => c64: |x| c64 { re: x as f32, im: 0.0 }, adjacent cast_large;
}

cast! {
    Bool => Bool: |x| Bool((x.0 != 0) as u8);
    Bool => i8: |x| (x.0 != 0) as i8;
    Bool => u8: |x| (x.0 != 0) as u8;
    Bool => i16: |x| (x.0 != 0) as i16;
    Bool => u16: |x| (x.0 != 0) as u16;
    Bool => i32: |x| (x.0 != 0) as i32;
    Bool => u32: |x| (x.0 != 0) as u32;
    Bool => i64: |x| (x.0 != 0) as i64;
    Bool => u64: |x| (x.0 != 0) as u64;
    Bool => f16: |x| f16::from_bits(if x.0 != 0 { 0x3c00 } else { 0 });
    Bool => f32: |x| (x.0 != 0) as u8 as f32;
    Bool => f64: |x| (x.0 != 0) as u8 as f64;
    Bool => c64: |x| c64 { re: x.cast_to(), im: 0.0 };
    Bool => c128: |x| c128 { re: x.cast_to(), im: 0.0 };

    f64 => Bool: |x| Bool((x != 0.0) as u8);
    f64 => i64: |x| f64_to_i64(x);
    f64 => u64: |x| f64_to_u64(x);
    f64 => f16: |x| f16::from_f64(x);
    f64 => f32: |x| x as f32;
    f64 => f64: |x| x;
    f64 => c64: |x| c64 { re: x as f32, im: 0.0 };
    f64 => c128: |x| c128 { re: x, im: 0.0 };

    f32 => Bool: |x| Bool((x != 0.0) as u8);
    f32 => i64: |x| f32_to_i64(x);
    f32 => u64: |x| f32_to_u64(x);
    f32 => f16: |x| f16::from_f32(x), adjacent super::half::from_f32;
    f32 => f32: |x| x;
    f32 => f64: |x| x as f64;
    f32 => c64: |x| c64 { re: x, im: 0.0 };
    f32 => c128: |x| c128 { re: x as f64, im: 0.0 };

    f16 => Bool: |x| Bool((x.to_bits() & 0x7fff != 0) as u8);
    f16 => i8: |x| x.to_f32().cast_to(), adjacent cast_through::<f16, f32, i8>;
    f16 => u8: |x| x.to_f32().cast_to(), adjacent cast_through::<f16, f32, u8>;
    f16 => i16: |x| x.to_f32().cast_to(), adjacent cast_through::<f16, f32, i16>;
    f16 => u16: |x| x.to_f32().cast_to(), adjacent cast_through::<f16, f32, u16>;
    f16 => i32: |x| x.to_f32().cast_to(), adjacent cast_through::<f16, f32, i32>;
    f16 => u32: |x| x.to_f32().cast_to();
    f16 => i64: |x| x.to_f32().cast_to(), adjacent cast_through::<f16, f32, i64>;
    f16 => u64: |x| x.to_f32().cast_to(), adjacent cast_through::<f16, f32, u64>;
    f16 => f16: |x| x;
    f16 => f32: |x| x.to_f32(), adjacent super::half::to_f32;
    f16 => f64: |x| x.to_f64(), adjacent super::half::to_f64;
    f16 => c64: |x| c64 { re: x.to_f32(), im: 0.0 };
    f16 => c128: |x| c128 { re: x.to_f64(), im: 0.0 };

    c64 => Bool: |x| Bool((x.re != 0.0 || x.im != 0.0) as u8);
    c64 => c64: |x| x;
    c64 => c128: |x| c128 { re: x.re as f64, im: x.im as f64 };
    c128 => Bool: |x| Bool((x.re != 0.0 || x.im != 0.0) as u8);
    c128 => c64: |x| c64 { re: x.re as f32, im: x.im as f32 };
    c128 => c128: |x| x;
}

#[cfg(target_arch = "x86_64")]
macro_rules! to_small_int {
    ($($d:ty)*) => {$(
        cast! {
            f64 => $d: |x| f64_to_i32(x) as $d, adjacent x86::to_low_bits;
            f32 => $d: |x| f32_to_i32(x) as $d, adjacent x86::to_low_bits;
            c64 => $d: |x| x.re.cast_to(), adjacent x86::to_low_bits;
            c128 => $d: |x| x.re.cast_to(), adjacent x86::to_low_bits;
        }
    )*};
}

#[cfg(target_arch = "x86_64")]
cast! {
    // Through 64 bits, which keeps more of what is out of range.
    f64 => u32: |x| f64_to_i64(x) as u32, adjacent x86::to_u32;
    f32 => u32: |x| f32_to_i64(x) as u32, adjacent x86::to_u32;
    c64 => u32: |x| x.re.cast_to(), adjacent x86::to_u32;
    c128 => u32: |x| x.re.cast_to(), adjacent x86::to_u32;
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! to_small_int {
    ($($d:ty)*) => {$(
        cast! {
            f64 => $d: |x| f64_to_i32(x) as $d;
            f32 => $d: |x| f32_to_i32(x) as $d;
            c64 => $d: |x| x.re.cast_to();
            c128 => $d: |x| x.re.cast_to();
        }
    )*};
}

#[cfg(not(target_arch = "x86_64"))]
cast! {
    f64 => u32: |x| x as u32;
    f32 => u32: |x| x as u32;
    c64 => u32: |x| x.re.cast_to();
    c128 => u32: |x| x.re.cast_to();
}

to_small_int!(i8 u8 i16 u16 i32);

/// The imaginary part is dropped; callers warn about that.
macro_rules! real_part {
    ($($s:ty => $($d:ty)*;)*) => {$(
        $(impl CastTo<$d> for $s {
            #[inline(always)]
            fn cast_to(self) -> $d {
                self.re.cast_to()
            }
        })*
    )*};
}
real_part! {
    c64 => i64 u64 f16 f32 f64;
    c128 => i64 u64 f16 f32 f64;
}

rnp_math::extended_only! {
    mod extended;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_to_integers_like_c() {
        let i: i8 = 300.7f64.cast_to();
        assert_eq!(i, 44);
        let i: i64 = (-1.9f64).cast_to();
        assert_eq!(i, -1);
        let u: u64 = 1.5e19f64.cast_to();
        assert_eq!(u, 15_000_000_000_000_000_000);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn out_of_range() {
        let i: i32 = f64::NAN.cast_to();
        assert_eq!(i, i32::MIN);
        let u: u8 = 1e20f64.cast_to();
        assert_eq!(u, 0);
        let u: u64 = (-1.0f64).cast_to();
        assert_eq!(u, u64::MAX);
        // np.full(5, x).astype("u4")
        for (x, group, single) in [
            (-3e9, 2147483648, 1294967296),
            (5e9, 0, 705032704),
            (-1.0, 4294967295, 4294967295),
            (3e9, 3000000000, 3000000000),
            (f64::NAN, 2147483648, 0),
            (f64::INFINITY, 0, 0),
        ] {
            let mut out = [0u32; 5];
            // SAFETY: both arrays have five elements.
            unsafe { f64::cast_adjacent([x; 5].as_ptr(), out.as_mut_ptr(), 5) };
            assert_eq!(out, [group, group, group, group, single], "{x}");
            // SAFETY: as above.
            unsafe { f32::cast_adjacent([x as f32; 5].as_ptr(), out.as_mut_ptr(), 5) };
            assert_eq!(out, [group, group, group, group, single], "{x}");
        }
    }

    #[test]
    fn truth_values() {
        let b: Bool = f64::NAN.cast_to();
        assert_eq!(b, Bool(1));
        let b: Bool = c128 { re: 0.0, im: 2.0 }.cast_to();
        assert_eq!(b, Bool(1));
        let b: Bool = (-0.0f32).cast_to();
        assert_eq!(b, Bool(0));
        // Any byte but zero is true.
        let i: i32 = Bool(7).cast_to();
        assert_eq!(i, 1);
        let x: f16 = Bool(255).cast_to();
        assert_eq!(x, f16::from_f32(1.0));
    }

    #[test]
    fn blocks_give_the_same_as_single_elements() {
        fn check<S: CastTo<D>, D: Copy + PartialEq + std::fmt::Debug + Default>(values: &[S]) {
            for n in [0, 1, 7, 64, 65, values.len()] {
                let mut out = vec![D::default(); n];
                // SAFETY: both have `n` elements.
                unsafe { S::cast_adjacent(values.as_ptr(), out.as_mut_ptr(), n) };
                let expected: Vec<D> = values[..n].iter().map(|x| x.cast_to()).collect();
                assert_eq!(out, expected);
            }
        }
        let doubles: Vec<f64> = (0..200).map(|i| (i - 100) as f64 * 1.37).collect();
        let singles: Vec<f32> = doubles.iter().map(|&x| x as f32).collect();
        let halves: Vec<f16> = singles.iter().map(|&x| f16::from_f32(x)).collect();
        let ints: Vec<i64> = (0..200).map(|i| (i - 100) * 700).collect();
        check::<f64, i8>(&doubles);
        check::<f64, u16>(&doubles);
        check::<f64, i32>(&doubles);
        check::<f32, i32>(&singles);
        check::<f32, u8>(&singles);
        check::<f32, f16>(&singles);
        check::<f16, f32>(&halves);
        check::<f16, f64>(&halves);
        check::<f16, i16>(&halves);
        check::<f16, u64>(&halves);
        check::<i64, f16>(&ints);
        check::<i64, f64>(&ints);
    }
}

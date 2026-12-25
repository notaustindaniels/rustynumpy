//! Half precision conversions and helpers (`npymath/halffloat.cpp`, `common/half.hpp`,
//! `common/half_private.hpp`).
//!
//! Conversions round once, to nearest even, keep NaN payloads (without making signalling
//! NaNs quiet) and report overflow and underflow through [`crate::fpe`] exactly
//! when NumPy does. The methods of [`f16`](struct@f16) itself do neither: `f16::from_f64` rounds
//! twice on CPUs with F16C. Mathematical functions of halves live in [`crate::real`].

use crate::fpe::{self, FpFlags};
use crate::{f16, real};

const SIGN: u16 = 0x8000;
const INF: u16 = 0x7c00;
const NAN: u16 = 0x7e00;

/// `sig / 2**shift`, rounded to nearest, ties to even. `1 <= shift < 64`.
#[inline(always)]
fn round_shift(sig: u64, shift: u32) -> u64 {
    let quotient = sig >> shift;
    let rest = sig & ((1 << shift) - 1);
    let tie = 1u64 << (shift - 1);
    quotient + (rest + (quotient & 1) > tie) as u64
}

/// Magnitude of a half from the magnitude bits of a wider number with `MANT` explicit
/// mantissa bits and exponent bias `BIAS`.
#[inline(always)]
fn narrow<const MANT: u32, const BIAS: u64>(abs: u64) -> u16 {
    let smallest_normal = (BIAS - 14) << MANT;
    let too_large = (BIAS + 16) << MANT;
    if abs >= smallest_normal && abs < too_large {
        let rounded = round_shift(abs - ((BIAS - 15) << MANT), MANT - 10) as u16;
        if rounded == INF {
            fpe::raise(FpFlags::OVERFLOW);
        }
        return rounded;
    }
    if abs >= too_large {
        let inf = (2 * BIAS + 1) << MANT;
        if abs > inf {
            // The payload is cut off; it must not become zero, which means infinity.
            return INF | (((abs & ((1 << MANT) - 1)) >> (MANT - 10)) as u16).max(1);
        }
        if abs < inf {
            fpe::raise(FpFlags::OVERFLOW);
        }
        return INF;
    }
    let exp = abs >> MANT;
    if exp < BIAS - 25 {
        // Below half of the smallest subnormal.
        if abs != 0 {
            fpe::raise(FpFlags::UNDERFLOW);
        }
        return 0;
    }
    let sig = abs & ((1 << MANT) - 1) | 1 << MANT;
    let shift = (MANT as u64 - 10 + BIAS - 14 - exp) as u32;
    if sig & ((1 << shift) - 1) != 0 {
        fpe::raise(FpFlags::UNDERFLOW);
    }
    round_shift(sig, shift) as u16
}

/// Magnitude bits of a wider number from those of a half. Exact.
#[inline(always)]
fn widen<const MANT: u32, const BIAS: u64>(abs: u16) -> u64 {
    let sig = (abs & 0x3ff) as u64;
    let exp = (abs >> 10) as u64;
    match exp {
        0 if sig == 0 => 0,
        0 => {
            // Move the leading bit of the subnormal to the implicit position.
            let shift = sig.leading_zeros() - (63 - 10);
            (BIAS - 14 - shift as u64) << MANT | ((sig << shift) & 0x3ff) << (MANT - 10)
        }
        31 => (2 * BIAS + 1) << MANT | sig << (MANT - 10),
        _ => (exp + BIAS - 15) << MANT | sig << (MANT - 10),
    }
}

/// Exact conversion to `f32`.
#[inline]
pub fn to_f32(h: f16) -> f32 {
    let bits = h.to_bits();
    f32::from_bits(((bits & SIGN) as u32) << 16 | widen::<23, 127>(bits & !SIGN) as u32)
}

/// Exact conversion to `f64`.
#[inline]
pub fn to_f64(h: f16) -> f64 {
    let bits = h.to_bits();
    f64::from_bits(((bits & SIGN) as u64) << 48 | widen::<52, 1023>(bits & !SIGN))
}

/// Rounds an `f32` to the nearest half. Raises OVERFLOW if a finite number becomes
/// infinite and UNDERFLOW if a number below the normal range is not exact.
#[inline]
pub fn from_f32(x: f32) -> f16 {
    let bits = x.to_bits();
    let sign = (bits >> 16) as u16 & SIGN;
    f16::from_bits(sign | narrow::<23, 127>((bits & 0x7fff_ffff) as u64))
}

/// Rounds an `f64` to the nearest half; a single rounding. Flags as for [`from_f32`].
#[inline]
pub fn from_f64(x: f64) -> f16 {
    let bits = x.to_bits();
    let sign = (bits >> 48) as u16 & SIGN;
    f16::from_bits(sign | narrow::<52, 1023>(bits & !(1 << 63)))
}

/// Converts an integer the way NumPy casts any signed integer type: through `f32`.
#[inline]
pub fn from_i64(x: i64) -> f16 {
    from_f32(x as f32)
}

/// Converts an integer the way NumPy casts any unsigned integer type: through `f32`.
#[inline]
pub fn from_u64(x: u64) -> f16 {
    from_f32(x as f32)
}

/// True for NaN.
#[inline]
pub fn isnan(h: f16) -> bool {
    h.to_bits() & !SIGN > INF
}

/// True for either infinity.
#[inline]
pub fn isinf(h: f16) -> bool {
    h.to_bits() & !SIGN == INF
}

/// True unless `h` is infinite or NaN.
#[inline]
pub fn isfinite(h: f16) -> bool {
    h.to_bits() & INF != INF
}

/// True for either zero.
#[inline]
pub fn iszero(h: f16) -> bool {
    h.to_bits() & !SIGN == 0
}

/// True if the sign bit is set, also for zeros and NaNs.
#[inline]
pub fn signbit(h: f16) -> bool {
    h.to_bits() & SIGN != 0
}

/// `x` with the sign bit of `y`.
#[inline]
pub fn copysign(x: f16, y: f16) -> f16 {
    f16::from_bits(x.to_bits() & !SIGN | y.to_bits() & SIGN)
}

/// Integers that are ordered like the numbers; both zeros are 0.
#[inline]
fn order(h: f16) -> i16 {
    let magnitude = (h.to_bits() & !SIGN) as i16;
    if signbit(h) { -magnitude } else { magnitude }
}

/// `x == y`; false if one is NaN.
#[inline]
pub fn eq(x: f16, y: f16) -> bool {
    !isnan(x) && !isnan(y) && eq_nonan(x, y)
}

/// `x == y` for numbers known not to be NaN.
#[inline]
pub fn eq_nonan(x: f16, y: f16) -> bool {
    order(x) == order(y)
}

/// `x != y`; true if one is NaN.
#[inline]
pub fn ne(x: f16, y: f16) -> bool {
    !eq(x, y)
}

/// `x < y`; false if one is NaN.
#[inline]
pub fn lt(x: f16, y: f16) -> bool {
    !isnan(x) && !isnan(y) && lt_nonan(x, y)
}

/// `x < y` for numbers known not to be NaN.
#[inline]
pub fn lt_nonan(x: f16, y: f16) -> bool {
    order(x) < order(y)
}

/// `x <= y`; false if one is NaN.
#[inline]
pub fn le(x: f16, y: f16) -> bool {
    !isnan(x) && !isnan(y) && le_nonan(x, y)
}

/// `x <= y` for numbers known not to be NaN.
#[inline]
pub fn le_nonan(x: f16, y: f16) -> bool {
    order(x) <= order(y)
}

/// `x > y`; false if one is NaN.
#[inline]
pub fn gt(x: f16, y: f16) -> bool {
    lt(y, x)
}

/// `x >= y`; false if one is NaN.
#[inline]
pub fn ge(x: f16, y: f16) -> bool {
    le(y, x)
}

/// Distance to the next number of larger magnitude. The result is positive even for
/// negative numbers, and smaller by half for negative powers of two: unlike
/// [`real::spacing`] of the wider types, NumPy's version always looks upwards.
/// NaN with INVALID for NaN and infinities, infinite with OVERFLOW for the largest number.
pub fn spacing(h: f16) -> f16 {
    let bits = h.to_bits();
    let exp = bits & INF;
    let negative_power_of_two = bits & SIGN != 0 && bits & 0x3ff == 0;
    // Exponent field below which the result is subnormal.
    let subnormal = if negative_power_of_two { 0x2c00 } else { 0x2800 };
    f16::from_bits(if exp == INF {
        fpe::raise(FpFlags::INVALID);
        NAN
    } else if bits == 0x7bff {
        fpe::raise(FpFlags::OVERFLOW);
        INF
    } else if exp > subnormal {
        exp - subnormal
    } else if exp > 0x0400 {
        1 << ((exp >> 10) - 1 - negative_power_of_two as u16)
    } else {
        1
    })
}

/// The next number after `x` in the direction of `y`. Raises OVERFLOW when it steps from
/// the largest finite number to infinity.
pub fn nextafter(x: f16, y: f16) -> f16 {
    let (a, b) = (x.to_bits(), y.to_bits());
    let next = if isnan(x) || isnan(y) {
        NAN
    } else if order(x) == order(y) {
        b
    } else if iszero(x) {
        b & SIGN | 1
    } else if signbit(x) == (order(x) > order(y)) {
        a + 1
    } else {
        a - 1
    };
    let next = f16::from_bits(next);
    if isinf(next) && isfinite(x) {
        fpe::raise(FpFlags::OVERFLOW);
    }
    next
}

/// Python's `divmod`: quotient rounded down and remainder with the sign of `y`. Computed
/// in `f32`, see [`real::divmod`].
#[inline]
pub fn divmod(x: f16, y: f16) -> (f16, f16) {
    real::divmod(x, y)
}

/// [`to_f32`] for all elements.
///
/// # Panics
/// If the lengths differ.
pub fn f16_to_f32_slice(src: &[f16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len(), "slices of different length");
    // SAFETY: the slices are valid for `len` elements and cannot overlap.
    unsafe { f16_to_f32_raw(src.as_ptr(), dst.as_mut_ptr(), src.len()) }
}

/// [`from_f32`] for all elements, with the same flags.
///
/// # Panics
/// If the lengths differ.
pub fn f32_to_f16_slice(src: &[f32], dst: &mut [f16]) {
    assert_eq!(src.len(), dst.len(), "slices of different length");
    // SAFETY: the slices are valid for `len` elements and cannot overlap.
    unsafe { f32_to_f16_raw(src.as_ptr(), dst.as_mut_ptr(), src.len()) }
}

/// [`to_f32`] for `len` contiguous elements that may be unaligned.
///
/// # Safety
/// `src` must be readable and `dst` writable for `len` elements, without overlap.
pub unsafe fn f16_to_f32_raw(src: *const f16, dst: *mut f32, len: usize) {
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if f16c::available() {
        done = f16c::f16_to_f32(src, dst, len);
    }
    for i in done..len {
        dst.add(i).write_unaligned(to_f32(src.add(i).read_unaligned()));
    }
}

/// [`from_f32`] for `len` contiguous elements that may be unaligned.
///
/// # Safety
/// `src` must be readable and `dst` writable for `len` elements, without overlap.
pub unsafe fn f32_to_f16_raw(src: *const f32, dst: *mut f16, len: usize) {
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if f16c::available() {
        done = f16c::f32_to_f16(src, dst, len);
    }
    for i in done..len {
        dst.add(i).write_unaligned(from_f32(src.add(i).read_unaligned()));
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod f16c {
    //! Eight conversions at a time. The instructions make signalling NaNs quiet and use
    //! another definition of underflow, so those cases are treated separately.

    use std::arch::x86_64::*;

    use super::{from_f32, to_f32};
    use crate::f16;
    use crate::fpe::{self, FpFlags};

    pub fn available() -> bool {
        is_x86_feature_detected!("f16c") && is_x86_feature_detected!("avx2")
    }

    /// Converts whole blocks and returns the number of elements done.
    #[target_feature(enable = "avx2,f16c")]
    pub unsafe fn f16_to_f32(src: *const f16, dst: *mut f32, len: usize) -> usize {
        for block in 0..len / 8 {
            let (src, dst) = (src.add(block * 8), dst.add(block * 8));
            let h = _mm_loadu_si128(src.cast());
            let abs = _mm_and_si128(h, _mm_set1_epi16(0x7fff));
            let signalling = _mm_and_si128(
                _mm_cmpgt_epi16(abs, _mm_set1_epi16(0x7c00)),
                _mm_cmplt_epi16(abs, _mm_set1_epi16(0x7e00)),
            );
            if _mm_testz_si128(signalling, signalling) != 0 {
                _mm256_storeu_ps(dst, _mm256_cvtph_ps(h));
            } else {
                for i in 0..8 {
                    dst.add(i).write_unaligned(to_f32(src.add(i).read_unaligned()));
                }
            }
        }
        len / 8 * 8
    }

    /// Converts whole blocks and returns the number of elements done.
    #[target_feature(enable = "avx2,f16c")]
    pub unsafe fn f32_to_f16(src: *const f32, dst: *mut f16, len: usize) -> usize {
        let mut underflow = false;
        for block in 0..len / 8 {
            let (src, dst) = (src.add(block * 8), dst.add(block * 8));
            let x = _mm256_loadu_ps(src);
            let abs = _mm256_and_si256(_mm256_castps_si256(x), _mm256_set1_epi32(0x7fff_ffff));
            let signalling = _mm256_and_si256(
                _mm256_cmpgt_epi32(abs, _mm256_set1_epi32(0x7f80_0000)),
                _mm256_cmpgt_epi32(_mm256_set1_epi32(0x7fc0_0000), abs),
            );
            if _mm256_testz_si256(signalling, signalling) == 0 {
                for i in 0..8 {
                    dst.add(i).write_unaligned(from_f32(src.add(i).read_unaligned()));
                }
                continue;
            }
            // Raises OVERFLOW exactly like the scalar code, but UNDERFLOW not for
            // numbers that are rounded up to the smallest normal half.
            let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(x);
            _mm_storeu_si128(dst.cast(), h);
            let tiny = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x3880_0000), abs);
            if _mm256_testz_si256(tiny, tiny) == 0 {
                let back = _mm256_castps_si256(_mm256_cvtph_ps(h));
                let exact = _mm256_cmpeq_epi32(back, _mm256_castps_si256(x));
                underflow |= _mm256_testc_si256(exact, tiny) == 0;
            }
        }
        if underflow {
            fpe::raise(FpFlags::UNDERFLOW);
        }
        len / 8 * 8
    }
}

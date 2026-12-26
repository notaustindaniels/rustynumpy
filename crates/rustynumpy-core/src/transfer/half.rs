//! Conversion of runs of half precision numbers, with the F16C instructions if the
//! CPU has them.
//!
//! The instructions differ from NumPy's conversions (`npymath/halffloat.cpp`) in two
//! ways: they turn signalling NaNs into quiet ones, and they do not count numbers as
//! underflowing that are rounded up to the smallest normal one. Groups with a NaN are
//! therefore converted one by one, and underflow is detected separately.

use super::numcast::CastTo;
use rnp_math::f16;

/// # Safety
/// See [`CastTo::cast_adjacent`].
pub(super) unsafe fn from_f32(src: *const f32, dst: *mut f16, n: usize) {
    #[cfg(target_arch = "x86_64")]
    if x86::is_available() {
        // SAFETY: the CPU has the instructions; the runs are forwarded.
        return unsafe { x86::from_f32(src, dst, n) };
    }
    // SAFETY: forwarded.
    unsafe { one_by_one(src, dst, n) }
}

/// # Safety
/// See [`CastTo::cast_adjacent`].
pub(super) unsafe fn to_f32(src: *const f16, dst: *mut f32, n: usize) {
    #[cfg(target_arch = "x86_64")]
    if x86::is_available() {
        // SAFETY: the CPU has the instructions; the runs are forwarded.
        return unsafe { x86::to_f32(src, dst, n) };
    }
    // SAFETY: forwarded.
    unsafe { one_by_one(src, dst, n) }
}

/// # Safety
/// See [`CastTo::cast_adjacent`].
pub(super) unsafe fn to_f64(src: *const f16, dst: *mut f64, n: usize) {
    #[cfg(target_arch = "x86_64")]
    if x86::is_available() {
        // SAFETY: the CPU has the instructions; the runs are forwarded.
        return unsafe { x86::to_f64(src, dst, n) };
    }
    // SAFETY: forwarded.
    unsafe { one_by_one(src, dst, n) }
}

/// # Safety
/// See [`CastTo::cast_adjacent`].
#[inline]
unsafe fn one_by_one<S: CastTo<D>, D>(src: *const S, dst: *mut D, n: usize) {
    for i in 0..n {
        // SAFETY: guaranteed by the caller.
        unsafe {
            dst.add(i)
                .write_unaligned(src.add(i).read_unaligned().cast_to())
        };
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::one_by_one;
    use rnp_math::{f16, fpstatus, simd};
    use std::arch::x86_64::*;

    /// Numbers converted at once.
    const GROUP: usize = 8;

    #[inline]
    pub fn is_available() -> bool {
        simd::level() >= simd::Level::X86V3 && is_x86_feature_detected!("f16c")
    }

    /// # Safety
    /// The CPU must have the instructions; otherwise see
    /// [`CastTo::cast_adjacent`](super::CastTo::cast_adjacent).
    #[target_feature(enable = "avx2,f16c")]
    pub unsafe fn from_f32(src: *const f32, dst: *mut f16, n: usize) {
        let groups = n / GROUP;
        let mut underflow = _mm256_setzero_si256();
        for i in 0..groups {
            // SAFETY: this group is part of both runs.
            unsafe {
                let (src, dst) = (src.add(i * GROUP), dst.add(i * GROUP));
                let bits = _mm256_loadu_si256(src.cast());
                let magnitude = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fff_ffff));
                let is_nan = _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7f80_0000));
                if _mm256_testz_si256(is_nan, is_nan) == 0 {
                    one_by_one(src, dst, GROUP);
                    continue;
                }
                // This raises the overflow flag as it should.
                let half = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_castsi256_ps(bits));
                _mm_storeu_si128(dst.cast(), half);
                let back = _mm256_castps_si256(_mm256_cvtph_ps(half));
                let is_exact = _mm256_cmpeq_epi32(back, bits);
                let is_tiny = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x3880_0000), magnitude);
                underflow = _mm256_or_si256(underflow, _mm256_andnot_si256(is_exact, is_tiny));
            }
        }
        if _mm256_testz_si256(underflow, underflow) == 0 {
            fpstatus::raise_underflow();
        }
        let done = groups * GROUP;
        // SAFETY: the rest of both runs.
        unsafe { one_by_one(src.add(done), dst.add(done), n - done) };
    }

    /// Whether one of eight numbers is a NaN.
    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    fn any_nan(half: __m128i) -> bool {
        let magnitude = _mm_and_si128(half, _mm_set1_epi16(0x7fff));
        let is_nan = _mm_cmpgt_epi16(magnitude, _mm_set1_epi16(0x7c00));
        _mm_testz_si128(is_nan, is_nan) == 0
    }

    /// # Safety
    /// See [`from_f32`].
    #[target_feature(enable = "avx2,f16c")]
    pub unsafe fn to_f32(src: *const f16, dst: *mut f32, n: usize) {
        let groups = n / GROUP;
        for i in 0..groups {
            // SAFETY: this group is part of both runs.
            unsafe {
                let (src, dst) = (src.add(i * GROUP), dst.add(i * GROUP));
                let half = _mm_loadu_si128(src.cast());
                if any_nan(half) {
                    one_by_one(src, dst, GROUP);
                } else {
                    _mm256_storeu_ps(dst, _mm256_cvtph_ps(half));
                }
            }
        }
        let done = groups * GROUP;
        // SAFETY: the rest of both runs.
        unsafe { one_by_one(src.add(done), dst.add(done), n - done) };
    }

    /// # Safety
    /// See [`from_f32`].
    #[target_feature(enable = "avx2,f16c")]
    pub unsafe fn to_f64(src: *const f16, dst: *mut f64, n: usize) {
        let groups = n / GROUP;
        for i in 0..groups {
            // SAFETY: this group is part of both runs.
            unsafe {
                let (src, dst) = (src.add(i * GROUP), dst.add(i * GROUP));
                let half = _mm_loadu_si128(src.cast());
                if any_nan(half) {
                    one_by_one(src, dst, GROUP);
                } else {
                    let single = _mm256_cvtph_ps(half);
                    _mm256_storeu_pd(dst, _mm256_cvtps_pd(_mm256_castps256_ps128(single)));
                    let high = _mm256_extractf128_ps::<1>(single);
                    _mm256_storeu_pd(dst.add(4), _mm256_cvtps_pd(high));
                }
            }
        }
        let done = groups * GROUP;
        // SAFETY: the rest of both runs.
        unsafe { one_by_one(src.add(done), dst.add(done), n - done) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rnp_math::fpstatus::{self, FpFlags};

    #[test]
    fn every_half() {
        let halves: Vec<f16> = (0..=u16::MAX).map(f16::from_bits).collect();
        let mut singles = vec![0f32; halves.len()];
        let mut doubles = vec![0f64; halves.len()];
        // SAFETY: all have the same length.
        unsafe {
            to_f32(halves.as_ptr(), singles.as_mut_ptr(), halves.len());
            to_f64(halves.as_ptr(), doubles.as_mut_ptr(), halves.len());
        }
        for (i, half) in halves.iter().enumerate() {
            assert_eq!(singles[i].to_bits(), half.to_f32().to_bits());
            assert_eq!(doubles[i].to_bits(), half.to_f64().to_bits());
        }
    }

    #[test]
    fn singles_and_their_flags() {
        // Around every half and the points halfway between them, and at the limits.
        let mut singles: Vec<f32> = Vec::new();
        for bits in (0..0x7c00u16)
            .step_by(7)
            .chain(0x3f0..0x410)
            .chain(0x7bf0..=0x7c00)
        {
            let center = f16::from_bits(bits).to_f32().to_bits();
            singles.extend(
                [0u32, 1, 0xfff, 0x1000, 0x1001]
                    .iter()
                    .flat_map(|d| [center + d, center.saturating_sub(*d)])
                    .map(f32::from_bits),
            );
        }
        singles.extend([
            f32::NAN,
            f32::from_bits(0x7f80_0001),
            f32::MAX,
            f32::MIN_POSITIVE,
            1e-45,
        ]);
        singles.extend(singles.clone().iter().map(|x| -x));
        for group in singles.chunks(9) {
            let mut halves = vec![f16::from_bits(0); group.len()];
            let mut expected = halves.clone();
            fpstatus::clear();
            // SAFETY: all have the same length.
            unsafe { one_by_one(group.as_ptr(), expected.as_mut_ptr(), group.len()) };
            let expected_flags = fpstatus::take();
            // SAFETY: as above.
            unsafe { from_f32(group.as_ptr(), halves.as_mut_ptr(), group.len()) };
            let flags = fpstatus::take();
            let bits = |halves: &[f16]| halves.iter().map(|h| h.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&halves), bits(&expected), "{group:?}");
            let relevant = |flags: FpFlags| flags.0 & (FpFlags::OVERFLOW | FpFlags::UNDERFLOW).0;
            assert_eq!(relevant(flags), relevant(expected_flags), "{group:?}");
        }
    }
}

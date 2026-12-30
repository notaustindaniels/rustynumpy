//! Full-width arithmetic. Never cast a Python allocation to an aligned
//! register. Each load and store operates on an owned 64-byte snapshot.

use super::Target;
use super::vector::{Kind, Register};
use Kind::*;

// The intrinsic determines the input and output types. All are plain
// vectors of the target width. Call in the target-feature function so
// the platform ABI never has to pass a wide vector across that boundary.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! binary {
    ($a:ident, $b:ident, $fn:ident) => {{
        let mut result = Register::ZERO;
        let x = std::ptr::read_unaligned($a.0.as_ptr().cast());
        let y = std::ptr::read_unaligned($b.0.as_ptr().cast());
        std::ptr::write_unaligned(result.0.as_mut_ptr().cast(), $fn(x, y));
        result
    }};
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    macro_rules! arithmetic {
        ($name:ident, $isa:literal,
         $add8:ident, $add16:ident, $add32:ident, $add64:ident, $addf:ident, $addd:ident,
         $sub8:ident, $sub16:ident, $sub32:ident, $sub64:ident, $subf:ident, $subd:ident) => {
            #[target_feature(enable=$isa)]
            pub(super) fn $name(k: Kind, a: Register, b: Register, subtract: bool) -> Register {
                // SAFETY: the listed instructions accept every bit pattern.
                // Their arguments and results fit in a Register.
                unsafe {
                    match (subtract, k) {
                        (false, F32) => binary!(a, b, $addf),
                        (false, F64) => binary!(a, b, $addd),
                        (false, U8 | S8) => binary!(a, b, $add8),
                        (false, U16 | S16) => binary!(a, b, $add16),
                        (false, U32 | S32) => binary!(a, b, $add32),
                        (false, U64 | S64) => binary!(a, b, $add64),
                        (true, F32) => binary!(a, b, $subf),
                        (true, F64) => binary!(a, b, $subd),
                        (true, U8 | S8) => binary!(a, b, $sub8),
                        (true, U16 | S16) => binary!(a, b, $sub16),
                        (true, U32 | S32) => binary!(a, b, $sub32),
                        (true, U64 | S64) => binary!(a, b, $sub64),
                        _ => unreachable!("mask arithmetic"),
                    }
                }
            }
        };
    }

    arithmetic!(
        sse2,
        "sse2",
        _mm_add_epi8,
        _mm_add_epi16,
        _mm_add_epi32,
        _mm_add_epi64,
        _mm_add_ps,
        _mm_add_pd,
        _mm_sub_epi8,
        _mm_sub_epi16,
        _mm_sub_epi32,
        _mm_sub_epi64,
        _mm_sub_ps,
        _mm_sub_pd
    );
    arithmetic!(
        avx2,
        "avx2",
        _mm256_add_epi8,
        _mm256_add_epi16,
        _mm256_add_epi32,
        _mm256_add_epi64,
        _mm256_add_ps,
        _mm256_add_pd,
        _mm256_sub_epi8,
        _mm256_sub_epi16,
        _mm256_sub_epi32,
        _mm256_sub_epi64,
        _mm256_sub_ps,
        _mm256_sub_pd
    );
    arithmetic!(
        avx512,
        "avx512f,avx512bw",
        _mm512_add_epi8,
        _mm512_add_epi16,
        _mm512_add_epi32,
        _mm512_add_epi64,
        _mm512_add_ps,
        _mm512_add_pd,
        _mm512_sub_epi8,
        _mm512_sub_epi16,
        _mm512_sub_epi32,
        _mm512_sub_epi64,
        _mm512_sub_ps,
        _mm512_sub_pd
    );
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn neon(k: Kind, a: Register, b: Register, subtract: bool) -> Register {
    use std::arch::aarch64::*;
    // SAFETY: each argument and result occupies 16 bytes and accepts
    // any bit pattern. Unsigned and signed addition wrap identically.
    unsafe {
        match (subtract, k) {
            (false, F32) => binary!(a, b, vaddq_f32),
            (false, F64) => binary!(a, b, vaddq_f64),
            (false, U8 | S8) => binary!(a, b, vaddq_u8),
            (false, U16 | S16) => binary!(a, b, vaddq_u16),
            (false, U32 | S32) => binary!(a, b, vaddq_u32),
            (false, U64 | S64) => binary!(a, b, vaddq_u64),
            (true, F32) => binary!(a, b, vsubq_f32),
            (true, F64) => binary!(a, b, vsubq_f64),
            (true, U8 | S8) => binary!(a, b, vsubq_u8),
            (true, U16 | S16) => binary!(a, b, vsubq_u16),
            (true, U32 | S32) => binary!(a, b, vsubq_u32),
            (true, U64 | S64) => binary!(a, b, vsubq_u64),
            _ => unreachable!("mask arithmetic"),
        }
    }
}

impl Target {
    pub(super) fn add_sub(&self, k: Kind, a: Register, b: Register, subtract: bool) -> Register {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: SSE2 is baseline on x86-64. import() exposes the
        // wider targets only after the CPU and OS feature checks.
        unsafe {
            match self.width {
                16 => x86::sse2(k, a, b, subtract),
                32 => x86::avx2(k, a, b, subtract),
                64 => x86::avx512(k, a, b, subtract),
                _ => unreachable!("target width"),
            }
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: Advanced SIMD is part of the AArch64 baseline.
        unsafe {
            neon(k, a, b, subtract)
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        Register::from_fn(self.width, k, |i| {
            let (x, y) = (a.get(k, i), b.get(k, i));
            match k {
                F32 => {
                    let (x, y) = (f32::from_bits(x as u32), f32::from_bits(y as u32));
                    u64::from(if subtract { x - y } else { x + y }.to_bits())
                }
                F64 => {
                    let (x, y) = (f64::from_bits(x), f64::from_bits(y));
                    if subtract { x - y } else { x + y }.to_bits()
                }
                _ if subtract => x.wrapping_sub(y),
                _ => x.wrapping_add(y),
            }
        })
    }

    pub(super) fn cleanup(&self) {
        #[cfg(target_arch = "x86_64")]
        if self.width >= 32 {
            // SAFETY: both wide x86 targets have AVX.
            unsafe { std::arch::x86_64::_mm256_zeroupper() }
        }
    }
}

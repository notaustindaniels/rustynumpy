//! C semantics that plain Rust expressions would not reproduce.

use std::hint::black_box;

/// `pow` from the C library.
///
/// The optimiser replaces `powf` by `exp2`, a multiplication or a square root
/// once it sees a constant argument, and these round differently from the `pow`
/// call that NumPy makes. `black_box` hides constants from it.
#[inline]
pub(crate) fn pow(x: f64, y: f64) -> f64 {
    black_box(x).powf(black_box(y))
}

/// `powf` from the C library, see [`pow`].
#[inline]
pub(crate) fn powf(x: f32, y: f32) -> f32 {
    black_box(x).powf(black_box(y))
}

/// The C cast `(int64_t)x`.
///
/// A result out of range is undefined in C and visible in NumPy's output, for
/// example in `RandomState().negative_binomial(1, 0)`. The x86-64 instruction
/// produces `i64::MIN` for it, those of other architectures saturate as Rust's
/// `as` does.
#[inline]
pub(crate) fn to_int64(x: f64) -> i64 {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_mm_cvttsd_si64, _mm_set_sd};
        // SAFETY: SSE2 is part of the x86-64 baseline.
        unsafe { _mm_cvttsd_si64(_mm_set_sd(x)) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        x as i64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn casts() {
        assert_eq!(to_int64(-1.9), -1);
        assert_eq!(to_int64(9007199254740993.0), 9007199254740992);
        assert_eq!(to_int64(-9.223372036854775808e18), i64::MIN);
        #[cfg(target_arch = "x86_64")]
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 9.3e18] {
            assert_eq!(to_int64(x), i64::MIN);
        }
    }

    #[test]
    fn pow_is_not_replaced_by_exp2() {
        // The two functions of glibc differ here; `exp2` would be exact.
        let x = 0.1f64;
        assert!((pow(2.0, x) - 1.0717734625362931).abs() < 1e-15);
        assert_eq!(pow(2.0, 10.0), 1024.0);
    }
}

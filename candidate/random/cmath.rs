//! C semantics that plain Rust expressions would not reproduce.

use std::hint::black_box;

// The Apple Silicon libnpyrandom archive contracts products with
// additions in the same C expression. Keep separate operations for
// the portable generator streams and for other wheel targets.
const CONTRACT: bool = cfg!(all(
    feature = "c-api",
    target_os = "macos",
    target_arch = "aarch64"
));

#[inline]
pub(crate) fn mul_add(x: f64, y: f64, addend: f64) -> f64 {
    if CONTRACT {
        x.mul_add(y, addend)
    } else {
        x * y + addend
    }
}

#[inline]
pub(crate) fn mul_add_f32(x: f32, y: f32, addend: f32) -> f32 {
    if CONTRACT {
        x.mul_add(y, addend)
    } else {
        x * y + addend
    }
}

/// `pow` from the C library.
///
/// The optimiser replaces `powf` by other functions once it sees a constant
/// argument, for example `2.0.powf(x)` by `exp2(x)`, and these round differently
/// from the `pow` call that NumPy makes. `black_box` hides constants from it.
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

/// The C expression `(int64_t)floor(x)`.
///
/// `f64::floor` is a function call on targets without SSE4.1, and most of the
/// samplers with rejection need it for every candidate.
#[inline]
pub(crate) fn floor_to_int64(x: f64) -> i64 {
    let truncated = to_int64(x);
    // Truncation rounds negative numbers up. The minimum stands for all values
    // that are too small and must stay as it is.
    let above = truncated as f64 > x && truncated != i64::MIN;
    truncated.wrapping_sub(above as i64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BitGen, SplitMix64};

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
    fn floor_and_cast() {
        let check = |x: f64| assert_eq!(floor_to_int64(x), to_int64(x.floor()), "{x:e}");
        let mut edges = vec![
            0.0,
            f64::MIN_POSITIVE,
            5e-324,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
        ];
        for k in 0..70 {
            let power = 2f64.powi(k);
            edges.extend([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5].map(|d| power + d));
            edges.extend([power.next_up(), power.next_down()]);
        }
        for x in edges {
            check(x);
            check(-x);
        }
        let mut bits = SplitMix64::new(1);
        for _ in 0..100_000 {
            // Any bit pattern, and numbers of moderate size.
            check(f64::from_bits(bits.next_u64()));
            check((bits.next_f64() - 0.5) * 1e4);
        }
    }

    #[test]
    fn pow_is_not_replaced_by_exp2() {
        assert_eq!(pow(2.0, 10.0), 1024.0);
        // In glibc the two functions differ for about one argument in a
        // thousand.
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        assert!((0..100_000).any(|i| {
            let x = i as f64 * 1e-4 - 5.0;
            pow(2.0, x) != black_box(x).exp2()
        }));
    }
}

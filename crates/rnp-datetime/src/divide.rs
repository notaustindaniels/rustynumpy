//! Division of many numbers by one.
//!
//! NumPy uses libdivide (`_core/include/numpy/libdivide/libdivide.h`) for
//! `timedelta64` arrays divided by a scalar. This is the same idea, multiplication by a
//! scaled reciprocal, reduced to what the loops need: numerators below 2^63 in
//! magnitude, for which a 64-bit multiplier is always exact (Granlund and Montgomery,
//! "Division by Invariant Integers using Multiplication", PLDI 1994).

/// Below this many elements, plain division is faster than preparing a [`Divisor`].
pub(crate) const MIN_COUNT: usize = 12;

/// A divisor of at least 2, prepared for repeated use.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Divisor {
    /// `2^(64 + shift) / divisor`, rounded up.
    multiplier: u64,
    shift: u32,
}

impl Divisor {
    /// `divisor` must be between 2 and 2^63.
    pub(crate) fn new(divisor: u64) -> Divisor {
        debug_assert!((2..=1 << 63).contains(&divisor));
        // ceil(log2(divisor)), from 1 to 63.
        let bits = u64::BITS - (divisor - 1).leading_zeros();
        let multiplier = (1u128 << (63 + bits)) / u128::from(divisor) + 1;
        Divisor {
            multiplier: multiplier as u64,
            shift: bits - 1,
        }
    }

    /// `n / divisor` for `n < 2^63`.
    #[inline(always)]
    pub(crate) fn divide(self, n: u64) -> u64 {
        debug_assert!(n < 1 << 63);
        ((u128::from(n) * u128::from(self.multiplier)) >> 64) as u64 >> self.shift
    }

    /// `n / divisor`, rounded toward negative infinity.
    #[inline(always)]
    pub(crate) fn divide_floor(self, n: i64) -> i64 {
        // For negative n, floor(n / d) == !(!n / d), and !n is not negative.
        let sign = n >> 63;
        self.divide((n ^ sign) as u64) as i64 ^ sign
    }

    /// `n / divisor`, rounded toward zero, for `n > i64::MIN`.
    #[inline(always)]
    pub(crate) fn divide_trunc(self, n: i64) -> i64 {
        let sign = n >> 63;
        let quotient = self.divide(n.unsigned_abs()) as i64;
        (quotient ^ sign).wrapping_sub(sign)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(divisor: u64, n: i64) {
        let prepared = Divisor::new(divisor);
        let exact = |n: i64| i128::from(n);
        let d = i128::from(divisor);
        assert_eq!(
            i128::from(prepared.divide_floor(n)),
            exact(n).div_euclid(d),
            "floor({n} / {divisor})"
        );
        if n != i64::MIN {
            assert_eq!(
                i128::from(prepared.divide_trunc(n)),
                exact(n) / d,
                "trunc({n} / {divisor})"
            );
        }
    }

    #[test]
    fn agrees_with_division() {
        let mut divisors: Vec<u64> = (2..200).collect();
        for bits in 1..=63 {
            let power = 1u64 << bits;
            divisors.extend(
                [power - 1, power, power + 1]
                    .into_iter()
                    .filter(|&d| (2..=1 << 63).contains(&d)),
            );
        }
        divisors.extend([1000, 1_000_000, 86_400, 146_097, 6_700_417 * 641]);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for divisor in divisors {
            for n in [0, 1, -1, 2, -2, i64::MAX, i64::MIN, i64::MIN + 1] {
                check(divisor, n);
            }
            // Around multiples of the divisor, where rounding errors would show.
            for _ in 0..200 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let n = (state as i64) >> (state % 61);
                check(divisor, n);
                let multiple = (i128::from(n) / i128::from(divisor)) * i128::from(divisor);
                for near in -1..=1 {
                    if let Ok(n) = i64::try_from(multiple + near) {
                        check(divisor, n);
                    }
                }
            }
        }
    }
}

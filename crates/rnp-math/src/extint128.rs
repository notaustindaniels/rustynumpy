//! 128-bit integers that report overflow the way NumPy's do.
//!
//! Ported from `common/npy_extint128.h`. NumPy stores a sign and a 128-bit magnitude,
//! so its numbers range from `-(2**128 - 1)` to `2**128 - 1`, twice as far as `i128`,
//! and `numpy._core.tests.test_extint128` checks that. Algorithms that stay clear of
//! those limits are better off with `i128`.
//!
//! The header's `safe_add`, `safe_sub` and `safe_mul` are `i64::overflowing_add` and
//! so on, and are not repeated here.

use core::cmp::Ordering;
use core::fmt;
use core::ops::Neg;

/// A sign and a 128-bit magnitude (`npy_extint128_t`).
///
/// Zero may have either sign. Comparisons treat both as equal.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExtInt128 {
    negative: bool,
    magnitude: u128,
}

impl ExtInt128 {
    pub const ZERO: ExtInt128 = ExtInt128::new(false, 0);
    pub const ONE: ExtInt128 = ExtInt128::new(false, 1);
    /// `2**128 - 1`.
    pub const MAX: ExtInt128 = ExtInt128::new(false, u128::MAX);
    /// `-(2**128 - 1)`.
    pub const MIN: ExtInt128 = ExtInt128::new(true, u128::MAX);

    /// Builds a number from its parts.
    #[inline]
    pub const fn new(negative: bool, magnitude: u128) -> ExtInt128 {
        ExtInt128 { negative, magnitude }
    }

    /// The sign bit. It may be set for zero.
    #[inline]
    pub const fn is_sign_negative(self) -> bool {
        self.negative
    }

    /// The absolute value.
    #[inline]
    pub const fn magnitude(self) -> u128 {
        self.magnitude
    }

    /// The number modulo `2**64` and whether it was out of range (`to_64`).
    #[inline]
    pub const fn to_i64(self) -> (i64, bool) {
        let limit = i64::MAX as u128 + self.negative as u128;
        let low = self.magnitude as i64;
        (if self.negative { low.wrapping_neg() } else { low }, self.magnitude > limit)
    }

    /// The exact product of two 64-bit integers (`mul_64_64`).
    #[inline]
    pub const fn mul_i64(a: i64, b: i64) -> ExtInt128 {
        let magnitude = a.unsigned_abs() as u128 * b.unsigned_abs() as u128;
        ExtInt128::new((a < 0) != (b < 0), magnitude)
    }

    /// The sum and whether its magnitude overflowed 128 bits, in which case the value
    /// is meaningless (`add_128`).
    #[inline]
    pub const fn overflowing_add(self, other: ExtInt128) -> (ExtInt128, bool) {
        if self.negative == other.negative {
            let (magnitude, overflow) = self.magnitude.overflowing_add(other.magnitude);
            (ExtInt128::new(self.negative, magnitude), overflow)
        } else if self.magnitude >= other.magnitude {
            (ExtInt128::new(self.negative, self.magnitude - other.magnitude), false)
        } else {
            (ExtInt128::new(other.negative, other.magnitude - self.magnitude), false)
        }
    }

    /// The difference and whether its magnitude overflowed 128 bits, in which case the
    /// value is meaningless (`sub_128`).
    #[inline]
    pub const fn overflowing_sub(self, other: ExtInt128) -> (ExtInt128, bool) {
        self.overflowing_add(ExtInt128::new(!other.negative, other.magnitude))
    }

    /// Doubles the magnitude, dropping the top bit (`shl_128`).
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub const fn shl(self) -> ExtInt128 {
        ExtInt128::new(self.negative, self.magnitude << 1)
    }

    /// Halves the magnitude, dropping the lowest bit (`shr_128`).
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub const fn shr(self) -> ExtInt128 {
        ExtInt128::new(self.negative, self.magnitude >> 1)
    }

    /// The quotient rounded towards zero and the remainder with the sign of `self`
    /// (`divmod_128_64`).
    ///
    /// # Panics
    /// If `b` is not positive.
    #[inline]
    pub const fn divmod_i64(self, b: i64) -> (ExtInt128, i64) {
        assert!(b > 0, "the divisor must be positive");
        let b = b as u128;
        let rem = (self.magnitude % b) as i64;
        let quotient = ExtInt128::new(self.negative, self.magnitude / b);
        (quotient, if self.negative { -rem } else { rem })
    }

    /// The quotient rounded towards negative infinity (`floordiv_128_64`).
    ///
    /// # Panics
    /// If `b` is not positive.
    #[inline]
    pub const fn div_floor_i64(self, b: i64) -> ExtInt128 {
        let (mut quotient, rem) = self.divmod_i64(b);
        // Cannot overflow: a remainder means that b > 1.
        quotient.magnitude += (rem < 0) as u128;
        quotient
    }

    /// The quotient rounded towards positive infinity (`ceildiv_128_64`).
    ///
    /// # Panics
    /// If `b` is not positive.
    #[inline]
    pub const fn div_ceil_i64(self, b: i64) -> ExtInt128 {
        let (mut quotient, rem) = self.divmod_i64(b);
        quotient.magnitude += (rem > 0) as u128;
        quotient
    }
}

impl From<i64> for ExtInt128 {
    #[inline]
    fn from(x: i64) -> ExtInt128 {
        ExtInt128::new(x < 0, x.unsigned_abs() as u128)
    }
}

impl From<i128> for ExtInt128 {
    #[inline]
    fn from(x: i128) -> ExtInt128 {
        ExtInt128::new(x < 0, x.unsigned_abs())
    }
}

impl Neg for ExtInt128 {
    type Output = ExtInt128;
    #[inline]
    fn neg(self) -> ExtInt128 {
        ExtInt128::new(!self.negative, self.magnitude)
    }
}

impl PartialEq for ExtInt128 {
    #[inline]
    fn eq(&self, other: &ExtInt128) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for ExtInt128 {}

impl PartialOrd for ExtInt128 {
    #[inline]
    fn partial_cmp(&self, other: &ExtInt128) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// `gt_128`, and the rest of the ordering that goes with it.
impl Ord for ExtInt128 {
    #[inline]
    fn cmp(&self, other: &ExtInt128) -> Ordering {
        match (self.negative, other.negative) {
            (false, false) => self.magnitude.cmp(&other.magnitude),
            (true, true) => other.magnitude.cmp(&self.magnitude),
            _ if self.magnitude == 0 && other.magnitude == 0 => Ordering::Equal,
            (false, true) => Ordering::Greater,
            (true, false) => Ordering::Less,
        }
    }
}

impl fmt::Display for ExtInt128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let non_negative = !self.negative || self.magnitude == 0;
        f.pad_integral(non_negative, "", &self.magnitude.to_string())
    }
}

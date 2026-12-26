//! What the loops need besides [`crate::datetime::ops`]: operations that say whether
//! they overflowed instead of branching, so that loops of them can be vectorised.

use crate::datetime::NAT;
use crate::datetime::ops::isnat;

/// The sum and whether it does not fit. NaT plus anything is NaT, and a sum that would
/// be mistaken for NaT is an overflow, too.
#[inline(always)]
pub(super) fn add(a: i64, b: i64) -> (i64, bool) {
    let (sum, overflow) = a.overflowing_add(b);
    let nat = isnat(a) | isnat(b);
    (if nat { NAT } else { sum }, !nat & (overflow | isnat(sum)))
}

/// The difference and whether it does not fit; see [`add`].
#[inline(always)]
pub(super) fn subtract(a: i64, b: i64) -> (i64, bool) {
    let (difference, overflow) = a.overflowing_sub(b);
    let nat = isnat(a) | isnat(b);
    (
        if nat { NAT } else { difference },
        !nat & (overflow | isnat(difference)),
    )
}

/// A timedelta times an integer and whether the product does not fit. NaT times
/// anything is NaT.
#[inline(always)]
pub(super) fn multiply_int(td: i64, factor: i64) -> (i64, bool) {
    if isnat(td) {
        return (NAT, false);
    }
    let (product, overflow) = td.overflowing_mul(factor);
    (product, overflow | isnat(product))
}

/// `value as f64`, made of operations that exist for vectors of all sizes.
#[inline(always)]
pub(super) fn to_f64(value: i64) -> f64 {
    // Doubles whose lowest bits are the halves of the number: the lower one plus 2**52,
    // and the upper one, times 2**32, plus 2**84 + 2**63 to make it positive.
    let low = f64::from_bits((value as u64 & 0xffff_ffff) | 0x4330_0000_0000_0000);
    let high = f64::from_bits((value as u64 >> 32) ^ 0x4530_0000_8000_0000);
    let offsets = f64::from_bits(0x4530_0000_8010_0000);
    // Only the addition rounds.
    (high - offsets) + low
}

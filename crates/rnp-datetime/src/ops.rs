//! Operations on single datetimes and timedeltas, with their rules for NaT.
//!
//! Ported from the datetime loops of `_core/src/umath/loops.c.src`, the date overloads
//! in `_core/src/umath/clip.cpp`, `datetime_type` in `_core/src/common/numpy_tag.h`
//! (sorting), and `DATETIME_compare`, `DATETIME_argmax` and `DATETIME_argmin` in
//! `_core/src/multiarray/arraytypes.c.src`.
//!
//! All operands must have the same unit; see [`resolve`](crate::resolve) and
//! [`TimeCast`](crate::cast::TimeCast). Where a function returns [`FpFlags`], NumPy
//! raises those floating point exceptions, either on purpose or as a side effect of
//! floating point instructions.
//!
//! NaT is the smallest `int64`. Many functions below use that instead of testing for
//! it, which lets the compiler vectorise the loops that call them.

use core::cmp::Ordering;

use crate::NAT;
use crate::cast::time_from_f64;
use crate::error::{CheckedOp, DatetimeError, Result};
use crate::fpflags::FpFlags;

// ---------------------------------------------------------------------------------
// Unary operations
// ---------------------------------------------------------------------------------

/// `isnat`, and also `isnan`.
#[inline(always)]
pub const fn isnat(value: i64) -> bool {
    value == NAT
}

/// `isfinite`: not NaT.
#[inline(always)]
pub const fn isfinite(value: i64) -> bool {
    value != NAT
}

/// `isinf`: never.
#[inline(always)]
pub const fn isinf(_value: i64) -> bool {
    false
}

/// `negative`; NaT stays NaT.
#[inline(always)]
pub const fn negative(value: i64) -> i64 {
    // Wraps for NaT only, back to NaT.
    value.wrapping_neg()
}

/// `absolute`; NaT stays NaT.
#[inline(always)]
pub const fn absolute(value: i64) -> i64 {
    // Wraps for NaT only, back to NaT.
    value.wrapping_abs()
}

/// `sign` of a timedelta, a `float64`; NaN for NaT.
#[inline(always)]
pub const fn sign(value: i64) -> f64 {
    if value == NAT {
        f64::NAN
    } else {
        value.signum() as f64
    }
}

// ---------------------------------------------------------------------------------
// Comparisons
// ---------------------------------------------------------------------------------

/// `equal`; false if either is NaT.
#[inline(always)]
pub const fn equal(a: i64, b: i64) -> bool {
    (a == b) & (a != NAT)
}

/// `not_equal`; true if either is NaT.
#[inline(always)]
pub const fn not_equal(a: i64, b: i64) -> bool {
    (a != b) | (a == NAT)
}

/// `less`; false if either is NaT.
#[inline(always)]
pub const fn less(a: i64, b: i64) -> bool {
    // Nothing is less than NaT.
    (a < b) & (a != NAT)
}

/// `less_equal`; false if either is NaT.
#[inline(always)]
pub const fn less_equal(a: i64, b: i64) -> bool {
    // Only NaT is less than or equal to NaT.
    (a <= b) & (a != NAT)
}

/// `greater`; false if either is NaT.
#[inline(always)]
pub const fn greater(a: i64, b: i64) -> bool {
    less(b, a)
}

/// `greater_equal`; false if either is NaT.
#[inline(always)]
pub const fn greater_equal(a: i64, b: i64) -> bool {
    less_equal(b, a)
}

/// `maximum`; NaT if either is NaT.
#[inline(always)]
pub const fn maximum(a: i64, b: i64) -> i64 {
    // Subtracting one turns NaT into the largest value and keeps the order of the rest.
    max(a.wrapping_sub(1), b.wrapping_sub(1)).wrapping_add(1)
}

/// `minimum`; NaT if either is NaT.
#[inline(always)]
pub const fn minimum(a: i64, b: i64) -> i64 {
    min(a, b)
}

/// `fmax`; NaT only if both are NaT.
#[inline(always)]
pub const fn fmax(a: i64, b: i64) -> i64 {
    max(a, b)
}

/// `fmin`; NaT only if both are NaT.
#[inline(always)]
pub const fn fmin(a: i64, b: i64) -> i64 {
    // See `maximum`.
    min(a.wrapping_sub(1), b.wrapping_sub(1)).wrapping_add(1)
}

/// `clip`: `minimum(maximum(value, low), high)`; NaT if any of the three is NaT.
#[inline(always)]
pub const fn clip(value: i64, low: i64, high: i64) -> i64 {
    minimum(maximum(value, low), high)
}

// `Ord::max` is not const.

#[inline(always)]
const fn max(a: i64, b: i64) -> i64 {
    if a > b { a } else { b }
}

#[inline(always)]
const fn min(a: i64, b: i64) -> i64 {
    if a < b { a } else { b }
}

/// `datetime_type::less`: the order for ascending sorts, with NaT at the end.
#[inline(always)]
pub const fn sort_less(a: i64, b: i64) -> bool {
    // As unsigned numbers, with NaT as the largest.
    a.wrapping_sub(1) < b.wrapping_sub(1)
}

/// `datetime_type::greater`: the order for descending sorts, also with NaT at the end.
#[inline(always)]
pub const fn sort_greater(a: i64, b: i64) -> bool {
    a > b
}

/// `DATETIME_compare` and `TIMEDELTA_compare`: the order of [`sort_less`].
#[inline]
pub fn compare(a: i64, b: i64) -> Ordering {
    a.wrapping_sub(1).cmp(&b.wrapping_sub(1))
}

/// `DATETIME_argmax` and `TIMEDELTA_argmax`: the position of the first NaT if there is
/// one, otherwise that of the first maximum. `None` if there are no values.
pub fn argmax(values: &[i64]) -> Option<usize> {
    arg_extremum(values, |low, high| (low, high), |new, best| new > best)
}

/// `DATETIME_argmin` and `TIMEDELTA_argmin`: the position of the first NaT if there is
/// one, otherwise that of the first minimum. `None` if there are no values.
pub fn argmin(values: &[i64]) -> Option<usize> {
    arg_extremum(values, |low, _| (low, low), |new, best| new < best)
}

/// `pick` selects the smallest value and the candidate from the smallest and the largest
/// value of a block.
fn arg_extremum(
    values: &[i64],
    pick: impl Fn(i64, i64) -> (i64, i64),
    better: impl Fn(i64, i64) -> bool,
) -> Option<usize> {
    const BLOCK: usize = 1024;
    let mut best = *values.first()?;
    let mut best_start = 0;
    for (index, block) in values.chunks(BLOCK).enumerate() {
        // This loop vectorises, and tells whether there is anything to look for.
        let (low, high) = block
            .iter()
            .fold((i64::MAX, i64::MIN), |(low, high), &value| {
                (min(low, value), max(high, value))
            });
        let (low, candidate) = pick(low, high);
        if low == NAT {
            best = NAT;
            best_start = index * BLOCK;
            break;
        }
        if better(candidate, best) {
            best = candidate;
            best_start = index * BLOCK;
        }
    }
    let position = values[best_start..].iter().position(|&value| value == best);
    position.map(|position| best_start + position)
}

// ---------------------------------------------------------------------------------
// Checked arithmetic
// ---------------------------------------------------------------------------------

/// The sum, or `None` if it does not fit. NaT plus anything is NaT.
#[inline(always)]
pub const fn add(a: i64, b: i64) -> Option<i64> {
    if a == NAT || b == NAT {
        return Some(NAT);
    }
    // A sum that would be mistaken for NaT is an overflow, too.
    match a.checked_add(b) {
        Some(NAT) => None,
        sum => sum,
    }
}

/// The difference, or `None` if it does not fit. It is NaT if either operand is.
#[inline(always)]
pub const fn subtract(a: i64, b: i64) -> Option<i64> {
    if a == NAT || b == NAT {
        return Some(NAT);
    }
    match a.checked_sub(b) {
        Some(NAT) => None,
        difference => difference,
    }
}

/// A timedelta times an integer, or `None` if the product does not fit. NaT times
/// anything is NaT.
#[inline(always)]
pub const fn multiply_int(td: i64, factor: i64) -> Option<i64> {
    if td == NAT {
        return Some(NAT);
    }
    match td.checked_mul(factor) {
        Some(NAT) => None,
        product => product,
    }
}

impl CheckedOp {
    /// Calculates [`add`], [`subtract`] or [`multiply_int`], with NumPy's error if the
    /// result does not fit.
    #[inline]
    pub const fn apply(self, a: i64, b: i64) -> Result<i64> {
        let result = match self {
            CheckedOp::DatetimeAddTimedelta
            | CheckedOp::TimedeltaAddDatetime
            | CheckedOp::TimedeltaAddTimedelta => add(a, b),
            CheckedOp::DatetimeSubtractTimedelta
            | CheckedOp::DatetimeSubtractDatetime
            | CheckedOp::TimedeltaSubtractTimedelta => subtract(a, b),
            CheckedOp::TimedeltaMultiplyInt64 => multiply_int(a, b),
            CheckedOp::Int64MultiplyTimedelta => multiply_int(b, a),
        };
        match result {
            Some(result) => Ok(result),
            None => Err(DatetimeError::ArithmeticOverflow(self)),
        }
    }
}

// ---------------------------------------------------------------------------------
// Multiplication and division
// ---------------------------------------------------------------------------------

/// Whether a NaN raises the "invalid" flag when it is calculated with.
fn is_signaling(value: f64) -> bool {
    const QUIET: u64 = 1 << 51;
    value.is_nan() && value.to_bits() & QUIET == 0
}

/// 2^63, the smallest `float64` that is too large for an `int64`.
const TOO_LARGE: f64 = 9_223_372_036_854_775_808.0;

/// A timedelta times a `float64`, rounded toward zero. NaT if the timedelta is NaT or
/// the product is not finite or out of range.
#[inline(always)]
pub fn multiply_float(td: i64, factor: f64) -> (i64, FpFlags) {
    let product = td as f64 * factor;
    if td != NAT && product.abs() < TOO_LARGE {
        // SAFETY: the product is in the range of `int64`.
        return (unsafe { product.to_int_unchecked() }, FpFlags::NONE);
    }
    multiply_float_special(td, factor, product)
}

/// NaT, and all products that are not in the range of `int64`.
#[cold]
fn multiply_float_special(td: i64, factor: f64, product: f64) -> (i64, FpFlags) {
    if td == NAT {
        return (NAT, FpFlags::NONE);
    }
    if product.is_finite() {
        return time_from_f64(product);
    }
    let flags = if product.is_infinite() {
        FpFlags::OVERFLOW.when(factor.is_finite())
    } else {
        // Zero times infinity.
        FpFlags::INVALID.when(!factor.is_nan() || is_signaling(factor))
    };
    // An integer times a subnormal number is either normal or exact, so there is never an
    // underflow.
    (NAT, flags)
}

/// A timedelta divided by a `float64`, rounded toward zero, for `divide` and
/// `floor_divide`. NaT if the timedelta is NaT or the quotient is not finite or out of
/// range.
#[inline(always)]
pub fn divide_float(td: i64, divisor: f64) -> (i64, FpFlags) {
    /// Twice the bits of a number drop its sign. They grow with its magnitude.
    const SMALLEST_NORMAL: u64 = f64::MIN_POSITIVE.to_bits() << 1;
    const RANGE: u64 = (TOO_LARGE.to_bits() << 1) - SMALLEST_NORMAL;

    let quotient = td as f64 / divisor;
    let magnitude = quotient.to_bits() << 1;
    if td != NAT && magnitude.wrapping_sub(SMALLEST_NORMAL) < RANGE {
        // SAFETY: the quotient is in the range of `int64`.
        return (unsafe { quotient.to_int_unchecked() }, FpFlags::NONE);
    }
    divide_float_special(td, divisor, quotient)
}

/// NaT, and all quotients that are zero, subnormal or not in the range of `int64`.
#[inline(never)]
fn divide_float_special(td: i64, divisor: f64, quotient: f64) -> (i64, FpFlags) {
    if td == NAT {
        return (NAT, FpFlags::NONE);
    }
    if quotient == 0.0 {
        // This is always exact, since the smallest integer divided by the largest number
        // is not zero.
        return (0, FpFlags::NONE);
    }
    if quotient.is_nan() {
        // Zero divided by zero.
        let flags = FpFlags::INVALID.when(!divisor.is_nan() || is_signaling(divisor));
        return (NAT, flags);
    }
    if quotient.is_infinite() {
        let flags = if divisor == 0.0 {
            FpFlags::DIVIDE_BY_ZERO
        } else {
            FpFlags::OVERFLOW
        };
        return (NAT, flags);
    }
    if quotient.is_subnormal() {
        // This raises "underflow", unless it is exact.
        let inexact = quotient.mul_add(divisor, -(td as f64)) != 0.0;
        return (0, FpFlags::UNDERFLOW.when(inexact));
    }
    time_from_f64(quotient)
}

/// A timedelta divided by an integer, rounded toward zero, for both `divide` and
/// `floor_divide`. NaT if the timedelta is NaT or the divisor is zero.
///
/// NumPy raises the "divide by zero" flag only if the divisor is the same for all
/// elements of the loop, which includes scalars; see
/// [`timedelta_divide_int`](crate::loops::timedelta_divide_int).
#[inline(always)]
pub const fn divide_int(td: i64, divisor: i64) -> i64 {
    if td == NAT || divisor == 0 {
        NAT
    } else {
        // Cannot overflow, because `td` is not the smallest number.
        td / divisor
    }
}

/// `divide` of two timedeltas, a `float64`. NaN if either is NaT.
#[inline(always)]
pub fn divide(a: i64, b: i64) -> (f64, FpFlags) {
    if a == NAT || b == NAT {
        return (f64::NAN, FpFlags::NONE);
    }
    let flags = if b != 0 {
        FpFlags::NONE
    } else if a != 0 {
        FpFlags::DIVIDE_BY_ZERO
    } else {
        FpFlags::INVALID
    };
    (a as f64 / b as f64, flags)
}

/// `remainder` of two timedeltas, with the sign of the divisor. NaT if either is NaT or
/// the divisor is zero.
#[inline(always)]
pub const fn remainder(a: i64, b: i64) -> (i64, FpFlags) {
    if a == NAT || b == NAT {
        (NAT, FpFlags::NONE)
    } else if b == 0 {
        (NAT, FpFlags::DIVIDE_BY_ZERO)
    } else {
        (floor_div_rem(a, b).1, FpFlags::NONE)
    }
}

/// `floor_divide` of two timedeltas, an `int64`. Zero with the "invalid" flag if either
/// is NaT.
#[inline(always)]
pub const fn floor_divide(a: i64, b: i64) -> (i64, FpFlags) {
    if a == NAT || b == NAT {
        (0, FpFlags::INVALID)
    } else if b == 0 {
        (0, FpFlags::DIVIDE_BY_ZERO)
    } else {
        (floor_div_rem(a, b).0, FpFlags::NONE)
    }
}

/// `divmod` of two timedeltas: an `int64` and a timedelta.
#[inline(always)]
pub const fn divmod(a: i64, b: i64) -> (i64, i64, FpFlags) {
    if a == NAT || b == NAT {
        (0, NAT, FpFlags::INVALID)
    } else if b == 0 {
        (0, NAT, FpFlags::DIVIDE_BY_ZERO)
    } else {
        let (quotient, remainder) = floor_div_rem(a, b);
        (quotient, remainder, FpFlags::NONE)
    }
}

/// Quotient and remainder as in Python. `a` must not be NaT, `b` must not be zero.
#[inline(always)]
const fn floor_div_rem(a: i64, b: i64) -> (i64, i64) {
    let quotient = a / b;
    let remainder = a % b;
    if remainder != 0 && (a > 0) != (b > 0) {
        (quotient - 1, remainder + b)
    } else {
        (quotient, remainder)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INTERESTING: [i64; 11] = [
        NAT,
        NAT + 1,
        NAT + 2,
        -7,
        -1,
        0,
        1,
        2,
        7,
        i64::MAX - 1,
        i64::MAX,
    ];

    /// The definitions of the C loops, word by word.
    #[test]
    fn comparisons_match_their_definition() {
        for a in INTERESTING {
            for b in INTERESTING {
                let valid = a != NAT && b != NAT;
                assert_eq!(equal(a, b), a == b && valid);
                assert_eq!(not_equal(a, b), a != b || !valid);
                assert_eq!(less(a, b), a < b && valid, "{a} < {b}");
                assert_eq!(less_equal(a, b), a <= b && valid);
                assert_eq!(greater(a, b), a > b && valid);
                assert_eq!(greater_equal(a, b), a >= b && valid);

                let propagate = |value| if valid { value } else { NAT };
                assert_eq!(maximum(a, b), propagate(a.max(b)));
                assert_eq!(minimum(a, b), propagate(a.min(b)));
                let ignore = |value| match (a, b) {
                    (NAT, other) | (other, NAT) => other,
                    _ => value,
                };
                assert_eq!(fmax(a, b), ignore(a.max(b)));
                assert_eq!(fmin(a, b), ignore(a.min(b)));

                let nat_last = |a: i64, b: i64| (a == NAT, a).cmp(&(b == NAT, b));
                assert_eq!(compare(a, b), nat_last(a, b));
                assert_eq!(sort_less(a, b), nat_last(a, b).is_lt());
                assert_eq!(sort_greater(a, b), a != NAT && (b == NAT || a > b));

                for c in INTERESTING {
                    let expected = if valid && c != NAT {
                        a.max(b).min(c)
                    } else {
                        NAT
                    };
                    assert_eq!(clip(a, b, c), expected);
                }
            }
        }
    }

    #[test]
    fn unary_operations() {
        for value in [negative(NAT), absolute(NAT)] {
            assert_eq!(value, NAT);
        }
        assert_eq!(negative(5), -5);
        assert_eq!(absolute(NAT + 1), i64::MAX);
        assert!(sign(NAT).is_nan());
        assert_eq!([sign(-9), sign(0), sign(9)], [-1.0, 0.0, 1.0]);
        assert!(isnat(NAT) && !isnat(0) && isfinite(0) && !isfinite(NAT) && !isinf(NAT));
    }

    #[test]
    fn results_that_look_like_nat_overflow() {
        assert_eq!(add(i64::MAX, 1), None);
        assert_eq!(add(NAT + 1, -1), None);
        assert_eq!(add(i64::MAX, NAT), Some(NAT));
        assert_eq!(subtract(NAT + 1, 1), None);
        assert_eq!(subtract(-1, i64::MAX), None);
        assert_eq!(subtract(0, NAT), Some(NAT));
        assert_eq!(multiply_int(1 << 62, 2), None);
        assert_eq!(multiply_int(1 << 62, -2), None);
        assert_eq!(multiply_int(NAT, 0), Some(NAT));
        // The integer operand may be the smallest number.
        assert_eq!(multiply_int(1, i64::MIN), None);
        assert_eq!(multiply_int(0, i64::MIN), Some(0));
        assert_eq!(
            CheckedOp::Int64MultiplyTimedelta
                .apply(i64::MIN, 1)
                .unwrap_err()
                .to_string(),
            "Overflow in int64 * timedelta64 multiplication"
        );
        assert_eq!(CheckedOp::Int64MultiplyTimedelta.apply(0, NAT), Ok(NAT));
    }

    #[test]
    fn multiplication_by_floats() {
        let none = FpFlags::NONE;
        assert_eq!(multiply_float(3, -1.5), (-4, none));
        assert_eq!(multiply_float(NAT, f64::NAN), (NAT, none));
        assert_eq!(multiply_float(1 << 62, 4.0), (NAT, FpFlags::INVALID));
        assert_eq!(multiply_float(1 << 62, 1e300), (NAT, FpFlags::OVERFLOW));
        assert_eq!(multiply_float(1, f64::INFINITY), (NAT, none));
        assert_eq!(multiply_float(0, f64::INFINITY), (NAT, FpFlags::INVALID));
        assert_eq!(multiply_float(1, f64::NAN), (NAT, none));
        assert_eq!(multiply_float(i64::MAX, 5e-324), (0, none));
        let signaling = f64::from_bits(0x7ff0_0000_0000_0001);
        assert_eq!(multiply_float(1, signaling), (NAT, FpFlags::INVALID));
    }

    #[test]
    fn division_by_floats() {
        let none = FpFlags::NONE;
        assert_eq!(divide_float(-7, 2.0), (-3, none));
        assert_eq!(divide_float(7, 0.0), (NAT, FpFlags::DIVIDE_BY_ZERO));
        assert_eq!(divide_float(0, -0.0), (NAT, FpFlags::INVALID));
        assert_eq!(divide_float(0, 3.0), (0, none));
        assert_eq!(divide_float(NAT, 0.0), (NAT, none));
        assert_eq!(divide_float(7, f64::INFINITY), (0, none));
        assert_eq!(divide_float(7, f64::NAN), (NAT, none));
        assert_eq!(divide_float(i64::MAX, 1e-300), (NAT, FpFlags::OVERFLOW));
        assert_eq!(divide_float(i64::MAX, 0.5), (NAT, FpFlags::INVALID));
        assert_eq!(divide_float(1, 1.7e308), (0, FpFlags::UNDERFLOW));
        // 2^-1023 is subnormal, but exact.
        assert_eq!(divide_float(1, f64::from_bits(0x7fe << 52)), (0, none));
    }

    #[test]
    fn division_of_timedeltas() {
        let none = FpFlags::NONE;
        assert_eq!(divide_int(-7, 2), -3);
        assert_eq!(divide_int(NAT + 1, -1), i64::MAX);
        assert_eq!(divide_int(NAT, -1), NAT);
        assert_eq!(divide_int(3, 0), NAT);
        assert_eq!(divide_int(3, i64::MIN), 0);

        assert_eq!(divide(1, 4), (0.25, none));
        assert_eq!(divide(-1, 0), (f64::NEG_INFINITY, FpFlags::DIVIDE_BY_ZERO));
        assert_eq!(divide(0, 0).1, FpFlags::INVALID);
        assert_eq!(divide(NAT, 0).1, none);

        assert_eq!(floor_divide(-7, 2), (-4, none));
        assert_eq!(floor_divide(NAT, 0), (0, FpFlags::INVALID));
        assert_eq!(remainder(-7, 2), (1, none));
        assert_eq!(remainder(7, -2), (-1, none));
        assert_eq!(remainder(NAT, 0), (NAT, none));
        assert_eq!(remainder(5, 0), (NAT, FpFlags::DIVIDE_BY_ZERO));
        assert_eq!(divmod(7, -2), (-4, -1, none));
        assert_eq!(divmod(5, 0), (0, NAT, FpFlags::DIVIDE_BY_ZERO));
        assert_eq!(divmod(5, NAT), (0, NAT, FpFlags::INVALID));
        for a in &INTERESTING[1..] {
            for b in INTERESTING.iter().filter(|&&b| b != NAT && b != 0) {
                let (quotient, remainder, _) = divmod(*a, *b);
                let exact = i128::from(quotient) * i128::from(*b) + i128::from(remainder);
                assert_eq!(exact, i128::from(*a));
                assert!(remainder == 0 || (remainder > 0) == (*b > 0));
                assert!(remainder.unsigned_abs() < b.unsigned_abs());
            }
        }
    }

    #[test]
    fn argmax_and_argmin() {
        assert_eq!(argmax(&[]), None);
        assert_eq!(argmax(&[3, 5, 5, 1]), Some(1));
        assert_eq!(argmin(&[3, 5, 1, 1]), Some(2));
        assert_eq!(argmax(&[i64::MIN + 1]), Some(0));
        assert_eq!(argmin(&[i64::MAX, i64::MAX]), Some(0));
        assert_eq!(argmax(&[3, NAT, 9, NAT]), Some(1));
        assert_eq!(argmin(&[3, NAT, 9, NAT]), Some(1));
        let mut values: Vec<i64> = (0..5000).map(|n| (n * 7919) % 4999).collect();
        let largest = values.iter().position(|&value| value == 4998);
        assert_eq!(argmax(&values), largest);
        values[4000] = -1;
        values[4999] = -1;
        assert_eq!(argmin(&values), Some(4000));
        values[3000] = NAT;
        values[3001] = NAT;
        assert_eq!(argmax(&values), Some(3000));
        assert_eq!(argmin(&values), Some(3000));
    }
}

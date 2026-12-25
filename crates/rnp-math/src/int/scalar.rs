//! Integer arithmetic for NumPy scalars, which reports overflow.
//!
//! Ported from `umath/scalarmath.c.src`. Each function returns the value and the
//! floating point error it amounts to, for `np.errstate` to act on; the flags of the
//! thread are not touched. The value is the same one that the array loop gives.
//!
//! What is missing here cannot fail: bitwise operations, comparisons and the shifts,
//! for which [`super::left_shift`] and [`super::right_shift`] apply to scalars too.

use super::{Int, NegativePower, wrapping_power};
use crate::fpstatus::FpFlags;

#[inline(always)]
fn overflowing<T>((value, overflow): (T, bool)) -> (T, FpFlags) {
    (value, if overflow { FpFlags::OVERFLOW } else { FpFlags::NONE })
}

/// `a + b`, wrapping around with `overflow`.
#[inline]
pub fn add<T: Int>(a: T, b: T) -> (T, FpFlags) {
    overflowing(a.overflowing_add(b))
}

/// `a - b`, wrapping around with `overflow`.
#[inline]
pub fn subtract<T: Int>(a: T, b: T) -> (T, FpFlags) {
    overflowing(a.overflowing_sub(b))
}

/// `a * b`, wrapping around with `overflow`.
#[inline]
pub fn multiply<T: Int>(a: T, b: T) -> (T, FpFlags) {
    overflowing(a.overflowing_mul(b))
}

/// `a // b`. Zero with `divide by zero` if `b` is zero; `MIN` with `overflow` for
/// `MIN // -1`.
#[inline]
pub fn floor_divide<T: Int>(a: T, b: T) -> (T, FpFlags) {
    let ((quotient, _), flags) = divmod(a, b);
    (quotient, flags)
}

/// `a % b` with the sign of `b`. Zero with `divide by zero` if `b` is zero; plain zero
/// for `MIN % -1`.
#[inline]
pub fn remainder<T: Int>(a: T, b: T) -> (T, FpFlags) {
    if b == T::ZERO {
        return (T::ZERO, FpFlags::DIVIDE_BY_ZERO);
    }
    let rem = a.wrapping_rem(b);
    let adjust = T::SIGNED && rem != T::ZERO && (a > T::ZERO) != (b > T::ZERO);
    (if adjust { rem.wrapping_add(b) } else { rem }, FpFlags::NONE)
}

/// `divmod(a, b)`: [`floor_divide`] and [`remainder`] with the flags of both.
#[inline]
pub fn divmod<T: Int>(a: T, b: T) -> ((T, T), FpFlags) {
    if b == T::ZERO {
        return ((T::ZERO, T::ZERO), FpFlags::DIVIDE_BY_ZERO);
    }
    if T::SIGNED && b == !T::ZERO && a == T::MIN {
        return ((T::MIN, T::ZERO), FpFlags::OVERFLOW);
    }
    let quotient = a.wrapping_div(b);
    let rem = a.wrapping_sub(quotient.wrapping_mul(b));
    if T::SIGNED && rem != T::ZERO && (a > T::ZERO) != (b > T::ZERO) {
        ((quotient.wrapping_sub(T::ONE), rem.wrapping_add(b)), FpFlags::NONE)
    } else {
        ((quotient, rem), FpFlags::NONE)
    }
}

/// `a ** b`, wrapping around *without* reporting it, like NumPy.
#[inline]
pub fn power<T: Int>(a: T, b: T) -> Result<T, NegativePower> {
    if b < T::ZERO { Err(NegativePower) } else { Ok(wrapping_power(a, b)) }
}

/// `-x`, wrapping around with `overflow`: for `MIN`, and every unsigned value but 0.
#[inline]
pub fn negative<T: Int>(x: T) -> (T, FpFlags) {
    overflowing(T::ZERO.overflowing_sub(x))
}

/// `abs(x)`. `MIN` wraps around to itself with `overflow`.
#[inline]
pub fn absolute<T: Int>(x: T) -> (T, FpFlags) {
    if x < T::ZERO { negative(x) } else { (x, FpFlags::NONE) }
}

/// `a / b`, which is a `float64` for scalars of every integer type.
///
/// Dividing by zero is reported through the flags of the thread, not a return value.
/// Arrays have no such loop: they are cast to `float64` first.
#[inline]
pub fn true_divide<T: Int>(a: T, b: T) -> f64 {
    a.to_f64() / b.to_f64()
}

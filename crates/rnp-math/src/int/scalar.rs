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
    (
        value,
        if overflow {
            FpFlags::OVERFLOW
        } else {
            FpFlags::NONE
        },
    )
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
    (
        if adjust { rem.wrapping_add(b) } else { rem },
        FpFlags::NONE,
    )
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
        (
            (quotient.wrapping_sub(T::ONE), rem.wrapping_add(b)),
            FpFlags::NONE,
        )
    } else {
        ((quotient, rem), FpFlags::NONE)
    }
}

/// `a ** b`, wrapping around *without* reporting it, like NumPy.
#[inline]
pub fn power<T: Int>(a: T, b: T) -> Result<T, NegativePower> {
    if b < T::ZERO {
        Err(NegativePower)
    } else {
        Ok(wrapping_power(a, b))
    }
}

/// `-x`, wrapping around with `overflow`: for `MIN`, and every unsigned value but 0.
#[inline]
pub fn negative<T: Int>(x: T) -> (T, FpFlags) {
    overflowing(T::ZERO.overflowing_sub(x))
}

/// `abs(x)`. `MIN` wraps around to itself with `overflow`.
#[inline]
pub fn absolute<T: Int>(x: T) -> (T, FpFlags) {
    if x < T::ZERO {
        negative(x)
    } else {
        (x, FpFlags::NONE)
    }
}

/// `a / b`, which is a `float64` for scalars of every integer type.
///
/// Dividing by zero is reported through the flags of the thread, not a return value.
/// Arrays have no such loop: they are cast to `float64` first.
#[inline]
pub fn true_divide<T: Int>(a: T, b: T) -> f64 {
    a.to_f64() / b.to_f64()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fpstatus;

    const NONE: FpFlags = FpFlags::NONE;
    const OVERFLOW: FpFlags = FpFlags::OVERFLOW;
    const DIVIDE: FpFlags = FpFlags::DIVIDE_BY_ZERO;

    #[test]
    fn same_as_numpy() {
        assert_eq!(add(100i8, 100), (-56, OVERFLOW));
        assert_eq!(subtract(5u8, 6), (255, OVERFLOW));
        assert_eq!(multiply(1i64 << 62, 2), (i64::MIN, OVERFLOW));
        assert_eq!(floor_divide(i8::MIN, -1), (i8::MIN, OVERFLOW));
        assert_eq!(floor_divide(-7i8, 2), (-4, NONE));
        assert_eq!(floor_divide(5i8, 0), (0, DIVIDE));
        assert_eq!(remainder(-7i8, 2), (1, NONE));
        assert_eq!(remainder(7i8, -2), (-1, NONE));
        assert_eq!(remainder(i8::MIN, -1), (0, NONE));
        assert_eq!(remainder(7u8, 0), (0, DIVIDE));
        assert_eq!(divmod(-7i8, 2), ((-4, 1), NONE));
        assert_eq!(divmod(i8::MIN, -1), ((i8::MIN, 0), OVERFLOW));
        assert_eq!(divmod(7i8, 0), ((0, 0), DIVIDE));
        assert_eq!(power(2i8, 7), Ok(-128));
        assert_eq!(power(3i8, 100), Ok(-47));
        assert_eq!(power(3u64, 41), Ok(18026252303461234787));
        assert_eq!(power(1i8, -1), Err(NegativePower));
        assert_eq!(negative(i8::MIN), (i8::MIN, OVERFLOW));
        assert_eq!(negative(5u8), (251, OVERFLOW));
        assert_eq!(negative(0u8), (0, NONE));
        assert_eq!(absolute(i8::MIN), (i8::MIN, OVERFLOW));
        assert_eq!(absolute(-5i8), (5, NONE));

        let divide = |a: i8, b: i8| fpstatus::capture(|| true_divide(a, b));
        assert_eq!(divide(1, 3), (0.3333333333333333, NONE));
        assert_eq!(divide(1, 0), (f64::INFINITY, DIVIDE));
        let (quotient, flags) = divide(0, 0);
        assert!(quotient.is_nan() && flags == FpFlags::INVALID);
    }

    /// Checks all pairs of 8-bit integers by calculating with 32 bits.
    macro_rules! check_all_pairs {
        ($t:ident) => {
            let fit = |x: i32| (x as $t, if x == x as $t as i32 { NONE } else { OVERFLOW });
            for a in $t::MIN..=$t::MAX {
                let x = a as i32;
                assert_eq!(negative(a), fit(-x));
                assert_eq!(absolute(a), fit(x.abs()));
                for b in $t::MIN..=$t::MAX {
                    let y = b as i32;
                    assert_eq!(add(a, b), fit(x + y));
                    assert_eq!(subtract(a, b), fit(x - y));
                    assert_eq!(multiply(a, b), fit(x * y));
                    if b != 0 {
                        let quotient = (x as f64 / y as f64).floor() as i32;
                        let rem = x - quotient * y;
                        let (quotient, flags) = fit(quotient);
                        assert_eq!(floor_divide(a, b), (quotient, flags));
                        assert_eq!(remainder(a, b), fit(rem));
                        assert_eq!(divmod(a, b), ((quotient, rem as $t), flags));
                    }
                    if y >= 0 {
                        assert_eq!(power(a, b), Ok(x.wrapping_pow(y as u32) as $t));
                    }
                }
            }
        };
    }

    #[test]
    fn all_small_integers() {
        check_all_pairs!(i8);
        check_all_pairs!(u8);
    }
}

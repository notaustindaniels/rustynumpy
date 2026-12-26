//! Division by a divisor that stays the same, using multiplication.
//!
//! Ported from `common/simd/intdiv.h` and `umath/loops_arithmetic.dispatch.c.src`,
//! which NumPy uses for `array // scalar`. The method is that of T. Granlund and
//! P. L. Montgomery, *Division by Invariant Integers using Multiplication*, PLDI 1994,
//! figures 4.1 (unsigned), 5.2 (signed, truncating) and 6.1 (signed, floor).

use super::Int;
use crate::fpstatus;

/// A divisor prepared for dividing many integers by it.
///
/// ```
/// use rnp_math::int::divisor::Divisor;
/// let seven = Divisor::new(7i32).unwrap();
/// assert_eq!(seven.floor_divide(-15), -3);
/// assert_eq!(seven.remainder(-15), 6);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Divisor<T> {
    divisor: T,
    /// The reciprocal, scaled, modulo `2**BITS`.
    multiplier: T,
    /// Unsigned: 0 for a divisor of 1, otherwise 1. Not used if signed.
    pre_shift: u32,
    shift: u32,
}

impl<T: Int> Divisor<T> {
    /// Prepares `divisor`. Returns `None` for zero.
    pub fn new(divisor: T) -> Option<Divisor<T>> {
        if divisor == T::ZERO {
            return None;
        }
        let d = divisor.unsigned_abs().to_u64_wrapping() as u128;
        // ceil(log2(d))
        let log2 = if d == 1 { 0 } else { (d - 1).ilog2() + 1 };
        let bits = T::BITS;
        Some(if T::SIGNED {
            let log2 = log2.max(1);
            let multiplier = (1u128 << (bits + log2 - 1)) / d + 1;
            Divisor {
                divisor,
                multiplier: T::from_u64_wrapping(multiplier as u64),
                pre_shift: 0,
                shift: log2 - 1,
            }
        } else {
            let multiplier = (((1u128 << log2) - d) << bits) / d + 1;
            Divisor {
                divisor,
                multiplier: T::from_u64_wrapping(multiplier as u64),
                pre_shift: log2.min(1),
                shift: log2.max(1) - 1,
            }
        })
    }

    /// The divisor itself.
    #[inline(always)]
    pub fn get(self) -> T {
        self.divisor
    }

    /// The quotient rounded towards negative infinity. `MIN // -1` is `MIN`; unlike
    /// [`super::floor_divide`] this does not raise `overflow` for it.
    #[inline(always)]
    pub fn floor_divide(self, a: T) -> T {
        if !T::SIGNED {
            let high = self.multiplier.mul_high(a);
            let sum = high.wrapping_add(a.wrapping_sub(high).wrapping_shr(self.pre_shift));
            return sum.wrapping_shr(self.shift);
        }
        // Reduce to a truncating division: if the exact quotient is negative, move `a`
        // one step towards zero, divide, and subtract one.
        let one_if = |condition: bool| if condition { T::ONE } else { T::ZERO };
        let divisor_negative = one_if(self.divisor < T::ZERO);
        let a_negative = one_if(a < divisor_negative);
        let n = a.wrapping_add(a_negative.wrapping_sub(divisor_negative));
        self.trunc_divide(n)
            .wrapping_sub(a_negative ^ divisor_negative)
    }

    /// Signed division rounding towards zero.
    #[inline(always)]
    fn trunc_divide(self, n: T) -> T {
        let sign = |x: T| x.wrapping_shr(T::BITS - 1);
        let q = n.wrapping_add(self.multiplier.mul_high(n));
        let q = q.wrapping_shr(self.shift).wrapping_sub(sign(n));
        let divisor_sign = sign(self.divisor);
        (q ^ divisor_sign).wrapping_sub(divisor_sign)
    }

    /// The remainder of [`Self::floor_divide`], with the sign of the divisor.
    #[inline(always)]
    pub fn remainder(self, a: T) -> T {
        a.wrapping_sub(self.floor_divide(a).wrapping_mul(self.divisor))
    }
}

/// `np.floor_divide(src, divisor, out=dst)` for a scalar divisor, raising the same
/// flags as [`super::floor_divide`].
///
/// # Panics
/// If the lengths differ.
pub fn floor_divide_slice<T: Int>(src: &[T], divisor: T, dst: &mut [T]) {
    assert_eq!(src.len(), dst.len());
    let Some(d) = Divisor::new(divisor) else {
        dst.fill(T::ZERO);
        if !dst.is_empty() {
            fpstatus::raise_divide_by_zero();
        }
        return;
    };
    if T::SIGNED && divisor == !T::ZERO {
        let mut overflow = false;
        for (x, out) in src.iter().zip(dst) {
            overflow |= *x == T::MIN;
            *out = x.wrapping_neg();
        }
        if overflow {
            fpstatus::raise_overflow();
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        /// The same loop, vectorised for AVX2.
        #[target_feature(enable = "avx2")]
        fn avx2<T: Int>(src: &[T], d: Divisor<T>, dst: &mut [T]) {
            for (x, out) in src.iter().zip(dst) {
                *out = d.floor_divide(*x);
            }
        }
        if crate::simd::level() >= crate::simd::Level::X86V3 {
            // SAFETY: that level includes AVX2.
            return unsafe { avx2(src, d, dst) };
        }
    }
    for (x, out) in src.iter().zip(dst) {
        *out = d.floor_divide(*x);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fpstatus::FpFlags;
    use crate::int;

    fn check<T: Int>(numbers: &[T]) {
        for &b in numbers {
            let Some(divisor) = Divisor::new(b) else {
                assert_eq!(b, T::ZERO);
                continue;
            };
            assert_eq!(divisor.get(), b);
            let expected: Vec<T> = numbers.iter().map(|&a| int::floor_divide(a, b)).collect();
            for (&a, &quotient) in numbers.iter().zip(&expected) {
                assert_eq!(divisor.floor_divide(a), quotient, "{a} // {b}");
                assert_eq!(divisor.remainder(a), int::remainder(a, b), "{a} % {b}");
            }
            let mut quotients = vec![T::ZERO; numbers.len()];
            let ((), flags) = fpstatus::capture(|| floor_divide_slice(numbers, b, &mut quotients));
            assert_eq!(quotients, expected);
            let overflow = T::SIGNED && b == !T::ZERO && numbers.contains(&T::MIN);
            assert_eq!(
                flags,
                if overflow {
                    FpFlags::OVERFLOW
                } else {
                    FpFlags::NONE
                }
            );
        }
    }

    #[test]
    fn all_small_integers() {
        check(&(i8::MIN..=i8::MAX).collect::<Vec<_>>());
        check(&(u8::MIN..=u8::MAX).collect::<Vec<_>>());
    }

    /// Numbers that differ little from a power of two, or from a fraction of the largest.
    #[test]
    fn large_integers() {
        fn numbers<T: Int>() -> Vec<T> {
            let mut some = vec![];
            let centers = (0..T::BITS).map(|n| T::ONE.wrapping_shl(n));
            let fractions = [3, 7, 10, 1000].map(|n| T::MAX.wrapping_div(T::from_u64_wrapping(n)));
            for x in centers.chain([T::ZERO, T::MIN, T::MAX]).chain(fractions) {
                for x in [x, x.wrapping_neg()] {
                    some.extend([x.wrapping_sub(T::ONE), x, x.wrapping_add(T::ONE)]);
                }
            }
            some.sort();
            some.dedup();
            some
        }
        // 1000 does not fit into the 8-bit types.
        check(&numbers::<i16>());
        check(&numbers::<u16>());
        check(&numbers::<i32>());
        check(&numbers::<u32>());
        check(&numbers::<i64>());
        check(&numbers::<u64>());
    }

    #[test]
    fn division_by_zero() {
        let mut quotients = [7u16; 3];
        let ((), flags) = fpstatus::capture(|| floor_divide_slice(&[1, 2, 3], 0, &mut quotients));
        assert_eq!((quotients, flags), ([0; 3], FpFlags::DIVIDE_BY_ZERO));
        let ((), flags) = fpstatus::capture(|| floor_divide_slice(&[], 0u16, &mut []));
        assert_eq!(flags, FpFlags::NONE);
    }
}

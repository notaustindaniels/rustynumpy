//! `np.floor_divide`, `np.remainder`, `np.divmod` and `np.fmod` for integers.
//!
//! Ported from `loops.c.src`, `loops_arithmetic.dispatch.c.src` and
//! `loops_modulo.dispatch.c.src`. Division is one of the slowest instructions, so if all
//! elements have the same divisor, they are multiplied by its reciprocal instead.

use super::drive::{Column, binary_in_order, broadcast_value, independent, unary};
use super::isa::Body;
use crate::math::fpstatus;
use crate::math::int::divisor::Divisor;
use crate::math::int::{self, Int};
use std::marker::PhantomData;

/// Shorter loops do not use a reciprocal, because computing one takes as long as a few
/// divisions.
const MANY: usize = 8;

/// The divisor, if it is not zero and the same for so many elements that its reciprocal
/// pays off. None of the elements depends on the result for another one then.
///
/// # Safety
/// The operands must be valid for `n` elements.
#[inline(always)]
unsafe fn constant_divisor<T: Int>(
    a: (*const u8, isize),
    b: (*const u8, isize),
    r: (*mut u8, isize),
    n: usize,
) -> Option<T> {
    if n < MANY || !independent::<T, T>(a, r, n) {
        return None;
    }
    // SAFETY: forwarded from the caller.
    unsafe { broadcast_value::<T, T>(b, r, n) }.filter(|&divisor| divisor != T::ZERO)
}

/// The loop of `np.floor_divide`.
#[derive(Clone, Copy)]
pub(super) struct FloorDivide<T>(PhantomData<T>);

impl<T> FloorDivide<T> {
    pub(super) const NEW: Self = FloorDivide(PhantomData);
}

impl<T: Int> Body for FloorDivide<T> {
    #[inline(always)]
    unsafe fn run<const WIDTH: usize>(self, args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        let n = dims[0] as usize;
        let a = (args[0].cast_const(), steps[0]);
        let b = (args[1].cast_const(), steps[1]);
        let r = (args[2], steps[2]);
        let size = size_of::<T>() as isize;
        // SAFETY: forwarded from the caller.
        unsafe {
            let Some(divisor) = constant_divisor::<T>(a, b, r, n) else {
                return binary_in_order(a, b, r, n, |x: T, y: T| match rounded_down(x, y) {
                    Some((quotient, _)) => quotient,
                    None => int::floor_divide(x, y),
                });
            };
            if T::SIGNED && divisor == !T::ZERO {
                // Before the loop, because the result may replace the input.
                let overflow =
                    Column::<T>::new(a.0, a.1, n).fold(false, |any, x| any | (x == T::MIN));
                unary(a, r, n, |x: T| x.wrapping_neg());
                if overflow {
                    fpstatus::raise_overflow();
                }
                return;
            }
            #[cfg(target_arch = "x86_64")]
            if T::BITS == 64 && WIDTH >= 32 && a.1 == size && r.1 == size {
                return quotients::divide::<T, WIDTH>(a.0.cast(), divisor, r.0.cast(), n);
            }
            if let Some(divisor) = Divisor::new(divisor) {
                unary(a, r, n, |x: T| divisor.floor_divide(x));
            }
        }
    }
}

/// `np.remainder`
///
/// # Safety
/// As for a [`Kernel`](crate::ufunc::Kernel).
#[inline(always)]
pub(super) unsafe fn remainder<T: Int>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let n = dims[0] as usize;
    let a = (args[0].cast_const(), steps[0]);
    let b = (args[1].cast_const(), steps[1]);
    let r = (args[2], steps[2]);
    // SAFETY: forwarded from the caller.
    unsafe {
        match constant_divisor::<T>(a, b, r, n).and_then(Divisor::new) {
            Some(divisor) => unary(a, r, n, |x: T| divisor.remainder(x)),
            None => binary_in_order(a, b, r, n, |x: T, y: T| match rounded_down(x, y) {
                Some((_, remainder)) => remainder,
                None => int::remainder(x, y),
            }),
        }
    }
}

/// `np.divmod` for two numbers.
#[inline(always)]
pub(super) fn divmod<T: Int>(a: T, b: T) -> (T, T) {
    rounded_down(a, b).unwrap_or_else(|| int::divmod(a, b))
}

/// `np.fmod` for two numbers.
#[inline(always)]
pub(super) fn fmod<T: Int>(a: T, b: T) -> T {
    if is_special(b) {
        int::fmod(a, b)
    } else {
        rounded_to_zero(a, b).1
    }
}

/// Whether divisions by the number need care: 0, which gives neither a quotient nor a
/// remainder, and -1, for which the quotient may not fit into the type.
#[inline(always)]
fn is_special<T: Int>(divisor: T) -> bool {
    divisor == T::ZERO || T::SIGNED && divisor == !T::ZERO
}

/// The quotient, rounded towards negative infinity, and the remainder that goes with it.
/// `None` for [special](is_special) divisors.
///
/// Whether the results of the division have to be corrected depends on the signs, and that
/// is as hard to predict as they are. So this does without a branch for it.
#[inline(always)]
fn rounded_down<T: Int>(a: T, b: T) -> Option<(T, T)> {
    if is_special(b) {
        return None;
    }
    let (quotient, remainder) = rounded_to_zero(a, b);
    if !T::SIGNED {
        return Some((quotient, remainder));
    }
    // -1 if there is a remainder and its sign is not that of the divisor, else 0. The sign
    // bit of the first factor says whether the signs differ, that of the second whether
    // there is a remainder.
    let correction =
        ((remainder ^ b) & (remainder | remainder.wrapping_neg())).wrapping_shr(T::BITS - 1);
    Some((
        quotient.wrapping_add(correction),
        remainder.wrapping_add(b & correction),
    ))
}

/// The quotient and the remainder of C's division. The divisor must not be
/// [special](is_special).
#[inline(always)]
fn rounded_to_zero<T: Int>(a: T, b: T) -> (T, T) {
    if T::SIGNED && T::BITS == 16 {
        // On x86 the instruction for 16 bits keeps the upper parts of the registers, and so
        // each division would wait for the one before.
        let (a, b) = (a.to_u64_wrapping() as i32, b.to_u64_wrapping() as i32);
        let narrow = |x: i32| T::from_u64_wrapping(x as u64);
        return (narrow(a.wrapping_div(b)), narrow(a.wrapping_rem(b)));
    }
    (a.wrapping_div(b), a.wrapping_rem(b))
}

/// Quotients of 64-bit integers.
///
/// Multiplying by a reciprocal needs the upper half of the product. For smaller types the
/// compiler vectorises that by itself, but there is no instruction for vectors of 128-bit
/// products. Like NumPy (`npyv__mullhi_u64`), this makes them out of products of 32-bit
/// halves.
#[cfg(target_arch = "x86_64")]
mod quotients {
    use crate::math::int::Int;
    use std::arch::asm;
    use std::arch::x86_64::*;

    /// A divisor prepared for dividing unsigned numbers by it. This is the method of
    /// [`Divisor`](crate::math::int::divisor::Divisor).
    #[derive(Clone, Copy)]
    struct Reciprocal {
        multiplier: u64,
        pre_shift: u32,
        shift: u32,
    }

    impl Reciprocal {
        /// The divisor must not be zero.
        fn new(divisor: u64) -> Reciprocal {
            let bits = u64::BITS - (divisor - 1).leading_zeros();
            let divisor = divisor as u128;
            Reciprocal {
                multiplier: ((((1u128 << bits) - divisor) << 64) / divisor + 1) as u64,
                pre_shift: bits.min(1),
                shift: bits.max(1) - 1,
            }
        }
    }

    /// `np.floor_divide(a, divisor)` for `n` contiguous numbers of 64 bits and vectors of
    /// `WIDTH` bytes, 32 or 64.
    ///
    /// # Safety
    /// `a` and `r` must be valid for `n` elements and either the same or without overlap.
    /// The divisor must be neither 0 nor -1. The CPU must have the instructions for the
    /// vectors.
    #[inline(always)]
    pub(super) unsafe fn divide<T: Int, const WIDTH: usize>(
        a: *const T,
        divisor: T,
        r: *mut T,
        n: usize,
    ) {
        debug_assert_eq!(T::BITS, 64);
        let (a, r) = (a.cast(), r.cast());
        let reciprocal = Reciprocal::new(divisor.unsigned_abs().to_u64_wrapping());
        // SAFETY: forwarded from the caller.
        unsafe {
            match (T::SIGNED, WIDTH) {
                (true, 64) => divide_512::<true>(a, reciprocal, divisor < T::ZERO, r, n),
                (true, _) => divide_256::<true>(a, reciprocal, divisor < T::ZERO, r, n),
                (false, 64) => divide_512::<false>(a, reciprocal, false, r, n),
                (false, _) => divide_256::<false>(a, reciprocal, false, r, n),
            }
        }
    }

    /// Defines [`divide`] for vectors of one size.
    macro_rules! implement {
        (
            $name:ident, $features:literal, $vector:ty, $register:ident, $lanes:literal;
            $load:ident, $store:ident, $splat:ident, $add:ident, $sub:ident,
            $and:ident, $and_not:ident, $xor:ident, $shift_right:ident;
            |$x:ident| $sign:expr
        ) => {
            /// See [`divide`]. The reciprocal is that of the absolute value of the divisor.
            #[target_feature(enable = $features)]
            unsafe fn $name<const SIGNED: bool>(
                a: *const i64,
                reciprocal: Reciprocal,
                divisor_is_negative: bool,
                r: *mut i64,
                n: usize,
            ) {
                let count = |n: u32| _mm_cvtsi32_si128(n as i32);
                let (pre_shift, shift) = (count(reciprocal.pre_shift), count(reciprocal.shift));
                let half = count(32);
                let lower_half = $splat(0xffff_ffff);
                let multiplier = $splat(reciprocal.multiplier as i64);
                let multiplier_high = $shift_right(multiplier, half);
                let divisor_sign = $splat(-(divisor_is_negative as i64));

                // The products of the lower halves of the elements. The compiler takes the
                // intrinsic for a multiplication of 64-bit numbers, which it may move away
                // from the proof that their upper halves do not count. Then it is slow.
                let multiply = |x: $vector, y: $vector| -> $vector {
                    let product;
                    // SAFETY: an instruction without side effects that this function may use.
                    unsafe {
                        asm!(
                            "vpmuludq {}, {}, {}",
                            lateout($register) product,
                            in($register) x,
                            in($register) y,
                            options(pure, nomem, nostack, preserves_flags),
                        )
                    };
                    product
                };
                let unsigned = |x: $vector| -> $vector {
                    let x_high = $shift_right(x, half);
                    let low = multiply(x, multiplier);
                    let middle = $add(multiply(x, multiplier_high), $shift_right(low, half));
                    let other_middle =
                        $add(multiply(x_high, multiplier), $and(middle, lower_half));
                    let high = $add(
                        multiply(x_high, multiplier_high),
                        $add($shift_right(middle, half), $shift_right(other_middle, half)),
                    );
                    let half_way = $shift_right($sub(x, high), pre_shift);
                    $shift_right($add(high, half_way), shift)
                };
                let quotient = |x: $vector| -> $vector {
                    if !SIGNED {
                        return unsigned(x);
                    }
                    // Negate both numbers if the divisor is negative. For `x < 0` the
                    // quotient is `!(!x / divisor)`, which rounds down. -MIN is not negative
                    // although it looks like that, and as an unsigned number it is right.
                    let negated = $sub($xor(x, divisor_sign), divisor_sign);
                    let $x = $and_not($and(x, divisor_sign), negated);
                    let sign = $sign;
                    $xor(unsigned($xor(negated, sign)), sign)
                };

                let mut i = 0;
                while n - i >= $lanes {
                    // SAFETY: `a` and `r` have as many elements left.
                    unsafe { $store(r.add(i).cast(), quotient($load(a.add(i).cast()))) };
                    i += $lanes;
                }
                if i < n {
                    let mut rest = [0i64; $lanes];
                    // SAFETY: as above.
                    unsafe {
                        a.add(i).copy_to_nonoverlapping(rest.as_mut_ptr(), n - i);
                        let quotients = quotient($load(rest.as_ptr().cast()));
                        $store(rest.as_mut_ptr().cast(), quotients);
                        rest.as_ptr().copy_to_nonoverlapping(r.add(i), n - i);
                    }
                }
            }
        };
    }

    implement! {
        divide_256, "avx2", __m256i, ymm_reg, 4;
        _mm256_loadu_si256, _mm256_storeu_si256, _mm256_set1_epi64x, _mm256_add_epi64,
        _mm256_sub_epi64, _mm256_and_si256, _mm256_andnot_si256, _mm256_xor_si256,
        _mm256_srl_epi64;
        |x| _mm256_cmpgt_epi64(_mm256_setzero_si256(), x)
    }

    implement! {
        divide_512, "avx512f", __m512i, zmm_reg, 8;
        _mm512_loadu_si512, _mm512_storeu_si512, _mm512_set1_epi64, _mm512_add_epi64,
        _mm512_sub_epi64, _mm512_and_si512, _mm512_andnot_si512, _mm512_xor_si512,
        _mm512_srl_epi64;
        |x| _mm512_srai_epi64::<63>(x)
    }
}

//! Multiplication by and division of floating point numbers and timedeltas, and
//! integer division.
//!
//! Flags are determined from the operands instead of being left to the hardware:
//! vectorised loops calculate with elements that turn out to be NaT, and must not
//! raise anything for them.

use super::drive::{Overflow, binary, checked, checked_from, fill, read, unary, write};
use super::ops::{multiply_int, to_f64};
use crate::datetime::ops::{divide_float, isnat, multiply_float};
use crate::datetime::{NAT, fpflags};
use crate::math::fpstatus::{self, FpFlags};

/// Below this many elements it does not pay to prepare a constant operand.
const MIN_COUNT: isize = 12;

/// Replaces the flags raised by instructions since `before` was read. This does what
/// [`fpstatus::suppress`] does, without a closure that would not be compiled for the
/// instruction set of the caller.
#[inline(always)]
fn replace_flags(before: FpFlags, raised: FpFlags) {
    if fpstatus::get() != before {
        fpstatus::clear();
    }
    fpstatus::raise(before | raised);
}

/// The given flags if the condition is met.
#[inline(always)]
fn when(condition: bool, flags: FpFlags) -> FpFlags {
    if condition { flags } else { FpFlags::NONE }
}

/// `TIMEDELTA_mq_m_multiply`
///
/// # Safety
/// See [`Kernel`](crate::ufunc::Kernel), like for all functions here.
#[inline(always)]
pub(super) unsafe fn multiply_by_int(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<(), Overflow> {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if steps[1] != 0 || dims[0] < MIN_COUNT {
            return checked_from(0, args, dims, steps, multiply_int);
        }
        let factor: i64 = read(args[1], 0, 0);
        // Any larger value has a product of at least 2**63 in magnitude.
        let limit = match factor {
            0 => i64::MAX,
            _ => (i64::MAX as u64 / factor.unsigned_abs()) as i64,
        };
        checked(args, dims, steps, |td, _| {
            let nat = isnat(td);
            let product = if nat { NAT } else { td.wrapping_mul(factor) };
            (product, !nat & ((td > limit) | (td < -limit)))
        })
    }
}

/// `TIMEDELTA_qm_m_multiply`
///
/// # Safety
/// See [`multiply_by_int`].
#[inline(always)]
pub(super) unsafe fn multiply_int_by(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<(), Overflow> {
    // SAFETY: guaranteed by the caller. The product does not depend on the order.
    unsafe {
        multiply_by_int(
            &[args[1], args[0], args[2]],
            dims,
            &[steps[1], steps[0], steps[2]],
        )
    }
}

/// `TIMEDELTA_md_m_multiply`
///
/// # Safety
/// See [`multiply_by_int`].
#[inline(always)]
pub(super) unsafe fn multiply_by_float(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let before = fpstatus::get();
    let mut flags = fpflags::FpFlags::NONE;
    // SAFETY: guaranteed by the caller.
    unsafe {
        binary(args, dims, steps, |td: i64, factor: f64| {
            let (result, raised) = multiply_float(td, factor);
            flags |= raised;
            result
        });
    }
    replace_flags(before, FpFlags(flags.0));
}

/// `TIMEDELTA_dm_m_multiply`
///
/// # Safety
/// See [`multiply_by_int`].
#[inline(always)]
pub(super) unsafe fn multiply_float_by(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // SAFETY: guaranteed by the caller. The product does not depend on the order.
    unsafe {
        multiply_by_float(
            &[args[1], args[0], args[2]],
            dims,
            &[steps[1], steps[0], steps[2]],
        );
    }
}

/// `TIMEDELTA_md_m_divide`
///
/// # Safety
/// See [`multiply_by_int`].
#[inline(always)]
pub(super) unsafe fn divide_by_float(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let before = fpstatus::get();
    let mut flags = fpflags::FpFlags::NONE;
    // SAFETY: guaranteed by the caller.
    unsafe {
        binary(args, dims, steps, |td: i64, divisor: f64| {
            let (result, raised) = divide_float(td, divisor);
            flags |= raised;
            result
        });
    }
    replace_flags(before, FpFlags(flags.0));
}

/// `TIMEDELTA_mm_d_divide`
///
/// # Safety
/// See [`multiply_by_int`].
#[inline(always)]
pub(super) unsafe fn divide(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let before = fpstatus::get();
    let (mut zero_by_zero, mut by_zero) = (false, false);
    // SAFETY: guaranteed by the caller.
    unsafe {
        binary(args, dims, steps, |a: i64, b: i64| {
            let nat = isnat(a) | isnat(b);
            zero_by_zero |= (b == 0) & (a == 0);
            by_zero |= (b == 0) & (a != 0) & !nat;
            let quotient = to_f64(a) / to_f64(b);
            if nat { f64::NAN } else { quotient }
        });
    }
    let raised = when(zero_by_zero, FpFlags::INVALID) | when(by_zero, FpFlags::DIVIDE_BY_ZERO);
    replace_flags(before, raised);
}

/// Whether a loop divides everything by the same number: it has elements, and the step
/// of the divisor is zero.
#[inline(always)]
fn has_constant_divisor(dims: &[isize], steps: &[isize]) -> bool {
    dims[0] > 0 && steps[1] == 0
}

/// A divisor prepared for dividing many timedeltas by it.
///
/// Division becomes a multiplication by the scaled reciprocal (T. Granlund and P. L.
/// Montgomery, *Division by Invariant Integers using Multiplication*, PLDI 1994). A
/// multiplier of 64 bits is always precise enough here because timedeltas are less than
/// 2**63 in magnitude, NaT aside.
#[derive(Clone, Copy)]
struct Reciprocal {
    /// `2**(64 + shift) / |divisor|`, rounded up.
    multiplier: u64,
    shift: u32,
    divisor: i64,
}

impl Reciprocal {
    /// `None` if the divisor is -1, 0 or 1.
    fn new(divisor: i64) -> Option<Reciprocal> {
        let magnitude = divisor.unsigned_abs();
        if magnitude < 2 {
            return None;
        }
        // The logarithm to base 2, rounded up: from 1 to 63.
        let bits = u64::BITS - (magnitude - 1).leading_zeros();
        let multiplier = (1u128 << (63 + bits)) / u128::from(magnitude) + 1;
        Some(Reciprocal {
            multiplier: multiplier as u64,
            shift: bits - 1,
            divisor,
        })
    }

    /// `n / |divisor|` for `n < 2**63`.
    #[inline(always)]
    fn divide(self, n: u64) -> u64 {
        // The upper half of the product, from halves of the factors: there are vector
        // instructions for multiplying those, but not for whole ones.
        const LOW: u64 = u32::MAX as u64;
        let (n0, n1) = (n & LOW, n >> 32);
        let (m0, m1) = (self.multiplier & LOW, self.multiplier >> 32);
        let cross = (n0 * m1).wrapping_add((n0 * m0) >> 32);
        let middle = (n1 * m0).wrapping_add(cross & LOW);
        let high = (n1 * m1)
            .wrapping_add(cross >> 32)
            .wrapping_add(middle >> 32);
        high >> self.shift
    }

    /// `n / divisor`, rounded toward zero. Any number for NaT.
    #[inline(always)]
    fn divide_trunc(self, n: i64) -> i64 {
        let sign = (n ^ self.divisor) >> 63;
        let quotient = self.divide(n.unsigned_abs()) as i64;
        (quotient ^ sign).wrapping_sub(sign)
    }

    /// `n / divisor`, rounded toward negative infinity. Any number for NaT.
    #[inline(always)]
    fn divide_floor(self, n: i64) -> i64 {
        let divisor_sign = self.divisor >> 63;
        let n = (n ^ divisor_sign).wrapping_sub(divisor_sign);
        // With a positive divisor d, n / d rounds to !(!n / d) if n is negative, and
        // !n is not negative then.
        let sign = n >> 63;
        self.divide((n ^ sign) as u64) as i64 ^ sign
    }

    /// The remainder of [`Self::divide_floor`], with the sign of the divisor.
    #[inline(always)]
    fn remainder(self, n: i64) -> i64 {
        n.wrapping_sub(self.divide_floor(n).wrapping_mul(self.divisor))
    }
}

/// The constant divisor of a loop, prepared for many elements. `None` if it is not
/// constant, or not worth the effort, or if it is zero or NaT.
///
/// # Safety
/// See [`multiply_by_int`].
#[inline(always)]
unsafe fn constant_reciprocal(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Option<Reciprocal> {
    if !has_constant_divisor(dims, steps) || dims[0] < MIN_COUNT {
        return None;
    }
    // SAFETY: guaranteed by the caller.
    let divisor: i64 = unsafe { read(args[1], 0, 0) };
    if isnat(divisor) {
        None
    } else {
        Reciprocal::new(divisor)
    }
}

/// `TIMEDELTA_mq_m_divide`: rounds toward zero.
///
/// Raises "divide by zero" only if the divisor is constant.
///
/// # Safety
/// See [`multiply_by_int`].
#[inline(always)]
pub(super) unsafe fn divide_by_int(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if has_constant_divisor(dims, steps) {
            let divisor: i64 = read(args[1], 0, 0);
            if divisor == 0 {
                fpstatus::raise_divide_by_zero();
                return fill(args[2], dims[0], steps[2], NAT);
            }
            if dims[0] >= MIN_COUNT
                && let Some(divisor) = Reciprocal::new(divisor)
            {
                return unary(
                    [args[0], args[2]],
                    dims[0],
                    [steps[0], steps[2]],
                    |td: i64| {
                        if isnat(td) {
                            NAT
                        } else {
                            divisor.divide_trunc(td)
                        }
                    },
                );
            }
        }
        binary(args, dims, steps, |td: i64, divisor: i64| {
            if isnat(td) || divisor == 0 {
                NAT
            } else {
                td.wrapping_div(divisor)
            }
        });
    }
}

/// Quotient and remainder, rounding the quotient toward negative infinity. The
/// divisor must not be zero.
#[inline(always)]
fn floor_div_rem(a: i64, b: i64) -> (i64, i64) {
    let (quotient, rem) = (a.wrapping_div(b), a.wrapping_rem(b));
    if rem != 0 && (rem ^ b) < 0 {
        (quotient - 1, rem + b)
    } else {
        (quotient, rem)
    }
}

/// `TIMEDELTA_mm_m_remainder`: with the sign of the divisor.
///
/// # Safety
/// See [`multiply_by_int`].
#[inline(always)]
pub(super) unsafe fn remainder(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if let Some(divisor) = constant_reciprocal(args, dims, steps) {
            return unary(
                [args[0], args[2]],
                dims[0],
                [steps[0], steps[2]],
                |a: i64| {
                    if isnat(a) { NAT } else { divisor.remainder(a) }
                },
            );
        }
        let mut by_zero = false;
        binary(args, dims, steps, |a: i64, b: i64| {
            if isnat(a) || isnat(b) {
                NAT
            } else if b == 0 {
                by_zero = true;
                NAT
            } else {
                floor_div_rem(a, b).1
            }
        });
        if by_zero {
            fpstatus::raise_divide_by_zero();
        }
    }
}

/// `TIMEDELTA_mm_q_floor_divide`
///
/// # Safety
/// See [`multiply_by_int`].
#[inline(always)]
pub(super) unsafe fn floor_divide(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let (mut invalid, mut by_zero) = (false, false);
    // SAFETY: guaranteed by the caller.
    unsafe {
        if has_constant_divisor(dims, steps) {
            // Such a divisor decides about the flags alone, even if there are NaTs.
            let divisor: i64 = read(args[1], 0, 0);
            if divisor == 0 || isnat(divisor) {
                let zero = divisor == 0;
                fpstatus::raise(if zero {
                    FpFlags::DIVIDE_BY_ZERO
                } else {
                    FpFlags::INVALID
                });
                return fill(args[2], dims[0], steps[2], 0i64);
            }
        }
        if let Some(divisor) = constant_reciprocal(args, dims, steps) {
            unary(
                [args[0], args[2]],
                dims[0],
                [steps[0], steps[2]],
                |a: i64| {
                    invalid |= isnat(a);
                    if isnat(a) { 0 } else { divisor.divide_floor(a) }
                },
            );
        } else {
            binary(args, dims, steps, |a: i64, b: i64| {
                if isnat(a) || isnat(b) {
                    invalid = true;
                    0
                } else if b == 0 {
                    by_zero = true;
                    0
                } else {
                    floor_div_rem(a, b).0
                }
            });
        }
    }
    fpstatus::raise(when(invalid, FpFlags::INVALID) | when(by_zero, FpFlags::DIVIDE_BY_ZERO));
}

/// `TIMEDELTA_mm_qm_divmod`
///
/// # Safety
/// See [`multiply_by_int`].
#[inline(always)]
pub(super) unsafe fn divmod(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let (mut invalid, mut by_zero) = (false, false);
    // SAFETY: guaranteed by the caller.
    unsafe {
        let divisor = constant_reciprocal(args, dims, steps);
        for i in 0..dims[0] {
            let (a, b): (i64, i64) = (read(args[0], i, steps[0]), read(args[1], i, steps[1]));
            let (quotient, rem) = if isnat(a) || isnat(b) {
                invalid = true;
                (0, NAT)
            } else if b == 0 {
                by_zero = true;
                (0, NAT)
            } else if let Some(divisor) = divisor {
                let quotient = divisor.divide_floor(a);
                (quotient, a.wrapping_sub(quotient.wrapping_mul(b)))
            } else {
                floor_div_rem(a, b)
            };
            write(args[2], i, steps[2], quotient);
            write(args[3], i, steps[3], rem);
        }
    }
    fpstatus::raise(when(invalid, FpFlags::INVALID) | when(by_zero, FpFlags::DIVIDE_BY_ZERO));
}

/// `a / divisor`, rounded toward zero and toward negative infinity.
#[cfg(test)]
pub(super) fn reciprocal_quotients(a: i64, divisor: i64) -> (i64, i64) {
    let divisor = Reciprocal::new(divisor).unwrap();
    (divisor.divide_trunc(a), divisor.divide_floor(a))
}

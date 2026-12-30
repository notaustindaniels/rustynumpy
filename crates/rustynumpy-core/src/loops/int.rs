//! Loops for the integer types.
//!
//! Ported from the integer sections of `loops.c.src`, `loops_autovec.dispatch.c.src`,
//! `loops_comparison.dispatch.c.src`, `loops_minmax.dispatch.c.src` and
//! `loops_unary.dispatch.c.src`.

use super::division::{FloorDivide, divmod, fmod, remainder};
use super::drive::{
    Column, broadcast_value, custom, fill, independent, map, map_in_order, preserving_flags, quiet,
    reducing, unary, zip, zip_commutative, zip_in_order, zip2_in_order,
};
use super::isa::{Selected, avx2, avx512, avx512_exchanged, plain};
use crate::error::{Error, Result};
use crate::math::int::{self, Int};
use crate::ufunc::{LoopCtx, LoopFn};

/// The loop of a ufunc whose inputs are all of type `T`.
pub(super) fn get<T: Int>(ufunc: &str) -> Option<Selected> {
    if let Some(func) = sign_agnostic::<T::Unsigned>(ufunc) {
        return Some(func);
    }
    Some(match ufunc {
        "floor_divide" => avx512(FloorDivide::<T>::NEW),
        "remainder" => avx512(custom!(remainder::<T: Int>)),
        "divmod" => plain(zip2_in_order::<false, _, _, _, _, _>(divmod::<T>)),
        "fmod" => plain(zip_in_order(fmod::<T>)),
        "power" => Selected::plain(LoopFn::Strided(power::<T>)),
        "gcd" => avx2(reducing(
            zip_in_order(int::gcd::<T>),
            |mut acc, b: Column<T>| {
                for i in 0..b.len() {
                    acc = int::gcd(acc, b.get(i));
                    if acc == T::ONE {
                        // Nothing can change that any more.
                        break;
                    }
                }
                acc
            },
        )),
        "lcm" => avx2(zip_in_order(int::lcm::<T>)),
        "right_shift" => avx512(zip(int::right_shift::<T>)),
        "absolute" if !T::SIGNED => copy::<T>(),
        "absolute" => avx512(map(int::absolute::<T>)),
        "sign" => avx512(map(int::sign::<T>)),
        "reciprocal" => plain(map_in_order(int::reciprocal::<T>)),
        "bitwise_count" => avx512(map(int::bitwise_count::<T>)),
        "maximum" | "fmax" => avx512(reducing(
            zip_commutative(int::maximum::<T>),
            |acc, b: Column<T>| b.fold(acc, int::maximum),
        )),
        "minimum" | "fmin" => avx512(reducing(
            zip_commutative(int::minimum::<T>),
            |acc, b: Column<T>| b.fold(acc, int::minimum),
        )),
        "less" => avx512(zip(|a: T, b: T| (a < b) as u8)),
        "less_equal" => avx512(zip(|a: T, b: T| (a <= b) as u8)),
        "greater" => avx512_exchanged(zip(|a: T, b: T| (a < b) as u8)),
        "greater_equal" => avx512_exchanged(zip(|a: T, b: T| (a <= b) as u8)),
        _ => return None,
    })
}

/// The loops that do the same to the bits of signed and unsigned integers.
fn sign_agnostic<U: Int>(ufunc: &str) -> Option<Selected> {
    Some(match ufunc {
        "add" => avx2(reducing(
            zip_commutative(|a: U, b: U| a.wrapping_add(b)),
            |acc, b: Column<U>| b.fold(acc, |acc, x| acc.wrapping_add(x)),
        )),
        "subtract" => avx2(reducing(
            zip(|a: U, b: U| a.wrapping_sub(b)),
            |acc, b: Column<U>| b.fold(acc, |acc, x| acc.wrapping_sub(x)),
        )),
        "multiply" => avx512(reducing(
            zip_commutative(|a: U, b: U| a.wrapping_mul(b)),
            |acc, b: Column<U>| b.fold(acc, |acc, x| acc.wrapping_mul(x)),
        )),
        "bitwise_and" => avx2(reducing(
            zip_commutative(|a: U, b: U| a & b),
            |acc, b: Column<U>| b.fold(acc, |acc, x| acc & x),
        )),
        "bitwise_or" => avx2(reducing(
            zip_commutative(|a: U, b: U| a | b),
            |acc, b: Column<U>| b.fold(acc, |acc, x| acc | x),
        )),
        "bitwise_xor" => avx2(reducing(
            zip_commutative(|a: U, b: U| a ^ b),
            |acc, b: Column<U>| b.fold(acc, |acc, x| acc ^ x),
        )),
        "invert" => avx2(map(|x: U| !x)),
        // NumPy clears the flags for the wider types, because of what some compilers make of
        // its loop.
        "left_shift" if U::BITS >= 32 => avx512(quiet(zip(int::left_shift::<U>))),
        "left_shift" => left_shift::<U>(),
        "negative" => avx512(map(|x: U| x.wrapping_neg())),
        "square" => avx512(map(|x: U| x.wrapping_mul(x))),
        "positive" | "conjugate" | "floor" | "ceil" | "trunc" => copy::<U>(),
        "_ones_like" => plain(fill(|| U::ONE)),
        "equal" => avx512(zip_commutative(|a: U, b: U| (a == b) as u8)),
        "not_equal" => avx512(zip_commutative(|a: U, b: U| (a != b) as u8)),
        "logical_and" => avx512(zip_commutative(|a: U, b: U| {
            (a != U::ZERO) as u8 & (b != U::ZERO) as u8
        })),
        "logical_or" => avx512(zip_commutative(|a: U, b: U| (a | b != U::ZERO) as u8)),
        "logical_xor" => avx512(zip_commutative(|a: U, b: U| {
            (a != U::ZERO) as u8 ^ (b != U::ZERO) as u8
        })),
        "logical_not" => avx512(map(|x: U| (x == U::ZERO) as u8)),
        "isnan" | "isinf" => plain(fill(|| 0u8)),
        "isfinite" => plain(fill(|| 1u8)),
        _ => return None,
    })
}

/// The loop of `left_shift`, leaving the floating point flags alone. The same for signed
/// and unsigned integers: negative counts are huge unsigned ones, and both give 0.
///
/// With SSE2 the compiler makes powers of two out of the counts by converting them from
/// floating point numbers, which raises `invalid` if they are too large.
pub(super) fn left_shift<U: Int>() -> Selected {
    avx512(preserving_flags(zip(int::left_shift::<U>)))
}

/// A loop that copies its input.
pub(super) fn copy<T: Copy + 'static>() -> Selected {
    plain(map(|x: T| x))
}

/// `np.power`, which stops at the first negative exponent.
///
/// # Safety
/// See [`StridedLoop`](crate::ufunc::StridedLoop).
unsafe fn power<T: Int>(
    _: &LoopCtx<'_>,
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<()> {
    let n = dims[0] as usize;
    let (a, b, r) = (
        (args[0].cast_const(), steps[0]),
        (args[1].cast_const(), steps[1]),
        (args[2], steps[2]),
    );
    let negative = |err: int::NegativePower| Error::value(err.to_string());
    // SAFETY: forwarded from the caller.
    unsafe {
        // Neither a reduction nor an accumulation, where every result is the next base.
        // Setting up the faster loop takes as long as a few powers.
        if n >= 8
            && r.1 != 0
            && independent::<T, T>(a, r, n)
            && let Some(e) = broadcast_value::<T, T>(b, r, n)
            && let LoopFn::Kernel(kernel) = constant_power::<T>().func
        {
            // Finds out whether the exponent is negative.
            int::power(T::ONE, e).map_err(negative)?;
            kernel(args, dims, steps);
            return Ok(());
        }
        for i in 0..n as isize {
            let x = a.0.wrapping_offset(i * a.1).cast::<T>().read();
            let e = b.0.wrapping_offset(i * b.1).cast::<T>().read();
            let result = int::power(x, e).map_err(negative)?;
            r.0.wrapping_offset(i * r.1).cast::<T>().write(result);
        }
    }
    Ok(())
}

/// The loop of [`power`] for an exponent that is the same for all elements, and not
/// negative.
fn constant_power<T: Int>() -> Selected {
    avx512(custom!(square_and_multiply::<T: Int>))
}

/// See [`constant_power`].
///
/// # Safety
/// As for a [`Kernel`](crate::ufunc::Kernel). There must be an element, and none may depend
/// on the result for another one.
#[inline(always)]
unsafe fn square_and_multiply<T: Int>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    /// All elements need the same steps, so whole blocks of them take each step together.
    const BLOCK: usize = 64;

    let n = dims[0] as usize;
    let (a, r) = ((args[0].cast_const(), steps[0]), (args[2], steps[2]));
    // SAFETY: forwarded from the caller, and there is an element.
    let exponent = unsafe { args[1].cast::<T>().read() };
    if exponent == T::ONE.wrapping_add(T::ONE) {
        // SAFETY: as above.
        return unsafe { unary(a, r, n, |x: T| x.wrapping_mul(x)) };
    }
    for start in (0..n).step_by(BLOCK) {
        let len = BLOCK.min(n - start);
        let at = |i: usize, stride: isize| (start + i) as isize * stride;
        let mut squares = [T::ZERO; BLOCK];
        for (i, x) in squares[..len].iter_mut().enumerate() {
            // SAFETY: as above.
            *x = unsafe { a.0.wrapping_offset(at(i, a.1)).cast::<T>().read() };
        }
        let mut e = exponent;
        let mut products = [T::ONE; BLOCK];
        if e & T::ONE == T::ONE {
            products = squares;
        }
        e = e.wrapping_shr(1);
        while e > T::ZERO {
            for x in &mut squares {
                *x = x.wrapping_mul(*x);
            }
            if e & T::ONE == T::ONE {
                for (product, &x) in products.iter_mut().zip(&squares) {
                    *product = product.wrapping_mul(x);
                }
            }
            e = e.wrapping_shr(1);
        }
        for (i, &x) in products[..len].iter().enumerate() {
            // SAFETY: as above.
            unsafe { r.0.wrapping_offset(at(i, r.1)).cast::<T>().write(x) };
        }
    }
}

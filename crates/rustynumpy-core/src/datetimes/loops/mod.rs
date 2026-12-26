//! The ufunc loops for datetimes and timedeltas.
//!
//! Ported from the datetime sections of `umath/loops.c.src` and `umath/clip.cpp`.
//!
//! All operands are 64-bit integers with the smallest one, NaT, as a missing value.
//! NaT propagates through arithmetic, compares false, and is ignored by `fmax` and
//! `fmin` only. The loops do not know the units: the type resolvers of the ufuncs
//! cast operands to a common one first.
//!
//! Sums, differences and products with integers that do not fit raise
//! `OverflowError`. The elements before such a result have been written.

mod arith;
mod drive;
mod ops;
#[cfg(test)]
mod tests;

use crate::datetime::error::{CheckedOp, DatetimeError};
use crate::datetime::ops as element;
use crate::error::Error;
#[cfg(target_arch = "x86_64")]
use crate::math::simd;
use crate::ufunc::{Kernel, LoopCtx, LoopFn, StridedLoop};
use drive::Overflow;

/// A loop, compiled for the baseline of the target and for AVX2.
struct Entry {
    ufunc: &'static str,
    /// Its type strings, like in `ufunc.types`.
    types: &'static [&'static str],
    baseline: LoopFn,
    #[cfg(target_arch = "x86_64")]
    avx2: LoopFn,
}

/// Looks up the loop of a ufunc for a type string such as `Mm->M`.
///
/// Knows all of the type strings in [`crate::ufunc::definitions`] that contain `M` or
/// `m`.
pub fn get(ufunc: &str, types: &str) -> Option<LoopFn> {
    let entry = LOOPS
        .iter()
        .find(|entry| entry.ufunc == ufunc && entry.types.contains(&types))?;
    #[cfg(target_arch = "x86_64")]
    if simd::level() >= simd::Level::X86V3 {
        return Some(entry.avx2);
    }
    Some(entry.baseline)
}

#[cold]
fn overflow(op: CheckedOp) -> Error {
    Error::overflow(DatetimeError::ArithmeticOverflow(op).to_string())
}

/// The versions of a loop that cannot fail.
macro_rules! kernel {
    ($ufunc:literal, [$($types:literal),*], $body:expr) => {{
        /// # Safety
        /// See [`Kernel`].
        unsafe fn baseline(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
            // SAFETY: guaranteed by the caller.
            unsafe { $body(args, dims, steps) }
        }
        /// # Safety
        /// See [`Kernel`]. The CPU must have AVX2.
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        unsafe fn avx2(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
            // SAFETY: guaranteed by the caller.
            unsafe { $body(args, dims, steps) }
        }
        Entry {
            ufunc: $ufunc,
            types: &[$($types),*],
            baseline: LoopFn::Kernel(baseline as Kernel),
            #[cfg(target_arch = "x86_64")]
            avx2: LoopFn::Kernel(avx2 as Kernel),
        }
    }};
}

/// The versions of a loop with overflow checks.
macro_rules! checked {
    ($ufunc:literal, $types:literal, $op:ident, $body:expr) => {{
        /// # Safety
        /// See [`StridedLoop`].
        unsafe fn baseline(
            _: &LoopCtx<'_>,
            args: &[*mut u8],
            dims: &[isize],
            steps: &[isize],
        ) -> crate::Result<()> {
            // SAFETY: guaranteed by the caller.
            unsafe { $body(args, dims, steps) }.map_err(|Overflow| overflow(CheckedOp::$op))
        }
        /// # Safety
        /// See [`StridedLoop`]. The CPU must have AVX2.
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        unsafe fn avx2(
            _: &LoopCtx<'_>,
            args: &[*mut u8],
            dims: &[isize],
            steps: &[isize],
        ) -> crate::Result<()> {
            // SAFETY: guaranteed by the caller.
            unsafe { $body(args, dims, steps) }.map_err(|Overflow| overflow(CheckedOp::$op))
        }
        Entry {
            ufunc: $ufunc,
            types: &[$types],
            baseline: LoopFn::Strided(baseline as StridedLoop),
            #[cfg(target_arch = "x86_64")]
            avx2: LoopFn::Strided(avx2 as StridedLoop),
        }
    }};
}

/// A loop with one input and one output, given by the operation on one element.
macro_rules! unary {
    ($ufunc:literal, [$($types:literal),*], $f:expr) => {{
        /// # Safety
        /// See [`Kernel`].
        #[inline(always)]
        unsafe fn body(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
            // SAFETY: guaranteed by the caller.
            unsafe { drive::unary([args[0], args[1]], dims[0], [steps[0], steps[1]], $f) }
        }
        kernel!($ufunc, [$($types),*], body)
    }};
}

/// A loop with two inputs and one output, given by the driver and the operation.
macro_rules! binary {
    ($ufunc:literal, [$($types:literal),*], $driver:path, $f:expr) => {{
        /// # Safety
        /// See [`Kernel`].
        #[inline(always)]
        unsafe fn body(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
            // SAFETY: guaranteed by the caller.
            unsafe { $driver(args, dims, steps, $f) }
        }
        kernel!($ufunc, [$($types),*], body)
    }};
}

macro_rules! comparison {
    ($ufunc:literal, $f:expr) => {
        binary!($ufunc, ["MM->?", "mm->?"], drive::binary, $f)
    };
}

macro_rules! extremum {
    ($ufunc:literal, $f:expr) => {
        binary!($ufunc, ["MM->M", "mm->m"], drive::binary_or_reduce, $f)
    };
}

static LOOPS: [Entry; 38] = [
    checked!("add", "Mm->M", DatetimeAddTimedelta, add),
    checked!("add", "mM->M", TimedeltaAddDatetime, add),
    checked!("add", "mm->m", TimedeltaAddTimedelta, add_or_sum),
    checked!("subtract", "Mm->M", DatetimeSubtractTimedelta, subtract),
    checked!("subtract", "MM->m", DatetimeSubtractDatetime, subtract),
    checked!("subtract", "mm->m", TimedeltaSubtractTimedelta, subtract),
    checked!(
        "multiply",
        "mq->m",
        TimedeltaMultiplyInt64,
        arith::multiply_by_int
    ),
    checked!(
        "multiply",
        "qm->m",
        Int64MultiplyTimedelta,
        arith::multiply_int_by
    ),
    kernel!("multiply", ["md->m"], arith::multiply_by_float),
    kernel!("multiply", ["dm->m"], arith::multiply_float_by),
    kernel!("divide", ["mq->m"], arith::divide_by_int),
    kernel!("divide", ["md->m"], arith::divide_by_float),
    kernel!("divide", ["mm->d"], arith::divide),
    kernel!("floor_divide", ["mq->m"], arith::divide_by_int),
    kernel!("floor_divide", ["md->m"], arith::divide_by_float),
    kernel!("floor_divide", ["mm->q"], arith::floor_divide),
    kernel!("remainder", ["mm->m"], arith::remainder),
    kernel!("divmod", ["mm->qm"], arith::divmod),
    comparison!("equal", element::equal),
    comparison!("not_equal", element::not_equal),
    comparison!("less", element::less),
    comparison!("less_equal", element::less_equal),
    comparison!("greater", element::greater),
    comparison!("greater_equal", element::greater_equal),
    extremum!("maximum", element::maximum),
    extremum!("minimum", element::minimum),
    extremum!("fmax", element::fmax),
    extremum!("fmin", element::fmin),
    kernel!("clip", ["MMM->M", "mmm->m"], clip),
    unary!("negative", ["m->m"], element::negative),
    unary!("absolute", ["m->m"], element::absolute),
    unary!("positive", ["m->m"], |a: i64| a),
    unary!("sign", ["m->d"], element::sign),
    unary!("isnat", ["M->?", "m->?"], element::isnat),
    unary!("isnan", ["M->?", "m->?"], element::isnat),
    unary!("isfinite", ["M->?", "m->?"], element::isfinite),
    unary!("isinf", ["M->?", "m->?"], element::isinf),
    unary!("_ones_like", ["M->M", "m->m"], |_: i64| 1i64),
];

/// `DATETIME_mM_M_add` and `DATETIME_Mm_M_add`
///
/// # Safety
/// See [`Kernel`].
#[inline(always)]
unsafe fn add(args: &[*mut u8], dims: &[isize], steps: &[isize]) -> Result<(), Overflow> {
    // SAFETY: guaranteed by the caller.
    unsafe { drive::checked(args, dims, steps, ops::add) }
}

/// `TIMEDELTA_mm_m_add`
///
/// # Safety
/// See [`Kernel`].
#[inline(always)]
unsafe fn add_or_sum(args: &[*mut u8], dims: &[isize], steps: &[isize]) -> Result<(), Overflow> {
    // SAFETY: guaranteed by the caller.
    unsafe { drive::checked_or_sum(args, dims, steps, ops::add) }
}

/// `DATETIME_Mm_M_subtract`, `DATETIME_MM_m_subtract` and `TIMEDELTA_mm_m_subtract`
///
/// # Safety
/// See [`Kernel`].
#[inline(always)]
unsafe fn subtract(args: &[*mut u8], dims: &[isize], steps: &[isize]) -> Result<(), Overflow> {
    // SAFETY: guaranteed by the caller.
    unsafe { drive::checked(args, dims, steps, ops::subtract) }
}

/// `DATETIME_clip` and `TIMEDELTA_clip`
///
/// # Safety
/// See [`Kernel`].
#[inline(always)]
unsafe fn clip(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let n = dims[0];
    // SAFETY: guaranteed by the caller.
    unsafe {
        if n > 0 && steps[1] == 0 && steps[2] == 0 {
            let (low, high) = (drive::read(args[1], 0, 0), drive::read(args[2], 0, 0));
            return drive::unary([args[0], args[3]], n, [steps[0], steps[3]], |value: i64| {
                element::clip(value, low, high)
            });
        }
        for i in 0..n {
            let operand = |k: usize| drive::read::<i64>(args[k], i, steps[k]);
            drive::write(
                args[3],
                i,
                steps[3],
                element::clip(operand(0), operand(1), operand(2)),
            );
        }
    }
}

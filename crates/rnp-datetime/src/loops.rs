//! The ufunc inner loops for datetimes and timedeltas.
//!
//! Ported from `_core/src/umath/loops.c.src` (`DATETIME_*` and `TIMEDELTA_*`),
//! `_core/src/umath/loops_autovec.dispatch.c.src` (`isinf`), `_core/src/umath/clip.cpp`,
//! and their registration in `_core/code_generators/generate_umath.py`.
//!
//! The loops follow NumPy's calling convention: `args` holds one pointer for every
//! operand, `dims[0]` is the number of elements, and `steps` holds the distance from one
//! element to the next in bytes for every operand. As in C, elements are handled strictly
//! one after the other, so a loop can also be used for reductions, where the output is
//! the first input and its step is zero, and for accumulations, where it is the next
//! element of the first input.
//!
//! Every loop has the same signature, [`TimeLoop`], and the same requirements.
//!
//! # Safety
//!
//! For every operand of the loop, `args` must have a pointer to `dims[0]` elements that
//! are aligned, `steps` bytes apart, and valid for reading (inputs) or writing (outputs).

use crate::NAT;
use crate::divide::{Divisor, MIN_COUNT};
use crate::error::{CheckedOp, DatetimeError, Result};
use crate::fpflags::FpFlags;
use crate::meta::TimeType;
use crate::ops;

/// An inner loop.
///
/// Returns the floating point exceptions that the loop raises in NumPy, or an overflow
/// error. After an error, the elements before the one that overflowed have been written.
///
/// # Safety
///
/// See the [module documentation](self).
pub type TimeLoop = unsafe fn(args: &[*mut u8], dims: &[isize], steps: &[isize]) -> Result<FpFlags>;

const NO_FLAGS: Result<FpFlags> = Ok(FpFlags::NONE);

/// Defines a loop that is compiled a second time for processors with AVX2.
///
/// Rust's baseline for x86-64 has no vector comparison of 64-bit integers, and emulates
/// it. NumPy requires SSE4.2, which does have one.
macro_rules! dispatched {
    (
        $(#[$doc:meta])*
        $name:ident($args:ident, $dims:ident, $steps:ident) $body:block
    ) => {
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// See the [module documentation](self).
        pub unsafe fn $name(
            args: &[*mut u8],
            dims: &[isize],
            steps: &[isize],
        ) -> Result<FpFlags> {
            #[inline(always)]
            unsafe fn generic(
                $args: &[*mut u8],
                $dims: &[isize],
                $steps: &[isize],
            ) -> Result<FpFlags> $body

            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                unsafe fn avx2(
                    args: &[*mut u8],
                    dims: &[isize],
                    steps: &[isize],
                ) -> Result<FpFlags> {
                    // SAFETY: guaranteed by the caller.
                    unsafe { generic(args, dims, steps) }
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: the processor supports AVX2. The caller guarantees the rest.
                    return unsafe { avx2(args, dims, steps) };
                }
            }
            // SAFETY: guaranteed by the caller.
            unsafe { generic(args, dims, steps) }
        }
    };
}

// ---------------------------------------------------------------------------------
// Loop helpers
// ---------------------------------------------------------------------------------

/// Whether operands with this step are contiguous.
#[inline(always)]
fn is_contiguous<T>(step: isize) -> bool {
    step == size_of::<T>() as isize
}

// The helpers are always inlined, all the way into the loops. That keeps the flags and
// whatever `f` captures in registers, and gives a copy of the loop with constant steps,
// which the compiler can vectorise.

/// Calls `f` for every element of one input, writes the results and collects the flags.
///
/// # Safety
///
/// See the [module documentation](self); the types must be those of the operands.
#[inline(always)]
unsafe fn unary<A: Copy, R>(
    [input, output]: [*mut u8; 2],
    n: isize,
    [step_in, step_out]: [isize; 2],
    f: impl Fn(A) -> (R, FpFlags),
) -> FpFlags {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if is_contiguous::<A>(step_in) && is_contiguous::<R>(step_out) {
            let steps = [size_of::<A>() as isize, size_of::<R>() as isize];
            unary_with_steps([input, output], n, steps, f)
        } else {
            unary_with_steps([input, output], n, [step_in, step_out], f)
        }
    }
}

/// # Safety
///
/// See [`unary`].
#[inline(always)]
unsafe fn unary_with_steps<A: Copy, R>(
    [input, output]: [*mut u8; 2],
    n: isize,
    [step_in, step_out]: [isize; 2],
    f: impl Fn(A) -> (R, FpFlags),
) -> FpFlags {
    let mut flags = FpFlags::NONE;
    for i in 0..n {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let (result, raised) = f(input.offset(i * step_in).cast::<A>().read());
            output.offset(i * step_out).cast::<R>().write(result);
            flags |= raised;
        }
    }
    flags
}

/// Calls `f` for every pair of elements, writes the results and collects the flags.
///
/// # Safety
///
/// See [`unary`].
#[inline(always)]
unsafe fn binary<A: Copy, B: Copy, R>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
    f: impl Fn(A, B) -> (R, FpFlags),
) -> FpFlags {
    let args = [args[0], args[1], args[2]];
    let (n, steps) = (dims[0], [steps[0], steps[1], steps[2]]);
    let sizes = [size_of::<A>(), size_of::<B>(), size_of::<R>()].map(|size| size as isize);
    // SAFETY: guaranteed by the caller.
    unsafe {
        if steps == sizes {
            binary_with_steps(args, n, sizes, f)
        } else if steps == [sizes[0], 0, sizes[2]] {
            binary_with_steps(args, n, [sizes[0], 0, sizes[2]], f)
        } else if steps == [0, sizes[1], sizes[2]] {
            binary_with_steps(args, n, [0, sizes[1], sizes[2]], f)
        } else {
            binary_with_steps(args, n, steps, f)
        }
    }
}

/// # Safety
///
/// See [`unary`].
#[inline(always)]
unsafe fn binary_with_steps<A: Copy, B: Copy, R>(
    [in1, in2, output]: [*mut u8; 3],
    n: isize,
    [step1, step2, step_out]: [isize; 3],
    f: impl Fn(A, B) -> (R, FpFlags),
) -> FpFlags {
    let mut flags = FpFlags::NONE;
    for i in 0..n {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let a = in1.offset(i * step1).cast::<A>().read();
            let b = in2.offset(i * step2).cast::<B>().read();
            let (result, raised) = f(a, b);
            output.offset(i * step_out).cast::<R>().write(result);
            flags |= raised;
        }
    }
    flags
}

/// Whether a loop is a reduction, `IS_BINARY_REDUCE`, with anything to do.
#[inline(always)]
fn is_reduction(args: &[*mut u8], dims: &[isize], steps: &[isize]) -> bool {
    core::ptr::eq(args[0], args[2]) && steps[0] == 0 && steps[2] == 0 && dims[0] > 0
}

/// [`binary`] for operations that are often used in reductions: `maximum` and its
/// relatives.
///
/// # Safety
///
/// See [`unary`].
#[inline(always)]
unsafe fn binary_or_reduce(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
    f: impl Fn(i64, i64) -> i64,
) -> Result<FpFlags> {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if !is_reduction(args, dims, steps) {
            binary(args, dims, steps, |a, b| (f(a, b), FpFlags::NONE));
        } else if is_contiguous::<i64>(steps[1]) {
            reduce([args[0], args[1]], dims[0], size_of::<i64>() as isize, f);
        } else {
            reduce([args[0], args[1]], dims[0], steps[1], f);
        }
    }
    NO_FLAGS
}

/// # Safety
///
/// See [`unary`]. The accumulator must be readable, too.
#[inline(always)]
unsafe fn reduce(
    [accumulator, input]: [*mut u8; 2],
    n: isize,
    step: isize,
    f: impl Fn(i64, i64) -> i64,
) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let mut result = accumulator.cast::<i64>().read();
        for i in 0..n {
            result = f(result, input.offset(i * step).cast::<i64>().read());
        }
        accumulator.cast::<i64>().write(result);
    }
}

/// A loop with overflow checks.
///
/// # Safety
///
/// See [`unary`].
#[inline(always)]
unsafe fn checked(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
    op: CheckedOp,
    f: impl Fn(i64, i64) -> Option<i64>,
) -> Result<FpFlags> {
    let n = dims[0];
    let (in1, in2, output) = (args[0], args[1], args[2]);
    if is_reduction(args, dims, steps) {
        // SAFETY: guaranteed by the caller. Input and output are the same element.
        unsafe {
            let mut result = in1.cast::<i64>().read();
            for i in 0..n {
                let value = in2.offset(i * steps[1]).cast::<i64>().read();
                match f(result, value) {
                    Some(next) => result = next,
                    None => {
                        output.cast::<i64>().write(result);
                        return Err(DatetimeError::ArithmeticOverflow(op));
                    }
                }
            }
            output.cast::<i64>().write(result);
        }
        return NO_FLAGS;
    }
    let run = |step1: isize, step2: isize, step_out: isize| {
        for i in 0..n {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let a = in1.offset(i * step1).cast::<i64>().read();
                let b = in2.offset(i * step2).cast::<i64>().read();
                match f(a, b) {
                    Some(result) => output.offset(i * step_out).cast::<i64>().write(result),
                    None => return Err(DatetimeError::ArithmeticOverflow(op)),
                }
            }
        }
        NO_FLAGS
    };
    if steps[..3] == [8; 3] {
        run(8, 8, 8)
    } else {
        run(steps[0], steps[1], steps[2])
    }
}

// ---------------------------------------------------------------------------------
// Unary loops
// ---------------------------------------------------------------------------------

macro_rules! unary_loops {
    ($($(#[$doc:meta])* $name:ident: |$x:ident| -> $R:ty { $e:expr })*) => {$(
        dispatched! {
            $(#[$doc])*
            $name(args, dims, steps) {
                // SAFETY: guaranteed by the caller.
                unsafe {
                    unary(
                        [args[0], args[1]],
                        dims[0],
                        [steps[0], steps[1]],
                        |$x: i64| -> ($R, FpFlags) { ($e, FpFlags::NONE) },
                    );
                }
                NO_FLAGS
            }
        }
    )*};
}

unary_loops! {
    /// `TIMEDELTA_negative`
    timedelta_negative: |x| -> i64 { ops::negative(x) }
    /// `TIMEDELTA_positive`
    timedelta_positive: |x| -> i64 { x }
    /// `TIMEDELTA_absolute`
    timedelta_absolute: |x| -> i64 { ops::absolute(x) }
    /// `TIMEDELTA_sign`, with `float64` output.
    timedelta_sign: |x| -> f64 { ops::sign(x) }
    /// `DATETIME_isnat` and `DATETIME_isnan`, also for timedeltas. The output is `bool`.
    isnat: |x| -> u8 { u8::from(ops::isnat(x)) }
    /// `DATETIME_isfinite`, also for timedeltas. The output is `bool`.
    isfinite: |x| -> u8 { u8::from(ops::isfinite(x)) }
    /// `DATETIME_isinf`, also for timedeltas. The output is `bool`.
    isinf: |x| -> u8 { u8::from(ops::isinf(x)) }
}

/// Sets all elements of an output.
///
/// # Safety
///
/// See [`unary`].
#[inline(always)]
unsafe fn fill(output: *mut u8, n: isize, step: isize, value: i64) {
    for i in 0..n {
        // SAFETY: guaranteed by the caller.
        unsafe { output.offset(i * step).cast::<i64>().write(value) };
    }
}

/// `DATETIME__ones_like`, also for timedeltas.
///
/// # Safety
///
/// See the [module documentation](self).
pub unsafe fn ones_like(args: &[*mut u8], dims: &[isize], steps: &[isize]) -> Result<FpFlags> {
    // SAFETY: guaranteed by the caller.
    unsafe { fill(args[1], dims[0], steps[1], 1) };
    NO_FLAGS
}

// ---------------------------------------------------------------------------------
// Comparisons
// ---------------------------------------------------------------------------------

macro_rules! comparison_loops {
    ($($(#[$doc:meta])* $name:ident)*) => {$(
        dispatched! {
            $(#[$doc])*
            $name(args, dims, steps) {
                // SAFETY: guaranteed by the caller.
                unsafe {
                    binary(args, dims, steps, |a: i64, b: i64| {
                        (u8::from(ops::$name(a, b)), FpFlags::NONE)
                    });
                }
                NO_FLAGS
            }
        }
    )*};
}

comparison_loops! {
    /// `DATETIME_equal`, also for timedeltas. The output is `bool`.
    equal
    /// `DATETIME_not_equal`, also for timedeltas. The output is `bool`.
    not_equal
    /// `DATETIME_less`, also for timedeltas. The output is `bool`.
    less
    /// `DATETIME_less_equal`, also for timedeltas. The output is `bool`.
    less_equal
    /// `DATETIME_greater`, also for timedeltas. The output is `bool`.
    greater
    /// `DATETIME_greater_equal`, also for timedeltas. The output is `bool`.
    greater_equal
}

macro_rules! extremum_loops {
    ($($(#[$doc:meta])* $name:ident)*) => {$(
        dispatched! {
            $(#[$doc])*
            $name(args, dims, steps) {
                // SAFETY: guaranteed by the caller.
                unsafe { binary_or_reduce(args, dims, steps, ops::$name) }
            }
        }
    )*};
}

extremum_loops! {
    /// `DATETIME_maximum`, also for timedeltas.
    maximum
    /// `DATETIME_minimum`, also for timedeltas.
    minimum
    /// `DATETIME_fmax`, also for timedeltas.
    fmax
    /// `DATETIME_fmin`, also for timedeltas.
    fmin
}

dispatched! {
    /// `DATETIME_clip`, also for timedeltas. The operands are the values, the lower and
    /// the upper bound, and the output.
    clip(args, dims, steps) {
        let n = dims[0];
        // SAFETY: guaranteed by the caller.
        unsafe {
            if n > 0 && steps[1] == 0 && steps[2] == 0 {
                let low = args[1].cast::<i64>().read();
                let high = args[2].cast::<i64>().read();
                unary([args[0], args[3]], n, [steps[0], steps[3]], |x: i64| {
                    (ops::clip(x, low, high), FpFlags::NONE)
                });
                return NO_FLAGS;
            }
            for i in 0..n {
                let x = args[0].offset(i * steps[0]).cast::<i64>().read();
                let low = args[1].offset(i * steps[1]).cast::<i64>().read();
                let high = args[2].offset(i * steps[2]).cast::<i64>().read();
                let output = args[3].offset(i * steps[3]).cast::<i64>();
                output.write(ops::clip(x, low, high));
            }
        }
        NO_FLAGS
    }
}

// ---------------------------------------------------------------------------------
// Arithmetic
// ---------------------------------------------------------------------------------

macro_rules! checked_loops {
    ($($(#[$doc:meta])* $name:ident: $op:ident, |$a:ident, $b:ident| $e:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// See the [module documentation](self).
        pub unsafe fn $name(
            args: &[*mut u8],
            dims: &[isize],
            steps: &[isize],
        ) -> Result<FpFlags> {
            // SAFETY: guaranteed by the caller.
            unsafe { checked(args, dims, steps, CheckedOp::$op, |$a, $b| $e) }
        }
    )*};
}

checked_loops! {
    /// `DATETIME_Mm_M_add`
    datetime_add_timedelta: DatetimeAddTimedelta, |a, b| ops::add(a, b);
    /// `DATETIME_mM_M_add`
    timedelta_add_datetime: TimedeltaAddDatetime, |a, b| ops::add(a, b);
    /// `TIMEDELTA_mm_m_add`
    timedelta_add_timedelta: TimedeltaAddTimedelta, |a, b| ops::add(a, b);
    /// `DATETIME_Mm_M_subtract`
    datetime_subtract_timedelta: DatetimeSubtractTimedelta, |a, b| ops::subtract(a, b);
    /// `DATETIME_MM_m_subtract`
    datetime_subtract_datetime: DatetimeSubtractDatetime, |a, b| ops::subtract(a, b);
    /// `TIMEDELTA_mm_m_subtract`
    timedelta_subtract_timedelta: TimedeltaSubtractTimedelta, |a, b| ops::subtract(a, b);
    /// `TIMEDELTA_mq_m_multiply`, with an `int64` as the second operand.
    timedelta_multiply_int: TimedeltaMultiplyInt64, |a, b| ops::multiply_int(a, b);
    /// `TIMEDELTA_qm_m_multiply`, with an `int64` as the first operand.
    int_multiply_timedelta: Int64MultiplyTimedelta, |a, b| ops::multiply_int(b, a);
}

macro_rules! flag_loops {
    ($($(#[$doc:meta])* $name:ident: |$a:ident: $A:ty, $b:ident: $B:ty| $e:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// See the [module documentation](self).
        pub unsafe fn $name(
            args: &[*mut u8],
            dims: &[isize],
            steps: &[isize],
        ) -> Result<FpFlags> {
            // SAFETY: guaranteed by the caller.
            Ok(unsafe { binary(args, dims, steps, |$a: $A, $b: $B| $e) })
        }
    )*};
}

flag_loops! {
    /// `TIMEDELTA_md_m_multiply`, with a `float64` as the second operand.
    timedelta_multiply_float: |a: i64, b: f64| ops::multiply_float(a, b);
    /// `TIMEDELTA_dm_m_multiply`, with a `float64` as the first operand.
    float_multiply_timedelta: |a: f64, b: i64| ops::multiply_float(b, a);
    /// `TIMEDELTA_md_m_divide`, with a `float64` as the second operand. This is also
    /// `floor_divide`.
    timedelta_divide_float: |a: i64, b: f64| ops::divide_float(a, b);
    /// `TIMEDELTA_mm_d_divide`, with `float64` output.
    timedelta_divide_timedelta: |a: i64, b: i64| ops::divide(a, b);
    /// `TIMEDELTA_mm_m_remainder`
    timedelta_remainder: |a: i64, b: i64| ops::remainder(a, b);
}

/// `TIMEDELTA_mq_m_divide`, with an `int64` as the second operand. This is also
/// `floor_divide`, even though it rounds toward zero.
///
/// The "divide by zero" flag is raised only if the step of the divisor is zero, as it is
/// for scalars.
///
/// # Safety
///
/// See the [module documentation](self).
pub unsafe fn timedelta_divide_int(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<FpFlags> {
    let n = dims[0];
    // SAFETY: guaranteed by the caller.
    unsafe {
        if steps[1] != 0 {
            binary(args, dims, steps, |a, b| {
                (ops::divide_int(a, b), FpFlags::NONE)
            });
            return NO_FLAGS;
        }
        if n == 0 {
            return NO_FLAGS;
        }
        let divisor = args[1].cast::<i64>().read();
        if divisor == 0 {
            fill(args[2], n, steps[2], NAT);
            return Ok(FpFlags::DIVIDE_BY_ZERO);
        }
        let operands = [args[0], args[2]];
        let steps = [steps[0], steps[2]];
        let magnitude = divisor.unsigned_abs();
        if magnitude == 1 || (n as usize) < MIN_COUNT {
            unary(operands, n, steps, |a| {
                (ops::divide_int(a, divisor), FpFlags::NONE)
            });
        } else {
            let prepared = Divisor::new(magnitude);
            // Zero or minus one.
            let sign = divisor >> 63;
            unary(operands, n, steps, |a: i64| {
                let quotient = if a == NAT {
                    NAT
                } else {
                    (prepared.divide_trunc(a) ^ sign).wrapping_sub(sign)
                };
                (quotient, FpFlags::NONE)
            });
        }
    }
    NO_FLAGS
}

/// `TIMEDELTA_mm_q_floor_divide`, with `int64` output.
///
/// If the step of the divisor is zero and the divisor is, too, NaT in the first operand
/// does not raise the "invalid" flag.
///
/// # Safety
///
/// See the [module documentation](self).
pub unsafe fn timedelta_floor_divide(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<FpFlags> {
    let n = dims[0];
    // SAFETY: guaranteed by the caller.
    unsafe {
        if steps[1] != 0 {
            return Ok(binary(args, dims, steps, ops::floor_divide));
        }
        if n == 0 {
            return NO_FLAGS;
        }
        let divisor = args[1].cast::<i64>().read();
        if divisor == 0 || divisor == NAT {
            fill(args[2], n, steps[2], 0);
            return Ok(if divisor == 0 {
                FpFlags::DIVIDE_BY_ZERO
            } else {
                FpFlags::INVALID
            });
        }
        let operands = [args[0], args[2]];
        let steps = [steps[0], steps[2]];
        let magnitude = divisor.unsigned_abs();
        if magnitude == 1 || (n as usize) < MIN_COUNT {
            return Ok(unary(operands, n, steps, |a| ops::floor_divide(a, divisor)));
        }
        let prepared = Divisor::new(magnitude);
        let sign = divisor >> 63;
        Ok(unary(operands, n, steps, |a: i64| {
            if a == NAT {
                (0, FpFlags::INVALID)
            } else {
                // a / -d == -a / d
                let quotient = prepared.divide_floor((a ^ sign).wrapping_sub(sign));
                (quotient, FpFlags::NONE)
            }
        }))
    }
}

/// `TIMEDELTA_mm_qm_divmod`: the operands are the dividend, the divisor, the quotient
/// (`int64`) and the remainder.
///
/// # Safety
///
/// See the [module documentation](self).
pub unsafe fn timedelta_divmod(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<FpFlags> {
    let mut flags = FpFlags::NONE;
    for i in 0..dims[0] {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let a = args[0].offset(i * steps[0]).cast::<i64>().read();
            let b = args[1].offset(i * steps[1]).cast::<i64>().read();
            let (quotient, remainder, raised) = ops::divmod(a, b);
            args[2].offset(i * steps[2]).cast::<i64>().write(quotient);
            args[3].offset(i * steps[3]).cast::<i64>().write(remainder);
            flags |= raised;
        }
    }
    Ok(flags)
}

// ---------------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------------

/// The ufuncs that have loops for datetimes or timedeltas.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[allow(missing_docs)]
pub enum TimeUfunc {
    Add,
    Subtract,
    Multiply,
    /// Also known as `true_divide`.
    Divide,
    FloorDivide,
    /// Also known as `mod`.
    Remainder,
    Divmod,
    Negative,
    Positive,
    Absolute,
    Sign,
    Greater,
    GreaterEqual,
    Less,
    LessEqual,
    Equal,
    NotEqual,
    Maximum,
    Minimum,
    Fmax,
    Fmin,
    Clip,
    Isnat,
    Isfinite,
    Isinf,
    Isnan,
    /// `_ones_like`
    OnesLike,
}

impl TimeUfunc {
    /// All of them.
    pub const ALL: [TimeUfunc; 27] = [
        TimeUfunc::Add,
        TimeUfunc::Subtract,
        TimeUfunc::Multiply,
        TimeUfunc::Divide,
        TimeUfunc::FloorDivide,
        TimeUfunc::Remainder,
        TimeUfunc::Divmod,
        TimeUfunc::Negative,
        TimeUfunc::Positive,
        TimeUfunc::Absolute,
        TimeUfunc::Sign,
        TimeUfunc::Greater,
        TimeUfunc::GreaterEqual,
        TimeUfunc::Less,
        TimeUfunc::LessEqual,
        TimeUfunc::Equal,
        TimeUfunc::NotEqual,
        TimeUfunc::Maximum,
        TimeUfunc::Minimum,
        TimeUfunc::Fmax,
        TimeUfunc::Fmin,
        TimeUfunc::Clip,
        TimeUfunc::Isnat,
        TimeUfunc::Isfinite,
        TimeUfunc::Isinf,
        TimeUfunc::Isnan,
        TimeUfunc::OnesLike,
    ];

    /// The `__name__` of the ufunc.
    pub const fn name(self) -> &'static str {
        match self {
            TimeUfunc::Add => "add",
            TimeUfunc::Subtract => "subtract",
            TimeUfunc::Multiply => "multiply",
            TimeUfunc::Divide => "divide",
            TimeUfunc::FloorDivide => "floor_divide",
            TimeUfunc::Remainder => "remainder",
            TimeUfunc::Divmod => "divmod",
            TimeUfunc::Negative => "negative",
            TimeUfunc::Positive => "positive",
            TimeUfunc::Absolute => "absolute",
            TimeUfunc::Sign => "sign",
            TimeUfunc::Greater => "greater",
            TimeUfunc::GreaterEqual => "greater_equal",
            TimeUfunc::Less => "less",
            TimeUfunc::LessEqual => "less_equal",
            TimeUfunc::Equal => "equal",
            TimeUfunc::NotEqual => "not_equal",
            TimeUfunc::Maximum => "maximum",
            TimeUfunc::Minimum => "minimum",
            TimeUfunc::Fmax => "fmax",
            TimeUfunc::Fmin => "fmin",
            TimeUfunc::Clip => "clip",
            TimeUfunc::Isnat => "isnat",
            TimeUfunc::Isfinite => "isfinite",
            TimeUfunc::Isinf => "isinf",
            TimeUfunc::Isnan => "isnan",
            TimeUfunc::OnesLike => "_ones_like",
        }
    }

    /// The ufunc with this `__name__`.
    pub fn from_name(name: &str) -> Option<TimeUfunc> {
        TimeUfunc::ALL
            .into_iter()
            .find(|ufunc| ufunc.name() == name)
    }

    /// The number of inputs.
    pub const fn nin(self) -> usize {
        match self {
            TimeUfunc::Negative
            | TimeUfunc::Positive
            | TimeUfunc::Absolute
            | TimeUfunc::Sign
            | TimeUfunc::Isnat
            | TimeUfunc::Isfinite
            | TimeUfunc::Isinf
            | TimeUfunc::Isnan
            | TimeUfunc::OnesLike => 1,
            TimeUfunc::Clip => 3,
            _ => 2,
        }
    }

    /// The number of outputs.
    pub const fn nout(self) -> usize {
        match self {
            TimeUfunc::Divmod => 2,
            _ => 1,
        }
    }
}

/// The type of an operand of a loop.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LoopType {
    /// `datetime64` or `timedelta64`.
    Time(TimeType),
    /// `bool`, stored as one byte.
    Bool,
    /// `int64`; the type code is that of `long long`.
    Int64,
    /// `float64`
    Float64,
}

impl LoopType {
    /// The type code, as in `ufunc.types`.
    pub const fn type_char(self) -> char {
        match self {
            LoopType::Time(time) => time.kind.type_char(),
            LoopType::Bool => '?',
            LoopType::Int64 => 'q',
            LoopType::Float64 => 'd',
        }
    }
}

/// One registered loop.
#[derive(Clone, Copy, Debug)]
pub struct LoopEntry {
    /// The ufunc.
    pub ufunc: TimeUfunc,
    /// The type codes of the operands, as in `ufunc.types`.
    pub types: &'static str,
    /// The loop.
    pub run: TimeLoop,
}

/// All loops, in the order in which NumPy registers them.
pub static LOOPS: [LoopEntry; 54] = {
    const fn entry(ufunc: TimeUfunc, types: &'static str, run: TimeLoop) -> LoopEntry {
        LoopEntry { ufunc, types, run }
    }
    use TimeUfunc::*;
    [
        entry(Add, "Mm->M", datetime_add_timedelta),
        entry(Add, "mm->m", timedelta_add_timedelta),
        entry(Add, "mM->M", timedelta_add_datetime),
        entry(Subtract, "Mm->M", datetime_subtract_timedelta),
        entry(Subtract, "mm->m", timedelta_subtract_timedelta),
        entry(Subtract, "MM->m", datetime_subtract_datetime),
        entry(Multiply, "mq->m", timedelta_multiply_int),
        entry(Multiply, "qm->m", int_multiply_timedelta),
        entry(Multiply, "md->m", timedelta_multiply_float),
        entry(Multiply, "dm->m", float_multiply_timedelta),
        entry(FloorDivide, "mq->m", timedelta_divide_int),
        entry(FloorDivide, "md->m", timedelta_divide_float),
        entry(FloorDivide, "mm->q", timedelta_floor_divide),
        entry(Divide, "mq->m", timedelta_divide_int),
        entry(Divide, "md->m", timedelta_divide_float),
        entry(Divide, "mm->d", timedelta_divide_timedelta),
        entry(Remainder, "mm->m", timedelta_remainder),
        entry(Divmod, "mm->qm", timedelta_divmod),
        entry(OnesLike, "m->m", ones_like),
        entry(OnesLike, "M->M", ones_like),
        entry(Absolute, "m->m", timedelta_absolute),
        entry(Negative, "m->m", timedelta_negative),
        entry(Positive, "m->m", timedelta_positive),
        entry(Sign, "m->d", timedelta_sign),
        entry(Greater, "MM->?", greater),
        entry(Greater, "mm->?", greater),
        entry(GreaterEqual, "MM->?", greater_equal),
        entry(GreaterEqual, "mm->?", greater_equal),
        entry(Less, "MM->?", less),
        entry(Less, "mm->?", less),
        entry(LessEqual, "MM->?", less_equal),
        entry(LessEqual, "mm->?", less_equal),
        entry(Equal, "MM->?", equal),
        entry(Equal, "mm->?", equal),
        entry(NotEqual, "MM->?", not_equal),
        entry(NotEqual, "mm->?", not_equal),
        entry(Maximum, "mm->m", maximum),
        entry(Maximum, "MM->M", maximum),
        entry(Minimum, "mm->m", minimum),
        entry(Minimum, "MM->M", minimum),
        entry(Fmax, "mm->m", fmax),
        entry(Fmax, "MM->M", fmax),
        entry(Fmin, "mm->m", fmin),
        entry(Fmin, "MM->M", fmin),
        entry(Clip, "mmm->m", clip),
        entry(Clip, "MMM->M", clip),
        entry(Isnat, "M->?", isnat),
        entry(Isnat, "m->?", isnat),
        entry(Isfinite, "m->?", isfinite),
        entry(Isfinite, "M->?", isfinite),
        entry(Isnan, "m->?", isnat),
        entry(Isnan, "M->?", isnat),
        entry(Isinf, "m->?", isinf),
        entry(Isinf, "M->?", isinf),
    ]
};

/// The loop of a ufunc for these operand types, inputs first.
pub fn find_loop(ufunc: TimeUfunc, types: &[LoopType]) -> Option<&'static LoopEntry> {
    LOOPS.iter().find(|entry| {
        let codes = entry.types.chars().filter(|c| !matches!(c, '-' | '>'));
        entry.ufunc == ufunc && codes.eq(types.iter().map(|time| time.type_char()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use TimeUfunc::*;

    /// Runs a loop on arrays that are contiguous or, with a stretch factor, not.
    fn run<A: Copy + Default, B: Copy + Default, R: Copy + Default>(
        ufunc: TimeUfunc,
        types: &str,
        a: &[A],
        b: &[B],
        stretch: usize,
    ) -> (Vec<R>, Result<FpFlags>) {
        fn spread<T: Copy + Default>(values: &[T], stretch: usize) -> (Vec<T>, isize) {
            if let [value] = values {
                return (vec![*value], 0);
            }
            let mut out = vec![T::default(); values.len() * stretch];
            for (index, &value) in values.iter().enumerate() {
                out[index * stretch] = value;
            }
            (out, (stretch * size_of::<T>()) as isize)
        }
        let n = if a.is_empty() {
            0
        } else {
            a.len().max(b.len())
        };
        let (mut a, step_a) = spread(a, stretch);
        let (mut b, step_b) = spread(b, stretch);
        let mut out = vec![R::default(); n * stretch];
        let entry = LOOPS
            .iter()
            .find(|entry| entry.ufunc == ufunc && entry.types == types)
            .unwrap();
        // SAFETY: all arrays have `n` elements, or one with step zero.
        let flags = unsafe {
            (entry.run)(
                &[
                    a.as_mut_ptr().cast(),
                    b.as_mut_ptr().cast(),
                    out.as_mut_ptr().cast(),
                ],
                &[n as isize],
                &[step_a, step_b, (stretch * size_of::<R>()) as isize],
            )
        };
        (out.into_iter().step_by(stretch).collect(), flags)
    }

    const DIVIDE_BY_ZERO: Result<FpFlags> = Ok(FpFlags::DIVIDE_BY_ZERO);
    const INVALID: Result<FpFlags> = Ok(FpFlags::INVALID);

    #[test]
    fn registry_is_consistent() {
        for entry in &LOOPS {
            let (inputs, outputs) = entry.types.split_once("->").unwrap();
            assert_eq!(inputs.len(), entry.ufunc.nin(), "{entry:?}");
            assert_eq!(outputs.len(), entry.ufunc.nout(), "{entry:?}");
        }
        for ufunc in TimeUfunc::ALL {
            assert!(LOOPS.iter().any(|entry| entry.ufunc == ufunc));
            assert_eq!(TimeUfunc::from_name(ufunc.name()), Some(ufunc));
        }
        assert_eq!(TimeUfunc::from_name("power"), None);
    }

    #[test]
    fn division_by_zero_depends_on_the_step() {
        let a = [3i64, NAT, 0];
        // A scalar divisor raises the flag, an array does not.
        for ufunc in [Divide, FloorDivide] {
            for stretch in [1, 3] {
                assert_eq!(
                    run::<_, _, i64>(ufunc, "mq->m", &a, &[0i64], stretch),
                    (vec![NAT; 3], DIVIDE_BY_ZERO)
                );
                assert_eq!(
                    run::<_, _, i64>(ufunc, "mq->m", &a, &[0i64; 3], stretch),
                    (vec![NAT; 3], NO_FLAGS)
                );
            }
        }
        // A scalar zero hides NaT, but an array does not.
        assert_eq!(
            run::<_, _, i64>(FloorDivide, "mm->q", &a, &[0i64], 1),
            (vec![0; 3], DIVIDE_BY_ZERO)
        );
        assert_eq!(
            run::<_, _, i64>(FloorDivide, "mm->q", &a, &[0i64; 3], 1),
            (vec![0; 3], Ok(FpFlags(9)))
        );
        assert_eq!(
            run::<_, _, i64>(FloorDivide, "mm->q", &a, &[NAT], 1),
            (vec![0; 3], INVALID)
        );
        // Nothing happens without elements.
        assert_eq!(
            run::<i64, _, i64>(FloorDivide, "mm->q", &[], &[0i64], 1).1,
            NO_FLAGS
        );
        assert_eq!(
            run::<i64, _, i64>(Divide, "mq->m", &[], &[0i64], 1).1,
            NO_FLAGS
        );
    }

    #[test]
    fn constant_divisors_agree_with_the_element_operations() {
        let mut values: Vec<i64> = vec![0, 1, -1, 2, -2, i64::MAX, -i64::MAX, 1 << 62];
        values.extend((0..200).map(|n: i64| n.wrapping_mul(0x1234_5678_9abc_def1) >> (n % 60)));
        let divisors = [1, -1, 2, -2, 3, -3, 7, -10, 86_400, i64::MAX, -i64::MAX];
        for divisor in divisors {
            for count in [3, values.len()] {
                let values = &values[..count];
                let expected: Vec<i64> = values.iter().map(|a| a / divisor).collect();
                assert_eq!(
                    run::<_, _, i64>(Divide, "mq->m", values, &[divisor], 1),
                    (expected, NO_FLAGS)
                );
                let expected: Vec<i64> = values
                    .iter()
                    .map(|&a| ops::floor_divide(a, divisor).0)
                    .collect();
                assert_eq!(
                    run::<_, _, i64>(FloorDivide, "mm->q", values, &[divisor], 2),
                    (expected, NO_FLAGS)
                );
            }
        }
        // An integer divisor can be the smallest number, which is not NaT.
        assert_eq!(
            run::<_, _, i64>(Divide, "mq->m", &values, &[i64::MIN], 1),
            (vec![0; values.len()], NO_FLAGS)
        );
        values[100] = NAT;
        let (quotients, flags) = run::<_, _, i64>(FloorDivide, "mm->q", &values, &[7i64], 1);
        assert_eq!((quotients[100], flags), (0, INVALID));
        let (quotients, flags) = run::<_, _, i64>(Divide, "mq->m", &values, &[7i64], 1);
        assert_eq!((quotients[100], flags), (NAT, NO_FLAGS));
    }

    #[test]
    fn overflow_stops_the_loop() {
        for stretch in [1, 2] {
            let a = [1i64, 2, i64::MAX, 4];
            let (out, result) = run::<_, _, i64>(Add, "Mm->M", &a, &[1i64; 4], stretch);
            assert_eq!(out, [2, 3, 0, 0]);
            assert_eq!(
                result.unwrap_err().to_string(),
                "Overflow in datetime64 + timedelta64 addition"
            );
        }
    }

    #[test]
    fn reductions() {
        let mut values: Vec<i64> = (1..=100).collect();
        let reduce = |ufunc, types, value: i64, values: &mut [i64]| {
            let entry = LOOPS
                .iter()
                .find(|entry| entry.ufunc == ufunc && entry.types == types)
                .unwrap();
            let mut accumulator = value;
            let pointer = (&raw mut accumulator).cast::<u8>();
            // SAFETY: input and output are the accumulator.
            let result = unsafe {
                (entry.run)(
                    &[pointer, values.as_mut_ptr().cast(), pointer],
                    &[values.len() as isize],
                    &[0, 8, 0],
                )
            };
            (accumulator, result)
        };
        assert_eq!(reduce(Add, "mm->m", 0, &mut values), (5050, NO_FLAGS));
        assert_eq!(reduce(Maximum, "MM->M", 7, &mut values), (100, NO_FLAGS));
        assert_eq!(reduce(Minimum, "MM->M", 7, &mut values), (1, NO_FLAGS));
        values[50] = NAT;
        assert_eq!(reduce(Add, "mm->m", 0, &mut values), (NAT, NO_FLAGS));
        assert_eq!(reduce(Maximum, "mm->m", 7, &mut values), (NAT, NO_FLAGS));
        assert_eq!(reduce(Minimum, "mm->m", 7, &mut values), (NAT, NO_FLAGS));
        assert_eq!(reduce(Fmax, "mm->m", 7, &mut values), (100, NO_FLAGS));
        assert_eq!(reduce(Fmin, "mm->m", 7, &mut values), (1, NO_FLAGS));
        let (partial, result) = reduce(Add, "mm->m", i64::MAX - 10, &mut values);
        assert_eq!(partial, i64::MAX);
        assert!(result.is_err());
    }

    #[test]
    fn accumulations() {
        let mut values: Vec<i64> = (0..100).collect();
        let pointer = values.as_mut_ptr().cast::<u8>();
        // SAFETY: the output starts one element after the first input, and there are 99
        // sums.
        let result = unsafe {
            timedelta_add_timedelta(
                &[pointer, pointer.add(8), pointer.add(8)],
                &[99],
                &[8, 8, 8],
            )
        };
        assert_eq!(result, NO_FLAGS);
        assert_eq!(values[99], 4950);
        // SAFETY: as above.
        let result = unsafe {
            maximum(
                &[pointer, pointer.add(8), pointer.add(8)],
                &[99],
                &[8, 8, 8],
            )
        };
        assert_eq!(result, NO_FLAGS);
        assert_eq!(values[99], 4950);
    }

    #[test]
    fn remaining_loops() {
        assert_eq!(
            run::<_, _, u8>(Less, "MM->?", &[1i64, NAT, 3], &[2i64, 5, 3], 1),
            (vec![1, 0, 0], NO_FLAGS)
        );
        assert_eq!(
            run::<_, _, u8>(NotEqual, "mm->?", &[1i64, NAT, 3], &[1i64], 2),
            (vec![0, 1, 1], NO_FLAGS)
        );
        assert_eq!(
            run::<_, _, i64>(Multiply, "md->m", &[3i64, 0], &[0.5f64, f64::INFINITY], 1),
            (vec![1, NAT], INVALID)
        );
        assert_eq!(
            run::<_, _, i64>(Multiply, "dm->m", &[2.5f64], &[2i64, NAT], 1),
            (vec![5, NAT], NO_FLAGS)
        );
        assert_eq!(
            run::<_, _, f64>(Divide, "mm->d", &[1i64, -3], &[2i64, 0], 1),
            (vec![0.5, f64::NEG_INFINITY], DIVIDE_BY_ZERO)
        );
        assert_eq!(
            run::<_, _, i64>(Remainder, "mm->m", &[5i64, -5, 5], &[3i64, 3, 0], 1),
            (vec![2, 1, NAT], DIVIDE_BY_ZERO)
        );

        let mut input = [5i64, NAT, -5];
        let mut other = [2i64, 1, 2];
        let (mut out1, mut out2) = ([0i64; 3], [0i64; 3]);
        let mut args: [*mut u8; 4] = [
            input.as_mut_ptr().cast(),
            other.as_mut_ptr().cast(),
            out1.as_mut_ptr().cast(),
            out2.as_mut_ptr().cast(),
        ];
        // SAFETY: all arrays have three elements.
        unsafe {
            assert_eq!(timedelta_divmod(&args, &[3], &[8; 4]), INVALID);
            assert_eq!((out1, out2), ([2, 0, -3], [1, NAT, 1]));
            let (mut low, mut high) = (-1i64, 1i64);
            args[1] = (&raw mut low).cast();
            args[2] = (&raw mut high).cast();
            assert_eq!(clip(&args, &[3], &[8, 0, 0, 8]), NO_FLAGS);
            assert_eq!(out2, [1, NAT, -1]);
            args[1] = args[0];
            assert_eq!(clip(&args, &[3], &[8, 8, 0, 8]), NO_FLAGS);
            assert_eq!(out2, [1, NAT, -5]);
            let args = [args[0], args[3]];
            assert_eq!(timedelta_absolute(&args, &[3], &[8, 8]), NO_FLAGS);
            assert_eq!(out2, [5, NAT, 5]);
            assert_eq!(ones_like(&args, &[2], &[8, 16]), NO_FLAGS);
            assert_eq!(out2, [1, NAT, 1]);
            assert_eq!(isfinite(&args, &[3], &[8, 1]), NO_FLAGS);
            assert_eq!(out2[0].to_ne_bytes()[..3], [1, 0, 1]);
        }
    }

    /// The pointers of empty arrays can be anything, even for reductions and scalar
    /// operands.
    #[test]
    fn empty_loops_touch_nothing() {
        let nowhere = core::ptr::dangling_mut::<i64>().cast::<u8>();
        for entry in &LOOPS {
            for steps in [[0; 4], [8; 4], [0, 8, 0, 0], [8, 0, 8, 8]] {
                // SAFETY: there are no elements.
                let flags = unsafe { (entry.run)(&[nowhere; 4], &[0], &steps) };
                assert_eq!(flags, NO_FLAGS, "{entry:?} {steps:?}");
            }
        }
    }

    #[test]
    fn finds_loops_by_type() {
        let meta = crate::meta::DatetimeMetaData::GENERIC;
        let datetime = LoopType::Time(TimeType::datetime(meta));
        let timedelta = LoopType::Time(TimeType::timedelta(meta));
        let types = |ufunc, types: &[LoopType]| find_loop(ufunc, types).map(|entry| entry.types);
        assert_eq!(types(Add, &[datetime, timedelta, datetime]), Some("Mm->M"));
        assert_eq!(types(Add, &[datetime, datetime, datetime]), None);
        assert_eq!(
            types(Divmod, &[timedelta, timedelta, LoopType::Int64, timedelta]),
            Some("mm->qm")
        );
        assert_eq!(types(Sign, &[timedelta, LoopType::Float64]), Some("m->d"));
        assert_eq!(types(Isnat, &[datetime, LoopType::Bool]), Some("M->?"));
    }
}

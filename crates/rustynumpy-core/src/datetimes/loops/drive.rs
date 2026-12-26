//! How the loops walk over their operands.
//!
//! The common layouts, contiguous operands and scalars, get a loop with constant
//! steps, which the compiler vectorises. It checks at run time whether the operands
//! overlap and handles one element after the other if they do, as the unoptimised
//! loop would. That matters for accumulations, where each result is the first operand
//! of the next element.
//!
//! Everything here is `inline(always)`, so that it is compiled for the instruction
//! set of the caller.
//!
//! # Safety
//!
//! The requirements of all functions are those of a [`Kernel`](crate::ufunc::Kernel):
//! `args` holds a pointer for every operand, to `dims[0]` valid and aligned elements
//! that are `steps` bytes apart. The element types must be those of the operands.

/// The step of a contiguous operand.
#[inline(always)]
const fn size<T>() -> isize {
    size_of::<T>() as isize
}

/// Reads element `i` of an operand.
///
/// # Safety
/// The element must be valid and aligned.
#[inline(always)]
pub(super) unsafe fn read<T: Copy>(operand: *const u8, i: isize, step: isize) -> T {
    // SAFETY: guaranteed by the caller.
    unsafe { operand.offset(i * step).cast::<T>().read() }
}

/// Writes element `i` of an operand.
///
/// # Safety
/// The element must be valid and aligned.
#[inline(always)]
pub(super) unsafe fn write<T: Copy>(operand: *mut u8, i: isize, step: isize, value: T) {
    // SAFETY: guaranteed by the caller.
    unsafe { operand.offset(i * step).cast::<T>().write(value) }
}

/// Calculates one output from one input.
///
/// # Safety
/// See the [module documentation](self).
#[inline(always)]
pub(super) unsafe fn unary<A: Copy, R: Copy>(
    args: [*mut u8; 2],
    n: isize,
    steps: [isize; 2],
    mut f: impl FnMut(A) -> R,
) {
    /// # Safety
    /// As above.
    #[inline(always)]
    unsafe fn run<A: Copy, R: Copy>(
        [input, output]: [*mut u8; 2],
        n: isize,
        [step_in, step_out]: [isize; 2],
        f: &mut impl FnMut(A) -> R,
    ) {
        for i in 0..n {
            // SAFETY: guaranteed by the caller.
            unsafe { write(output, i, step_out, f(read(input, i, step_in))) };
        }
    }
    let constant = [size::<A>(), size::<R>()];
    // SAFETY: guaranteed by the caller.
    unsafe {
        if steps == constant {
            run(args, n, constant, &mut f);
        } else {
            run(args, n, steps, &mut f);
        }
    }
}

/// Sets every element of an output.
///
/// # Safety
/// See the [module documentation](self).
#[inline(always)]
pub(super) unsafe fn fill<R: Copy>(output: *mut u8, n: isize, step: isize, value: R) {
    for i in 0..n {
        // SAFETY: guaranteed by the caller.
        unsafe { write(output, i, step, value) };
    }
}

/// Calls the function with the given steps, but as constants if they are those of
/// contiguous operands and scalars.
macro_rules! with_constant_steps {
    ($steps:expr, [$A:ty, $B:ty, $R:ty], $run:ident($($arg:expr),*)) => {{
        let steps: [isize; 3] = $steps;
        if steps == [size::<$A>(), size::<$B>(), size::<$R>()] {
            $run([size::<$A>(), size::<$B>(), size::<$R>()], $($arg),*)
        } else if steps == [size::<$A>(), 0, size::<$R>()] {
            $run([size::<$A>(), 0, size::<$R>()], $($arg),*)
        } else if steps == [0, size::<$B>(), size::<$R>()] {
            $run([0, size::<$B>(), size::<$R>()], $($arg),*)
        } else {
            $run(steps, $($arg),*)
        }
    }};
}

/// Calculates one output from two inputs.
///
/// # Safety
/// See the [module documentation](self).
#[inline(always)]
pub(super) unsafe fn binary<A: Copy, B: Copy, R: Copy>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
    mut f: impl FnMut(A, B) -> R,
) {
    /// # Safety
    /// As above.
    #[inline(always)]
    unsafe fn run<A: Copy, B: Copy, R: Copy>(
        [step1, step2, step3]: [isize; 3],
        [in1, in2, output]: [*mut u8; 3],
        n: isize,
        f: &mut impl FnMut(A, B) -> R,
    ) {
        for i in 0..n {
            // SAFETY: guaranteed by the caller.
            unsafe {
                write(
                    output,
                    i,
                    step3,
                    f(read(in1, i, step1), read(in2, i, step2)),
                )
            };
        }
    }
    let args = [args[0], args[1], args[2]];
    let steps = [steps[0], steps[1], steps[2]];
    // SAFETY: guaranteed by the caller.
    unsafe { with_constant_steps!(steps, [A, B, R], run(args, dims[0], &mut f)) }
}

/// `IS_BINARY_REDUCE`: whether a loop combines all elements of its second operand
/// into one result.
#[inline(always)]
fn is_reduction(args: &[*mut u8], steps: &[isize]) -> bool {
    std::ptr::eq(args[0], args[2]) && steps[0] == 0 && steps[2] == 0
}

/// [`binary`] for operations that are associative and commutative, so that the
/// compiler may reorder a reduction.
///
/// # Safety
/// See the [module documentation](self).
#[inline(always)]
pub(super) unsafe fn binary_or_reduce(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
    f: impl Fn(i64, i64) -> i64,
) {
    /// # Safety
    /// The operand must have `n` elements.
    #[inline(always)]
    unsafe fn reduce(
        start: i64,
        input: *const u8,
        n: isize,
        step: isize,
        f: &impl Fn(i64, i64) -> i64,
    ) -> i64 {
        // SAFETY: guaranteed by the caller.
        (0..n).fold(start, |total, i| f(total, unsafe { read(input, i, step) }))
    }
    // SAFETY: guaranteed by the caller. In a reduction, first input and output are the
    // same element.
    unsafe {
        if !is_reduction(args, steps) {
            return binary(args, dims, steps, f);
        }
        let result = args[0].cast::<i64>();
        let contiguous = size::<i64>();
        result.write(if steps[1] == contiguous {
            reduce(result.read(), args[1], dims[0], contiguous, &f)
        } else {
            reduce(result.read(), args[1], dims[0], steps[1], &f)
        });
    }
}

/// An element did not fit into the output.
#[derive(Debug, PartialEq)]
pub(super) struct Overflow;

/// Elements checked at once by [`checked`] and [`checked_sum`]. All operands of a block
/// fit into the first-level cache.
const BLOCK: isize = 256;

/// Below this many elements it does not pay to prepare for blocks.
const MIN_COUNT: isize = 8;

/// Whether two operands of eight-byte elements are the same or have nothing in common,
/// so that the order in which they are read and written does not matter.
#[inline(always)]
fn separate(input: *mut u8, step_in: isize, output: *mut u8, step_out: isize, n: isize) -> bool {
    let range = |start: *mut u8, step: isize| {
        let last = start.wrapping_offset((n - 1) * step);
        (start.min(last) as usize, start.max(last) as usize + 8)
    };
    let ((start1, end1), (start2, end2)) = (range(input, step_in), range(output, step_out));
    (input, step_in) == (output, step_out) || end1 <= start2 || end2 <= start1
}

/// Calculates with overflow checks. `f` returns the result and whether it is unusable.
///
/// Stops at the first overflow. The elements before it have been written then, the
/// others are untouched.
///
/// # Safety
/// See the [module documentation](self).
#[inline(always)]
pub(super) unsafe fn checked(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
    f: impl Fn(i64, i64) -> (i64, bool),
) -> Result<(), Overflow> {
    /// Looks for overflows a block at a time, without branches, and writes the results
    /// of blocks that have none. Returns the number of elements done.
    ///
    /// # Safety
    /// As above.
    #[inline(always)]
    unsafe fn run(
        [step1, step2, step3]: [isize; 3],
        [in1, in2, output]: [*mut u8; 3],
        n: isize,
        f: &impl Fn(i64, i64) -> (i64, bool),
    ) -> isize {
        let mut start = 0;
        while start < n {
            let end = n.min(start + BLOCK);
            let mut failed = false;
            for i in start..end {
                // SAFETY: guaranteed by the caller.
                failed |= unsafe { f(read(in1, i, step1), read(in2, i, step2)) }.1;
            }
            if failed {
                break;
            }
            for i in start..end {
                // SAFETY: guaranteed by the caller.
                unsafe {
                    write(
                        output,
                        i,
                        step3,
                        f(read(in1, i, step1), read(in2, i, step2)).0,
                    )
                };
            }
            start = end;
        }
        start
    }
    let n = dims[0];
    let in_blocks = n >= MIN_COUNT
        && steps[2] != 0
        && separate(args[0], steps[0], args[2], steps[2], n)
        && separate(args[1], steps[1], args[2], steps[2], n);
    // SAFETY: guaranteed by the caller.
    unsafe {
        let done = if in_blocks {
            let args = [args[0], args[1], args[2]];
            let steps = [steps[0], steps[1], steps[2]];
            with_constant_steps!(steps, [i64, i64, i64], run(args, n, &f))
        } else {
            0
        };
        checked_from(done, args, dims, steps, f)
    }
}

/// [`checked`], one element after the other, starting with number `start`.
///
/// # Safety
/// See the [module documentation](self).
#[inline(always)]
pub(super) unsafe fn checked_from(
    start: isize,
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
    f: impl Fn(i64, i64) -> (i64, bool),
) -> Result<(), Overflow> {
    for i in start..dims[0] {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let (result, overflow) = f(read(args[0], i, steps[0]), read(args[1], i, steps[1]));
            if overflow {
                return Err(Overflow);
            }
            write(args[2], i, steps[2], result);
        }
    }
    Ok(())
}

/// [`checked`] for additions, with a faster way to add up all elements of an operand.
/// It overflows if adding one element after the other does.
///
/// # Safety
/// See the [module documentation](self).
#[inline(always)]
pub(super) unsafe fn checked_or_sum(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
    f: impl Fn(i64, i64) -> (i64, bool),
) -> Result<(), Overflow> {
    const HALF: i64 = 1 << 62;
    /// As long as a total is at most `HALF`, a block of values up to this magnitude
    /// cannot make it overflow.
    const SMALL: i64 = (HALF - 1) / BLOCK as i64;

    /// The sum of a block, and whether any value is not small.
    ///
    /// # Safety
    /// The operand must have the elements.
    #[inline(always)]
    unsafe fn add_up(input: *const u8, start: isize, end: isize, step: isize) -> (i64, bool) {
        let (mut sum, mut large) = (0i64, false);
        for i in start..end {
            // SAFETY: guaranteed by the caller.
            let value: i64 = unsafe { read(input, i, step) };
            sum = sum.wrapping_add(value);
            large |= !(-SMALL..=SMALL).contains(&value);
        }
        (sum, large)
    }
    // SAFETY: guaranteed by the caller. In a reduction, first input and output are the
    // same element.
    unsafe {
        if !is_reduction(args, steps) {
            return checked(args, dims, steps, f);
        }
        let (result, input, step, n) = (args[0].cast::<i64>(), args[1], steps[1], dims[0]);
        let contiguous = size::<i64>();
        let mut total = result.read();
        let mut start = 0;
        while start < n {
            let end = n.min(start + BLOCK);
            let (sum, large) = if step == contiguous {
                add_up(input, start, end, contiguous)
            } else {
                add_up(input, start, end, step)
            };
            if !large && (-HALF..=HALF).contains(&total) {
                total += sum;
            } else {
                for i in start..end {
                    let (next, overflow) = f(total, read(input, i, step));
                    if overflow {
                        result.write(total);
                        return Err(Overflow);
                    }
                    total = next;
                }
            }
            start = end;
        }
        result.write(total);
    }
    Ok(())
}

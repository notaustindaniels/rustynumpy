//! Single transforms from one slice to another.
//!
//! The functions of the same names in `numpy/fft/pocketfft/pocketfft_hdronly.h`
//! work on arrays; those are in [`nd`](crate::nd). The ones here treat input
//! that does not have the right length like `numpy/fft/_pocketfft_umath.cpp`:
//! numbers in excess are ignored and missing ones taken to be zero.

use rnp_math::Complex;

use crate::error::FftError;
use crate::float::FftFloat;
use crate::lines::{C2c, C2r, Job, Line, Points, R2c, run_lines};
use crate::plan::{CfftPlan, RfftPlan};

/// Runs `job` for a single line.
///
/// # Safety
/// The slices must be valid for the job.
unsafe fn run<T: FftFloat, A, B>(
    job: &impl Job<T>,
    points: Points,
    input: &[A],
    output: &mut [B],
    fct: T,
) -> Result<(), FftError> {
    let line = Line {
        input: input.as_ptr().cast(),
        output: output.as_mut_ptr().cast(),
        fct,
    };
    // SAFETY: guaranteed by the caller.
    unsafe { run_lines(job, points, core::iter::once(line)) }
}

/// The points of two contiguous slices.
fn points<A, B>(input: &[A], _: &[B]) -> Points {
    Points {
        n_in: input.len(),
        step_in: size_of::<A>() as isize,
        step_out: size_of::<B>() as isize,
    }
}

/// Complex transform of `input`, times `fct`. The exponent is negative if
/// `forward`.
///
/// The transform has as many points as `output`, which must not be empty.
///
/// ```
/// use rnp_math::Complex;
///
/// let a = [1.0, 2.0, 3.0, 4.0].map(Complex::from_real);
/// let mut b = [Complex::default(); 4];
/// rnp_fft::c2c(&a, &mut b, true, 1.0)?;
/// let expected = [(10.0, 0.0), (-2.0, 2.0), (-2.0, 0.0), (-2.0, -2.0)];
/// assert_eq!(b, expected.map(|(re, im)| Complex::new(re, im)));
/// # Ok::<(), rnp_fft::FftError>(())
/// ```
pub fn c2c<T: FftFloat>(
    input: &[Complex<T>],
    output: &mut [Complex<T>],
    forward: bool,
    fct: T,
) -> Result<(), FftError> {
    let plan = &*CfftPlan::get(output.len())?;
    let points = points(input, output);
    // SAFETY: the output has as many points as the plan, and slices are aligned
    // and do not overlap.
    unsafe {
        run(
            &C2c {
                plan,
                points,
                forward,
            },
            points,
            input,
            output,
            fct,
        )
    }
}

/// Transform of `n` real numbers, times `fct`. The exponent is negative if
/// `forward`.
///
/// Only the first `n / 2 + 1` numbers of the spectrum are computed, since each of
/// the others is the complex conjugate of one of them. `output` must have exactly
/// this length, or the function fails with [`FftError::WrongOutputShape`].
pub fn r2c<T: FftFloat>(
    n: usize,
    input: &[T],
    output: &mut [Complex<T>],
    forward: bool,
    fct: T,
) -> Result<(), FftError> {
    let plan = &*RfftPlan::get(n)?;
    if output.len() != n / 2 + 1 {
        return Err(FftError::WrongOutputShape);
    }
    let points = points(input, output);
    // SAFETY: the length of the output has been checked, and slices are aligned
    // and do not overlap.
    unsafe {
        run(
            &R2c {
                plan,
                points,
                forward,
            },
            points,
            input,
            output,
            fct,
        )
    }
}

/// Transform with a real result, times `fct`. The exponent is negative if
/// `forward`.
///
/// The transform has as many points as `output`, which must not be empty. Of
/// `input`, the first `output.len() / 2 + 1` numbers are used. The imaginary part
/// of the first one is ignored, as is that of the last one if the length of
/// `output` is even: they would have to be zero for the result to be real.
pub fn c2r<T: FftFloat>(
    input: &[Complex<T>],
    output: &mut [T],
    forward: bool,
    fct: T,
) -> Result<(), FftError> {
    let plan = &*RfftPlan::get(output.len())?;
    let points = points(input, output);
    // SAFETY: the output has as many points as the plan, and slices are aligned
    // and do not overlap.
    unsafe {
        run(
            &C2r {
                plan,
                points,
                forward,
            },
            points,
            input,
            output,
            fct,
        )
    }
}

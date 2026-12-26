//! The inner loops of NumPy's FFT ufuncs.
//!
//! Ported from `numpy/fft/_pocketfft_umath.cpp`. All of them follow NumPy's
//! convention for generalised ufuncs: `args` are the data pointers of the input,
//! the normalisation factor and the output; `dims` holds the number of outer
//! iterations, the number of input points and the number of output points; and
//! `steps` holds the outer strides of the three operands followed by the strides
//! along the input and the output points, all in bytes.
//!
//! | ufunc         | signature     | types       | loop                 |
//! |---------------|---------------|-------------|----------------------|
//! | `fft`         | `(n),()->(m)` | `DdD` `FfF` | [`fft_loop`]         |
//! | `rfft_n_even` | `(n),()->(m)` | `ddD` `ffF` | [`rfft_n_even_loop`] |
//! | `rfft_n_odd`  | `(n),()->(m)` | `ddD` `ffF` | [`rfft_n_odd_loop`]  |
//! | `ifft`        | `(m),()->(n)` | `DdD` `FfF` | [`ifft_loop`]        |
//! | `irfft`       | `(m),()->(n)` | `Ddd` `Fff` | [`irfft_loop`]       |
//!
//! The number of output points is the length of the transform. Input points
//! beyond that are ignored and missing ones taken to be zero. For the real
//! transforms, `rfft_n_even` and `rfft_n_odd` stand for the two lengths that give
//! the same number of output points, `2 * m - 2` and `2 * m - 1`, and `irfft`
//! uses only the real parts of the numbers that have to be real.
//!
//! Every loop comes in two forms. The one with the plain name has the type of an
//! inner loop and panics if the transform cannot be done. The one starting with
//! `try_` returns the error instead, for the caller to raise the exception named
//! by [`FftError::class`].
//!
//! # Safety
//!
//! All loops have the same requirements. `args` must hold three pointers, `dims`
//! three sizes and `steps` five strides, describing memory that is valid for the
//! operands and aligned for their element types. The output must not overlap the
//! inputs, unless input and output start at the same address and have the same
//! strides. (NumPy makes temporary copies if operands overlap in any other way.)

use crate::error::FftError;
use crate::float::FftFloat;
use crate::lines::{C2c, C2r, Job, Line, Points, R2c, run_lines};
use crate::plan::{CfftPlan, RfftPlan};

/// The operands of a loop.
struct Operands {
    input: *const u8,
    fct: *const u8,
    output: *mut u8,
    outer: usize,
    outer_steps: [isize; 3],
    n_out: usize,
    points: Points,
}

impl Operands {
    fn new(args: &[*mut u8], dims: &[isize], steps: &[isize]) -> Operands {
        Operands {
            input: args[0],
            fct: args[1],
            output: args[2],
            outer: dims[0] as usize,
            outer_steps: [steps[0], steps[1], steps[2]],
            n_out: dims[2] as usize,
            points: Points {
                n_in: dims[1] as usize,
                step_in: steps[3],
                step_out: steps[4],
            },
        }
    }

    /// Whether NumPy passes the whole loop on to pocketfft's functions for
    /// arrays, because there is a register full of lines, the factor is the same
    /// for all of them, and all `needed` input points are there.
    ///
    /// The results are the same either way, but the errors are not: the functions
    /// for arrays do nothing if there are no points, whereas making a plan for a
    /// transform without points fails.
    fn uses_array_function<T>(&self, needed: usize) -> bool {
        // Lanes of a 128-bit register.
        let vlen = 16 / size_of::<T>();
        self.outer >= vlen && self.points.n_in >= needed && self.outer_steps[1] == 0
    }

    /// Runs `job` for every outer iteration.
    ///
    /// # Safety
    /// The operands must be valid for the job.
    unsafe fn run<T: FftFloat>(&self, job: &impl Job<T>) -> Result<(), FftError> {
        let [step_in, step_fct, step_out] = self.outer_steps;
        let lines = (0..self.outer).map(|i| {
            let i = i as isize;
            Line {
                input: self.input.wrapping_offset(step_in.wrapping_mul(i)),
                // SAFETY: there is a factor for every outer iteration.
                fct: unsafe {
                    *self
                        .fct
                        .wrapping_offset(step_fct.wrapping_mul(i))
                        .cast::<T>()
                },
                output: self.output.wrapping_offset(step_out.wrapping_mul(i)),
            }
        });
        // SAFETY: guaranteed by the caller.
        unsafe { run_lines(job, self.points, lines) }
    }
}

/// `fft_loop` for both directions.
unsafe fn c2c<T: FftFloat>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
    forward: bool,
) -> Result<(), FftError> {
    let ops = Operands::new(args, dims, steps);
    let [step_in, _, step_out] = ops.outer_steps;
    if ops.uses_array_function::<T>(ops.n_out) {
        if ops.n_out == 0 {
            return Ok(());
        }
        let in_place = ops.input == ops.output;
        if in_place && (step_in != step_out || ops.points.step_in != ops.points.step_out) {
            return Err(FftError::StrideMismatch);
        }
    }
    let plan = CfftPlan::get(ops.n_out)?;
    // SAFETY: guaranteed by the caller.
    unsafe {
        ops.run::<T>(&C2c {
            plan: &plan,
            points: ops.points,
            forward,
        })
    }
}

/// `rfft_impl`: a real transform of `npts` points.
unsafe fn r2c<T: FftFloat>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
    npts: usize,
) -> Result<(), FftError> {
    let ops = Operands::new(args, dims, steps);
    if npts == 0 && ops.uses_array_function::<T>(0) {
        return Ok(());
    }
    let plan = RfftPlan::get(npts)?;
    // SAFETY: guaranteed by the caller.
    unsafe {
        ops.run::<T>(&R2c {
            plan: &plan,
            points: ops.points,
            forward: true,
        })
    }
}

/// Forward complex transforms. `T` is the type of the real and imaginary parts.
///
/// # Safety
/// See the [module documentation](self#safety).
pub unsafe fn try_fft_loop<T: FftFloat>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<(), FftError> {
    // SAFETY: guaranteed by the caller.
    unsafe { c2c::<T>(args, dims, steps, true) }
}

/// Backward complex transforms. `T` is the type of the real and imaginary parts.
///
/// # Safety
/// See the [module documentation](self#safety).
pub unsafe fn try_ifft_loop<T: FftFloat>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<(), FftError> {
    // SAFETY: guaranteed by the caller.
    unsafe { c2c::<T>(args, dims, steps, false) }
}

/// Forward transforms of an even number of real points, twice the number of
/// output points minus two.
///
/// # Safety
/// See the [module documentation](self#safety).
pub unsafe fn try_rfft_n_even_loop<T: FftFloat>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<(), FftError> {
    // Without output points there is no matching number of input points.
    let npts = (dims[2] as usize)
        .checked_sub(1)
        .ok_or(FftError::ZeroLength)?
        * 2;
    // SAFETY: guaranteed by the caller.
    unsafe { r2c::<T>(args, dims, steps, npts) }
}

/// Forward transforms of an odd number of real points, twice the number of
/// output points minus one.
///
/// # Safety
/// See the [module documentation](self#safety).
pub unsafe fn try_rfft_n_odd_loop<T: FftFloat>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<(), FftError> {
    // Without output points there is no matching number of input points.
    let npts = (dims[2] as usize)
        .checked_sub(1)
        .ok_or(FftError::ZeroLength)?
        * 2
        + 1;
    // SAFETY: guaranteed by the caller.
    unsafe { r2c::<T>(args, dims, steps, npts) }
}

/// Backward transforms to real data.
///
/// # Safety
/// See the [module documentation](self#safety).
pub unsafe fn try_irfft_loop<T: FftFloat>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<(), FftError> {
    let ops = Operands::new(args, dims, steps);
    if ops.n_out == 0 && ops.uses_array_function::<T>(1) {
        return Ok(());
    }
    let plan = RfftPlan::get(ops.n_out)?;
    // SAFETY: guaranteed by the caller.
    unsafe {
        ops.run::<T>(&C2r {
            plan: &plan,
            points: ops.points,
            forward: false,
        })
    }
}

macro_rules! inner_loop {
    ($(#[$doc:meta])* $name:ident, $try_name:ident) => {
        $(#[$doc])*
        ///
        /// # Panics
        /// With the text of the [`FftError`] if the transform cannot be done.
        ///
        /// # Safety
        /// See the [module documentation](self#safety).
        pub unsafe fn $name<T: FftFloat>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
            // SAFETY: guaranteed by the caller.
            if let Err(error) = unsafe { $try_name::<T>(args, dims, steps) } {
                panic!("{error}");
            }
        }
    };
}
inner_loop!(
    /// [`try_fft_loop`] as an inner loop.
    fft_loop,
    try_fft_loop
);
inner_loop!(
    /// [`try_ifft_loop`] as an inner loop.
    ifft_loop,
    try_ifft_loop
);
inner_loop!(
    /// [`try_rfft_n_even_loop`] as an inner loop.
    rfft_n_even_loop,
    try_rfft_n_even_loop
);
inner_loop!(
    /// [`try_rfft_n_odd_loop`] as an inner loop.
    rfft_n_odd_loop,
    try_rfft_n_odd_loop
);
inner_loop!(
    /// [`try_irfft_loop`] as an inner loop.
    irfft_loop,
    try_irfft_loop
);

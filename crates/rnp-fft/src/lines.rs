//! Transforms of many lines of strided memory.
//!
//! This is the part `_pocketfft_umath.cpp` and the multi-dimensional functions
//! of `pocketfft_hdronly.h` have in common: collecting the points of a line, or
//! of several lines at once, in contiguous work space, running the plan, and
//! distributing the results. Both sources process a register full of lines
//! together where they can. The grouping does not influence the results, so it
//! is chosen purely for speed here.

use rnp_math::Complex;

use crate::error::FftError;
use crate::float::FftFloat;
use crate::plan::{CfftPlan, RfftPlan, scale_into};
use crate::scratch::Scratch;
use crate::simd::{Elem, Isa, Kernel, Level, Mode};

/// One line of input and output.
#[derive(Clone, Copy)]
pub(crate) struct Line<F> {
    /// First point of the input.
    pub(crate) input: *const u8,
    /// First point of the output.
    pub(crate) output: *mut u8,
    /// Factor to multiply the result by.
    pub(crate) fct: F,
}

/// How the points of every line are laid out.
#[derive(Clone, Copy)]
pub(crate) struct Points {
    /// Number of points in the input. Missing ones are taken to be zero.
    pub(crate) n_in: usize,
    /// Bytes between the points of the input.
    pub(crate) step_in: isize,
    /// Bytes between the points of the output.
    pub(crate) step_out: isize,
}

/// A transform that can be applied to several lines at a time.
pub(crate) trait Job<F: FftFloat> {
    /// Elements of work space needed.
    fn work_len(&self) -> usize;
    /// Handles one line per lane of `M::E`.
    ///
    /// # Safety
    /// The lines must be valid for the plan and the layout of the points. `work`
    /// must be valid for `work_len()` elements and not overlap them. The CPU must
    /// support `M::Isa`.
    unsafe fn run<M: Mode<F>>(&self, lines: &[Line<F>], work: *mut M::E);
}

/// Most lanes any element type has.
const MAX_LANES: usize = 8;

/// Runs `job` on all lines.
///
/// # Safety
/// The lines must be valid for the job. The output of a line must not overlap
/// any other output, nor any input except its own, which it may share if both
/// have the same layout.
pub(crate) unsafe fn run_lines<F: FftFloat, J: Job<F>>(
    job: &J,
    lines: impl ExactSizeIterator<Item = Line<F>>,
) -> Result<(), FftError> {
    // SAFETY: the CPU supports the level; the rest is up to the caller.
    unsafe {
        match Level::detect() {
            Level::Baseline => run_lines_with::<F, J, F::One0, F::Many0>(job, lines),
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => run_lines_with::<F, J, F::One2, F::Many2>(job, lines),
        }
    }
}

/// [`run_lines`] with given modes for one and for many lines.
///
/// # Safety
/// As for [`run_lines`]; and the CPU must support the modes.
unsafe fn run_lines_with<F: FftFloat, J: Job<F>, One: Mode<F, E = F>, Many: Mode<F>>(
    job: &J,
    mut lines: impl ExactSizeIterator<Item = Line<F>>,
) -> Result<(), FftError> {
    let lanes = <Many::E as Elem<F>>::LANES;
    let work_len = job.work_len();
    let batches = lines.len() / lanes;
    let mut work = if batches > 0 {
        Scratch::<F>::new(work_len.checked_mul(lanes).ok_or(FftError::OutOfMemory)?)?
    } else {
        Scratch::<F>::new(work_len)?
    };
    for _ in 0..batches {
        let null = Line { input: core::ptr::null(), output: core::ptr::null_mut(), fct: F::ZERO };
        let mut group = [null; MAX_LANES];
        for (line, next) in group[..lanes].iter_mut().zip(&mut lines) {
            *line = next;
        }
        // SAFETY: guaranteed by the caller.
        unsafe { job.run::<Many>(&group[..lanes], work.as_mut_ptr().cast()) };
    }
    for line in lines {
        // SAFETY: guaranteed by the caller.
        unsafe { job.run::<One>(&[line], work.as_mut_ptr()) };
    }
    Ok(())
}

/// Complex to complex.
pub(crate) struct C2c<'a, F: FftFloat> {
    pub(crate) plan: &'a CfftPlan<F>,
    pub(crate) points: Points,
    pub(crate) forward: bool,
}

impl<F: FftFloat> Job<F> for C2c<'_, F> {
    fn work_len(&self) -> usize {
        2 * self.plan.len() + self.plan.work_len()
    }

    unsafe fn run<M: Mode<F>>(&self, lines: &[Line<F>], work: *mut M::E) {
        let n = self.plan.len();
        let Points { n_in, step_in, step_out } = self.points;
        // SAFETY: guaranteed by the caller. With one lane, `M::E` is `F`.
        unsafe {
            let load = |buf| {
                M::Isa::call(GatherComplex { lines, offset: 0, step: step_in, n_in, n, buf });
            };
            if lines.len() == 1 && step_out == size_of::<Complex<F>>() as isize {
                // The output serves as one of the buffers.
                let out = lines[0].output.cast::<M::E>();
                let (data, other) = if self.plan.result_in_work() { (work, out) } else { (out, work) };
                load(data);
                let result = self.plan.run::<M>(data, other, self.forward);
                M::Isa::call(Scale { src: result, dst: out, n: 2 * n, fct: lines[0].fct });
            } else {
                load(work);
                let src = self.plan.run::<M>(work, work.add(2 * n), self.forward);
                M::Isa::call(ScatterComplex { src, lines, step: step_out, n });
            }
        }
    }
}

/// Real to complex. The input has `plan.len()` points, the output half as many
/// plus one.
pub(crate) struct R2c<'a, F: FftFloat> {
    pub(crate) plan: &'a RfftPlan<F>,
    pub(crate) points: Points,
    /// Sign of the exponent: negative if true.
    pub(crate) forward: bool,
}

impl<F: FftFloat> Job<F> for R2c<'_, F> {
    fn work_len(&self) -> usize {
        self.plan.len() + self.plan.work_len()
    }

    unsafe fn run<M: Mode<F>>(&self, lines: &[Line<F>], work: *mut M::E) {
        let n = self.plan.len();
        let Points { n_in, step_in, step_out } = self.points;
        // SAFETY: guaranteed by the caller. With one lane, `M::E` is `F`.
        unsafe {
            let load = |buf| M::Isa::call(GatherReal { lines, step: step_in, n_in, n, buf });
            if lines.len() == 1 && self.forward && step_out == size_of::<Complex<F>>() as isize {
                // In FFTPACK order, everything but r0 is where it belongs if the
                // spectrum starts at the imaginary part of the first number.
                let out = lines[0].output.cast::<M::E>();
                let spectrum = out.add(1);
                let (data, other) = if self.plan.result_in_work(true) {
                    (work, spectrum)
                } else {
                    (spectrum, work)
                };
                load(data);
                let result = self.plan.run::<M>(data, other, true);
                M::Isa::call(Scale { src: result, dst: spectrum, n, fct: lines[0].fct });
                *out = *spectrum;
                *spectrum = M::E::splat(F::ZERO);
                if n & 1 == 0 {
                    *out.add(n + 1) = M::E::splat(F::ZERO);
                }
            } else {
                load(work);
                let src = self.plan.run::<M>(work, work.add(n), true);
                M::Isa::call(ScatterSpectrum { src, lines, step: step_out, n, conj: !self.forward });
            }
        }
    }
}

/// Complex to real. The output has `plan.len()` points, and that is also how
/// many the input would have if it were not cut off after half of them.
pub(crate) struct C2r<'a, F: FftFloat> {
    pub(crate) plan: &'a RfftPlan<F>,
    pub(crate) points: Points,
    /// Sign of the exponent: negative if true.
    pub(crate) forward: bool,
}

impl<F: FftFloat> Job<F> for C2r<'_, F> {
    fn work_len(&self) -> usize {
        self.plan.len() + self.plan.work_len()
    }

    unsafe fn run<M: Mode<F>>(&self, lines: &[Line<F>], work: *mut M::E) {
        let n = self.plan.len();
        let Points { n_in, step_in, step_out } = self.points;
        // SAFETY: guaranteed by the caller. With one lane, `M::E` is `F`.
        unsafe {
            let load = |buf| {
                M::Isa::call(GatherSpectrum { lines, step: step_in, n_in, n, conj: self.forward, buf });
            };
            if lines.len() == 1 && step_out == size_of::<F>() as isize {
                // The output serves as one of the buffers.
                let out = lines[0].output.cast::<M::E>();
                let (data, other) =
                    if self.plan.result_in_work(false) { (work, out) } else { (out, work) };
                load(data);
                let result = self.plan.run::<M>(data, other, false);
                M::Isa::call(Scale { src: result, dst: out, n, fct: lines[0].fct });
            } else {
                load(work);
                let src = self.plan.run::<M>(work, work.add(n), false);
                M::Isa::call(ScatterReal { src, lines, step: step_out, n });
            }
        }
    }
}

/// See [`scale_into`].
struct Scale<F, E> {
    src: *const E,
    dst: *mut E,
    n: usize,
    fct: F,
}

impl<F: FftFloat, E: Elem<F>> Kernel for Scale<F, E> {
    type Out = ();
    #[inline(always)]
    unsafe fn run(self) {
        // SAFETY: guaranteed by the caller.
        unsafe { scale_into(self.src, self.dst, self.n, self.fct) }
    }
}

/// The pointer `step * i` bytes after `p`.
#[inline(always)]
fn at<T>(p: *const u8, step: isize, i: usize) -> *const T {
    p.wrapping_offset(step.wrapping_mul(i as isize)).cast()
}

/// The pointer `step * i` bytes after `p`.
#[inline(always)]
fn at_mut<T>(p: *mut u8, step: isize, i: usize) -> *mut T {
    p.wrapping_offset(step.wrapping_mul(i as isize)).cast()
}

/// Lane `j` of the element at `p`.
#[inline(always)]
fn lane<F, E>(p: *mut E, j: usize) -> *mut F {
    p.cast::<F>().wrapping_add(j)
}

/// The factors of all lines.
#[inline(always)]
fn factors<F: FftFloat, E: Elem<F>>(lines: &[Line<F>]) -> E {
    let mut k = E::splat(F::ZERO);
    for (j, line) in lines.iter().enumerate().take(E::LANES) {
        // SAFETY: `j` is less than the number of lanes.
        unsafe { *lane::<F, E>(&mut k, j) = line.fct };
    }
    k
}

/// `buf[i] = input[i]` for complex numbers, up to `n`.
struct GatherComplex<'a, F, E> {
    lines: &'a [Line<F>],
    /// Bytes to skip at the start of each line.
    offset: isize,
    step: isize,
    n_in: usize,
    n: usize,
    buf: *mut E,
}

impl<F: FftFloat, E: Elem<F>> Kernel for GatherComplex<'_, F, E> {
    type Out = ();
    #[inline(always)]
    unsafe fn run(self) {
        let Self { lines, offset, step, n_in, n, buf } = self;
        let count = n_in.min(n);
        // SAFETY: guaranteed by the caller.
        unsafe {
            if lines.len() == 1 && step == size_of::<Complex<F>>() as isize {
                let src = lines[0].input.wrapping_offset(offset);
                if src != buf.cast_const().cast() {
                    core::ptr::copy(src.cast::<E>(), buf, 2 * count);
                }
            } else {
                for i in 0..count {
                    for (j, line) in lines.iter().enumerate() {
                        let z: Complex<F> = *at(line.input.wrapping_offset(offset), step, i);
                        *lane(buf.add(2 * i), j) = z.re;
                        *lane(buf.add(2 * i + 1), j) = z.im;
                    }
                }
            }
            for i in 2 * count..2 * n {
                *buf.add(i) = E::splat(F::ZERO);
            }
        }
    }
}

/// `buf[i] = input[i]` for real numbers, up to `n`.
struct GatherReal<'a, F, E> {
    lines: &'a [Line<F>],
    step: isize,
    n_in: usize,
    n: usize,
    buf: *mut E,
}

impl<F: FftFloat, E: Elem<F>> Kernel for GatherReal<'_, F, E> {
    type Out = ();
    #[inline(always)]
    unsafe fn run(self) {
        let Self { lines, step, n_in, n, buf } = self;
        let count = n_in.min(n);
        // SAFETY: guaranteed by the caller.
        unsafe {
            if lines.len() == 1 && step == size_of::<F>() as isize {
                core::ptr::copy(lines[0].input.cast::<E>(), buf, count);
            } else {
                for i in 0..count {
                    for (j, line) in lines.iter().enumerate() {
                        *lane(buf.add(i), j) = *at::<F>(line.input, step, i);
                    }
                }
            }
            for i in count..n {
                *buf.add(i) = E::splat(F::ZERO);
            }
        }
    }
}

/// Reads the first half of a Hermitian spectrum into FFTPACK order.
struct GatherSpectrum<'a, F, E> {
    lines: &'a [Line<F>],
    step: isize,
    n_in: usize,
    /// Length of the real data.
    n: usize,
    conj: bool,
    buf: *mut E,
}

impl<F: FftFloat, E: Elem<F>> Kernel for GatherSpectrum<'_, F, E> {
    type Out = ();
    #[inline(always)]
    unsafe fn run(self) {
        let Self { lines, step, n_in, n, conj, buf } = self;
        // SAFETY: guaranteed by the caller. The input is read in ascending order
        // and always ahead of the output, so that they may be the same memory.
        unsafe {
            let real_part = |i: usize, to: *mut E| {
                for (j, line) in lines.iter().enumerate() {
                    *lane(to, j) = if i < n_in { *at::<F>(line.input, step, i) } else { F::ZERO };
                }
            };
            real_part(0, buf);
            let pairs = GatherComplex {
                lines,
                offset: step,
                step,
                n_in: n_in.saturating_sub(1),
                n: (n - 1) / 2,
                buf: buf.add(1),
            };
            pairs.run();
            if conj {
                for i in 1..=(n - 1) / 2 {
                    *buf.add(2 * i) = (*buf.add(2 * i)).neg();
                }
            }
            if n & 1 == 0 {
                real_part(n / 2, buf.add(n - 1));
            }
        }
    }
}

/// `output[i] = src[i] * fct` for complex numbers.
struct ScatterComplex<'a, F, E> {
    src: *const E,
    lines: &'a [Line<F>],
    step: isize,
    n: usize,
}

impl<F: FftFloat, E: Elem<F>> Kernel for ScatterComplex<'_, F, E> {
    type Out = ();
    #[inline(always)]
    unsafe fn run(self) {
        let Self { src, lines, step, n } = self;
        let k = factors::<F, E>(lines);
        // SAFETY: guaranteed by the caller.
        unsafe {
            for i in 0..n {
                let mut re = (*src.add(2 * i)).mul(k);
                let mut im = (*src.add(2 * i + 1)).mul(k);
                for (j, line) in lines.iter().enumerate() {
                    *at_mut(line.output, step, i) =
                        Complex::<F> { re: *lane(&mut re, j), im: *lane(&mut im, j) };
                }
            }
        }
    }
}

/// `output[i] = src[i] * fct` for real numbers.
struct ScatterReal<'a, F, E> {
    src: *const E,
    lines: &'a [Line<F>],
    step: isize,
    n: usize,
}

impl<F: FftFloat, E: Elem<F>> Kernel for ScatterReal<'_, F, E> {
    type Out = ();
    #[inline(always)]
    unsafe fn run(self) {
        let Self { src, lines, step, n } = self;
        let k = factors::<F, E>(lines);
        // SAFETY: guaranteed by the caller.
        unsafe {
            for i in 0..n {
                let mut x = (*src.add(i)).mul(k);
                for (j, line) in lines.iter().enumerate() {
                    *at_mut::<F>(line.output, step, i) = *lane(&mut x, j);
                }
            }
        }
    }
}

/// Writes a spectrum in FFTPACK order as complex numbers.
struct ScatterSpectrum<'a, F, E> {
    src: *const E,
    lines: &'a [Line<F>],
    step: isize,
    /// Length of the real data.
    n: usize,
    conj: bool,
}

impl<F: FftFloat, E: Elem<F>> Kernel for ScatterSpectrum<'_, F, E> {
    type Out = ();
    #[inline(always)]
    unsafe fn run(self) {
        let Self { src, lines, step, n, conj } = self;
        let k = factors::<F, E>(lines);
        // SAFETY: guaranteed by the caller.
        unsafe {
            let write = |i: usize, mut re: E, mut im: E| {
                for (j, line) in lines.iter().enumerate() {
                    *at_mut(line.output, step, i) =
                        Complex::<F> { re: *lane(&mut re, j), im: *lane(&mut im, j) };
                }
            };
            let zero = E::splat(F::ZERO);
            write(0, (*src).mul(k), zero);
            for i in 1..=(n - 1) / 2 {
                let im = (*src.add(2 * i)).mul(k);
                write(i, (*src.add(2 * i - 1)).mul(k), if conj { im.neg() } else { im });
            }
            if n & 1 == 0 {
                write(n / 2, (*src.add(n - 1)).mul(k), zero);
            }
        }
    }
}

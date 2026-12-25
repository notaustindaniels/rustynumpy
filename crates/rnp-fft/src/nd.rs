//! Transforms over several axes of strided arrays.
//!
//! Ported from `c2c`, `r2c`, `c2r` and `general_nd` in
//! `numpy/fft/pocketfft/pocketfft_hdronly.h`.
//!
//! The functions ending in `_raw` take pointers and strides in bytes, like the
//! originals. The others take slices and strides in elements. There, a slice
//! starts at the lowest address the array uses, so the element whose indices are
//! all zero is the first one of the slice unless some strides are negative.
//!
//! The axes are transformed one after the other: the first one of `axes` first
//! by [`c2c_nd`], but the last one first by [`r2c_nd`], and last by [`c2r_nd`].
//! The result is multiplied by the factor in the first step.

use std::sync::Arc;

use rnp_math::Complex;

use crate::error::FftError;
use crate::float::FftFloat;
use crate::lines::{C2c, C2r, Line, Points, R2c, run_lines};
use crate::plan::{CfftPlan, RfftPlan};
use crate::scratch::Scratch;

/// All lines along one axis of a pair of arrays.
struct LineIter<F> {
    /// Length and strides of the other axes, the innermost last.
    dims: Vec<Dim>,
    next: Line<F>,
    remaining: usize,
}

struct Dim {
    len: usize,
    pos: usize,
    stride_in: isize,
    stride_out: isize,
}

impl<F: FftFloat> LineIter<F> {
    fn new(
        shape: &[usize],
        axis: usize,
        input: (*const u8, &[isize]),
        output: (*mut u8, &[isize]),
        fct: F,
    ) -> LineIter<F> {
        let mut dims: Vec<Dim> = (0..shape.len())
            .filter(|&i| i != axis && shape[i] != 1)
            .map(|i| Dim {
                len: shape[i],
                pos: 0,
                stride_in: input.1[i],
                stride_out: output.1[i],
            })
            .collect();
        // Neighbouring lines share cache lines, so visit them together. The order
        // makes no difference to the results.
        dims.sort_by_key(|d| core::cmp::Reverse(d.stride_in.unsigned_abs().min(d.stride_out.unsigned_abs())));
        let remaining = dims.iter().map(|d| d.len).product();
        LineIter { dims, next: Line { input: input.0, output: output.0, fct }, remaining }
    }
}

impl<F: FftFloat> Iterator for LineIter<F> {
    type Item = Line<F>;

    #[inline]
    fn next(&mut self) -> Option<Line<F>> {
        self.remaining = self.remaining.checked_sub(1)?;
        let line = self.next;
        for d in self.dims.iter_mut().rev() {
            d.pos += 1;
            let (step_in, step_out) = if d.pos < d.len {
                (d.stride_in, d.stride_out)
            } else {
                d.pos = 0;
                let back = -(d.len as isize - 1);
                (d.stride_in.wrapping_mul(back), d.stride_out.wrapping_mul(back))
            };
            self.next.input = self.next.input.wrapping_offset(step_in);
            self.next.output = self.next.output.wrapping_offset(step_out);
            if d.pos != 0 {
                break;
            }
        }
        Some(line)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<F: FftFloat> ExactSizeIterator for LineIter<F> {}

/// `sanity_check`, in the order of the C++ code.
fn sanity_check(
    shape: &[usize],
    stride_in: &[isize],
    stride_out: &[isize],
    in_place: bool,
    axes: &[usize],
) -> Result<(), FftError> {
    let ndim = shape.len();
    if ndim < 1 {
        return Err(FftError::NoDimensions);
    }
    if stride_in.len() != ndim || stride_out.len() != ndim {
        return Err(FftError::StrideDimensionMismatch);
    }
    if in_place && stride_in != stride_out {
        return Err(FftError::StrideMismatch);
    }
    for (i, &axis) in axes.iter().enumerate() {
        if axis >= ndim {
            return Err(FftError::BadAxis);
        }
        if axes[..i].contains(&axis) {
            return Err(FftError::RepeatedAxis);
        }
    }
    Ok(())
}

/// The shape with axis `axis` replaced by the length of a halved spectrum.
fn halved(shape: &[usize], axis: usize) -> Vec<usize> {
    let mut shape = shape.to_vec();
    shape[axis] = shape[axis] / 2 + 1;
    shape
}

/// Complex transforms over `axes`, with strides in bytes. The exponent is
/// negative if `forward`. Without any axes nothing is written.
///
/// # Safety
/// `input` and `output` must be valid for arrays of the given shape and strides
/// and aligned. They may be the same if the strides are too, but must not overlap
/// otherwise.
#[allow(clippy::too_many_arguments)]
pub unsafe fn c2c_nd_raw<T: FftFloat>(
    shape: &[usize],
    stride_in: &[isize],
    stride_out: &[isize],
    axes: &[usize],
    forward: bool,
    input: *const Complex<T>,
    output: *mut Complex<T>,
    fct: T,
) -> Result<(), FftError> {
    if shape.contains(&0) {
        return Ok(());
    }
    let in_place = input == output.cast_const();
    sanity_check(shape, stride_in, stride_out, in_place, axes)?;
    let output = output.cast::<u8>();
    let mut source = (input.cast::<u8>(), stride_in);
    let mut fct = fct;
    let mut plan: Option<Arc<CfftPlan<T>>> = None;
    for &axis in axes {
        let len = shape[axis];
        let plan = match &mut plan {
            Some(plan) if plan.len() == len => plan,
            other => other.insert(CfftPlan::get(len)?),
        };
        let points = Points { n_in: len, step_in: source.1[axis], step_out: stride_out[axis] };
        let lines = LineIter::new(shape, axis, source, (output, stride_out), fct);
        // SAFETY: guaranteed by the caller.
        unsafe { run_lines(&C2c { plan, points, forward }, lines)? };
        // The factor has been applied; the other axes work in place.
        fct = T::ONE;
        source = (output.cast_const(), stride_out);
    }
    Ok(())
}

/// Transforms of real data over `axes`, with strides in bytes. The exponent is
/// negative if `forward`. The output is about half as long as the input, namely
/// `shape_in[a] / 2 + 1`, along the last one of `axes`.
///
/// # Safety
/// `input` and `output` must be valid for arrays of these shapes and strides and
/// aligned, and must not overlap.
#[allow(clippy::too_many_arguments)]
pub unsafe fn r2c_nd_raw<T: FftFloat>(
    shape_in: &[usize],
    stride_in: &[isize],
    stride_out: &[isize],
    axes: &[usize],
    forward: bool,
    input: *const T,
    output: *mut Complex<T>,
    fct: T,
) -> Result<(), FftError> {
    if shape_in.contains(&0) {
        return Ok(());
    }
    sanity_check(shape_in, stride_in, stride_out, false, axes)?;
    let (&axis, others) = axes.split_last().ok_or(FftError::BadAxis)?;
    let len = shape_in[axis];
    let plan = RfftPlan::get(len)?;
    let points = Points { n_in: len, step_in: stride_in[axis], step_out: stride_out[axis] };
    let lines =
        LineIter::new(shape_in, axis, (input.cast(), stride_in), (output.cast(), stride_out), fct);
    // SAFETY: guaranteed by the caller.
    unsafe {
        run_lines(&R2c { plan: &plan, points, forward }, lines)?;
        let shape_out = halved(shape_in, axis);
        c2c_nd_raw(&shape_out, stride_out, stride_out, others, forward, output, output, T::ONE)
    }
}

/// Transforms to real data over `axes`, with strides in bytes. The exponent is
/// negative if `forward`. The input is about half as long as the output, namely
/// `shape_out[a] / 2 + 1`, along the last one of `axes`.
///
/// # Safety
/// `input` and `output` must be valid for arrays of these shapes and strides and
/// aligned, and must not overlap.
#[allow(clippy::too_many_arguments)]
pub unsafe fn c2r_nd_raw<T: FftFloat>(
    shape_out: &[usize],
    stride_in: &[isize],
    stride_out: &[isize],
    axes: &[usize],
    forward: bool,
    input: *const Complex<T>,
    output: *mut T,
    fct: T,
) -> Result<(), FftError> {
    if shape_out.contains(&0) {
        return Ok(());
    }
    sanity_check(shape_out, stride_in, stride_out, false, axes)?;
    let (&axis, others) = axes.split_last().ok_or(FftError::BadAxis)?;
    let shape_in = halved(shape_out, axis);
    let mut source = (input, stride_in);

    // The other axes go first, into an intermediate array.
    let mut inter;
    let stride_inter;
    if !others.is_empty() {
        let total = shape_in
            .iter()
            .try_fold(1usize, |n, &len| n.checked_mul(len))
            .ok_or(FftError::OutOfMemory)?;
        inter = Scratch::<Complex<T>>::new(total)?;
        let mut stride = size_of::<Complex<T>>() as isize;
        let mut strides = vec![0; shape_in.len()];
        for (s, &len) in strides.iter_mut().zip(&shape_in).rev() {
            *s = stride;
            stride *= len as isize;
        }
        stride_inter = strides;
        let p = inter.as_mut_ptr();
        // SAFETY: guaranteed by the caller; `inter` was made for this shape.
        unsafe {
            c2c_nd_raw(&shape_in, stride_in, &stride_inter, others, forward, input, p, T::ONE)?;
        }
        source = (p, &stride_inter);
    }

    let plan = RfftPlan::get(shape_out[axis])?;
    let points =
        Points { n_in: shape_in[axis], step_in: source.1[axis], step_out: stride_out[axis] };
    let lines =
        LineIter::new(shape_out, axis, (source.0.cast(), source.1), (output.cast(), stride_out), fct);
    // SAFETY: guaranteed by the caller.
    unsafe { run_lines(&C2r { plan: &plan, points, forward }, lines) }
}

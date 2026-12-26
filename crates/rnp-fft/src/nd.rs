//! Transforms over several axes of strided arrays.
//!
//! Ported from `c2c`, `r2c`, `c2r` and `general_nd` in
//! `numpy/fft/pocketfft/pocketfft_hdronly.h`.
//!
//! The functions ending in `_raw` take pointers and strides in bytes, like the
//! originals. The others take slices and strides in elements, and check that all
//! elements are inside the slices. A slice has to start at the lowest address the
//! array uses, so the element whose indices are all zero is the first one of the
//! slice unless some strides are negative. If different indices lead to the same
//! element of an output, its value is unspecified.
//!
//! # Order of operations
//!
//! The axes are transformed one after the other, which matters for the rounding:
//! the first one of `axes` first by [`c2c_nd`], but the last one first by
//! [`r2c_nd`], and last by [`c2r_nd`]. The result is multiplied by the factor in
//! the first step, or in the last one by [`c2r_nd`].

use std::sync::Arc;

use rnp_math::Complex;

use crate::error::FftError;
use crate::float::FftFloat;
use crate::lines::{C2c, C2r, Line, Points, R2c, run_lines};
use crate::plan::{CfftPlan, RfftPlan};
use crate::scratch::Scratch;

/// All lines along one axis of a pair of arrays.
pub(crate) struct LineIter<F> {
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
    /// The lines of arrays whose shapes agree with `shape` except along `axis`.
    /// Strides are in bytes.
    pub(crate) fn new(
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
        dims.sort_by_key(|d| {
            core::cmp::Reverse(d.stride_in.unsigned_abs().min(d.stride_out.unsigned_abs()))
        });
        // Strides of zero allow for more lines than any program can live to see.
        let remaining = dims.iter().fold(1usize, |n, d| n.saturating_mul(d.len));
        LineIter {
            dims,
            next: Line {
                input: input.0,
                output: output.0,
                fct,
            },
            remaining,
        }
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
                (
                    d.stride_in.wrapping_mul(back),
                    d.stride_out.wrapping_mul(back),
                )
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

/// A pointer to the element with all indices zero, after checking that all
/// elements are inside the slice.
fn start_of<E>(data: &[E], shape: &[usize], strides: &[isize]) -> Result<*const E, FftError> {
    Ok(data
        .as_ptr()
        .wrapping_add(origin(shape, strides, data.len())?))
}

/// [`start_of`] for the output.
fn start_of_mut<E>(data: &mut [E], shape: &[usize], strides: &[isize]) -> Result<*mut E, FftError> {
    let origin = origin(shape, strides, data.len())?;
    // Derived from the whole slice, since there may be elements before this one.
    Ok(data.as_mut_ptr().wrapping_add(origin))
}

/// Finds the element with all indices zero of an array that starts with its
/// lowest address, and checks that `len` elements are enough for all of it.
fn origin(shape: &[usize], strides: &[isize], len: usize) -> Result<usize, FftError> {
    let (mut below, mut above) = (0usize, 0usize);
    for (&n, &stride) in shape.iter().zip(strides) {
        let side = if stride < 0 { &mut below } else { &mut above };
        *side = (n - 1)
            .checked_mul(stride.unsigned_abs())
            .and_then(|extent| side.checked_add(extent))
            .ok_or(FftError::OutOfBounds)?;
    }
    match below.checked_add(above) {
        Some(last) if last < len => Ok(below),
        _ => Err(FftError::OutOfBounds),
    }
}

/// Strides in bytes. Wrapping around can only happen along axes of length one,
/// whose strides are never used.
fn in_bytes<E>(strides: &[isize]) -> Vec<isize> {
    strides
        .iter()
        .map(|s| s.wrapping_mul(size_of::<E>() as isize))
        .collect()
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
        let points = Points {
            n_in: len,
            step_in: source.1[axis],
            step_out: stride_out[axis],
        };
        let lines = LineIter::new(shape, axis, source, (output, stride_out), fct);
        // SAFETY: guaranteed by the caller.
        unsafe {
            run_lines(
                &C2c {
                    plan,
                    points,
                    forward,
                },
                points,
                lines,
            )?
        };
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
    let points = Points {
        n_in: len,
        step_in: stride_in[axis],
        step_out: stride_out[axis],
    };
    let lines = LineIter::new(
        shape_in,
        axis,
        (input.cast(), stride_in),
        (output.cast(), stride_out),
        fct,
    );
    // SAFETY: guaranteed by the caller.
    unsafe {
        run_lines(
            &R2c {
                plan: &plan,
                points,
                forward,
            },
            points,
            lines,
        )?;
        let shape_out = halved(shape_in, axis);
        c2c_nd_raw(
            &shape_out,
            stride_out,
            stride_out,
            others,
            forward,
            output,
            output,
            T::ONE,
        )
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
            c2c_nd_raw(
                &shape_in,
                stride_in,
                &stride_inter,
                others,
                forward,
                input,
                p,
                T::ONE,
            )?;
        }
        source = (p, &stride_inter);
    }

    let plan = RfftPlan::get(shape_out[axis])?;
    let points = Points {
        n_in: shape_in[axis],
        step_in: source.1[axis],
        step_out: stride_out[axis],
    };
    let lines = LineIter::new(
        shape_out,
        axis,
        (source.0.cast(), source.1),
        (output.cast(), stride_out),
        fct,
    );
    // SAFETY: guaranteed by the caller.
    unsafe {
        run_lines(
            &C2r {
                plan: &plan,
                points,
                forward,
            },
            points,
            lines,
        )
    }
}

/// Transforms without any axes: `output` is `input` times `fct`. Strides are in
/// bytes.
///
/// # Safety
/// As for [`c2c_nd_raw`]; and there must be at least one dimension.
unsafe fn scale_nd<T: FftFloat>(
    shape: &[usize],
    stride_in: &[isize],
    stride_out: &[isize],
    input: *const Complex<T>,
    output: *mut Complex<T>,
    fct: T,
) {
    let axis = shape.len() - 1;
    let (from, to) = ((input.cast(), stride_in), (output.cast(), stride_out));
    for line in LineIter::new(shape, axis, from, to, fct) {
        for i in 0..shape[axis] as isize {
            let from = line.input.wrapping_offset(stride_in[axis].wrapping_mul(i));
            let to = line
                .output
                .wrapping_offset(stride_out[axis].wrapping_mul(i));
            // SAFETY: guaranteed by the caller.
            unsafe { *to.cast::<Complex<T>>() = (*from.cast::<Complex<T>>()).scale(fct) };
        }
    }
}

/// Complex transforms over `axes`. The exponent is negative if `forward`.
///
/// `output` gets the transform of `input`, times `fct`. Both have the given shape
/// and their own strides, counted in elements; see the [module
/// documentation](self) for where the slices have to start. Elements of `output`
/// that are not part of the array are left alone.
///
/// ```
/// use rnp_fft::nd::c2c_nd;
/// use rnp_math::Complex;
///
/// // Two rows of three numbers; transform the columns.
/// let a = [1.0, 2.0, 3.0, 10.0, 20.0, 30.0].map(Complex::from_real);
/// let mut b = [Complex::default(); 6];
/// c2c_nd(&[2, 3], &[3, 1], &[3, 1], &[0], true, &a, &mut b, 1.0)?;
/// assert_eq!(b.map(|z| z.re), [11.0, 22.0, 33.0, -9.0, -18.0, -27.0]);
/// # Ok::<(), rnp_fft::FftError>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn c2c_nd<T: FftFloat>(
    shape: &[usize],
    stride_in: &[isize],
    stride_out: &[isize],
    axes: &[usize],
    forward: bool,
    input: &[Complex<T>],
    output: &mut [Complex<T>],
    fct: T,
) -> Result<(), FftError> {
    if shape.contains(&0) {
        return Ok(());
    }
    sanity_check(shape, stride_in, stride_out, false, axes)?;
    let input = start_of(input, shape, stride_in)?;
    let output = start_of_mut(output, shape, stride_out)?;
    let stride_in = in_bytes::<Complex<T>>(stride_in);
    let stride_out = in_bytes::<Complex<T>>(stride_out);
    if axes.is_empty() {
        // SAFETY: all elements are inside the slices.
        unsafe { scale_nd(shape, &stride_in, &stride_out, input, output, fct) };
        return Ok(());
    }
    // SAFETY: all elements are inside the slices, which are aligned and cannot
    // overlap.
    unsafe {
        c2c_nd_raw(
            shape,
            &stride_in,
            &stride_out,
            axes,
            forward,
            input,
            output,
            fct,
        )
    }
}

/// [`c2c_nd`] with the result in the place of the input.
pub fn c2c_nd_in_place<T: FftFloat>(
    shape: &[usize],
    strides: &[isize],
    axes: &[usize],
    forward: bool,
    data: &mut [Complex<T>],
    fct: T,
) -> Result<(), FftError> {
    if shape.contains(&0) {
        return Ok(());
    }
    sanity_check(shape, strides, strides, true, axes)?;
    let p = start_of_mut(data, shape, strides)?;
    let strides = in_bytes::<Complex<T>>(strides);
    if axes.is_empty() {
        // SAFETY: all elements are inside the slice.
        unsafe { scale_nd(shape, &strides, &strides, p, p, fct) };
        return Ok(());
    }
    // SAFETY: as in `c2c_nd`; and the strides are the same.
    unsafe { c2c_nd_raw(shape, &strides, &strides, axes, forward, p, p, fct) }
}

/// Transforms of real data over `axes`. The exponent is negative if `forward`.
///
/// The input has shape `shape_in`. The output is about half as long along the
/// last one of `axes`, namely `shape_in[a] / 2 + 1`, because the other half would
/// be redundant. There must be at least one axis. Strides are counted in elements
/// of the respective array; see the [module documentation](self) for where the
/// slices have to start.
#[allow(clippy::too_many_arguments)]
pub fn r2c_nd<T: FftFloat>(
    shape_in: &[usize],
    stride_in: &[isize],
    stride_out: &[isize],
    axes: &[usize],
    forward: bool,
    input: &[T],
    output: &mut [Complex<T>],
    fct: T,
) -> Result<(), FftError> {
    if shape_in.contains(&0) {
        return Ok(());
    }
    sanity_check(shape_in, stride_in, stride_out, false, axes)?;
    let shape_out = halved(shape_in, *axes.last().ok_or(FftError::BadAxis)?);
    let input = start_of(input, shape_in, stride_in)?;
    let output = start_of_mut(output, &shape_out, stride_out)?;
    let (stride_in, stride_out) = (in_bytes::<T>(stride_in), in_bytes::<Complex<T>>(stride_out));
    // SAFETY: as in `c2c_nd`.
    unsafe {
        r2c_nd_raw(
            shape_in,
            &stride_in,
            &stride_out,
            axes,
            forward,
            input,
            output,
            fct,
        )
    }
}

/// Transforms to real data over `axes`. The exponent is negative if `forward`.
///
/// The output has shape `shape_out`. The input is about half as long along the
/// last one of `axes`, namely `shape_out[a] / 2 + 1`; the other half is implied by
/// the output being real. There must be at least one axis. Strides are counted in
/// elements of the respective array; see the [module documentation](self) for
/// where the slices have to start.
#[allow(clippy::too_many_arguments)]
pub fn c2r_nd<T: FftFloat>(
    shape_out: &[usize],
    stride_in: &[isize],
    stride_out: &[isize],
    axes: &[usize],
    forward: bool,
    input: &[Complex<T>],
    output: &mut [T],
    fct: T,
) -> Result<(), FftError> {
    if shape_out.contains(&0) {
        return Ok(());
    }
    sanity_check(shape_out, stride_in, stride_out, false, axes)?;
    let shape_in = halved(shape_out, *axes.last().ok_or(FftError::BadAxis)?);
    let input = start_of(input, &shape_in, stride_in)?;
    let output = start_of_mut(output, shape_out, stride_out)?;
    let (stride_in, stride_out) = (in_bytes::<Complex<T>>(stride_in), in_bytes::<T>(stride_out));
    // SAFETY: as in `c2c_nd`.
    unsafe {
        c2r_nd_raw(
            shape_out,
            &stride_in,
            &stride_out,
            axes,
            forward,
            input,
            output,
            fct,
        )
    }
}

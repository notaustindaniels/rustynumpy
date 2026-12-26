//! The transforms of `numpy.fft`, for arrays in contiguous memory.
//!
//! Ported from `numpy/fft/_pocketfft.py`. The one-dimensional functions take a
//! slice. The `n`-dimensional ones take a slice with the elements of an array in
//! C order and its shape, and return the same for the result. All of them give
//! exactly the numbers NumPy gives, including what follows from the way it
//! passes on the normalisation factor (see [`Norm::factor`]).
//!
//! There are no `fft2`, `ifft2`, `rfft2` and `irfft2`, because they differ from
//! the functions ending in `n` only by having `[-2, -1]` as the default for
//! `axes`.

use std::borrow::Cow;

use core::fmt;
use core::str::FromStr;

use rnp_math::{Complex, Float};

use crate::error::{AxisCheck, FftError};
use crate::float::FftFloat;
use crate::lines::{C2c, C2r, Job, Points, R2c, run_lines};
use crate::nd::{LineIter, c2c_nd_raw};
use crate::plan::{CfftPlan, RfftPlan};
use crate::scratch::vec_with_capacity;

/// NumPy's `norm`: which transform of a pair is scaled, and by what factor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Norm {
    /// `"backward"`: only the backward transform is scaled, by `1 / n`.
    #[default]
    Backward,
    /// `"ortho"`: both transforms are scaled, by `1 / sqrt(n)`.
    Ortho,
    /// `"forward"`: only the forward transform is scaled, by `1 / n`.
    Forward,
}

impl Norm {
    /// The name NumPy uses.
    pub fn as_str(self) -> &'static str {
        match self {
            Norm::Backward => "backward",
            Norm::Ortho => "ortho",
            Norm::Forward => "forward",
        }
    }

    /// The mode that treats backward transforms like this one treats forward
    /// transforms (`_swap_direction`).
    ///
    /// ```
    /// use rnp_fft::{Norm, hfft, ihfft};
    ///
    /// // `ihfft` belongs to `rfft`, but its exponent is that of a backward
    /// // transform. By default it is scaled like one.
    /// let spectrum = ihfft(&[1.0, 3.0], None, Norm::Backward)?;
    /// assert_eq!([spectrum[0].re, spectrum[1].re], [2.0, -1.0]);
    /// assert_eq!(hfft(&spectrum, Some(2), Norm::Backward)?, [1.0, 3.0]);
    /// # Ok::<(), rnp_fft::FftError>(())
    /// ```
    pub fn swap_direction(self) -> Norm {
        match self {
            Norm::Backward => Norm::Forward,
            Norm::Ortho => Norm::Ortho,
            Norm::Forward => Norm::Backward,
        }
    }

    /// The factor for forward transforms of `n` points, or for backward ones if
    /// applied to [`Norm::swap_direction`]. `None` means that there is no scaling.
    ///
    /// NumPy computes the factor in the precision of the data, but passes the
    /// integer 1 if there is no scaling. That has a side effect: the ufunc then
    /// picks its `double` loop even for single precision, so the transform is
    /// computed in double precision and only the result is rounded. The functions
    /// of this module do the same.
    pub fn factor<T: FftFloat>(self, n: usize) -> Option<T> {
        match self {
            Norm::Backward => None,
            Norm::Ortho => Some(T::ONE / Float::sqrt(T::from_usize(n))),
            Norm::Forward => Some(T::ONE / T::from_usize(n)),
        }
    }
}

impl fmt::Display for Norm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Norm {
    type Err = FftError;

    fn from_str(s: &str) -> Result<Norm, FftError> {
        match s {
            "backward" => Ok(Norm::Backward),
            "ortho" => Ok(Norm::Ortho),
            "forward" => Ok(Norm::Forward),
            _ => Err(FftError::InvalidNorm(s.to_owned())),
        }
    }
}

/// The index of an axis that may be counted from the end
/// (`normalize_axis_index`).
pub(crate) fn normalize_axis(
    axis: isize,
    ndim: usize,
    check: AxisCheck,
) -> Result<usize, FftError> {
    let index = if axis < 0 {
        ndim.checked_add_signed(axis)
    } else {
        Some(axis as usize)
    };
    index
        .filter(|&i| i < ndim)
        .ok_or(FftError::AxisOutOfBounds {
            axis: axis as i64,
            ndim,
            check,
        })
}

/// Number of elements of an array. As in NumPy, there cannot be too many even if
/// an axis of length zero is left out.
fn size(shape: &[usize]) -> Result<usize, FftError> {
    let others = shape.iter().filter(|&&len| len > 0);
    let size = others
        .copied()
        .try_fold(1usize, |n, len| n.checked_mul(len));
    match size {
        Some(size) if size <= isize::MAX as usize => Ok(if shape.contains(&0) { 0 } else { size }),
        _ => Err(FftError::OutOfMemory),
    }
}

/// The array a transform along one axis works on.
struct Source<'a, A> {
    data: &'a [A],
    shape: &'a [usize],
    axis: usize,
}

impl<A> Source<'_, A> {
    /// Transforms all lines to a new array that has `n_out` points along the
    /// axis.
    ///
    /// # Safety
    /// The lines must be valid for `job`, which must write `n_out` points of type
    /// `B`.
    unsafe fn run<T: FftFloat, B, J: Job<T>>(
        &self,
        n_out: usize,
        fct: T,
        job: impl FnOnce(Points) -> J,
    ) -> Result<Vec<B>, FftError> {
        let mut shape_out = self.shape.to_vec();
        shape_out[self.axis] = n_out;
        let total = size(&shape_out)?;
        let mut out = vec_with_capacity::<B>(total)?;
        if total > 0 {
            let strides_in = strides::<A>(self.shape);
            let strides_out = strides::<B>(&shape_out);
            let points = Points {
                n_in: self.shape[self.axis],
                step_in: strides_in[self.axis],
                step_out: strides_out[self.axis],
            };
            let input = (self.data.as_ptr().cast(), &strides_in[..]);
            let output = (out.as_mut_ptr().cast(), &strides_out[..]);
            let lines = LineIter::new(self.shape, self.axis, input, output, fct);
            // SAFETY: the arrays have the shapes given, and every element of the
            // output is written.
            unsafe {
                run_lines(&job(points), points, lines)?;
                out.set_len(total);
            }
        }
        Ok(out)
    }
}

/// Strides in bytes of an array in C order.
fn strides<A>(shape: &[usize]) -> Vec<isize> {
    let mut stride = size_of::<A>() as isize;
    let mut strides = vec![0; shape.len()];
    for (s, &len) in strides.iter_mut().zip(shape).rev() {
        *s = stride;
        // Strides of empty arrays are not used and may overflow.
        stride = stride.wrapping_mul(len as isize);
    }
    strides
}

/// Whether to go through `f64`, which is the case for `f32` without a factor.
fn needs_double<T: FftFloat>(fct: Option<T>) -> bool {
    fct.is_none() && size_of::<T>() < size_of::<f64>()
}

fn convert<T: FftFloat, U: FftFloat>(z: &Complex<T>) -> Complex<U> {
    Complex::new(U::from_f64(z.re.to_f64()), U::from_f64(z.im.to_f64()))
}

/// The factor for a transform of `n` points, after checking that there are any.
fn factor<T: FftFloat>(n: i64, norm: Norm, forward: bool) -> Result<(usize, Option<T>), FftError> {
    if n < 1 {
        return Err(FftError::InvalidPoints(n));
    }
    let norm = if forward { norm } else { norm.swap_direction() };
    let n = usize::try_from(n).map_err(|_| FftError::OutOfMemory)?;
    Ok((n, norm.factor(n)))
}

/// The number of points of a transform of a slice.
fn points_or(n: Option<usize>, default: i64) -> Result<i64, FftError> {
    match n {
        None => Ok(default),
        Some(n) => i64::try_from(n).map_err(|_| FftError::OutOfMemory),
    }
}

/// `_raw_fft` for `fft` and `ifft`.
fn c2c_axis<T: FftFloat>(
    a: &Source<'_, Complex<T>>,
    n: i64,
    norm: Norm,
    forward: bool,
) -> Result<Vec<Complex<T>>, FftError> {
    fn with_factor<T: FftFloat>(
        a: &Source<'_, Complex<T>>,
        n: usize,
        fct: T,
        forward: bool,
    ) -> Result<Vec<Complex<T>>, FftError> {
        let plan = &*CfftPlan::get(n)?;
        // SAFETY: the job writes as many points as the plan has.
        unsafe {
            a.run(n, fct, |points| C2c {
                plan,
                points,
                forward,
            })
        }
    }
    let (n, fct) = factor(n, norm, forward)?;
    if !needs_double(fct) {
        return with_factor(a, n, fct.unwrap_or(T::ONE), forward);
    }
    let data: Vec<_> = a.data.iter().map(convert).collect();
    let wide = Source {
        data: &data,
        shape: a.shape,
        axis: a.axis,
    };
    Ok(with_factor(&wide, n, 1.0, forward)?
        .iter()
        .map(convert)
        .collect())
}

/// `_raw_fft` for `rfft`.
fn r2c_axis<T: FftFloat>(
    a: &Source<'_, T>,
    n: i64,
    norm: Norm,
) -> Result<Vec<Complex<T>>, FftError> {
    fn with_factor<T: FftFloat>(
        a: &Source<'_, T>,
        n: usize,
        fct: T,
    ) -> Result<Vec<Complex<T>>, FftError> {
        let plan = &*RfftPlan::get(n)?;
        // SAFETY: the job writes half as many points as the plan has, plus one.
        unsafe {
            a.run(n / 2 + 1, fct, |points| R2c {
                plan,
                points,
                forward: true,
            })
        }
    }
    let (n, fct) = factor(n, norm, true)?;
    if !needs_double(fct) {
        return with_factor(a, n, fct.unwrap_or(T::ONE));
    }
    let data: Vec<_> = a.data.iter().map(|x| x.to_f64()).collect();
    let wide = Source {
        data: &data,
        shape: a.shape,
        axis: a.axis,
    };
    Ok(with_factor(&wide, n, 1.0)?.iter().map(convert).collect())
}

/// `_raw_fft` for `irfft`.
fn c2r_axis<T: FftFloat>(
    a: &Source<'_, Complex<T>>,
    n: i64,
    norm: Norm,
) -> Result<Vec<T>, FftError> {
    fn with_factor<T: FftFloat>(
        a: &Source<'_, Complex<T>>,
        n: usize,
        fct: T,
    ) -> Result<Vec<T>, FftError> {
        let plan = &*RfftPlan::get(n)?;
        // SAFETY: the job writes as many points as the plan has.
        unsafe {
            a.run(n, fct, |points| C2r {
                plan,
                points,
                forward: false,
            })
        }
    }
    let (n, fct) = factor(n, norm, false)?;
    if !needs_double(fct) {
        return with_factor(a, n, fct.unwrap_or(T::ONE));
    }
    let data: Vec<_> = a.data.iter().map(convert).collect();
    let wide = Source {
        data: &data,
        shape: a.shape,
        axis: a.axis,
    };
    Ok(with_factor(&wide, n, 1.0)?
        .iter()
        .map(|&x| T::from_f64(x))
        .collect())
}

/// A slice as an array with one axis.
macro_rules! line {
    ($a:expr) => {
        &Source {
            data: $a,
            shape: &[$a.len()],
            axis: 0,
        }
    };
}

/// The default number of points if only `len` numbers of the spectrum are given,
/// because the others are redundant.
fn real_points(len: usize) -> i64 {
    (len as i64 - 1).saturating_mul(2)
}

/// `numpy.fft.fft`: the discrete Fourier transform.
///
/// `n`, the number of points, is the length of `a` by default. If they differ,
/// `a` is cut off or extended with zeros. Fails with
/// [`FftError::InvalidPoints`] if there are no points.
///
/// ```
/// use rnp_fft::{Norm, fft, ifft};
/// use rnp_math::Complex;
///
/// let a = [1.0, 2.0, 3.0, 4.0].map(Complex::from_real);
/// let spectrum = fft(&a, None, Norm::Backward)?;
/// assert_eq!(spectrum[1], Complex::new(-2.0, 2.0));
/// assert_eq!(ifft(&spectrum, None, Norm::Backward)?, a);
/// # Ok::<(), rnp_fft::FftError>(())
/// ```
pub fn fft<T: FftFloat>(
    a: &[Complex<T>],
    n: Option<usize>,
    norm: Norm,
) -> Result<Vec<Complex<T>>, FftError> {
    c2c_axis(line!(a), points_or(n, a.len() as i64)?, norm, true)
}

/// `numpy.fft.ifft`: the inverse of [`fft`], with the same conventions for `n`.
pub fn ifft<T: FftFloat>(
    a: &[Complex<T>],
    n: Option<usize>,
    norm: Norm,
) -> Result<Vec<Complex<T>>, FftError> {
    c2c_axis(line!(a), points_or(n, a.len() as i64)?, norm, false)
}

/// `numpy.fft.rfft`: the first half of the spectrum of real numbers, `n / 2 + 1`
/// numbers in all, with the same conventions for `n` as in [`fft`].
pub fn rfft<T: FftFloat>(
    a: &[T],
    n: Option<usize>,
    norm: Norm,
) -> Result<Vec<Complex<T>>, FftError> {
    r2c_axis(line!(a), points_or(n, a.len() as i64)?, norm)
}

/// `numpy.fft.irfft`: the inverse of [`rfft`].
///
/// `n` is the number of points in the result. The spectrum does not tell whether
/// it is even or odd; the default is `2 * (a.len() - 1)`. The spectrum is cut off
/// or extended with zeros if it does not have `n / 2 + 1` numbers.
///
/// ```
/// use rnp_fft::{Norm, irfft, rfft};
///
/// let a: [f64; 3] = [1.0, 2.0, 6.0];
/// let spectrum = rfft(&a, None, Norm::Ortho)?;
/// assert_eq!(spectrum.len(), 2);
/// let b = irfft(&spectrum, Some(3), Norm::Ortho)?;
/// assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-14));
/// # Ok::<(), rnp_fft::FftError>(())
/// ```
pub fn irfft<T: FftFloat>(
    a: &[Complex<T>],
    n: Option<usize>,
    norm: Norm,
) -> Result<Vec<T>, FftError> {
    c2r_axis(line!(a), points_or(n, real_points(a.len()))?, norm)
}

/// `numpy.fft.hfft`: the real spectrum of a signal with Hermitian symmetry, of
/// which only the first half is given.
///
/// This is [`irfft`] of the complex conjugate, scaled like a forward transform.
/// `n` has the same meaning and default as there.
pub fn hfft<T: FftFloat>(
    a: &[Complex<T>],
    n: Option<usize>,
    norm: Norm,
) -> Result<Vec<T>, FftError> {
    let conj: Vec<_> = a.iter().map(|z| z.conj()).collect();
    irfft(&conj, n, norm.swap_direction())
}

/// `numpy.fft.ihfft`: the inverse of [`hfft`].
///
/// This is the complex conjugate of [`rfft`], scaled like a backward transform.
pub fn ihfft<T: FftFloat>(
    a: &[T],
    n: Option<usize>,
    norm: Norm,
) -> Result<Vec<Complex<T>>, FftError> {
    let mut out = rfft(a, n, norm.swap_direction())?;
    for z in &mut out {
        *z = z.conj();
    }
    Ok(out)
}

/// `_cook_nd_args`: the axes to transform, in the order in which it is done, and
/// the number of points for each. That is from the last axis to the first, or the
/// other way round if the last one is transformed by [`irfft`].
fn cook_nd_args(
    shape: &[usize],
    s: Option<&[isize]>,
    axes: Option<&[isize]>,
    inverse_real: bool,
) -> Result<Vec<(usize, i64)>, FftError> {
    let ndim = shape.len();
    let count = axes.map(<[_]>::len).or(s.map(<[_]>::len)).unwrap_or(ndim);
    if s.is_some_and(|s| s.len() != count) {
        return Err(FftError::ShapeAxesMismatch);
    }
    let mut args = Vec::with_capacity(count);
    for i in 0..count {
        // By default, the last axes are transformed.
        let axis = axes.map_or(i as isize - count as isize, |axes| axes[i]);
        let whole = |check| normalize_axis(axis, ndim, check).map(|axis| shape[axis]);
        let n = match s.map(|s| s[i]) {
            None if inverse_real && i == count - 1 => real_points(whole(AxisCheck::Take)?),
            None => whole(AxisCheck::Take)? as i64,
            Some(-1) => whole(AxisCheck::Index)? as i64,
            Some(n) => n as i64,
        };
        args.push((axis, n));
    }
    if !inverse_real {
        args.reverse();
    }
    // The checks each transform makes, so that the first error is the one NumPy
    // runs into.
    let check = |(axis, n)| {
        if n < 1 {
            Err(FftError::InvalidPoints(n))
        } else {
            Ok((normalize_axis(axis, ndim, AxisCheck::Normalize)?, n))
        }
    };
    args.into_iter().map(check).collect()
}

/// Fails unless `len` elements are what an array of this shape has.
fn check_len(len: usize, shape: &[usize]) -> Result<(), FftError> {
    if size(shape) == Ok(len) {
        Ok(())
    } else {
        Err(FftError::OutOfBounds)
    }
}

/// [`fft`] or [`ifft`] over the given axes, one after the other.
fn c2c_axes<'a, T: FftFloat>(
    mut a: Cow<'a, [Complex<T>]>,
    shape: &mut [usize],
    axes: impl IntoIterator<Item = (usize, i64)>,
    norm: Norm,
    forward: bool,
) -> Result<Cow<'a, [Complex<T>]>, FftError> {
    for (axis, n) in axes {
        let (len, fct) = factor::<T>(n, norm, forward)?;
        match &mut a {
            Cow::Owned(a) if len == shape[axis] && !needs_double(fct) => {
                let strides = strides::<Complex<T>>(shape);
                let p = a.as_mut_ptr();
                let fct = fct.unwrap_or(T::ONE);
                // SAFETY: the strides are those of an array of this shape.
                unsafe { c2c_nd_raw(shape, &strides, &strides, &[axis], forward, p, p, fct)? }
            }
            _ => {
                let source = Source {
                    data: &a,
                    shape,
                    axis,
                };
                a = Cow::Owned(c2c_axis(&source, n, norm, forward)?);
                shape[axis] = len;
            }
        }
    }
    Ok(a)
}

/// `numpy.fft.fftn`: the discrete Fourier transform over several axes.
///
/// `a` holds the elements of an array of the given shape in C order. Returned are
/// the elements and the shape of the result.
///
/// `s` gives the number of points for each of `axes`, where -1 stands for the
/// length of the axis. If it differs from the length, the array is cut off or
/// extended with zeros. Negative axes count from the end, and an axis that is
/// given more than once is transformed as many times. By default, all axes are
/// transformed, or the last ones if only `s` is given.
///
/// ```
/// use rnp_fft::{Norm, fftn};
/// use rnp_math::Complex;
///
/// let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0].map(Complex::from_real);
/// // Transform the columns of two rows, extended to four.
/// let (spectrum, shape) = fftn(&a, &[2, 3], Some(&[4]), Some(&[0]), Norm::Backward)?;
/// assert_eq!(shape, [4, 3]);
/// assert_eq!(spectrum[3], Complex::new(1.0, -4.0));
/// # Ok::<(), rnp_fft::FftError>(())
/// ```
///
/// # Errors
///
/// Fails if an axis does not exist, if `s` and `axes` have different lengths, if
/// there are fewer than one point, or with [`FftError::OutOfBounds`] if `a` does
/// not have as many elements as the shape says.
pub fn fftn<T: FftFloat>(
    a: &[Complex<T>],
    shape: &[usize],
    s: Option<&[isize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<(Vec<Complex<T>>, Vec<usize>), FftError> {
    c2c_nd(a, shape, s, axes, norm, true)
}

/// `numpy.fft.ifftn`: the inverse of [`fftn`], with the same conventions.
pub fn ifftn<T: FftFloat>(
    a: &[Complex<T>],
    shape: &[usize],
    s: Option<&[isize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<(Vec<Complex<T>>, Vec<usize>), FftError> {
    c2c_nd(a, shape, s, axes, norm, false)
}

/// `_raw_fftnd`
fn c2c_nd<T: FftFloat>(
    a: &[Complex<T>],
    shape: &[usize],
    s: Option<&[isize]>,
    axes: Option<&[isize]>,
    norm: Norm,
    forward: bool,
) -> Result<(Vec<Complex<T>>, Vec<usize>), FftError> {
    check_len(a.len(), shape)?;
    let axes = cook_nd_args(shape, s, axes, false)?;
    let mut shape = shape.to_vec();
    let out = c2c_axes(Cow::Borrowed(a), &mut shape, axes, norm, forward)?;
    Ok((out.into_owned(), shape))
}

/// `numpy.fft.rfftn`: the transform of real numbers over several axes.
///
/// The last one of `axes` is transformed by [`rfft`], and then the others, from
/// the last to the first, by [`fft`]. Otherwise this is like [`fftn`], except that
/// there must be at least one axis ([`FftError::NoAxes`]).
pub fn rfftn<T: FftFloat>(
    a: &[T],
    shape: &[usize],
    s: Option<&[isize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<(Vec<Complex<T>>, Vec<usize>), FftError> {
    check_len(a.len(), shape)?;
    let axes = cook_nd_args(shape, s, axes, false)?;
    let mut axes = axes.into_iter();
    let (axis, n) = axes.next().ok_or(FftError::NoAxes)?;
    let mut shape = shape.to_vec();
    let out = r2c_axis(
        &Source {
            data: a,
            shape: &shape,
            axis,
        },
        n,
        norm,
    )?;
    shape[axis] = n as usize / 2 + 1;
    let out = c2c_axes(Cow::Owned(out), &mut shape, axes, norm, true)?;
    Ok((out.into_owned(), shape))
}

/// `numpy.fft.irfftn`: the inverse of [`rfftn`].
///
/// All axes but the last one of `axes` are transformed by [`ifft`], from the first
/// to the last, and that one by [`irfft`]. If `s` is not given, the length of the
/// result along this axis is `2 * (m - 1)`, where `m` is its length in the input.
pub fn irfftn<T: FftFloat>(
    a: &[Complex<T>],
    shape: &[usize],
    s: Option<&[isize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<(Vec<T>, Vec<usize>), FftError> {
    check_len(a.len(), shape)?;
    let mut axes = cook_nd_args(shape, s, axes, true)?;
    let (axis, n) = axes.pop().ok_or(FftError::NoAxes)?;
    let mut shape = shape.to_vec();
    let a = c2c_axes(Cow::Borrowed(a), &mut shape, axes, norm, false)?;
    let out = c2r_axis(
        &Source {
            data: &a,
            shape: &shape,
            axis,
        },
        n,
        norm,
    )?;
    shape[axis] = n as usize;
    Ok((out, shape))
}

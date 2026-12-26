//! `np.fft`: discrete Fourier transforms (`numpy/fft/_pocketfft.py`, `numpy/fft/_helper.py`).
//!
//! ```
//! # use rustynumpy as np;
//! // Which frequency is in the signal?
//! let t = np::arange(64)? / 64.0;
//! let signal = np::sin(2.0 * np::pi * 5.0 * &t)?;
//! let spectrum = np::fft::rfft(&signal, ())?;
//! let frequencies = np::fft::rfftfreq(64, 1.0 / 64.0)?;
//! let strongest = spectrum.abs().argmax(())?;
//! assert_eq!(frequencies.get(&strongest)?, 5.0);
//!
//! assert!(np::allclose(np::fft::irfft(&spectrum, ())?, &signal, ())?);
//! # Ok::<(), np::Error>(())
//! ```
//!
//! | | complex | real numbers to half of a spectrum | the other way round |
//! |---|---|---|---|
//! | along one axis | [`fft`], [`ifft`] | [`rfft`], [`irfft`] | [`ihfft`], [`hfft`] |
//! | along two axes | [`fft2`], [`ifft2`] | [`rfft2`], [`irfft2`] | |
//! | along several axes | [`fftn`], [`ifftn`] | [`rfftn`], [`irfftn`] | |
//!
//! They calculate with 32 bits for `float32` and `complex64`, and also for `float16`, and with 64
//! bits for everything else.

use crate::args::{Call, Integer, IntoAxes, IntoFloat, Number, Operand, options::options};
use crate::error::Result;
use crate::ufunc::{RECIPROCAL, SQRT, UFunc};
use crate::warnings::{WarningKind, warn};
use crate::{Array, ArrayLike, ArrayView, calls};
use rustynumpy_core::dims::normalize_axis;
use rustynumpy_core::gufuncs::fft::get;
use rustynumpy_core::{self as engine, Error};

/// In which direction a transform is divided by the number of points, so that forward and back
/// again gives the original.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Norm {
    /// `"backward"`: only the inverse transform.
    #[default]
    Backward,
    /// `"ortho"`: both, by the square root.
    Ortho,
    /// `"forward"`: only the forward transform.
    Forward,
}

impl Norm {
    /// For a transform in the other direction.
    fn swapped(self) -> Norm {
        match self {
            Norm::Backward => Norm::Forward,
            Norm::Ortho => Norm::Ortho,
            Norm::Forward => Norm::Backward,
        }
    }
}

options! {
    /// Options of transforms along one axis. The number of points can also be given directly.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::fft::{Fft, Norm};
    /// let a = np::ones((4, 6), ())?;
    /// assert_eq!(np::fft::fft(&a, ())?.shape(), [4, 6]);
    /// assert_eq!(np::fft::fft(&a, 8)?.shape(), [4, 8]);
    /// let along_columns = np::fft::fft(&a, Fft::new().axis(0).norm(Norm::Ortho))?;
    /// assert_eq!(along_columns.get(0)?, [2.0; 6]);
    /// # Ok::<(), np::Error>(())
    /// ```
    Fft from integer(n) {
        /// `n=`: the number of points. The array is cut off or filled with zeros. By default, it is
        /// the length of the array along the axis; for `irfft` and `hfft` this is the length of the
        /// output, by default `2 * (m - 1)`.
        n: some_integer;
        /// `axis=`: the axis to transform, which is the last one by default.
        axis: integer = -1;
        /// `norm=`: in which direction to divide by the number of points.
        norm: value(Norm) = Norm::Backward;
    }
}

options! {
    /// Options of transforms along several axes. The shape can also be given directly.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::fft::Fftn;
    /// let a = np::ones((4, 6, 8), ())?;
    /// assert_eq!(np::fft::fft2(&a, (8, 16))?.shape(), [4, 8, 16]);
    /// assert_eq!(np::fft::fftn(&a, Fftn::new().s((8, 16)).axes((0, 1)))?.shape(), [8, 16, 8]);
    /// # Ok::<(), np::Error>(())
    /// ```
    Fftn from shape(s) {
        /// `s=`: the number of points along each of the axes. The array is cut off or filled with
        /// zeros. -1 stands for the length of the array.
        s: shape;
        /// `axes=`: the axes to transform. By default these are the last two for `fft2` and similar
        /// functions, and all for `fftn` and similar ones.
        axes: axes;
        /// `norm=`: in which direction to divide by the number of points.
        norm: value(Norm) = Norm::Backward;
    }
}

static FFT: UFunc<2, 1> = UFunc::with_registry("fft", get);
static IFFT: UFunc<2, 1> = UFunc::with_registry("ifft", get);
static RFFT_EVEN: UFunc<2, 1> = UFunc::with_registry("rfft_n_even", get);
static RFFT_ODD: UFunc<2, 1> = UFunc::with_registry("rfft_n_odd", get);
static IRFFT: UFunc<2, 1> = UFunc::with_registry("irfft", get);

/// The transforms along one axis that the others are made of.
#[derive(Clone, Copy, PartialEq)]
enum Transform {
    Forward,
    Backward,
    RealForward,
    RealBackward,
}

impl Transform {
    /// `_raw_fft`
    fn run(self, a: &ArrayView<'_>, options: &Fft) -> engine::Result<Array> {
        let axis = normalize_axis(options.axis, a.ndim())?;
        let len = a.raw().shape[axis];
        let n = options.n.unwrap_or(match self {
            Transform::RealBackward => 2 * (len - 1),
            _ => len,
        });
        if n < 1 {
            return Err(Error::value(format!(
                "Invalid number of FFT data points ({n}) specified."
            )));
        }
        let float = Operand::Number(Number::Float(1.0));
        let real = calls::result_type(&[a.real()?.operand(), float])?;
        let norm = match self {
            Transform::Forward | Transform::RealForward => options.norm,
            Transform::Backward | Transform::RealBackward => options.norm.swapped(),
        };
        let factor = match norm {
            Norm::Backward => None,
            Norm::Ortho => Some(RECIPROCAL.call(SQRT.call(n, Call::new().dtype(&real))?, ())?),
            Norm::Forward => Some(RECIPROCAL.call(n, Call::new().dtype(&real))?),
        };
        let dtype = match self {
            Transform::RealBackward => real,
            _ => {
                let imaginary = Number::Complex(crate::complex128::new(0.0, 1.0));
                calls::result_type(&[a.operand(), Operand::Number(imaginary)])?
            }
        };
        let (ufunc, points) = match self {
            Transform::Forward => (&FFT, n),
            Transform::Backward => (&IFFT, n),
            Transform::RealForward if n % 2 == 0 => (&RFFT_EVEN, n / 2 + 1),
            Transform::RealForward => (&RFFT_ODD, n / 2 + 1),
            Transform::RealBackward => (&IRFFT, n),
        };
        let mut shape = a.raw().shape.clone();
        shape[axis] = points;
        let mut out = Array::zeroed(&shape, &dtype)?;
        let axis = vec![axis as isize];
        let axes = Call::new().axes(vec![axis.clone(), Vec::new(), axis]);
        match factor {
            Some(factor) => ufunc.call_into((a, factor), &mut out, axes)?,
            None => ufunc.call_into((a, 1), &mut out, axes)?,
        }
        Ok(out)
    }
}

/// `np.fft.fft(a, n, axis, norm)`: the discrete Fourier transform along an axis. The first element of
/// the result is the sum of all points; then come the positive frequencies in ascending order, and
/// after them the negative ones. [`fftfreq`] returns the frequencies.
///
/// ```
/// # use rustynumpy as np;
/// let spectrum = np::fft::fft([1.0, 0.0, 0.0, 0.0], ())?;
/// assert_eq!(spectrum, [1.0, 1.0, 1.0, 1.0]);
/// let padded = np::fft::fft([1.0, 2.0], 4)?;
/// assert_eq!(padded.real()?, [3.0, 1.0, -1.0, 1.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such axis, or no point.
#[track_caller]
pub fn fft(a: impl ArrayLike, options: impl Into<Fft>) -> Result<Array> {
    Ok(Transform::Forward.run(&a.asarray(), &options.into())?)
}

/// `np.fft.ifft(a, n, axis, norm)`: the inverse of [`fft`].
///
/// ```
/// # use rustynumpy as np;
/// let signal = np::fft::ifft([0.0, 4.0, 0.0, 0.0], ())?;
/// assert_eq!(signal.real()?, [1.0, 0.0, -1.0, 0.0]);
/// assert_eq!(signal.imag()?, [0.0, 1.0, 0.0, -1.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such axis, or no point.
#[track_caller]
pub fn ifft(a: impl ArrayLike, options: impl Into<Fft>) -> Result<Array> {
    Ok(Transform::Backward.run(&a.asarray(), &options.into())?)
}

/// `np.fft.rfft(a, n, axis, norm)`: the Fourier transform of real numbers, without the negative
/// frequencies, which would be the complex conjugates of the positive ones. The result has
/// `n / 2 + 1` elements; [`rfftfreq`] returns the frequencies.
///
/// ```
/// # use rustynumpy as np;
/// let spectrum = np::fft::rfft([0.0, 1.0, 0.0, -1.0], ())?;
/// assert_eq!(spectrum.imag()?, [0.0, -2.0, 0.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array is complex, there is no such axis, or no point.
#[track_caller]
pub fn rfft(a: impl ArrayLike, options: impl Into<Fft>) -> Result<Array> {
    Ok(Transform::RealForward.run(&a.asarray(), &options.into())?)
}

/// `np.fft.irfft(a, n, axis, norm)`: the inverse of [`rfft`]. The result is real.
///
/// `n` is the length of the result. The spectrum does not say whether it was even or odd: for an odd
/// one, it has to be given.
///
/// ```
/// # use rustynumpy as np;
/// let signal = np::array([1.0, 2.0, 3.0, 4.0, 5.0]);
/// let spectrum = np::fft::rfft(&signal, ())?;
/// assert_eq!(np::fft::irfft(&spectrum, ())?.shape(), [4]);
/// assert!(np::allclose(np::fft::irfft(&spectrum, signal.size())?, &signal, ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such axis, or no point.
#[track_caller]
pub fn irfft(a: impl ArrayLike, options: impl Into<Fft>) -> Result<Array> {
    Ok(Transform::RealBackward.run(&a.asarray(), &options.into())?)
}

/// `np.fft.hfft(a, n, axis, norm)`: the Fourier transform of a signal of which the second half would
/// be the complex conjugate of the first one, and is left out. The spectrum is real, and `n` is its
/// length.
///
/// ```
/// # use rustynumpy as np;
/// let signal = np::array([1.0, 2.0, 3.0]);
/// assert_eq!(np::fft::hfft(&signal, ())?, [8.0, -2.0, 0.0, -2.0]);
/// assert_eq!(np::fft::hfft(&signal, ())?, np::fft::fft([1.0, 2.0, 3.0, 2.0], ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such axis, or no point.
#[track_caller]
pub fn hfft(a: impl ArrayLike, options: impl Into<Fft>) -> Result<Array> {
    let options = options.into();
    let norm = options.norm.swapped();
    irfft(crate::conjugate(a.asarray())?, options.norm(norm))
}

/// `np.fft.ihfft(a, n, axis, norm)`: the inverse of [`hfft`]: from a real spectrum to the first half
/// of the signal.
///
/// ```
/// # use rustynumpy as np;
/// let signal = np::fft::ihfft([8.0, -2.0, 0.0, -2.0], ())?;
/// assert_eq!(signal.real()?, [1.0, 2.0, 3.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array is complex, there is no such axis, or no point.
#[track_caller]
pub fn ihfft(a: impl ArrayLike, options: impl Into<Fft>) -> Result<Array> {
    let options = options.into();
    let norm = options.norm.swapped();
    crate::conjugate(rfft(a, options.norm(norm))?)
}

/// An axis to transform, and the number of points.
type Step = (isize, isize);

/// `_cook_nd_args`
fn steps(
    a: &ArrayView<'_>,
    options: &Fftn,
    default_axes: Option<&[isize]>,
) -> engine::Result<Vec<Step>> {
    let axes = options.axes.list().or(default_axes);
    let (s, axes) = match (&options.s[..], axes) {
        ([], None) => (vec![-1; a.ndim()], (0..a.ndim() as isize).collect()),
        ([], Some(axes)) => (vec![-1; axes.len()], axes.to_vec()),
        (s, Some(axes)) => (s.to_vec(), axes.to_vec()),
        (s, None) => {
            warn(
                WarningKind::Deprecation,
                "`axes` should not be `None` if `s` is not `None` (Deprecated in NumPy 2.0). In a \
                 future version of NumPy, this will raise an error and `s[i]` will correspond to \
                 the size along the transformed axis specified by `axes[i]`. To retain current \
                 behaviour, pass a sequence [0, ..., k-1] to `axes` for an array of dimension k.",
            );
            (s.to_vec(), (-(s.len() as isize)..0).collect())
        }
    };
    if s.len() != axes.len() {
        return Err(Error::value("Shape and axes have different lengths."));
    }
    let step = |(axis, n)| match n {
        -1 => Ok((axis, length(a, axis)?)),
        _ => Ok((axis, n)),
    };
    axes.into_iter().zip(s).map(step).collect()
}

fn length(a: &ArrayView<'_>, axis: isize) -> engine::Result<isize> {
    Ok(a.raw().shape[normalize_axis(axis, a.ndim())?])
}

/// Transforms one axis after the other.
fn along_axes(
    mut a: ArrayView<'_>,
    norm: Norm,
    steps: impl IntoIterator<Item = (Transform, Step)>,
) -> engine::Result<Array> {
    for (transform, (axis, n)) in steps {
        let options = Fft {
            n: Some(n),
            axis,
            norm,
        };
        a = transform.run(&a, &options)?.into();
    }
    Ok(a.into_owned())
}

/// `_raw_fftnd`: from the last axis to the first one.
fn complex_transform(
    a: &impl ArrayLike,
    options: &Fftn,
    default_axes: Option<&[isize]>,
    transform: Transform,
) -> engine::Result<Array> {
    let a = a.asarray();
    let steps = steps(&a, options, default_axes)?;
    let steps = steps.into_iter().rev().map(|step| (transform, step));
    along_axes(a, options.norm, steps)
}

/// `rfftn`: the last axis becomes half as long, before the others are transformed.
fn real_forward(
    a: &impl ArrayLike,
    options: &Fftn,
    default_axes: Option<&[isize]>,
) -> engine::Result<Array> {
    let a = a.asarray();
    let mut others = steps(&a, options, default_axes)?;
    let last = others.pop().ok_or_else(no_axes)?;
    let others = others.into_iter().rev();
    let others = others.map(|step| (Transform::Forward, step));
    let first = std::iter::once((Transform::RealForward, last));
    along_axes(a, options.norm, first.chain(others))
}

/// `irfftn`: the last axis gets its full length, after the others have been transformed.
fn real_backward(
    a: &impl ArrayLike,
    options: &Fftn,
    default_axes: Option<&[isize]>,
) -> engine::Result<Array> {
    let a = a.asarray();
    let mut others = steps(&a, options, default_axes)?;
    let (axis, mut n) = others.pop().ok_or_else(no_axes)?;
    if options.s.is_empty() {
        n = 2 * (n - 1);
    }
    let others = others.into_iter();
    let others = others.map(|step| (Transform::Backward, step));
    let last = [(Transform::RealBackward, (axis, n))];
    along_axes(a, options.norm, others.chain(last))
}

fn no_axes() -> Error {
    Error::index("at least 1 axis must be transformed")
}

const LAST_TWO: Option<&[isize]> = Some(&[-2, -1]);

/// `np.fft.fftn(a, s, axes, norm)`: the Fourier transform along several axes, or all of them.
///
/// ```
/// # use rustynumpy as np;
/// let spectrum = np::fft::fftn(np::ones((2, 3, 4), ())?, ())?;
/// assert_eq!(spectrum.at::<np::complex128>((0, 0, 0))?.re, 24.0);
/// assert_eq!(np::count_nonzero(&spectrum, ())?, 1);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there are no such axes, no points, or `s` and `axes` have different lengths.
#[track_caller]
pub fn fftn(a: impl ArrayLike, options: impl Into<Fftn>) -> Result<Array> {
    Ok(complex_transform(
        &a,
        &options.into(),
        None,
        Transform::Forward,
    )?)
}

/// `np.fft.ifftn(a, s, axes, norm)`: the inverse of [`fftn`].
///
/// ```
/// # use rustynumpy as np;
/// let a = np::arange(6)?.reshape((2, 3))?;
/// let back = np::fft::ifftn(np::fft::fftn(&a, ())?, ())?;
/// assert!(np::allclose(back, &a, ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there are no such axes, no points, or `s` and `axes` have different lengths.
#[track_caller]
pub fn ifftn(a: impl ArrayLike, options: impl Into<Fftn>) -> Result<Array> {
    Ok(complex_transform(
        &a,
        &options.into(),
        None,
        Transform::Backward,
    )?)
}

/// `np.fft.fft2(a, s, axes, norm)`: the Fourier transform along two axes, by default the last ones,
/// like those of images.
///
/// ```
/// # use rustynumpy as np;
/// let image = np::zeros((8, 8), ())?;
/// assert_eq!(np::fft::fft2(&image, ())?.shape(), [8, 8]);
/// assert_eq!(np::fft::fft2(&image, (16, 16))?.shape(), [16, 16]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there are no such axes, no points, or `s` and `axes` have different lengths.
#[track_caller]
pub fn fft2(a: impl ArrayLike, options: impl Into<Fftn>) -> Result<Array> {
    Ok(complex_transform(
        &a,
        &options.into(),
        LAST_TWO,
        Transform::Forward,
    )?)
}

/// `np.fft.ifft2(a, s, axes, norm)`: the inverse of [`fft2`].
///
/// # Errors
/// If there are no such axes, no points, or `s` and `axes` have different lengths.
#[track_caller]
pub fn ifft2(a: impl ArrayLike, options: impl Into<Fftn>) -> Result<Array> {
    Ok(complex_transform(
        &a,
        &options.into(),
        LAST_TWO,
        Transform::Backward,
    )?)
}

/// `np.fft.rfftn(a, s, axes, norm)`: the Fourier transform of real numbers along several axes, or all
/// of them. Along the last one, the result only has the frequencies that are not negative, as that
/// of [`rfft`].
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::fft::rfftn(np::ones((4, 4, 6), ())?, ())?.shape(), [4, 4, 4]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array is complex, there are no such axes, no points, or `s` and `axes` have different
/// lengths.
#[track_caller]
pub fn rfftn(a: impl ArrayLike, options: impl Into<Fftn>) -> Result<Array> {
    Ok(real_forward(&a, &options.into(), None)?)
}

/// `np.fft.rfft2(a, s, axes, norm)`: like [`rfftn`], but along two axes, by default the last ones.
///
/// # Errors
/// If the array is complex, there are no such axes, no points, or `s` and `axes` have different
/// lengths.
#[track_caller]
pub fn rfft2(a: impl ArrayLike, options: impl Into<Fftn>) -> Result<Array> {
    Ok(real_forward(&a, &options.into(), LAST_TWO)?)
}

/// `np.fft.irfftn(a, s, axes, norm)`: the inverse of [`rfftn`]. The result is real.
///
/// The length of the last axis has to be given if it is odd, together with the others.
///
/// ```
/// # use rustynumpy as np;
/// use np::fft::Fftn;
/// let a = np::arange(15)?.reshape((3, 5))?;
/// let spectrum = np::fft::rfftn(&a, ())?;
/// let back = np::fft::irfftn(&spectrum, Fftn::new().s(a.shape()).axes((0, 1)))?;
/// assert!(np::allclose(back, &a, ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there are no such axes, no points, or `s` and `axes` have different lengths.
#[track_caller]
pub fn irfftn(a: impl ArrayLike, options: impl Into<Fftn>) -> Result<Array> {
    Ok(real_backward(&a, &options.into(), None)?)
}

/// `np.fft.irfft2(a, s, axes, norm)`: the inverse of [`rfft2`]. The result is real.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::arange(15)?.reshape((3, 5))?;
/// let back = np::fft::irfft2(np::fft::rfft2(&a, ())?, a.shape())?;
/// assert!(np::allclose(back, &a, ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there are no such axes, no points, or `s` and `axes` have different lengths.
#[track_caller]
pub fn irfft2(a: impl ArrayLike, options: impl Into<Fftn>) -> Result<Array> {
    Ok(real_backward(&a, &options.into(), LAST_TWO)?)
}

/// `np.fft.fftfreq(n, d)`: the frequencies that belong to the elements of the result of [`fft`], for
/// `n` points with the distance `d`, which is 1 if it is `()`.
///
/// ```
/// # use rustynumpy as np;
/// // 8 points, 0.1 seconds between them: the frequencies are in Hertz.
/// assert_eq!(np::fft::fftfreq(8, 0.1)?, [0.0, 1.25, 2.5, 3.75, -5.0, -3.75, -2.5, -1.25]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If `n` is negative, or `n` or `d` is 0.
#[track_caller]
pub fn fftfreq(n: impl Integer, d: impl IntoFloat) -> Result<Array> {
    let n = n.to_isize();
    let step = frequency_step(n, d.into_float())?;
    if n < 0 {
        return Err(Error::value("negative dimensions are not allowed"))?;
    }
    let first_negative = (n - 1) / 2 + 1;
    let numbers = (0..first_negative).chain(-(n / 2)..0);
    crate::multiply(numbers.map(|i| i as i64).collect::<Vec<_>>(), step)
}

/// `np.fft.rfftfreq(n, d)`: the frequencies that belong to the elements of the result of [`rfft`], for
/// `n` points with the distance `d`, which is 1 if it is `()`.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::fft::rfftfreq(8, 0.1)?, [0.0, 1.25, 2.5, 3.75, 5.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If `n` or `d` is 0.
#[track_caller]
pub fn rfftfreq(n: impl Integer, d: impl IntoFloat) -> Result<Array> {
    let n = n.to_isize();
    let step = frequency_step(n, d.into_float())?;
    crate::multiply(crate::arange(n.div_euclid(2) + 1)?, step)
}

/// The distance between two frequencies. It is a Python number.
fn frequency_step(n: isize, d: Option<f64>) -> engine::Result<f64> {
    match n as f64 * d.unwrap_or(1.0) {
        0.0 => Err(Error::zero_division("division by zero")),
        length => Ok(1.0 / length),
    }
}

/// `np.fft.fftshift(x, axes)`: brings the frequencies into their natural order: the element for 0
/// moves to the middle. `axes` are all axes if it is `()`.
///
/// ```
/// # use rustynumpy as np;
/// let frequencies = np::fft::fftfreq(5, 0.2)?;
/// assert_eq!(frequencies, [0.0, 1.0, 2.0, -2.0, -1.0]);
/// assert_eq!(np::fft::fftshift(&frequencies, ())?, [-2.0, -1.0, 0.0, 1.0, 2.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there are no such axes.
#[track_caller]
pub fn fftshift(x: impl ArrayLike, axes: impl IntoAxes) -> Result<Array> {
    Ok(shifted(&x.asarray(), axes, |n| n / 2)?)
}

/// `np.fft.ifftshift(x, axes)`: the inverse of [`fftshift`]. The two are only different for odd
/// lengths.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::arange(5)?;
/// assert_eq!(np::fft::ifftshift(np::fft::fftshift(&a, ())?, ())?, a);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there are no such axes.
#[track_caller]
pub fn ifftshift(x: impl ArrayLike, axes: impl IntoAxes) -> Result<Array> {
    Ok(shifted(&x.asarray(), axes, |n| -(n / 2))?)
}

fn shifted(
    x: &ArrayView<'_>,
    axes: impl IntoAxes,
    shift: impl Fn(isize) -> isize,
) -> engine::Result<Array> {
    let axes = match axes.into_axes().list() {
        Some(axes) => axes.to_vec(),
        None => (0..x.ndim() as isize).collect(),
    };
    let shifts = axes.iter().map(|&axis| {
        let axis = normalize_axis(axis, x.ndim())?;
        Ok(shift(x.raw().shape[axis]))
    });
    let shifts = shifts.collect::<engine::Result<Vec<_>>>()?;
    Ok(crate::roll(x, shifts, axes)?)
}

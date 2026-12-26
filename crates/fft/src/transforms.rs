//! `fft`, `rfft`, `hfft`, `fftn` and their relatives (`fft/_pocketfft.py`).

use std::str::FromStr;

use rustynumpy_core::args::{Axis, Dims, normalize_axis_index};
use rustynumpy_core::dtype::{DType, ResultArg, TypeArg, result_type};
use rustynumpy_core::error::{Error, Result};
use rustynumpy_core::ufunc::{UFunc, UFuncOpts};
use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{NdArray, Operand, Order, bail, c128, ufuncs};

use crate::gufuncs;

/// Which of a pair of transforms divides by the number of points (`norm=`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum Norm {
    /// The inverse transforms divide by it. This is also what NumPy's `None` means.
    #[default]
    Backward,
    /// All transforms divide by its square root.
    Ortho,
    /// The direct transforms divide by it.
    Forward,
}

impl Norm {
    /// NumPy's spelling, e.g. `ortho`.
    pub fn as_str(self) -> &'static str {
        match self {
            Norm::Backward => "backward",
            Norm::Ortho => "ortho",
            Norm::Forward => "forward",
        }
    }

    /// The same convention seen from the inverse transform.
    fn swapped(self) -> Norm {
        match self {
            Norm::Backward => Norm::Forward,
            Norm::Ortho => Norm::Ortho,
            Norm::Forward => Norm::Backward,
        }
    }
}

impl FromStr for Norm {
    type Err = Error;
    fn from_str(s: &str) -> Result<Norm> {
        [Norm::Backward, Norm::Ortho, Norm::Forward]
            .into_iter()
            .find(|norm| norm.as_str() == s)
            .ok_or_else(|| {
                Error::value(format!(
                    "Invalid norm value {s}; should be \"backward\", \"ortho\" or \"forward\"."
                ))
            })
    }
}

/// Options of the transforms along one axis, such as [`fft_with`].
#[derive(Clone, Debug)]
pub struct FftOpts {
    /// Number of points to transform (for `irfft` and `hfft`: of the result). Longer input is
    /// cut off and shorter input filled up with zeros. By default all of the input is used.
    pub n: Option<isize>,
    /// The axis, by default the last one.
    pub axis: Axis,
    /// Which transforms divide by the number of points.
    pub norm: Norm,
    /// Array for the result, which is returned.
    pub out: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for FftOpts {
    fn default() -> Self {
        FftOpts { n: None, axis: Axis::One(-1), norm: Norm::Backward, out: None, __more: () }
    }
}

/// Options of the transforms along several axes, such as [`fftn_with`].
#[derive(Clone, Debug, Default)]
pub struct FftnOpts {
    /// Number of points along each of `axes`: `-1` for all there are. (`None` has the same
    /// meaning but is deprecated; for the last axis of `irfftn` it is the default of `irfft`.)
    pub s: Option<Vec<Option<isize>>>,
    /// The axes, by default all. Axes that occur repeatedly are transformed repeatedly. NumPy
    /// has deprecated `s` without `axes`, which stands for the last axes.
    pub axes: Axis,
    /// Which transforms divide by the number of points.
    pub norm: Norm,
    /// Array for the result, which is returned. All transforms but those of `irfftn` before the
    /// last one use it for their intermediate results, too, so it must have the right shape for
    /// every one.
    pub out: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// Options of the two-dimensional transforms, such as [`fft2_with`]: those of [`FftnOpts`],
/// only that `axes` are the last two by default.
#[derive(Clone, Debug)]
pub struct Fft2Opts {
    /// See [`FftnOpts::s`].
    pub s: Option<Vec<Option<isize>>>,
    /// The axes, by default the last two. Any number is allowed.
    pub axes: Axis,
    /// Which transforms divide by the number of points.
    pub norm: Norm,
    /// See [`FftnOpts::out`].
    pub out: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for Fft2Opts {
    fn default() -> Self {
        Fft2Opts { s: None, axes: [-2, -1].into(), norm: Norm::Backward, out: None, __more: () }
    }
}

impl From<&Fft2Opts> for FftnOpts {
    fn from(opts: &Fft2Opts) -> FftnOpts {
        let Fft2Opts { s, axes, norm, out, .. } = opts.clone();
        FftnOpts { s, axes, norm, out, __more: () }
    }
}

/// One of the four basic transforms.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Fft,
    Ifft,
    Rfft,
    Irfft,
}

fn tuple_index() -> Error {
    Error::index("tuple index out of range")
}

/// `a.shape[axis]`
pub(crate) fn length(a: &NdArray, axis: &Axis) -> Result<usize> {
    match axis {
        &Axis::One(axis) => normalize_axis_index(axis, a.ndim(), None)
            .map(|i| a.shape()[i])
            .map_err(|_| tuple_index()),
        Axis::None => bail!(Type, "tuple indices must be integers or slices, not NoneType"),
        Axis::Many(_) => bail!(Type, "tuple indices must be integers or slices, not tuple"),
    }
}

/// Number of real points that the first half of a spectrum belongs to, if it is even.
fn real_length(points: usize) -> Result<isize> {
    // Python's integers do not overflow, but no array can be this long.
    let n = (points as isize - 1).checked_mul(2);
    n.ok_or_else(|| Error::value("Maximum allowed dimension exceeded"))
}

/// `_raw_fft`
fn transform(
    a: &NdArray,
    n: Option<isize>,
    axis: &Axis,
    kind: Kind,
    norm: Norm,
    out: Option<&NdArray>,
) -> Result<NdArray> {
    let n = match n {
        Some(n) => n,
        None if kind == Kind::Irfft => real_length(length(a, axis)?)?,
        None => length(a, axis)? as isize,
    };
    if n < 1 {
        bail!(Value, "Invalid number of FFT data points ({n}) specified.");
    }
    let norm = if matches!(kind, Kind::Fft | Kind::Rfft) { norm } else { norm.swapped() };
    let real_dtype = result_type([ResultArg::from(a.real()?.dtype()), 1.0.into()])?;
    let factor = factor(n, norm, &real_dtype)?;

    let (ufunc, points): (&UFunc, _) = match kind {
        Kind::Fft => (&gufuncs::FFT, n as usize),
        Kind::Ifft => (&gufuncs::IFFT, n as usize),
        Kind::Rfft if n % 2 == 0 => (&gufuncs::RFFT_N_EVEN, n as usize / 2 + 1),
        Kind::Rfft => (&gufuncs::RFFT_N_ODD, n as usize / 2 + 1),
        Kind::Irfft => (&gufuncs::IRFFT, n as usize),
    };
    let axis = axis.single(a.ndim())?;
    let out = match out {
        Some(out) if out.ndim() != a.ndim() || out.shape()[axis] != points => {
            bail!(Value, "output array has wrong shape.");
        }
        Some(out) => out.clone(),
        None => {
            let dtype = match kind {
                Kind::Irfft => real_dtype,
                _ => result_type([ResultArg::from(a.dtype()), c128::new(0.0, 1.0).into()])?,
            };
            let mut shape = Dims::from_slice(a.shape());
            shape[axis] = points;
            // SAFETY: the ufunc writes all elements. If it fails the array is dropped.
            unsafe { a.uninit_like(Some(&shape), &dtype, Order::K)? }
        }
    };
    let axis = Axis::One(axis as isize);
    let opts = UFuncOpts {
        axes: Some(vec![axis.clone(), Axis::from(()), axis]),
        out: [Some(out.clone())].into_iter().collect(),
        ..Default::default()
    };
    ufunc.call_with(&[a.into(), factor], &opts)?;
    Ok(out)
}

/// What the results are multiplied by, in the precision of the data.
fn factor(n: isize, norm: Norm, dtype: &DType) -> Result<Operand> {
    let call = |ufunc: &UFunc, x: Operand| -> Result<Operand> {
        let signature = ufunc.signature_from_dtype(TypeArg::from(dtype.clone()))?;
        let mut result = ufunc.call_with(&[x], &UFuncOpts { signature, ..Default::default() })?;
        Ok(result.pop().expect("a ufunc returns its output").into())
    };
    match norm {
        Norm::Backward => Ok(1.into()),
        Norm::Ortho => call(&ufuncs::RECIPROCAL, call(&ufuncs::SQRT, n.into())?),
        Norm::Forward => call(&ufuncs::RECIPROCAL, n.into()),
    }
}

/// Fourier transform along one axis.
///
/// Integers and `float64` give `complex128`; `float32`, `float16` and `complex64` give
/// `complex64`.
///
/// ```
/// use rustynumpy_core::{NdArray, c128};
/// use rustynumpy_fft::fft;
///
/// let a = NdArray::from_vec(vec![1.0, 0.0, 0.0, 2.0]);
/// let spectrum = fft(&a)?.to_vec::<c128>()?;
/// assert_eq!(spectrum[1], c128::new(1.0, 2.0));
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn fft(a: &NdArray) -> Result<NdArray> {
    fft_with(a, &FftOpts::default())
}

/// `np.fft.fft(a, n, axis, norm, out)`. Fails with a `ValueError` if there are no points, or if
/// `out` has a wrong shape, and with an `AxisError` or `IndexError` if there is no such axis.
pub fn fft_with(a: &NdArray, opts: &FftOpts) -> Result<NdArray> {
    transform(a, opts.n, &opts.axis, Kind::Fft, opts.norm, opts.out.as_ref())
}

/// Inverse of [`fft`].
pub fn ifft(a: &NdArray) -> Result<NdArray> {
    ifft_with(a, &FftOpts::default())
}

/// `np.fft.ifft(a, n, axis, norm, out)`. Errors as for [`fft_with`].
pub fn ifft_with(a: &NdArray, opts: &FftOpts) -> Result<NdArray> {
    transform(a, opts.n, &opts.axis, Kind::Ifft, opts.norm, opts.out.as_ref())
}

/// Fourier transform of real numbers: the first `n / 2 + 1` of its `n` points. The others are
/// the conjugates of these.
///
/// Complex numbers are a `TypeError`.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_fft::{irfft, rfft};
///
/// let a = NdArray::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
/// let half = rfft(&a)?;
/// assert_eq!(half.shape(), [3]);
/// assert_eq!(irfft(&half)?.to_vec::<f64>()?, [1.0, 2.0, 3.0, 4.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn rfft(a: &NdArray) -> Result<NdArray> {
    rfft_with(a, &FftOpts::default())
}

/// `np.fft.rfft(a, n, axis, norm, out)`. Errors as for [`fft_with`].
pub fn rfft_with(a: &NdArray, opts: &FftOpts) -> Result<NdArray> {
    transform(a, opts.n, &opts.axis, Kind::Rfft, opts.norm, opts.out.as_ref())
}

/// Inverse of [`rfft`] for an even number of points. For an odd one give `n` to [`irfft_with`].
pub fn irfft(a: &NdArray) -> Result<NdArray> {
    irfft_with(a, &FftOpts::default())
}

/// `np.fft.irfft(a, n, axis, norm, out)`, where `n` is the number of real points. Errors as for
/// [`fft_with`].
pub fn irfft_with(a: &NdArray, opts: &FftOpts) -> Result<NdArray> {
    transform(a, opts.n, &opts.axis, Kind::Irfft, opts.norm, opts.out.as_ref())
}

/// Fourier transform of a signal with Hermitian symmetry, given by its first half. The spectrum
/// is real and has an even number of points; for an odd one give `n` to [`hfft_with`].
pub fn hfft(a: &NdArray) -> Result<NdArray> {
    hfft_with(a, &FftOpts::default())
}

/// `np.fft.hfft(a, n, axis, norm, out)`, where `n` is the number of points of the result.
/// Errors as for [`fft_with`].
pub fn hfft_with(a: &NdArray, opts: &FftOpts) -> Result<NdArray> {
    let n = match opts.n {
        Some(n) => n,
        None => real_length(length(a, &opts.axis)?)?,
    };
    let a = ufuncs::CONJUGATE.call([a.into()])?;
    let norm = opts.norm.swapped();
    transform(&a, Some(n), &opts.axis, Kind::Irfft, norm, opts.out.as_ref())
}

/// Inverse of [`hfft`]: the first half of a signal with Hermitian symmetry.
pub fn ihfft(a: &NdArray) -> Result<NdArray> {
    ihfft_with(a, &FftOpts::default())
}

/// `np.fft.ihfft(a, n, axis, norm, out)`. Errors as for [`fft_with`].
pub fn ihfft_with(a: &NdArray, opts: &FftOpts) -> Result<NdArray> {
    let norm = opts.norm.swapped();
    let out = transform(a, opts.n, &opts.axis, Kind::Rfft, norm, opts.out.as_ref())?;
    ufuncs::CONJUGATE.call_into([(&out).into()], &out)?;
    Ok(out)
}

/// Number of points for every axis, and the axes (`_cook_nd_args`).
fn sizes_and_axes(
    a: &NdArray,
    opts: &FftnOpts,
    inverse_real: bool,
) -> Result<(Vec<Option<isize>>, Vec<isize>)> {
    let mut s: Vec<Option<isize>> = match (&opts.s, &opts.axes) {
        (Some(s), _) => s.clone(),
        (None, Axis::None) => a.shape().iter().map(|&n| Some(n as isize)).collect(),
        (None, Axis::Many(axes)) => {
            axes.iter().map(|&k| take_length(a, k).map(Some)).collect::<Result<_>>()?
        }
        (None, &Axis::One(axis)) => {
            take_length(a, axis)?;
            bail!(Type, "'numpy.int64' object is not iterable");
        }
    };
    let axes: Vec<isize> = match &opts.axes {
        Axis::None => {
            if opts.s.is_some() {
                warn(
                    Category::Deprecation,
                    "`axes` should not be `None` if `s` is not `None` (Deprecated in NumPy 2.0). \
                     In a future version of NumPy, this will raise an error and `s[i]` will \
                     correspond to the size along the transformed axis specified by `axes[i]`. To \
                     retain current behaviour, pass a sequence [0, ..., k-1] to `axes` for an \
                     array of dimension k.",
                )?;
            }
            (-(s.len() as isize)..0).collect()
        }
        Axis::Many(axes) => axes.to_vec(),
        Axis::One(_) => bail!(Type, "object of type 'int' has no len()"),
    };
    if s.len() != axes.len() {
        bail!(Value, "Shape and axes have different lengths.");
    }
    if inverse_real && opts.s.is_none() {
        let (Some(last), Some(&axis)) = (s.last_mut(), axes.last()) else {
            // Without `axes`, NumPy has made a list of them.
            let sequence = if opts.axes.is_none() { "list" } else { "tuple" };
            bail!(Index, "{sequence} index out of range");
        };
        *last = Some(real_length(length(a, &Axis::One(axis))?)?);
    }
    if s.contains(&None) {
        warn(
            Category::Deprecation,
            "Passing an array containing `None` values to `s` is deprecated in NumPy 2.0 and will \
             raise an error in a future version of NumPy. To use the default behaviour of the \
             corresponding 1-D transform, pass the value matching the default for its `n` \
             parameter. To use the default behaviour for every axis, the `s` argument can be \
             omitted.",
        )?;
    }
    for (n, &axis) in s.iter_mut().zip(&axes) {
        if *n == Some(-1) {
            *n = Some(length(a, &Axis::One(axis))? as isize);
        }
    }
    Ok((s, axes))
}

/// `np.take(a.shape, axis)`
fn take_length(a: &NdArray, axis: isize) -> Result<isize> {
    let ndim = a.ndim();
    if ndim == 0 {
        bail!(Index, "cannot do a non-empty take from an empty axes.");
    }
    match normalize_axis_index(axis, ndim, None) {
        Ok(i) => Ok(a.shape()[i] as isize),
        Err(_) => bail!(Index, "index {axis} is out of bounds for axis 0 with size {ndim}"),
    }
}

/// Transform along each of the axes, the last one first.
fn transform_each(
    mut a: NdArray,
    s: &[Option<isize>],
    axes: &[isize],
    kind: Kind,
    opts: &FftnOpts,
) -> Result<NdArray> {
    for (&n, &axis) in s.iter().zip(axes).rev() {
        a = transform(&a, n, &Axis::One(axis), kind, opts.norm, opts.out.as_ref())?;
    }
    Ok(a)
}

/// Fourier transform along all axes.
pub fn fftn(a: &NdArray) -> Result<NdArray> {
    fftn_with(a, &FftnOpts::default())
}

/// `np.fft.fftn(a, s, axes, norm, out)`. In addition to those of [`fft_with`], there are errors
/// if `s` and `axes` do not fit together. Without any axes the result is the array itself.
///
/// ```
/// use rustynumpy_core::{NdArray, c128};
/// use rustynumpy_fft::{FftnOpts, fftn_with};
///
/// let a = NdArray::from_shape_vec([2, 2, 2], vec![1.0; 8])?;
/// // Pad the first two axes to four points.
/// let opts = FftnOpts { s: Some(vec![Some(4); 2]), axes: [0, 1].into(), ..Default::default() };
/// let b = fftn_with(&a, &opts)?;
/// assert_eq!(b.shape(), [4, 4, 2]);
/// assert_eq!(b.get::<c128>(&[0, 0, 1])?, c128::new(4.0, 0.0));
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn fftn_with(a: &NdArray, opts: &FftnOpts) -> Result<NdArray> {
    let (s, axes) = sizes_and_axes(a, opts, false)?;
    transform_each(a.clone(), &s, &axes, Kind::Fft, opts)
}

/// Inverse of [`fftn`].
pub fn ifftn(a: &NdArray) -> Result<NdArray> {
    ifftn_with(a, &FftnOpts::default())
}

/// `np.fft.ifftn(a, s, axes, norm, out)`. Errors as for [`fftn_with`].
pub fn ifftn_with(a: &NdArray, opts: &FftnOpts) -> Result<NdArray> {
    let (s, axes) = sizes_and_axes(a, opts, false)?;
    transform_each(a.clone(), &s, &axes, Kind::Ifft, opts)
}

/// Fourier transform of real numbers along all axes. The last axis, which is transformed first,
/// is cut to the first half as in [`rfft`].
pub fn rfftn(a: &NdArray) -> Result<NdArray> {
    rfftn_with(a, &FftnOpts::default())
}

/// `np.fft.rfftn(a, s, axes, norm, out)`. Errors as for [`fftn_with`]; there must be an axis.
pub fn rfftn_with(a: &NdArray, opts: &FftnOpts) -> Result<NdArray> {
    let (s, axes) = sizes_and_axes(a, opts, false)?;
    let (Some((&n, s)), Some((&axis, axes))) = (s.split_last(), axes.split_last()) else {
        bail!(Index, "list index out of range");
    };
    let a = transform(a, n, &Axis::One(axis), Kind::Rfft, opts.norm, opts.out.as_ref())?;
    transform_each(a, s, axes, Kind::Fft, opts)
}

/// Inverse of [`rfftn`] for an even number of points along the last axis. For an odd one give
/// `s` to [`irfftn_with`].
pub fn irfftn(a: &NdArray) -> Result<NdArray> {
    irfftn_with(a, &FftnOpts::default())
}

/// `np.fft.irfftn(a, s, axes, norm, out)`, where `s` is the shape of the result. Errors as for
/// [`rfftn_with`].
pub fn irfftn_with(a: &NdArray, opts: &FftnOpts) -> Result<NdArray> {
    let (s, axes) = sizes_and_axes(a, opts, true)?;
    let (Some((&n, s)), Some((&axis, axes))) = (s.split_last(), axes.split_last()) else {
        bail!(Index, "list index out of range");
    };
    let mut a = a.clone();
    // From the first axis to the last, in contrast to the other transforms.
    for (&n, &axis) in s.iter().zip(axes) {
        a = transform(&a, n, &Axis::One(axis), Kind::Ifft, opts.norm, None)?;
    }
    transform(&a, n, &Axis::One(axis), Kind::Irfft, opts.norm, opts.out.as_ref())
}

/// Fourier transform along the last two axes.
pub fn fft2(a: &NdArray) -> Result<NdArray> {
    fft2_with(a, &Fft2Opts::default())
}

/// `np.fft.fft2(a, s, axes, norm, out)`. Errors as for [`fftn_with`].
pub fn fft2_with(a: &NdArray, opts: &Fft2Opts) -> Result<NdArray> {
    fftn_with(a, &opts.into())
}

/// Inverse of [`fft2`].
pub fn ifft2(a: &NdArray) -> Result<NdArray> {
    ifft2_with(a, &Fft2Opts::default())
}

/// `np.fft.ifft2(a, s, axes, norm, out)`. Errors as for [`fftn_with`].
pub fn ifft2_with(a: &NdArray, opts: &Fft2Opts) -> Result<NdArray> {
    ifftn_with(a, &opts.into())
}

/// Fourier transform of real numbers along the last two axes: see [`rfftn`].
pub fn rfft2(a: &NdArray) -> Result<NdArray> {
    rfft2_with(a, &Fft2Opts::default())
}

/// `np.fft.rfft2(a, s, axes, norm, out)`. Errors as for [`rfftn_with`].
pub fn rfft2_with(a: &NdArray, opts: &Fft2Opts) -> Result<NdArray> {
    rfftn_with(a, &opts.into())
}

/// Inverse of [`rfft2`]: see [`irfftn`].
pub fn irfft2(a: &NdArray) -> Result<NdArray> {
    irfft2_with(a, &Fft2Opts::default())
}

/// `np.fft.irfft2(a, s, axes, norm, out)`. Errors as for [`irfftn_with`].
pub fn irfft2_with(a: &NdArray, opts: &Fft2Opts) -> Result<NdArray> {
    irfftn_with(a, &opts.into())
}

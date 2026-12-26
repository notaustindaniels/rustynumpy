//! `np.polynomial.polyutils`: helpers for series and their domains
//! (`numpy/polynomial/polyutils.py`).

use crate::args::{Number, Operand, options::options};
use crate::error::Result;
use crate::math::f16;
use crate::{Array, ArrayLike, ArrayList, ArrayView, Arrays, DType, IntoFloat, IntoView, Kind};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::format::arrayprint::{FloatMode, Sign, print_options};
use rustynumpy_core::format::dragon4::{
    DigitMode, Dragon4Float, Dragon4Options, TrimMode, dragon4_positional, dragon4_scientific,
};

options! {
    /// Options of [`as_series`]. Whether to trim can also be given directly.
    AsSeries from value(trim: bool) {
        /// `trim=`: whether to remove zeros at the end.
        trim: value(bool) = true;
    }
}

/// `np.polynomial.polyutils.as_series(alist, trim)`: lists of coefficients as arrays with one
/// dimension and a common dtype, which is that of floats or complex numbers. Zeros at the end are
/// removed.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::polyutils::as_series;
/// let [a, b] = as_series((2, [1.5, 0.0]), ())?.unpack()?;
/// assert_eq!((a, b), (np::array([2.0]), np::array([1.5])));
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If one of them is empty, has more than one dimension, or does not consist of numbers.
#[track_caller]
pub fn as_series(alist: impl ArrayList, options: impl Into<AsSeries>) -> Result<Arrays> {
    Ok(Arrays(series(alist.views(), options.into().trim)?))
}

pub(super) fn series(arrays: Vec<ArrayView<'_>>, trim: bool) -> engine::Result<Vec<Array>> {
    let mut arrays: Vec<_> = arrays.into_iter().map(crate::atleast_1d).collect();
    for array in &arrays {
        if array.size() == 0 {
            return Err(Error::value("Coefficient array is empty"));
        }
        if array.ndim() != 1 {
            return Err(Error::value("Coefficient array is not 1-d"));
        }
    }
    if trim {
        arrays = arrays
            .into_iter()
            .map(trimmed)
            .collect::<engine::Result<_>>()?;
    }
    let Some(dtype) = common_type(&arrays) else {
        return Err(Error::value("Coefficient arrays have no common type"));
    };
    let converted = arrays.iter().map(|array| Ok(array.astype(&dtype)?));
    converted.collect()
}

/// One list of numbers as an array of floats or complex numbers.
pub(super) fn one_dimensional(c: &ArrayView<'_>) -> engine::Result<Array> {
    let mut all = series(vec![c.view()], false)?;
    Ok(all.remove(0))
}

/// One list of coefficients, without zeros at the end.
pub(super) fn one_series(c: &ArrayView<'_>) -> engine::Result<Array> {
    let mut all = series(vec![c.view()], true)?;
    Ok(all.remove(0))
}

/// Two lists of coefficients with a common dtype, without zeros at the end.
pub(super) fn two_series(c1: &ArrayView<'_>, c2: &ArrayView<'_>) -> engine::Result<(Array, Array)> {
    let mut all = series(vec![c1.view(), c2.view()], true)?;
    let c2 = all.remove(1);
    Ok((all.remove(0), c2))
}

/// `np.common_type`
fn common_type(arrays: &[ArrayView<'_>]) -> Option<DType> {
    let mut is_complex = false;
    let mut size = 2;
    for array in arrays {
        let dtype = array.dtype();
        size = size.max(match dtype.kind() {
            Kind::SignedInteger | Kind::UnsignedInteger => 8,
            Kind::Float => dtype.itemsize(),
            Kind::Complex => {
                is_complex = true;
                dtype.itemsize() / 2
            }
            _ => return None,
        });
    }
    Some(match (is_complex, size) {
        (false, 2) => crate::float16,
        (false, 4) => crate::float32,
        (false, _) => crate::float64,
        (true, 4) => crate::complex64,
        (true, _) => crate::complex128,
    })
}

/// `np.polynomial.polyutils.trimseq(seq)`: removes the zeros at the end, but not the first
/// element.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::polyutils::trimseq;
/// assert_eq!(trimseq([1, 0, 2, 0, 0])?, [1, 0, 2]);
/// assert_eq!(trimseq([0, 0])?, [0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array does not have one dimension.
#[track_caller]
pub fn trimseq<'a>(seq: impl IntoView<'a>) -> Result<ArrayView<'a>> {
    let seq = seq.into_view();
    let [_] = seq.dims()?;
    Ok(trimmed(seq)?)
}

pub(super) fn trimmed(c: ArrayView<'_>) -> engine::Result<ArrayView<'_>> {
    if c.size() == 0 || c.get(-1)?.truth()? {
        return Ok(c);
    }
    let last = crate::flatnonzero(&c)?.to_vec::<usize>()?.pop();
    Ok(c.get(..=last.unwrap_or(0))?)
}

/// `np.polynomial.polyutils.trimcoef(c, tol)`: removes the coefficients at the end whose absolute
/// value is not larger than `tol`, which is 0 if it is `()`.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::polyutils::trimcoef;
/// assert_eq!(trimcoef([0, 0, 3, 0, 5, 0, 0], ())?, [0, 0, 3, 0, 5]);
/// assert_eq!(trimcoef([1.0, 2.0, 1e-9], 1e-6)?, [1.0, 2.0]);
/// assert_eq!(trimcoef([1e-9, 1e-9], 1e-6)?, [0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the coefficients are no numbers, there are none, or `tol` is negative.
#[track_caller]
pub fn trimcoef(c: impl ArrayLike, tol: impl IntoFloat) -> Result<Array> {
    let tol = tol.into_float().unwrap_or(0.0);
    if tol < 0.0 {
        return Err(Error::value("tol must be non-negative"))?;
    }
    let c = one_series(&c.asarray())?;
    let large = crate::flatnonzero(crate::greater(crate::absolute(&c)?, tol)?)?;
    match large.to_vec::<usize>()?.pop() {
        Some(last) => Ok(c.get(..=last)?.into_owned()),
        None => crate::multiply(c.get(..1)?, 0),
    }
}

/// `np.polynomial.polyutils.getdomain(x)`: the smallest interval with all these points.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::polyutils::getdomain;
/// assert_eq!(getdomain([3, -5, 4])?, [-5, 4]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// For complex numbers, these are the lower left and upper right corners of a rectangle.
///
/// # Errors
/// If there are no points, or they are no numbers.
#[track_caller]
pub fn getdomain(x: impl ArrayLike) -> Result<Array> {
    let x = &one_dimensional(&x.asarray())?;
    let ends = |x: &ArrayView<'_>| crate::stack([x.min(())?, x.max(())?], ());
    if x.dtype().kind() != Kind::Complex {
        return ends(x);
    }
    let mut domain = crate::zeros(2, crate::complex128)?;
    domain.real_mut()?.assign(ends(&x.real()?)?)?;
    domain.imag_mut()?.assign(ends(&x.imag()?)?)?;
    Ok(domain)
}

/// `np.polynomial.polyutils.mapparms(old, new)`: the numbers `off` and `scl` for which
/// `off + scl * x` maps one interval to another one.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::polyutils::mapparms;
/// let (off, scl) = mapparms([0, 4], [-1, 1])?;
/// assert_eq!((off, scl), (np::array(-1.0), np::array(0.5)));
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If one of them does not have two elements.
#[track_caller]
pub fn mapparms(old: impl ArrayLike, new: impl ArrayLike) -> Result<(Array, Array)> {
    let (old, new) = (old.asarray(), new.asarray());
    let ([old0, old1], [new0, new1]) = (ends(&old)?, ends(&new)?);
    let old_length = crate::subtract(&old1, &old0)?;
    let new_length = crate::subtract(&new1, &new0)?;
    let off = crate::subtract(crate::multiply(old1, new0)?, crate::multiply(old0, new1)?)?;
    Ok((
        crate::divide(off, &old_length)?,
        crate::divide(new_length, &old_length)?,
    ))
}

fn ends<'a>(domain: &ArrayView<'a>) -> engine::Result<[ArrayView<'a>; 2]> {
    Ok(domain.unpack()?)
}

/// `np.polynomial.polyutils.mapdomain(x, old, new)`: maps points from one interval to another one.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::polyutils::mapdomain;
/// assert_eq!(mapdomain([0, 1, 4], [0, 4], [-1, 1])?, [-1.0, -0.5, 1.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If one of the intervals does not have two elements, or the points are no numbers.
#[track_caller]
pub fn mapdomain(x: impl ArrayLike, old: impl ArrayLike, new: impl ArrayLike) -> Result<Array> {
    let (off, scl) = mapparms(old, new)?;
    crate::add(off, crate::multiply(scl, x)?)
}

/// `np.polynomial.polyutils.format_float(x, parens)`: a coefficient as text, with the current
/// printing options. Numbers in scientific notation are put in parentheses if `parens` is true.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::polyutils::format_float;
/// assert_eq!(format_float(2.0, true)?, "2.0");
/// assert_eq!(format_float(2.5e-10, true)?, "(2.5e-10)");
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If this is not a single number.
#[track_caller]
pub fn format_float(x: impl ArrayLike, parens: bool) -> Result<String> {
    // The digits are the shortest ones that identify the number among those of its dtype.
    Ok(match x.operand() {
        Operand::Number(Number::Int(number)) => number.to_string(),
        operand => {
            let x = operand.into_view();
            match (x.dtype().kind(), x.itemsize()) {
                (Kind::Float, 2) => float_text(x.item::<f16>()?, x.item()?, parens)?,
                (Kind::Float, 4) => float_text(x.item::<f32>()?, x.item()?, parens)?,
                (Kind::Float, _) => float_text(x.item::<f64>()?, x.item()?, parens)?,
                _ => x.item::<String>()?,
            }
        }
    })
}

fn float_text<T: Dragon4Float>(number: T, value: f64, parens: bool) -> engine::Result<String> {
    let options = print_options();
    if value.is_nan() {
        return Ok(options.nanstr.clone());
    }
    if value.is_infinite() {
        return Ok(options.infstr.clone());
    }
    let is_fixed = options.floatmode == FloatMode::Fixed;
    let digits = Dragon4Options {
        digit_mode: if is_fixed {
            DigitMode::Exact
        } else {
            DigitMode::Unique
        },
        trim: if is_fixed {
            TrimMode::None
        } else {
            TrimMode::LeaveOneZero
        },
        precision: options.precision as i32,
        sign: options.sign == Sign::Plus,
        ..Dragon4Options::default()
    };
    let smallest = 10f64.powi((1 - digits.precision).div_euclid(2).min(0));
    let size = value.abs();
    if size == 0.0 || (smallest..1e8).contains(&size) {
        return Ok(dragon4_positional(number, &digits)?);
    }
    let text = dragon4_scientific(number, &digits)?;
    Ok(if parens { format!("({text})") } else { text })
}

//! Reductions that ignore NaN (`numpy/lib/_nanfunctions_impl.py`).

use crate::args::{Accumulate, GivenDType, Reduce, Var};
use crate::error::Result;
use crate::reductions::divide_in_place;
use crate::statistics::Quantile;
use crate::statistics::quantiles::{
    Probabilities, Request, along_one_axis, median_along, quantiles_along, supports_nan,
};
use crate::ufunc::{self, UFunc};
use crate::warnings::{WarningKind, warn};
use crate::{Array, ArrayLike, ArrayView, Call, Casting, ErrMode, Kind, calls};
use rustynumpy_core as engine;
use rustynumpy_core::Error;

/// A copy with another value instead of NaN, and where they were. If the dtype has no NaN, this
/// is the array itself, and no mask (`_replace_nan`).
fn replace_nan<'a>(
    a: &ArrayView<'a>,
    value: f64,
) -> engine::Result<(ArrayView<'a>, Option<Array>)> {
    if !a.dtype().kind().is_inexact() {
        return Ok((a.clone(), None));
    }
    let mask = crate::isnan(a)?;
    let mut copy = a.duplicate()?;
    fill_where(&mut copy, value, &mask)?;
    Ok((copy.into(), Some(mask)))
}

fn fill_where(a: &mut Array, value: f64, mask: &Array) -> engine::Result<()> {
    calls::copy_to(
        &mut *a.elements_mut()?,
        &value.operand(),
        Casting::Unsafe.engine(),
        Some(mask),
    )
}

/// `np.nansum(a, ...)`: the sum of all elements that are not NaN, or along axes.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::nansum([1.0, np::nan, 3.0], ())?, 4.0);
/// assert_eq!(np::nansum([np::nan], ())?, 0.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Options: all of [`Reduce`].
///
/// # Errors
/// If there is no such axis, or the elements cannot be added.
#[track_caller]
pub fn nansum(a: impl ArrayLike, options: impl Into<Reduce>) -> Result<Array> {
    let (a, _) = replace_nan(&a.asarray(), 0.0)?;
    crate::sum(a, options)
}

/// `np.nanprod(a, ...)`: the product of all elements that are not NaN, or along axes.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::nanprod([2.0, np::nan, 3.0], ())?, 6.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Options: all of [`Reduce`].
///
/// # Errors
/// If there is no such axis, or the elements cannot be multiplied.
#[track_caller]
pub fn nanprod(a: impl ArrayLike, options: impl Into<Reduce>) -> Result<Array> {
    let (a, _) = replace_nan(&a.asarray(), 1.0)?;
    crate::prod(a, options)
}

/// `np.nancumsum(a, ...)`: the sums of all elements up to each place, as if NaN were 0. Without an
/// axis, the array is flattened.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::nancumsum([1.0, np::nan, 3.0], ())?, [1.0, 1.0, 4.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such axis, or the elements cannot be added.
#[track_caller]
pub fn nancumsum(a: impl ArrayLike, options: impl Into<Accumulate>) -> Result<Array> {
    let (a, _) = replace_nan(&a.asarray(), 0.0)?;
    crate::cumsum(a, options)
}

/// `np.nancumprod(a, ...)`: the products of all elements up to each place, as if NaN were 1. Without
/// an axis, the array is flattened.
///
/// # Errors
/// If there is no such axis, or the elements cannot be multiplied.
#[track_caller]
pub fn nancumprod(a: impl ArrayLike, options: impl Into<Accumulate>) -> Result<Array> {
    let (a, _) = replace_nan(&a.asarray(), 1.0)?;
    crate::cumprod(a, options)
}

/// `np.nanmax(a, ...)`: the largest element that is not NaN, or those along axes.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::nanmax([1.0, np::nan, 3.0], ())?, 3.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Where everything is NaN, the result is NaN, with the warning "All-NaN slice encountered".
///
/// Options: all of [`Reduce`] but `dtype`.
///
/// # Errors
/// If there is no such axis, or no element. In the latter case, `initial` helps.
#[track_caller]
pub fn nanmax(a: impl ArrayLike, options: impl Into<Reduce>) -> Result<Array> {
    Ok(extreme(
        &ufunc::FMAX,
        "nanmax",
        &a.asarray(),
        &options.into(),
    )?)
}

/// `np.nanmin(a, ...)`: the smallest element that is not NaN, or those along axes.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::nanmin([1.0, np::nan, 3.0], ())?, 1.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Where everything is NaN, the result is NaN, with the warning "All-NaN slice encountered".
///
/// Options: all of [`Reduce`] but `dtype`.
///
/// # Errors
/// If there is no such axis, or no element. In the latter case, `initial` helps.
#[track_caller]
pub fn nanmin(a: impl ArrayLike, options: impl Into<Reduce>) -> Result<Array> {
    Ok(extreme(
        &ufunc::FMIN,
        "nanmin",
        &a.asarray(),
        &options.into(),
    )?)
}

fn extreme(
    ufunc: &UFunc<2, 1>,
    name: &str,
    a: &ArrayView<'_>,
    options: &Reduce,
) -> engine::Result<Array> {
    options.only(name, &["keepdims", "initial", "where"])?;
    let result = calls::reduce(ufunc.engine(), a, options)?;
    if crate::isnan(&result)?.any_true()? {
        warn(WarningKind::Runtime, "All-NaN slice encountered");
    }
    Ok(result)
}

/// `np.nanargmax(a, axis, keepdims)`: the index of the largest element that is not NaN, or of those
/// along an axis. Without an axis, it is an index for the flattened array.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::nanargmax([1.0, np::nan, 3.0], ())?, 2);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such axis, or no element that is not NaN.
#[track_caller]
pub fn nanargmax(a: impl ArrayLike, options: impl Into<Reduce>) -> Result<Array> {
    let options = options.into();
    options.only("nanargmax", &["keepdims"])?;
    without_nan(&a.asarray(), f64::NEG_INFINITY, &options)?.argmax(options)
}

/// `np.nanargmin(a, axis, keepdims)`: the index of the smallest element that is not NaN, or of those
/// along an axis. Without an axis, it is an index for the flattened array.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::nanargmin([[2.0, np::nan], [1.0, 3.0]], 0)?, [1, 1]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such axis, or no element that is not NaN.
#[track_caller]
pub fn nanargmin(a: impl ArrayLike, options: impl Into<Reduce>) -> Result<Array> {
    let options = options.into();
    options.only("nanargmin", &["keepdims"])?;
    without_nan(&a.asarray(), f64::INFINITY, &options)?.argmin(options)
}

/// Replaces NaN by a value that cannot be the result. There must be something else in each slice.
fn without_nan<'a>(
    a: &ArrayView<'a>,
    value: f64,
    options: &Reduce,
) -> engine::Result<ArrayView<'a>> {
    let (a, mask) = replace_nan(a, value)?;
    if let Some(mask) = mask.filter(|mask| mask.size() > 0)
        && crate::all(mask, options.clone())?.any_true()?
    {
        return Err(Error::value("All-NaN slice encountered"));
    }
    Ok(a)
}

/// `np.nanmean(a, ...)`: the mean of all elements that are not NaN, or along axes.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1.0, np::nan], [3.0, 4.0]]);
/// assert_eq!(np::nanmean(&a, 0)?, [2.0, 4.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Where everything is NaN, the result is NaN, with the warning "Mean of empty slice".
///
/// Options: all of [`Reduce`] but `initial`.
///
/// # Errors
/// If there is no such axis, or these are no numbers.
#[track_caller]
pub fn nanmean(a: impl ArrayLike, options: impl Into<Reduce>) -> Result<Array> {
    let options = options.into();
    options.only("nanmean", &["keepdims", "dtype", "where"])?;
    let (a, Some(mask)) = replace_nan(&a.asarray(), 0.0)? else {
        return crate::mean(a, options);
    };
    check_dtype(&options.dtype)?;
    let count = crate::sum(!mask, options.clone().dtype(crate::intp))?;
    let mut mean = crate::sum(a, options)?;
    divide_by_count(&mut mean, &count)?;
    if crate::equal(&count, 0)?.any_true()? {
        warn(WarningKind::Runtime, "Mean of empty slice");
    }
    Ok(mean)
}

fn check_dtype(dtype: &GivenDType) -> engine::Result<()> {
    match dtype.get()? {
        Some(dtype) if !dtype.kind().is_inexact() => {
            Err(Error::type_("If a is inexact, then dtype must be inexact"))
        }
        _ => Ok(()),
    }
}

/// The counts may be 0 (`_divide_by_count`).
fn divide_by_count(sums: &mut Array, counts: &Array) -> Result<()> {
    let quiet = crate::geterr()
        .invalid(ErrMode::Ignore)
        .divide(ErrMode::Ignore);
    crate::errstate(quiet, || divide_in_place(sums, counts))
}

/// `np.nanvar(a, ...)`: the variance of all elements that are not NaN, or along axes.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::nanvar([1.0, np::nan, 3.0], ())?, 1.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Where there are not enough elements, the result is NaN, with the warning "Degrees of freedom
/// <= 0 for slice."
///
/// Options: [`Var`].
///
/// # Errors
/// If there is no such axis, or these are no numbers.
#[track_caller]
pub fn nanvar(a: impl ArrayLike, options: impl Into<Var>) -> Result<Array> {
    let options = options.into();
    options.only("nanvar")?;
    Ok(variance(&a.asarray(), options)?)
}

/// `np.nanstd(a, ...)`: the standard deviation of all elements that are not NaN, or along axes.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::nanstd([1.0, np::nan, 3.0], np::Var::new().ddof(1))?, 2.0f64.sqrt());
/// # Ok::<(), np::Error>(())
/// ```
///
/// Where there are not enough elements, the result is NaN, with the warning "Degrees of freedom
/// <= 0 for slice."
///
/// Options: [`Var`].
///
/// # Errors
/// If there is no such axis, or these are no numbers.
#[track_caller]
pub fn nanstd(a: impl ArrayLike, options: impl Into<Var>) -> Result<Array> {
    let options = options.into();
    options.only("nanstd")?;
    crate::sqrt(variance(&a.asarray(), options)?)
}

fn variance(a: &ArrayView<'_>, options: Var) -> engine::Result<Array> {
    let (a, Some(mask)) = replace_nan(a, 0.0)? else {
        return Ok(crate::var(a, options)?);
    };
    check_dtype(&options.dtype)?;
    let sum = Reduce {
        axis: options.axis,
        keepdims: true,
        dtype: options.dtype,
        initial: None,
        where_: options.where_.clone(),
    };
    let count = crate::sum(!&mask, sum.clone().dtype(crate::intp))?;
    let mean = match options.mean {
        Some(mean) => mean,
        None => {
            let mut mean = crate::sum(&a, sum.clone())?;
            divide_by_count(&mut mean, &count)?;
            mean
        }
    };

    // The distances keep the dtype of the array. The elements that `where` excludes do not
    // take part in the sum either.
    let mut distance = a.into_owned();
    let subtract = Call {
        where_: options.where_,
        ..Call::new().casting(Casting::Unsafe)
    };
    ufunc::SUBTRACT.update(&mut distance, mean, subtract)?;
    fill_where(&mut distance, 0.0, &mask)?;
    let squares = match distance.dtype().kind() {
        Kind::Complex => crate::multiply(&distance, crate::conjugate(&distance)?)?
            .real()?
            .into_owned(),
        _ => crate::square(distance)?,
    };
    let mut variance = crate::sum(squares, sum.keepdims(options.keepdims))?;

    let freedom = crate::subtract(count.reshape(variance.shape())?, options.ddof)?;
    divide_by_count(&mut variance, &freedom)?;
    let is_bad = crate::less_equal(freedom, 0)?;
    if is_bad.any_true()? {
        warn(WarningKind::Runtime, "Degrees of freedom <= 0 for slice.");
        fill_where(&mut variance, f64::NAN, &is_bad)?;
    }
    Ok(variance)
}

/// `np.nanmedian(a, axis, keepdims)`: the median of all elements that are not NaN, or along axes.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[10.0, np::nan, 4.0], [3.0, 2.0, 1.0]]);
/// assert_eq!(np::nanmedian(&a, ())?, 3.0);
/// assert_eq!(np::nanmedian(&a, 0)?, [6.5, 2.0, 2.5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Where everything is NaN, the result is NaN, with the warning "All-NaN slice encountered".
///
/// Options: `axis` and `keepdims` of [`Quantile`].
///
/// # Errors
/// If there is no such axis, or these are no numbers.
#[track_caller]
pub fn nanmedian(a: impl ArrayLike, options: impl Into<Quantile>) -> Result<Array> {
    let (a, options) = (a.asarray(), options.into());
    options.only_axes("nanmedian")?;
    if a.size() == 0 {
        return nanmean(a, crate::axis(options.axis).keepdims(options.keepdims));
    }
    let median = |a: &ArrayView<'_>, _: Option<&ArrayView<'_>>, axis| match has_nan(a)? {
        true => for_each_slice(a, None, axis, &[], |values, _| median_along(values, 0)),
        false => median_along(a, axis),
    };
    Ok(along_one_axis(
        &a,
        &options.axis,
        options.keepdims,
        None,
        median,
    )?)
}

/// `np.nanpercentile(a, q, axis, method, keepdims, weights)`: the numbers that `q` percent of the
/// elements are not greater than, without those that are NaN.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[10.0, np::nan, 4.0], [3.0, 2.0, 1.0]]);
/// assert_eq!(np::nanpercentile(&a, 50, ())?, 3.0);
/// assert_eq!(np::nanpercentile(&a, [0, 50], 1)?, [[4.0, 1.0], [7.0, 2.0]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Where everything is NaN, the result is NaN, with the warning "All-NaN slice encountered".
///
/// Options: [`Quantile`].
///
/// # Errors
/// If a percentage is not between 0 and 100, there is no such axis or method, or the elements are
/// no real numbers.
#[track_caller]
pub fn nanpercentile(
    a: impl ArrayLike,
    q: impl ArrayLike,
    options: impl Into<Quantile>,
) -> Result<Array> {
    let q = Probabilities::from_percent(q.operand());
    Ok(nan_quantiles(
        &a.asarray(),
        q,
        options.into(),
        "nanpercentile",
    )?)
}

/// `np.nanquantile(a, q, axis, method, keepdims, weights)`: the same as
/// [`np::nanpercentile`](nanpercentile), with numbers from 0 to 1.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::nanquantile([10.0, np::nan, 4.0], 0.5, ())?, 7.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Options: [`Quantile`].
///
/// # Errors
/// If a number is not between 0 and 1, there is no such axis or method, or the elements are no
/// real numbers.
#[track_caller]
pub fn nanquantile(
    a: impl ArrayLike,
    q: impl ArrayLike,
    options: impl Into<Quantile>,
) -> Result<Array> {
    let q = Probabilities::from_fractions(q.operand());
    Ok(nan_quantiles(
        &a.asarray(),
        q,
        options.into(),
        "nanquantile",
    )?)
}

fn nan_quantiles(
    a: &ArrayView<'_>,
    q: Probabilities,
    options: Quantile,
    function: &str,
) -> engine::Result<Array> {
    let request = Request::new(function, a, q, options)?;
    if a.size() == 0 {
        let options = crate::axis(request.axis).keepdims(request.keepdims);
        return Ok(nanmean(a, options)?);
    }
    request.reduce(a, |a, weights, axis, request| match has_nan(a)? {
        true => for_each_slice(a, weights, axis, request.q.shape(), |values, weights| {
            quantiles_along(values, weights, 0, request)
        }),
        false => quantiles_along(a, weights, axis, request),
    })
}

fn has_nan(a: &ArrayView<'_>) -> engine::Result<bool> {
    Ok(supports_nan(a) && crate::isnan(a)?.any_true()?)
}

/// Calls a function with the elements of each slice along an axis that are not NaN, and with
/// their weights. Its results have the shape `shape`, whose axes come first.
fn for_each_slice(
    a: &ArrayView<'_>,
    weights: Option<&ArrayView<'_>>,
    axis: usize,
    shape: &[usize],
    function: impl Fn(&ArrayView<'_>, Option<&ArrayView<'_>>) -> engine::Result<Array>,
) -> engine::Result<Array> {
    let moved = crate::moveaxis(a, axis, -1)?;
    let (&n, others) = moved.shape().split_last().expect("there is an axis");
    let slices = moved.reshape((moved.size() / n, n))?;
    let weights = match weights {
        Some(weights) => {
            let weights = calls::broadcast_to(weights, &a.raw().shape)?;
            Some(crate::moveaxis(weights, axis, -1)?.reshape(slices.shape())?)
        }
        None => None,
    };
    let mut results = Vec::with_capacity(slices.shape()[0]);
    for (i, slice) in slices.rows()?.enumerate() {
        let is_number = !crate::isnan(&slice)?;
        let values = slice.get(&is_number)?;
        if values.size() == 0 {
            warn(WarningKind::Runtime, "All-NaN slice encountered");
            // Any element is a NaN of the right dtype.
            let nan = slice.get(0)?;
            results.push(calls::broadcast_to(&nan, &crate::dims_of(shape))?.into_owned());
            continue;
        }
        let weights = weights.as_ref().map(|weights| weights.get((i, &is_number)));
        results.push(function(&values, weights.transpose()?.as_ref())?);
    }
    let results = crate::stack(results, -1)?;
    Ok(results.reshape([shape, others].concat())?.into_owned())
}

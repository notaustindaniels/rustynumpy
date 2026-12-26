//! Averages, medians and covariances of the elements that are not masked.

use super::{MaskedArray, MaskedLike, fill_values, masks};
use crate::args::{Reduce, accept, along, distinct_axes, options::options};
use crate::error::Result;
use crate::statistics::{along_one_axis, fitting_weights};
use crate::ufunc as plain;
use crate::{Array, ArrayLike as _, ArrayView, Average, Call, Kind, Quantile, calls};
use rustynumpy_core as engine;
use rustynumpy_core::Error;

// ---- Inside of the module

/// The averages, and what they were divided by.
fn weighted(a: &MaskedArray, options: Average) -> Result<(MaskedArray, MaskedArray)> {
    accept("average", options.refused)?;
    let axes = match options.axis.list() {
        Some(axes) => Some(distinct_axes(axes, a.ndim(), Some("axis"))?),
        None => None,
    };
    let reduce = Reduce::new().axis(options.axis).keepdims(options.keepdims);
    let Some(weights) = options.weights else {
        let mean = a.mean(reduce.clone())?;
        let count = a.count(reduce)?.astype(mean.dtype())?;
        return Ok((mean, count.into()));
    };
    let weights = fitting_weights(weights, a.data(), axes.as_deref())?;
    let kind = a.dtype().kind();
    let dtype = match kind.is_integer() || kind == Kind::Bool {
        true => crate::result_type((a.dtype(), weights.dtype(), crate::float64))?,
        false => crate::result_type((a.dtype(), weights.dtype()))?,
    };
    let mask = a.known_mask().cloned();
    let sum_of = |products: Array| {
        MaskedArray::from_parts(products, mask.clone()).sum(reduce.clone().dtype(&dtype))
    };
    let call = Call::new().dtype(&dtype);
    let products = plain::MULTIPLY.call((a.data(), &weights), call)?;
    // Only the weights of elements that are not masked count.
    let weights = calls::broadcast_to(&weights, &a.data().raw().shape)?.into_owned();
    let (total, sum) = (sum_of(products)?, sum_of(weights)?);
    let average = match total.ndim() {
        // As for the numbers that NumPy has here, the result may be NaN.
        0 => {
            let average = crate::divide(total.data(), sum.data())?;
            MaskedArray::from_parts(average, total.known_mask().cloned())
        }
        _ => super::divide(&total, &sum)?,
    };
    Ok((average, sum))
}

/// The medians along one axis. The result does not matter where everything is masked.
fn median_along(a: &ArrayView<'_>, mask: &ArrayView<'_>, axis: usize) -> engine::Result<Array> {
    let is_inexact = matches!(a.dtype().kind(), Kind::Float | Kind::Complex);
    // The masked elements come after the others, except for NaN, which decides the result anyway.
    let largest = match is_inexact {
        true => crate::array(crate::inf),
        false => fill_values::extremum(&a.dtype(), false)?,
    };
    let largest = fill_values::checked(&largest.operand(), &a.dtype())?;
    let sorted = crate::sort(masks::filled(a, mask, &largest)?, axis)?;

    let count = Reduce::new().axis(axis).keepdims(true).dtype(crate::intp);
    let count = crate::sum(masks::inverted(mask)?, count)?;
    let upper = crate::floor_divide(&count, 2)?;
    let is_odd = crate::remainder(&count, 2)?.astype(crate::bool_)?;
    let lower = crate::where_(&is_odd, &upper, &upper - 1)?;
    let taken = |places: &Array| -> engine::Result<Array> {
        let elements = crate::take_along_axis(&sorted, places, axis)?;
        Ok(elements.squeeze(axis)?.into_owned())
    };
    let (lower, upper) = (taken(&lower)?, taken(&upper)?);
    if !is_inexact {
        return Ok(crate::stack((lower, upper), 0)?.mean(0)?);
    }
    let middle = crate::divide(
        crate::add(&lower, &upper)?,
        crate::array(2.0).astype(a.dtype())?,
    )?;
    let is_odd = is_odd.squeeze(axis)?;
    let median = crate::where_(is_odd, lower, middle)?;
    let last = sorted.get(along(axis, -1))?;
    let nan = fill_values::checked(&crate::array(crate::nan).operand(), &a.dtype())?;
    Ok(crate::where_(crate::isnan(last)?, nan, median)?)
}

// ---- The functions of NumPy

/// `np.ma.average(a, axis, weights)`: the average of all elements that are not masked, or along axes,
/// with weights.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::array([1.0, 2.0, 6.0], [false, false, true])?;
/// assert_eq!(np::ma::average(&m, ())?, 1.5);
/// assert_eq!(np::ma::average(&m, np::Average::new().weights([1, 3, 9]))?, 1.75);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the shape of the weights does not fit.
#[track_caller]
pub fn average(a: impl MaskedLike, options: impl Into<Average>) -> Result<MaskedArray> {
    Ok(average_with_weights(a, options)?.0)
}

/// `np.ma.average(a, axis, weights, returned=True)`: the averages, and the sums of the weights that
/// they were divided by. Without weights, these are the numbers of elements that are not masked.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::array([1.0, 2.0, 6.0], [false, false, true])?;
/// let (average, count) = np::ma::average_with_weights(&m, ())?;
/// assert_eq!((average.item()?, count.item()?), (1.5, 2.0));
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the shape of the weights does not fit.
#[track_caller]
pub fn average_with_weights(
    a: impl MaskedLike,
    options: impl Into<Average>,
) -> Result<(MaskedArray, MaskedArray)> {
    weighted(&a.argument().into_masked_array(), options.into())
}

/// `np.ma.median(a, axis, keepdims)`: the median of all elements that are not masked, or along axes.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([[3, 99, 1], [2, 4, 99]], 99)?;
/// assert_eq!(np::ma::median(&m, ())?, 2.5);
/// assert_eq!(np::ma::median(&m, 1)?, [2.0, 3.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Options: `axis` and `keepdims` of [`np::Quantile`](Quantile).
///
/// # Errors
/// If there is no such axis, or these are no numbers.
#[track_caller]
pub fn median(a: impl MaskedLike, options: impl Into<Quantile>) -> Result<MaskedArray> {
    let (a, options) = (a.argument().into_masked_array(), options.into());
    options.only_axes("median")?;
    if a.size() == 0 && a.known_mask().is_some() {
        return a.mean(Reduce::new().axis(options.axis).keepdims(options.keepdims));
    }
    let Some(mask) = a.known_mask() else {
        let median = crate::median(a.data(), options)?;
        return Ok(match a.dtype().kind() {
            Kind::Float | Kind::Complex => median.into(),
            _ => a.derive(median, None),
        });
    };
    let (axis, keepdims) = (options.axis, options.keepdims);
    let data = along_one_axis(
        a.data(),
        &axis,
        keepdims,
        Some(mask.view()),
        |a, mask, axis| median_along(a, mask.expect("it was given"), axis),
    )?;
    let mask = crate::all(mask, Reduce::new().axis(axis).keepdims(keepdims))?;
    Ok(match data.ndim() {
        0 => super::ufunc::single(data, Some(mask))?,
        _ => MaskedArray::from_parts(data, Some(mask)),
    })
}

options! {
    /// Options of [`np::ma::cov`](crate::ma::cov) and [`np::ma::corrcoef`](crate::ma::corrcoef).
    /// `y` can also be given directly.
    Cov from masked(y) {
        /// `y=`: more variables, in the same form.
        y: masked;
        /// `rowvar=`: whether the rows are the variables, which is the default. Otherwise these
        /// are the columns.
        rowvar: value(bool) = true;
        /// `bias=`: whether to divide by the number of observations instead of that less one.
        bias: flag;
        /// `allow_masked=`: whether there may be masked elements, which is the default. Each
        /// covariance only uses the observations for which both variables are there.
        allow_masked: value(bool) = true;
        /// `ddof=`: divides by the number of observations less this one, whatever `bias` is.
        ddof: some_integer;
    }
}

/// `_covhelper`: a row for each variable, with 0 for what is masked, and 1 for each element that is
/// not.
fn deviations(x: &MaskedArray, options: &Cov) -> engine::Result<(Array, Array)> {
    let prepared = |x: &MaskedArray| -> Result<MaskedArray> {
        let x = super::atleast_2d(x)?.astype(crate::float64)?;
        match !options.allow_masked && super::is_masked(&x)? {
            true => Err(Error::value("Cannot process masked data."))?,
            false => Ok(x),
        }
    };
    let mut x = prepared(x)?;
    let rowvar = options.rowvar || x.shape()[0] == 1;
    if let Some(y) = &options.y {
        let mut y = prepared(y)?;
        if x.shape() == y.shape() && (super::is_masked(&x)? || super::is_masked(&y)?) {
            // Observations are only used if both of them are there.
            let mask = masks::union(x.known_mask().cloned(), y.known_mask().cloned())?;
            (x, y) = (x.with_mask(mask.clone()), y.with_mask(mask));
        }
        x = super::concatenate((x, y), if rowvar { 0 } else { 1 })?;
    }
    if !rowvar {
        x = x.t();
    }
    let is_valid = masks::inverted(&x.full_mask()?)?;
    // Where the mean is not finite, this masks the variable, for which only zeros are left.
    let x = super::subtract(&x, x.mean(crate::axis(1).keepdims(true))?)?;
    Ok((x.filled(0)?, is_valid.astype(crate::float64)?))
}

/// `np.ma.cov(x, y, rowvar, bias, allow_masked, ddof)`: the covariances. The rows of `x` are the
/// variables, and the columns are the observations.
///
/// ```
/// # use rustynumpy as np;
/// let x = np::ma::array([[1, 2, 3, 9], [1, 3, 8, 7]], [[false, false, false, true], [false; 4]])?;
/// let c = np::ma::cov(&x, ())?;
/// assert_eq!(c.get((0, 0))?, 1.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Each one only uses the observations for which both variables are there. If these are too few, it
/// is masked. The mean is that of all elements of a variable that are there.
///
/// # Errors
/// If there are more than two dimensions, the numbers of observations differ, or something is
/// masked although `allow_masked` is false.
#[track_caller]
pub fn cov(x: impl MaskedLike, options: impl Into<Cov>) -> Result<MaskedArray> {
    let options = options.into();
    let ddof = options.ddof.unwrap_or(isize::from(!options.bias));
    let (x, is_valid) = deviations(&x.argument().into_masked_array(), &options)?;
    let freedom = crate::subtract(crate::dot(&is_valid, is_valid.t())?, ddof)?;
    let products = crate::dot(&x, x.t())?;
    let data = super::ufunc::quietly(|| crate::divide(products, &freedom))?;
    let mask = crate::less_equal(freedom, 0)?;
    MaskedArray::from_parts(data, Some(mask)).squeeze(())
}

/// `np.ma.corrcoef(x, y, rowvar, allow_masked)`: the correlation coefficients of Pearson. The rows of `x`
/// are the variables, and the columns are the observations.
///
/// ```
/// # use rustynumpy as np;
/// let x = np::ma::array([1.0, 2.0, 3.0, 99.0], [false, false, false, true])?;
/// let c = np::ma::corrcoef(&x, [2.0, 4.0, 6.0, 0.0])?;
/// assert!(np::ma::allclose(c, np::ones((2, 2), ())?, ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Options: `y`, `rowvar` and `allow_masked` of [`Cov`].
///
/// # Errors
/// If there are more than two dimensions, the numbers of observations differ, or something is
/// masked although `allow_masked` is false.
#[track_caller]
pub fn corrcoef(x: impl MaskedLike, options: impl Into<Cov>) -> Result<MaskedArray> {
    let options = options.into();
    let others = [("bias", options.bias), ("ddof", options.ddof.is_some())];
    let given = others.into_iter().find(|(_, is_given)| *is_given);
    accept("corrcoef", given.map(|(name, _)| name))?;
    let covariances = cov(x, options)?;
    if covariances.ndim() == 0 {
        // As in NumPy, there is no correlation of a single variable.
        return Ok(super::MASKED.clone());
    }
    let deviation = super::sqrt(covariances.diagonal(())?)?;
    super::divide(
        &covariances,
        super::ufunc::MULTIPLY.outer(&deviation, &deviation)?,
    )
}

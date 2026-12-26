//! Medians and quantiles.

use super::averages::fitting_weights;
use crate::args::{Axes, Item, Number, Operand, Reduce, accept, distinct_axes};
use crate::args::{Slice, options::options};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, Call, ClipMode, Kind, calls, ufunc};
use engine::flags::{Casting, SearchSide};
use rustynumpy_core as engine;
use rustynumpy_core::Error;

options! {
    /// Options of [`np::quantile`](crate::quantile), [`np::percentile`](crate::percentile),
    /// [`np::median`](crate::median), and their variants that ignore NaN. An axis or the name of
    /// a method can also be given directly.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::Quantile;
    /// let a = np::array([[1, 2, 4], [6, 7, 9]]);
    /// assert_eq!(np::percentile(&a, 50, 1)?, [2.0, 7.0]);
    /// assert_eq!(np::percentile(&a, 40, "nearest")?, 4);
    /// assert_eq!(np::percentile(&a, 50, np::axis(1).keepdims(true))?, [[2.0], [7.0]]);
    /// assert_eq!(np::percentile(&a, 40, Quantile::new().axis(1).method("lower"))?, [1, 6]);
    /// # Ok::<(), np::Error>(())
    /// ```
    Quantile from axes {
        /// `axis=`: the axes that disappear.
        axis: axes;
        /// `method=`: what to do if the quantile is between two elements. This is `"linear"` by
        /// default. The others are `"lower"`, `"higher"`, `"midpoint"`, `"nearest"`,
        /// `"inverted_cdf"`, `"averaged_inverted_cdf"`, `"closest_observation"`,
        /// `"interpolated_inverted_cdf"`, `"hazen"`, `"weibull"`, `"median_unbiased"` and
        /// `"normal_unbiased"`. The [documentation of NumPy][1] has their definitions.
        ///
        /// [1]: https://numpy.org/doc/2.5/reference/generated/numpy.quantile.html
        method: some_into(String);
        /// `keepdims=`: whether the axes stay, with length 1.
        keepdims: flag;
        /// `weights=`: how much each element counts, for the method `"inverted_cdf"`. The shape
        /// is that of the array, or of the axes that disappear.
        weights: array;
        /// An option of other reductions that was given, but does not exist here.
        refused: hidden(Option<&'static str>);
    }
}

impl From<Reduce> for Quantile {
    fn from(options: Reduce) -> Quantile {
        Quantile {
            refused: options.first_except(&["keepdims"]),
            axis: options.axis,
            keepdims: options.keepdims,
            ..Quantile::default()
        }
    }
}

impl From<&str> for Quantile {
    fn from(method: &str) -> Quantile {
        Quantile::new().method(method)
    }
}

impl Quantile {
    /// Refuses the options that medians do not have.
    pub(crate) fn only_axes(&self, function: &str) -> engine::Result<()> {
        let method = self.method.as_ref().map(|_| "method");
        let weights = self.weights.as_ref().map(|_| "weights");
        accept(function, self.refused.or(method).or(weights))
    }
}

/// `np.median(a, axis, keepdims)`: the median of all elements, or along axes: what is in the middle
/// if the elements are sorted, or the mean of the two that are.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::median([3, 1, 100], ())?, 3.0);
/// assert_eq!(np::median([[1, 2], [5, 8]], 1)?, [1.5, 6.5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// It is NaN if there is one, unlike that of [`np::nanmedian`](crate::nanmedian).
///
/// Options: `axis` and `keepdims` of [`Quantile`].
///
/// # Errors
/// If there is no such axis, or these are no numbers.
#[track_caller]
pub fn median(a: impl ArrayLike, options: impl Into<Quantile>) -> Result<Array> {
    let options = options.into();
    options.only_axes("median")?;
    let (axis, keepdims) = (options.axis, options.keepdims);
    Ok(along_one_axis(
        &a.asarray(),
        &axis,
        keepdims,
        None,
        |a, _, axis| median_along(a, axis),
    )?)
}

/// `np.percentile(a, q, axis, method, keepdims, weights)`: the numbers that `q` percent of the elements
/// are not greater than, of all elements or along axes.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[10, 7, 4], [3, 2, 1]]);
/// assert_eq!(np::percentile(&a, 50, ())?, 3.5);
/// assert_eq!(np::percentile(&a, [0, 50], 1)?, [[4.0, 1.0], [7.0, 2.0]]);
/// let [low, high]: [f64; 2] = np::percentile(&a, [25, 75], ())?.unpack()?;
/// assert_eq!((low, high), (2.25, 6.25));
/// # Ok::<(), np::Error>(())
/// ```
///
/// If `q` is an array, its axes come first in the result. If there is a NaN, the percentiles are
/// NaN, unlike those of [`np::nanpercentile`](crate::nanpercentile).
///
/// Options: [`Quantile`].
///
/// # Errors
/// If a percentage is not between 0 and 100, there is no such axis or method, or the elements are
/// no real numbers.
#[track_caller]
pub fn percentile(
    a: impl ArrayLike,
    q: impl ArrayLike,
    options: impl Into<Quantile>,
) -> Result<Array> {
    let (a, q) = (a.asarray(), Probabilities::from_percent(q.operand()));
    let request = Request::new("percentile", &a, q, options.into())?;
    Ok(request.reduce(&a, quantiles_along)?)
}

/// `np.quantile(a, q, axis, method, keepdims, weights)`: the same as [`np::percentile`](percentile), with
/// numbers from 0 to 1.
///
/// ```
/// # use rustynumpy as np;
/// use np::Quantile;
/// let a = np::array([1.0, 2.0, 3.0, 4.0]);
/// assert_eq!(np::quantile(&a, 0.25, ())?, 1.75);
/// assert_eq!(np::quantile(&a, [0.25, 0.5], "hazen")?, [1.5, 2.5]);
/// let weighted = Quantile::new().method("inverted_cdf").weights([1, 0, 0, 5]);
/// assert_eq!(np::quantile(&a, 0.5, weighted)?, 4.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Options: [`Quantile`].
///
/// # Errors
/// If a number is not between 0 and 1, there is no such axis or method, or the elements are no
/// real numbers.
#[track_caller]
pub fn quantile(
    a: impl ArrayLike,
    q: impl ArrayLike,
    options: impl Into<Quantile>,
) -> Result<Array> {
    let (a, q) = (a.asarray(), Probabilities::from_fractions(q.operand()));
    let request = Request::new("quantile", &a, q, options.into())?;
    Ok(request.reduce(&a, quantiles_along)?)
}

/// Calls a function that reduces a single axis: all elements are in one axis then, and so are
/// those of several axes. It gets the weights, too, in the same form (`_ureduce`).
pub(crate) fn along_one_axis(
    a: &ArrayView<'_>,
    axes: &Axes,
    keepdims: bool,
    weights: Option<ArrayView<'_>>,
    function: impl FnOnce(&ArrayView<'_>, Option<&ArrayView<'_>>, usize) -> engine::Result<Array>,
) -> engine::Result<Array> {
    let ndim = a.ndim();
    let Some(axes) = axes.list() else {
        let weights = weights.map(|weights| weights.ravel()).transpose()?;
        let result = function(&a.ravel()?, weights.as_ref(), 0)?;
        return match keepdims {
            true => with_new_axes(result, ndim, |_| true),
            false => Ok(result),
        };
    };
    let axes = distinct_axes(axes, ndim, None)?;
    let result = match axes[..] {
        [axis] => function(a, weights.as_ref(), axis)?,
        _ => {
            let kept: Vec<usize> = (0..ndim).filter(|axis| !axes.contains(axis)).collect();
            let front: Vec<usize> = (0..kept.len()).collect();
            let merged = |array: &ArrayView<'_>| -> Result<Array> {
                let moved = crate::moveaxis(array, &kept, &front)?;
                let (kept, merged) = moved.shape().split_at(front.len());
                let shape = [kept, &[merged.iter().product()]].concat();
                Ok(moved.reshape(shape)?.into_owned())
            };
            let weights = weights.as_ref().map(merged).transpose()?;
            function(&merged(a)?.view(), weights.as_deref(), kept.len())?
        }
    };
    match keepdims {
        true => with_new_axes(result, ndim, |axis| axes.contains(&axis)),
        false => Ok(result),
    }
}

/// Puts axes of length 1 among the last ones, so that these are as many as before a reduction.
fn with_new_axes(
    result: Array,
    ndim: usize,
    is_new: impl Fn(usize) -> bool,
) -> engine::Result<Array> {
    let mut index = vec![Item::Ellipsis];
    index.extend((0..ndim).map(|axis| match is_new(axis) {
        true => Item::NewAxis,
        false => Item::Slice(Slice::default()),
    }));
    Ok(result.get(index)?.into_owned())
}

/// Whether there can be a NaN or NaT.
pub(crate) fn supports_nan(a: &ArrayView<'_>) -> bool {
    let kind = a.dtype().kind();
    kind.is_inexact() || matches!(kind, Kind::Datetime | Kind::Timedelta)
}

/// `_median`
pub(crate) fn median_along(a: &ArrayView<'_>, axis: usize) -> engine::Result<Array> {
    let n = a.shape()[axis];
    let middle = match n % 2 {
        0 => n.saturating_sub(1) / 2..n / 2 + 1,
        _ => n / 2..n / 2 + 1,
    };
    let mut sorted = a.duplicate()?;
    if n > 0 {
        let mut places: Vec<i64> = middle.clone().map(|i| i as i64).collect();
        if supports_nan(a) {
            places.push(-1);
        }
        let places = crate::array(places);
        calls::partition(&mut *sorted.elements_mut()?, &places, axis as isize)?;
    }
    // The mean also converts the only element in the middle.
    let median = crate::mean(sorted.get(crate::args::along(axis, middle))?, axis)?;
    match n > 0 && supports_nan(a) {
        true => replace_if_nan(median, &sorted.get(crate::args::along(axis, -1))?),
        false => Ok(median),
    }
}

/// NaN is the last element after sorting. If it is there, it is the result.
fn replace_if_nan(mut result: Array, last: &ArrayView<'_>) -> engine::Result<Array> {
    let is_nan = crate::isnan(last)?;
    if is_nan.any_true()? {
        let last = last.operand();
        calls::copy_to(
            &mut *result.elements_mut()?,
            &last,
            Casting::SameKind,
            Some(&is_nan),
        )?;
    }
    Ok(result)
}

/// The argument `q`.
pub(crate) struct Probabilities {
    /// From 0 to 1.
    values: engine::Result<Array>,
    /// Whether this was a number, whose dtype does not matter.
    is_number: bool,
    range: &'static str,
}

impl Probabilities {
    pub fn from_percent(q: Operand<'_>) -> Probabilities {
        let is_number = matches!(q, Operand::Number(_));
        let hundred = Operand::Number(Number::Int(100));
        Probabilities {
            values: calls::ufunc_one(ufunc::DIVIDE.engine(), &mut [q, hundred]),
            is_number,
            range: "Percentiles must be in the range [0, 100]",
        }
    }

    pub fn from_fractions(q: Operand<'_>) -> Probabilities {
        let is_number = matches!(q, Operand::Number(_));
        Probabilities {
            values: Ok(q.into_view().into_owned()),
            is_number,
            range: "Quantiles must be in the range [0, 1]",
        }
    }
}

/// The arguments of a function for quantiles, after they have been checked.
pub(crate) struct Request {
    pub q: Array,
    q_is_number: bool,
    method: String,
    weights: Option<Array>,
    pub axis: Axes,
    pub keepdims: bool,
}

impl Request {
    pub fn new(
        function: &str,
        a: &ArrayView<'_>,
        q: Probabilities,
        options: Quantile,
    ) -> engine::Result<Request> {
        accept(function, options.refused)?;
        if a.dtype().kind() == Kind::Complex {
            return Err(Error::type_("a must be an array of real numbers"));
        }
        let range = q.range;
        let mut request = Request {
            q: q.values?,
            q_is_number: q.is_number,
            method: options.method.unwrap_or_else(|| "linear".to_owned()),
            weights: None,
            axis: options.axis,
            keepdims: options.keepdims,
        };
        let is_valid = crate::greater_equal(&request.q, 0)? & crate::less_equal(&request.q, 1)?;
        if !crate::all(is_valid, ())?.truth()? {
            return Err(Error::value(range));
        }
        if let Some(weights) = options.weights {
            if request.method != "inverted_cdf" {
                return Err(Error::value(format!(
                    "Only method 'inverted_cdf' supports weights. Got: {}.",
                    request.method
                )));
            }
            let axes = request.axis.list();
            let axes = axes.map(|axes| distinct_axes(axes, a.ndim(), Some("axis")));
            let weights = fitting_weights(weights, a, axes.transpose()?.as_deref())?;
            if crate::less(&weights, 0)?.any_true()? {
                return Err(Error::value("Weights must be non-negative."));
            }
            request.weights = Some(weights);
        }
        if request.q.ndim() > 2 {
            return Err(Error::value("q must be a scalar or 1d"));
        }
        Ok(request)
    }

    /// Calls the function that calculates the quantiles along one axis.
    pub fn reduce(
        &self,
        a: &ArrayView<'_>,
        function: impl FnOnce(
            &ArrayView<'_>,
            Option<&ArrayView<'_>>,
            usize,
            &Request,
        ) -> engine::Result<Array>,
    ) -> engine::Result<Array> {
        let weights = self.weights.as_ref().map(|weights| weights.view());
        along_one_axis(a, &self.axis, self.keepdims, weights, |a, weights, axis| {
            function(a, weights, axis, self)
        })
    }
}

/// `_quantile`
pub(crate) fn quantiles_along(
    a: &ArrayView<'_>,
    weights: Option<&ArrayView<'_>>,
    axis: usize,
    request: &Request,
) -> engine::Result<Array> {
    if let Some(weights) = weights {
        return weighted_quantiles(a, weights, axis, &request.q);
    }
    let n = a.shape()[axis];
    let method = Method::find(&request.method)?;
    let index = method.virtual_index(n, &request.q)?;
    if index.dtype().kind().is_integer() && (method.is_discrete() || method == Method::Linear) {
        let sorted = partitioned(a, axis, &index.to_vec()?)?;
        let last = last_elements(&sorted)?;
        return finish(take_first(&sorted, &index)?, last);
    }
    let previous = crate::floor(&index)?;
    let next = crate::add(&previous, 1)?;
    // The largest element is the last one, and the smallest one the first.
    let is_above = crate::greater_equal(&index, n as i64 - 1)?;
    let is_below = crate::less(&index, 0)?;
    let inside = |i: Array| {
        let i = crate::where_(&is_below, 0, crate::where_(&is_above, -1, i)?)?;
        i.astype(crate::int64)
    };
    let (previous, next) = (inside(previous)?, inside(next)?);
    let mut places: Vec<i64> = vec![0];
    places.extend(previous.to_vec::<i64>()?);
    places.extend(next.to_vec::<i64>()?);
    let sorted = partitioned(a, axis, &places)?;
    let last = last_elements(&sorted)?;
    let gamma = method.gamma(&index, crate::subtract(&index, &previous)?)?;
    let (previous, next) = (take_first(&sorted, &previous)?, take_first(&sorted, &next)?);
    let result = match request.q_is_number {
        true => lerp(
            &previous,
            &next,
            gamma.astype(crate::float64)?.item::<f64>()?,
        )?,
        false => {
            let mut shape = index.shape().to_vec();
            shape.resize(previous.ndim(), 1);
            lerp(&previous, &next, gamma.reshape(shape)?)?
        }
    };
    finish(result, last)
}

/// A copy with the axis in front, in which the elements at these places are where they are in the
/// sorted array, and so is the last one, which is NaN if there is any.
fn partitioned(
    a: &ArrayView<'_>,
    axis: usize,
    places: &[i64],
) -> engine::Result<ArrayView<'static>> {
    let mut places = places.to_vec();
    places.push(-1);
    places.sort_unstable();
    places.dedup();
    let mut sorted = a.duplicate()?;
    calls::partition(
        &mut *sorted.elements_mut()?,
        &crate::array(places),
        axis as isize,
    )?;
    Ok(crate::moveaxis(sorted, axis, 0)?)
}

/// `a[index]`
fn take_first(a: &ArrayView<'_>, index: &Array) -> engine::Result<Array> {
    calls::take(a, index, Some(0), ClipMode::Raise.engine())
}

/// The last elements, if they could be NaN.
fn last_elements<'a>(sorted: &ArrayView<'a>) -> engine::Result<Option<ArrayView<'a>>> {
    let last = supports_nan(sorted).then(|| sorted.get(-1));
    Ok(last.transpose()?)
}

fn finish(result: Array, last: Option<ArrayView<'_>>) -> engine::Result<Array> {
    match last {
        Some(last) => replace_if_nan(result, &last),
        None => Ok(result),
    }
}

/// `a + (b - a) * t`, calculated from the nearer end, which makes it exact at both ends (`_lerp`).
fn lerp(a: &Array, b: &Array, t: impl ArrayLike) -> Result<Array> {
    let difference = crate::subtract(b, a)?;
    let mut result = crate::add(a, crate::multiply(&difference, &t)?)?;
    let is_nearer_to_b = crate::greater_equal(&t, 0.5)?;
    if is_nearer_to_b.any_true()? {
        let distance = crate::multiply(&difference, crate::subtract(1, &t)?)?;
        let options = Call::new()
            .where_(is_nearer_to_b)
            .casting(crate::Casting::Unsafe);
        ufunc::SUBTRACT.call_into((b, distance), &mut result, options)?;
    }
    Ok(result)
}

/// How to find the place of a quantile among the sorted elements, and what to do if it is between
/// two of them.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Method {
    InvertedCdf,
    AveragedInvertedCdf,
    ClosestObservation,
    InterpolatedInvertedCdf,
    Hazen,
    Weibull,
    Linear,
    MedianUnbiased,
    NormalUnbiased,
    Lower,
    Higher,
    Midpoint,
    Nearest,
}

impl Method {
    const NAMES: [(&'static str, Method); 13] = [
        ("inverted_cdf", Method::InvertedCdf),
        ("averaged_inverted_cdf", Method::AveragedInvertedCdf),
        ("closest_observation", Method::ClosestObservation),
        ("interpolated_inverted_cdf", Method::InterpolatedInvertedCdf),
        ("hazen", Method::Hazen),
        ("weibull", Method::Weibull),
        ("linear", Method::Linear),
        ("median_unbiased", Method::MedianUnbiased),
        ("normal_unbiased", Method::NormalUnbiased),
        ("lower", Method::Lower),
        ("higher", Method::Higher),
        ("midpoint", Method::Midpoint),
        ("nearest", Method::Nearest),
    ];

    fn find(name: &str) -> engine::Result<Method> {
        match Method::NAMES.iter().find(|(known, _)| *known == name) {
            Some((_, method)) => Ok(*method),
            None => {
                let names = Method::NAMES.map(|(name, _)| name);
                Err(Error::value(format!(
                    "'{name}' is not a valid method. Use one of: dict_keys({})",
                    format!("{names:?}").replace('"', "'")
                )))
            }
        }
    }

    /// Whether the result is always one of the elements. The index is an integer then.
    fn is_discrete(self) -> bool {
        matches!(
            self,
            Method::InvertedCdf
                | Method::ClosestObservation
                | Method::Lower
                | Method::Higher
                | Method::Nearest
        )
    }

    /// Where the quantiles are among the `n` sorted elements, counted from 0. It is between two
    /// of them if it is no integer.
    fn virtual_index(self, n: usize, q: &Array) -> Result<Array> {
        let n = n as i64;
        let scaled = || crate::multiply(n - 1, q);
        match self {
            Method::InvertedCdf => {
                nearest_index(crate::multiply(n, q)? - 1, |gamma, _| gamma.equal(0))
            }
            Method::AveragedInvertedCdf => Ok(crate::multiply(n, q)? - 1),
            Method::ClosestObservation => {
                nearest_index(crate::multiply(n, q)? - 1 - 0.5, |gamma, previous| {
                    gamma.equal(0) & (previous % 2).equal(1)
                })
            }
            Method::InterpolatedInvertedCdf => index_between(n, q, 0, 0),
            Method::Hazen => index_between(n, q, 0.5, 0.0),
            Method::Weibull => index_between(n, q, 0, 1),
            Method::MedianUnbiased => index_between(n, q, 1.0 / 3.0, 1.0 - 1.0 / 3.0 - 1.0 / 3.0),
            Method::NormalUnbiased => index_between(n, q, 0.375, 0.25),
            Method::Linear => scaled(),
            Method::Lower => crate::floor(scaled()?)?.astype(crate::int64),
            Method::Higher => crate::ceil(scaled()?)?.astype(crate::int64),
            Method::Nearest => crate::rint(scaled()?)?.astype(crate::int64),
            Method::Midpoint => Ok((crate::floor(scaled()?)? + crate::ceil(scaled()?)?) * 0.5),
        }
    }

    /// How far the result is on the way from one element to the next. `distance` is that from
    /// the index before the virtual one.
    #[allow(clippy::modulo_one)] // of numbers with a fraction
    fn gamma(self, virtual_index: &Array, distance: Array) -> Result<Array> {
        let gamma = match self {
            Method::AveragedInvertedCdf => crate::where_(distance.equal(0), 0.5, 1.0)?,
            Method::Midpoint => crate::where_((virtual_index % 1).equal(0), 0.0, 0.5)?,
            _ => distance,
        };
        gamma.astype(virtual_index.dtype())
    }
}

/// `n * q + (alpha + q * (1 - alpha - beta)) - 1`, where `rest` is what `q` is multiplied by
/// (`_compute_virtual_index`).
fn index_between(n: i64, q: &Array, alpha: impl ArrayLike, rest: impl ArrayLike) -> Result<Array> {
    let correction = crate::add(alpha, crate::multiply(q, rest)?)?;
    Ok(crate::multiply(n, q)? + correction - 1)
}

/// The next integer index, or the one before if the function says so
/// (`_discrete_interpolation_to_boundaries`).
fn nearest_index(index: Array, is_previous: impl Fn(&Array, &Array) -> Array) -> Result<Array> {
    let previous = crate::floor(&index)?;
    let gamma = &index - &previous;
    let result = crate::where_(is_previous(&gamma, &previous), &previous, &previous + 1)?;
    crate::maximum(result.astype(crate::int64)?, 0)
}

/// The method `"inverted_cdf"` with weights: the first element at which the sum of the weights so
/// far reaches the fraction `q` of the whole.
fn weighted_quantiles(
    a: &ArrayView<'_>,
    weights: &ArrayView<'_>,
    axis: usize,
    q: &Array,
) -> engine::Result<Array> {
    let a = crate::moveaxis(a, axis, 0)?;
    let weights = crate::moveaxis(weights, axis, 0)?;
    let order = crate::argsort(&a, 0)?;
    let sorted = crate::take_along_axis(&a, &order, 0)?;
    let weights = match weights.shape() == sorted.shape() {
        true => crate::take_along_axis(&weights, &order, 0)?,
        false => crate::take(weights.ravel()?, &order, ())?,
    };
    let mut cdf = crate::cumsum(
        weights,
        crate::Accumulate::new().axis(0).dtype(crate::float64),
    )?;
    let total = cdf.get(-1)?.into_owned();
    cdf = crate::divide(cdf, total)?;
    if crate::isnan(cdf.get(-1)?)?.any_true()? {
        return Err(Error::value("Weights included NaN, inf or were all zero."));
    }
    // Otherwise a number that cannot be represented exactly could be on the other side.
    if q.dtype().kind() == Kind::Float {
        cdf = cdf.astype(q.dtype())?;
    }
    // The first element whose weight is not 0 is the quantile for `q = 0`.
    if crate::equal(cdf.get(0)?, 0)?.any_true()? {
        cdf = crate::where_(cdf.equal(0), -1, cdf)?;
    }

    let n = sorted.shape()[0];
    let columns = sorted.reshape((n, sorted.size() / n))?;
    let mut found = Vec::new();
    for (values, cdf) in columns
        .t()
        .rows()?
        .zip(cdf.reshape(columns.shape())?.t().rows()?)
    {
        let index = calls::searchsorted(&cdf, q, SearchSide::Left, None)?;
        // For `q = 1` it can be behind the last one.
        let index = crate::minimum(index, n as i64 - 1)?;
        found.push(take_first(&values, &index)?);
    }
    let shape = [q.shape(), &sorted.shape()[1..]].concat();
    let result = match found.is_empty() {
        true => crate::zeros(shape, sorted.dtype())?,
        false => crate::stack(found, -1)?.reshape(shape)?.into_owned(),
    };
    finish(result, last_elements(&sorted)?)
}

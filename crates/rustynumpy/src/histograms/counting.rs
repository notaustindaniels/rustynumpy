//! How many elements are in each bin.

use super::bins::{
    BinRange, Limits, Uniform, distance, edges, integer, is_increasing, outer_edges,
};
use crate::args::{AxisValues, ForAxes, Number, Single, options::options};
use crate::error::Result;
use crate::warnings::{WarningKind, warn};
use crate::{Array, ArrayLike, ArrayView, Arrays, Kind, Side, calls, float64, intp, ufunc};
use rustynumpy_core as engine;
use rustynumpy_core::Error;

options! {
    /// Options of [`np::histogram`](crate::histogram), [`np::histogram2d`](crate::histogram2d) and
    /// [`np::histogramdd`](crate::histogramdd). The bins can also be given directly.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::Histogram;
    /// let x = np::array([0.5, 1.0, 1.5, 4.0, 5.0]);
    /// let (counts, edges) = np::histogram(&x, 3)?; // the number of bins
    /// assert_eq!((counts, edges), (np::array([3, 0, 2]), np::array([0.5, 2.0, 3.5, 5.0])));
    /// let (counts, _) = np::histogram(&x, [0, 1, 5])?; // their edges
    /// assert_eq!(counts, [1, 4]);
    /// let (counts, _) = np::histogram(&x, "auto")?; // the rule that finds the number
    /// assert_eq!(counts, [3, 0, 0, 2]);
    /// let (counts, _) = np::histogram(&x, Histogram::new().bins(2).range((0, 4)))?;
    /// assert_eq!(counts, [3, 1]);
    /// # Ok::<(), np::Error>(())
    /// ```
    Histogram from per_axis(bins) {
        /// `bins=`: the number of bins, which is 10 by default, or their edges, or the name of a
        /// rule that finds their number: `"auto"`, `"doane"`, `"fd"`, `"rice"`, `"scott"`,
        /// `"sqrt"`, `"stone"` or `"sturges"`.
        ///
        /// With several axes, this is for all of them, or a tuple with an entry for each. There
        /// are no rules then.
        bins: per_axis;
        /// `range=`: the lower and the upper limit, or both for each axis. Elements outside are
        /// not counted. By default, the limits are the smallest and the largest element.
        range: some_into(BinRange);
        /// `density=`: whether to divide by the number of elements and the width of the bins, so
        /// that the integral is 1.
        density: flag;
        /// `weights=`: how much each element counts.
        weights: array;
    }
}

/// `np.histogram(a, bins, range, density, weights)`: how many elements are in each bin, and the edges of
/// the bins. There is one more edge than bins.
///
/// ```
/// # use rustynumpy as np;
/// let (counts, edges) = np::histogram([1, 2, 1, 4, 0], [0, 1, 2, 3, 4])?;
/// assert_eq!(counts, [1, 2, 1, 1]);
///
/// let density = np::Histogram::new().bins(4).density(true);
/// let (density, edges) = np::histogram([1, 2, 1, 4, 0], density)?;
/// let area = (density * np::diff(&edges, ())?).sum(())?;
/// assert_eq!(area, 1.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Each bin contains its lower edge, but only the last one contains its upper edge.
///
/// Options: [`Histogram`].
///
/// # Errors
/// If the bins are not valid, a limit is not finite, or the weights have another shape.
#[track_caller]
pub fn histogram(a: impl ArrayLike, options: impl Into<Histogram>) -> Result<(Array, Array)> {
    let options = options.into();
    let (a, weights) = flat(&a.asarray(), options.weights.as_deref())?;
    let (edges, uniform) = edges(&a, options.bins, options.range, weights.is_some())?;
    let is_simple = |weights: &ArrayView<'_>| {
        let kind = weights.dtype().kind();
        kind == Kind::Bool || kind.is_number()
    };
    let counts = match uniform {
        Some(uniform) if weights.as_ref().is_none_or(is_simple) => {
            uniform_counts(&a, weights.as_ref(), &edges, &uniform)?
        }
        _ => cumulative_counts(&a, weights.as_ref(), &edges)?,
    };
    if options.density {
        let widths = crate::diff(&edges, ())?.astype(float64)?;
        let density = crate::divide(crate::divide(&counts, widths)?, counts.sum(())?)?;
        return Ok((density, edges));
    }
    Ok((counts, edges))
}

/// `np.histogram_bin_edges(a, bins, range)`: the edges of the bins that
/// [`np::histogram`](histogram) uses.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([0, 0, 0, 1, 2, 3, 3, 4, 5]);
/// assert_eq!(np::histogram_bin_edges(&a, 4)?, [0.0, 1.25, 2.5, 3.75, 5.0]);
/// assert_eq!(np::histogram_bin_edges(&a, "auto")?, [0, 1, 2, 3, 4, 5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Options: `bins` and `range` of [`Histogram`].
///
/// # Errors
/// If the bins are not valid, or a limit is not finite.
#[track_caller]
pub fn histogram_bin_edges(a: impl ArrayLike, options: impl Into<Histogram>) -> Result<Array> {
    let options = options.into();
    let (a, weights) = flat(&a.asarray(), options.weights.as_deref())?;
    Ok(edges(&a, options.bins, options.range, weights.is_some())?.0)
}

type Flat<'a> = (ArrayView<'a>, Option<ArrayView<'a>>);

/// Both with one dimension (`_ravel_and_check_weights`).
fn flat<'a>(a: &ArrayView<'a>, weights: Option<&ArrayView<'a>>) -> engine::Result<Flat<'a>> {
    let mut a = a.clone();
    if a.dtype().kind() == Kind::Bool {
        warn(
            WarningKind::Runtime,
            "Converting input from bool to <class 'numpy.uint8'> for compatibility.",
        );
        a = a.astype(crate::uint8)?.into();
    }
    if weights.is_some_and(|weights| weights.shape() != a.shape()) {
        return Err(Error::value("weights should have the same shape as a."));
    }
    let weights = weights.map(ArrayView::ravel).transpose()?;
    Ok((a.ravel()?, weights))
}

/// Calculates the number of the bin for each element.
pub(super) fn uniform_counts(
    a: &ArrayView<'_>,
    weights: Option<&ArrayView<'_>>,
    edges: &Array,
    bins: &Uniform,
) -> engine::Result<Array> {
    /// Fewer elements at a time than fit into the cache.
    const BLOCK: usize = 65536;
    let dtype = weights.map_or(intp, ArrayView::dtype);
    let mut counts = crate::zeros(bins.count, &dtype)?;
    let width = distance(&bins.last, &bins.first)?;
    for start in (0..a.size()).step_by(BLOCK) {
        let block = start..start + BLOCK;
        let mut a = a.get(block.clone())?;
        let mut weights = weights.map(|weights| weights.get(block)).transpose()?;
        let inside = crate::greater_equal(&a, &bins.first)? & crate::less_equal(&a, &bins.last)?;
        if !crate::all(&inside, ())?.truth()? {
            a = a.get(&inside)?;
            weights = weights.map(|weights| weights.get(&inside)).transpose()?;
        }
        if a.dtype() != edges.dtype() {
            a = a.astype(edges.dtype())?.into();
        }
        let index = bin_of(&a, edges, bins, &width)?;
        let count =
            |weights: Option<&ArrayView<'_>>| calls::bincount(&index, weights, bins.count as isize);
        match &weights {
            Some(weights) if dtype.kind() == Kind::Complex => {
                *counts.real_mut()? += count(Some(&weights.real()?))?;
                *counts.imag_mut()? += count(Some(&weights.imag()?))?;
            }
            weights => {
                counts = crate::add(counts, count(weights.as_ref())?.astype(&dtype)?)?;
            }
        }
    }
    Ok(counts)
}

/// The bins of elements that are between the first and the last edge.
fn bin_of(
    a: &ArrayView<'_>,
    edges: &Array,
    bins: &Uniform,
    width: &Array,
) -> engine::Result<Array> {
    let last = bins.count - 1;
    let place = crate::divide(distance(a, &bins.first)?, width)?;
    let index = crate::multiply(place, bins.count)?.astype(intp)?;
    // The last edge belongs to the last bin.
    let mut index = crate::minimum(index, last)?;
    // Rounding errors can lead to the bin next to the right one.
    let is_below = crate::less(a, edges.get(&index)?)?;
    index = crate::subtract(index, is_below)?;
    let is_above =
        crate::greater_equal(a, edges.get(&index + 1)?)? & crate::not_equal(&index, last)?;
    Ok(crate::add(index, is_above)?)
}

/// Finds the edges among the sorted elements.
fn cumulative_counts(
    a: &ArrayView<'_>,
    weights: Option<&ArrayView<'_>>,
    edges: &Array,
) -> engine::Result<Array> {
    // Only the last edge belongs to the bin before it.
    let places = |sorted: &ArrayView<'_>| {
        let inner = crate::searchsorted(sorted, edges.get(..-1)?, Side::Left)?;
        let last = crate::searchsorted(sorted, edges.get(-1..)?, Side::Right)?;
        crate::concatenate((inner, last), 0)
    };
    let below = match weights {
        None => places(&crate::sort(a, ())?.view())?,
        Some(weights) => {
            let order = crate::argsort(a, ())?;
            let sums = crate::cumsum(weights.get(&order)?, ())?;
            let sums = crate::concatenate((crate::zeros(1, weights.dtype())?, sums), 0)?;
            let mut below = crate::zeros(edges.shape(), weights.dtype())?;
            ufunc::ADD.update(&mut below, sums.get(places(&a.get(&order)?)?)?, ())?;
            below
        }
    };
    Ok(crate::diff(below, ())?)
}

/// What [`np::histogram2d`](histogram2d) returns.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Histogram2dResult {
    /// `H`: the numbers of points. The bins of `x` are the rows, and those of `y` the columns.
    pub h: Array,
    /// The edges of the bins of `x`.
    pub xedges: Array,
    /// The edges of the bins of `y`.
    pub yedges: Array,
}

/// `np.histogram2d(x, y, bins, range, density, weights)`: how many points are in each cell of a grid.
///
/// ```
/// # use rustynumpy as np;
/// use np::Histogram;
/// let (x, y) = (np::array([0.5, 1.5, 1.6]), np::array([10.0, 30.0, 31.0]));
/// let counts = np::histogram2d(&x, &y, Histogram::new().bins(2).range([[0, 2], [0, 40]]))?;
/// assert_eq!(counts.h, [[1.0, 0.0], [0.0, 2.0]]);
/// assert_eq!(counts.yedges, [0.0, 20.0, 40.0]);
///
/// // 3 bins for `x`, and edges for `y`.
/// let counts = np::histogram2d(&x, &y, (3, [0, 10, 40]))?;
/// assert_eq!(counts.h, [[0.0, 1.0], [0.0, 0.0], [0.0, 2.0]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Two integers in a list are the numbers of bins for each axis; more are the edges for both.
///
/// Options: [`Histogram`].
///
/// # Errors
/// If the lengths of `x` and `y` differ, the bins are not valid, or a limit is not finite.
#[track_caller]
pub fn histogram2d(
    x: impl ArrayLike,
    y: impl ArrayLike,
    options: impl Into<Histogram>,
) -> Result<Histogram2dResult> {
    let (x, y, mut options) = (x.asarray(), y.asarray(), options.into());
    if x.shape().first() != y.shape().first() {
        return Err(Error::value("x and y must have the same length."))?;
    }
    if let Some(AxisValues(ForAxes::All(Single::Array(edges)))) = options.bins.clone()
        && edges.ndim() > 0
        && !matches!(edges.shape()[0], 1 | 2)
    {
        options = options.bins((&edges, &edges));
    }
    let (h, edges) = histogramdd(crate::stack([x, y], -1)?, options)?;
    let [xedges, yedges] = edges.unpack()?;
    Ok(Histogram2dResult { h, xedges, yedges })
}

/// `np.histogramdd(sample, bins, range, density, weights)`: how many points are in each cell of a grid
/// with any number of axes, and the edges along each axis. Each row of `sample` is a point.
///
/// ```
/// # use rustynumpy as np;
/// let points = np::array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.9, 0.1, 0.8]]);
/// let (counts, edges) = np::histogramdd(&points, 2)?;
/// assert_eq!(counts, [[[1.0, 0.0], [0.0, 0.0]], [[0.0, 1.0], [0.0, 1.0]]]);
/// assert_eq!(edges[0], [0.0, 0.5, 1.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// If there is an array for each coordinate, as in `np.histogramdd([x, y, z])`, use
/// `np::stack([&x, &y, &z], 1)?`.
///
/// Options: [`Histogram`].
///
/// # Errors
/// If there are more than two dimensions, the bins are not valid, or a limit is not finite.
#[track_caller]
pub fn histogramdd(
    sample: impl ArrayLike,
    options: impl Into<Histogram>,
) -> Result<(Array, Arrays)> {
    let (mut sample, options) = (sample.asarray(), options.into());
    if sample.ndim() < 2 {
        sample = crate::atleast_2d(sample).t();
    }
    let [_, ndim] = sample.dims()?;
    let bins = match options.bins.map(|AxisValues(bins)| bins) {
        None => vec![Single::Number(Number::Int(10)); ndim],
        Some(ForAxes::All(bins)) if bins.asarray().ndim() == 0 => vec![bins; ndim],
        Some(ForAxes::All(bins)) => {
            let parts = bins.asarray();
            parts
                .rows()?
                .map(|part| Single::Array(part.into_owned()))
                .collect()
        }
        Some(ForAxes::Each(bins)) => bins,
    };
    if bins.len() != ndim {
        return Err(Error::value(
            "The dimension of bins must be equal to the dimension of the sample x.",
        ))?;
    }
    let mut ranges = match options.range {
        Some(range) => range.for_axes(ndim)?.into_iter().map(Some).collect(),
        None => vec![None; ndim],
    };

    let mut edges = Vec::with_capacity(ndim);
    let mut places = Vec::with_capacity(ndim);
    for (axis, bins) in bins.iter().enumerate() {
        let coordinate = sample.get((.., axis))?;
        let axis_edges = edges_along(axis, &coordinate, &bins.asarray(), ranges[axis].take())?;
        // The last edge belongs to the last bin.
        let is_last = crate::equal(&coordinate, axis_edges.get(-1)?)?;
        let place = crate::searchsorted(&axis_edges, &coordinate, Side::Right)?;
        places.push(crate::subtract(place, is_last)?);
        edges.push(axis_edges);
    }
    // With a bin at each end for the elements outside.
    let shape: Vec<usize> = edges.iter().map(|edges| edges.size() + 1).collect();
    let cells = crate::ravel_multi_index(&places, &shape, ())?;
    let size = shape.iter().product::<usize>();
    let weights = options.weights.as_deref();
    let counts = calls::bincount(&cells, weights, size as isize)?.astype(float64)?;
    let inside = vec![crate::Item::from(1..-1); ndim];
    let mut counts = counts.reshape(&shape)?.get(inside)?.into_owned();
    if options.density {
        let sum = counts.sum(())?;
        for (axis, edges) in edges.iter().enumerate() {
            let mut shape = vec![1; ndim];
            shape[axis] = -1;
            counts = crate::divide(counts, crate::diff(edges, ())?.reshape(shape)?)?;
        }
        counts = crate::divide(counts, sum)?;
    }
    Ok((counts, Arrays(edges)))
}

/// The edges for one of several axes.
fn edges_along(
    axis: usize,
    a: &ArrayView<'_>,
    bins: &ArrayView<'_>,
    range: Option<Limits>,
) -> engine::Result<Array> {
    let not_an_integer =
        || Error::type_(format!("`bins[{axis}]` must be an integer, when a scalar"));
    match bins.ndim() {
        0 if bins.dtype().kind() == Kind::Str => Err(not_an_integer()),
        0 if crate::less(bins, 1)?.truth()? => Err(Error::value(format!(
            "`bins[{axis}]` must be positive, when an integer"
        ))),
        0 => {
            let (first, last) = outer_edges(a, range)?;
            let count = integer(bins).ok_or_else(not_an_integer)?;
            Ok(crate::linspace(first, last, count.saturating_add(1))?)
        }
        1 if is_increasing(bins)? => Ok(bins.to_owned()),
        1 => Err(Error::value(format!(
            "`bins[{axis}]` must be monotonically increasing, when an array"
        ))),
        _ => Err(Error::value(format!(
            "`bins[{axis}]` must be a scalar or 1d array"
        ))),
    }
}

options! {
    /// Options of [`np::bincount`](crate::bincount). The weights can also be given directly.
    Bincount from array(weights) {
        /// `weights=`: how much each element counts.
        weights: array;
        /// `minlength=`: the smallest length of the result.
        minlength: integer;
    }
}

/// `np.bincount(x, weights, minlength)`: how often each of the numbers 0, 1, 2, ... occurs.
///
/// ```
/// # use rustynumpy as np;
/// use np::Bincount;
/// assert_eq!(np::bincount([1, 1, 3], ())?, [0, 2, 0, 1]);
/// assert_eq!(np::bincount([1, 1, 3], [0.5, 0.25, 2.0])?, [0.0, 0.75, 0.0, 2.0]);
/// assert_eq!(np::bincount([1, 1, 3], Bincount::new().minlength(6))?, [0, 2, 0, 1, 0, 0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// With weights, this adds up those of each group. They are converted to `np::float64`.
///
/// # Errors
/// If these are no integers, or there is a negative one, there is not exactly one dimension, or
/// the number of weights is wrong.
#[track_caller]
pub fn bincount(x: impl ArrayLike, options: impl Into<Bincount>) -> Result<Array> {
    let options = options.into();
    let weights = options.weights.as_deref();
    Ok(calls::bincount(&x.asarray(), weights, options.minlength)?)
}

options! {
    /// Options of [`np::digitize`](crate::digitize). `right` can also be given directly.
    Digitize from value(right: bool) {
        /// `right=`: whether each bin contains its upper edge, not the lower one.
        right: flag;
    }
}

/// `np.digitize(x, bins, right)`: the number of the bin to which each element belongs. The bins are
/// given by their edges, which have to increase or decrease.
///
/// ```
/// # use rustynumpy as np;
/// let edges = np::array([0.0, 1.0, 2.5, 4.0]);
/// assert_eq!(np::digitize([0.2, 6.4, 1.0, -1.0], &edges, ())?, [1, 4, 2, 0]);
/// assert_eq!(np::digitize([0.2, 6.4, 1.0, -1.0], &edges, true)?, [1, 4, 1, 0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Bin `i` is between `bins[i - 1]` and `bins[i]`. Elements before the first edge are in bin 0,
/// and those behind the last one in bin `bins.size()`.
///
/// # Errors
/// If the edges neither increase nor decrease, or `x` is complex.
#[track_caller]
pub fn digitize(
    x: impl ArrayLike,
    bins: impl ArrayLike,
    options: impl Into<Digitize>,
) -> Result<Array> {
    let (x, bins) = (x.asarray(), bins.asarray());
    if x.dtype().kind() == Kind::Complex {
        return Err(Error::type_("x may not be complex"))?;
    }
    let side = match options.into().right {
        true => Side::Left,
        false => Side::Right,
    };
    match calls::monotonicity(&bins)? {
        0 => Err(Error::value(
            "bins must be monotonically increasing or decreasing",
        ))?,
        -1 => {
            let reversed = bins.get(crate::Slice::from(..).step(-1))?;
            crate::subtract(bins.size(), crate::searchsorted(reversed, x, side)?)
        }
        _ => crate::searchsorted(bins, x, side),
    }
}

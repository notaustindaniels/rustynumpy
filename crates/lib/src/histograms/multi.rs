//! Histograms of points with several coordinates: `histogramdd` (`lib/_histograms_impl.py`) and
//! `histogram2d` (`lib/_twodim_base_impl.py`).

use rustynumpy_core::args::Casting;
use rustynumpy_core::array::{AstypeOpts, atleast_2d};
use rustynumpy_core::create::asarray;
use rustynumpy_core::index::funcs::ravel_multi_index;
use rustynumpy_core::raw::{BincountOpts, bincount_with};
use rustynumpy_core::sorting::{SearchSide, SearchsortedOpts};
use rustynumpy_core::ufunc::UFuncOpts;
use rustynumpy_core::umath::{self, ufuncs};
use rustynumpy_core::{DType, NdArray, Result, bail, s};

use super::edges::{bin_count, even_edges, outer_edges};
use super::{BinEstimator, BinRange, Bins};
use crate::statistics::scalars::{any, neighbour_differences, slice};

/// The points of [`histogramdd`].
#[derive(Clone, Debug)]
pub enum Sample {
    /// An array whose rows are points. One without a second axis has points with one coordinate.
    Array(NdArray),
    /// One array of coordinates for each dimension.
    Coordinates(Vec<NdArray>),
}

impl From<NdArray> for Sample {
    fn from(a: NdArray) -> Sample {
        Sample::Array(a)
    }
}
impl From<&NdArray> for Sample {
    fn from(a: &NdArray) -> Sample {
        Sample::Array(a.clone())
    }
}
impl From<Vec<NdArray>> for Sample {
    fn from(coordinates: Vec<NdArray>) -> Sample {
        Sample::Coordinates(coordinates)
    }
}
impl From<&[NdArray]> for Sample {
    fn from(coordinates: &[NdArray]) -> Sample {
        Sample::Coordinates(coordinates.to_vec())
    }
}

/// The bins of a histogram with several dimensions.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Dimensions {
    /// The same bins for each dimension: a number of them, not their edges.
    Same(Bins),
    /// Bins for each dimension.
    Each(Vec<Bins>),
}

macro_rules! dimensions_from_integers {
    ($($t:ty),*) => {$(
        impl From<$t> for Dimensions {
            fn from(n: $t) -> Dimensions {
                Dimensions::Same(n.into())
            }
        }
    )*};
}
dimensions_from_integers!(i32, i64, isize, usize);

/// NumPy knows estimators for one dimension only, so that this leads to an error.
impl From<BinEstimator> for Dimensions {
    fn from(method: BinEstimator) -> Dimensions {
        Dimensions::Same(method.into())
    }
}
/// The entries along the first axis belong to the dimensions, for example numbers of bins.
/// [`histogram2d`] takes an array for the edges in both dimensions, unless it has one or two
/// entries.
impl From<NdArray> for Dimensions {
    fn from(bins: NdArray) -> Dimensions {
        Dimensions::Same(bins.into())
    }
}
impl From<&NdArray> for Dimensions {
    fn from(bins: &NdArray) -> Dimensions {
        bins.clone().into()
    }
}
impl<B: Into<Bins>> From<Vec<B>> for Dimensions {
    fn from(bins: Vec<B>) -> Dimensions {
        Dimensions::Each(bins.into_iter().map(B::into).collect())
    }
}
impl<B: Into<Bins>, const N: usize> From<[B; N]> for Dimensions {
    fn from(bins: [B; N]) -> Dimensions {
        Dimensions::Each(bins.into_iter().map(B::into).collect())
    }
}

impl Dimensions {
    /// The bins for each dimension, if they are a sequence.
    fn each(&self) -> Result<Option<Vec<Bins>>> {
        match self {
            Dimensions::Each(bins) => Ok(Some(bins.clone())),
            Dimensions::Same(Bins::Edges(bins)) if bins.ndim() > 0 => {
                let entry = |i| Ok(Bins::Edges(bins.i(i as isize)?));
                (0..bins.shape()[0]).map(entry).collect::<Result<_>>().map(Some)
            }
            Dimensions::Same(_) => Ok(None),
        }
    }
}

/// Options of [`histogramdd_with`].
#[derive(Clone, Debug, Default)]
pub struct HistogramddOpts {
    /// Lowest and highest value for each dimension; `None` stands for those of the data.
    pub range: Option<Vec<Option<BinRange>>>,
    /// Return the probability density, whose integral is 1.
    pub density: bool,
    /// How much each point counts: real numbers.
    pub weights: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// Options of [`histogram2d_with`].
pub type Histogram2dOpts = HistogramddOpts;

/// How many points are in each cell of a grid, and the edges of the cells for each dimension.
/// Points outside are ignored.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::histograms::histogramdd;
///
/// let points = NdArray::from_shape_vec([3, 2], vec![0.0, 0.0, 1.0, 0.5, 2.0, 2.0])?;
/// let (counts, edges) = histogramdd(&points, 2)?;
/// assert_eq!(counts.to_vec::<f64>()?, [1.0, 0.0, 1.0, 1.0]);
/// assert_eq!(edges[1].to_vec::<f64>()?, [0.0, 1.0, 2.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn histogramdd(
    sample: impl Into<Sample>,
    bins: impl Into<Dimensions>,
) -> Result<(NdArray, Vec<NdArray>)> {
    histogramdd_with(sample, bins, &HistogramddOpts::default())
}

/// `np.histogramdd(sample, bins, range, density, weights)`
pub fn histogramdd_with(
    sample: impl Into<Sample>,
    bins: impl Into<Dimensions>,
    opts: &HistogramddOpts,
) -> Result<(NdArray, Vec<NdArray>)> {
    let HistogramddOpts { range, density, weights, __more: () } = opts;
    let sample = match sample.into() {
        Sample::Array(a) if a.ndim() == 2 => a,
        Sample::Array(a) => atleast_2d(&a).t(),
        Sample::Coordinates(columns) => atleast_2d(&asarray(columns)?).t(),
    };
    if sample.ndim() != 2 {
        bail!(Value, "too many values to unpack (expected 2)");
    }
    let ndim = sample.shape()[1];
    let bins = bins_of_dimensions(&bins.into(), ndim)?;
    if range.as_ref().is_some_and(|range| range.len() != ndim) {
        bail!(Value, "range argument must have one entry per dimension");
    }

    let mut edges = Vec::with_capacity(ndim);
    let mut widths = Vec::with_capacity(ndim);
    for (i, bins) in bins.iter().enumerate() {
        let range = range.as_ref().and_then(|range| range[i].as_ref());
        let of_axis = edges_of_axis(&sample.i(s![.., i as isize])?, i, bins, range)?;
        widths.push(neighbour_differences(&of_axis)?);
        edges.push(of_axis);
    }

    // The cells before the first edges and behind the last ones are counted, too.
    let mut places = Vec::with_capacity(ndim);
    for (i, edges) in edges.iter().enumerate() {
        let coordinates = sample.i(s![.., i as isize])?;
        let right = SearchsortedOpts { side: SearchSide::Right, ..Default::default() };
        let place = edges.searchsorted_with(&coordinates, &right)?;
        // The highest edge belongs to the last bin.
        let opts = UFuncOpts {
            out: [Some(place.clone())].into_iter().collect(),
            mask: Some(coordinates.eq(edges.i(-1)?)?),
            ..Default::default()
        };
        ufuncs::SUBTRACT.call_with(&[(&place).into(), 1.into()], &opts)?;
        places.push(place);
    }
    let shape: Vec<usize> = edges.iter().map(|edges| edges.shape()[0] + 1).collect();
    let cells = ravel_multi_index(places, &shape[..])?;
    // The product has been checked with the indices.
    let minlength = shape.iter().product::<usize>() as isize;
    let counts = bincount_with(
        cells,
        &BincountOpts { weights: weights.clone(), minlength, ..<_>::default() },
    )?;
    let shape: Vec<isize> = shape.iter().map(|&n| n as isize).collect();
    let safe = AstypeOpts { casting: Casting::Safe, ..Default::default() };
    let counts = counts.reshape(shape)?.astype_with(DType::F64, &safe)?;
    let mut counts = counts.index(&vec![slice(1, -1).into(); ndim])?;

    if *density {
        let sum = counts.sum(None)?;
        for (i, widths) in widths.iter().enumerate() {
            let mut shape = vec![1isize; ndim];
            shape[i] = -1;
            counts = umath::divide(counts, widths.reshape(shape)?)?;
        }
        ufuncs::DIVIDE.call_into([(&counts).into(), sum.into()], &counts)?;
    }
    Ok((counts, edges))
}

fn bins_of_dimensions(bins: &Dimensions, ndim: usize) -> Result<Vec<Bins>> {
    let len = match (bins, bins.each()?) {
        (_, Some(bins)) if bins.len() == ndim => return Ok(bins),
        (_, Some(bins)) => bins.len(),
        // A string is a sequence of characters.
        (Dimensions::Same(Bins::Method(method)), None) => method.as_str().len(),
        (Dimensions::Same(bins), None) => return Ok(vec![bins.clone(); ndim]),
        (Dimensions::Each(bins), None) => bins.len(),
    };
    if len != ndim {
        bail!(Value, "The dimension of bins must be equal to the dimension of the sample x.");
    }
    bail!(Type, "'<' not supported between instances of 'str' and 'int'")
}

/// The edges for one dimension. `a` has the coordinates of all points.
fn edges_of_axis(a: &NdArray, i: usize, bins: &Bins, range: Option<&BinRange>) -> Result<NdArray> {
    match bins {
        Bins::Method(_) => bail!(Type, "'<' not supported between instances of 'str' and 'int'"),
        Bins::Edges(edges) if edges.ndim() == 1 => {
            if any(&edges.i(..-1)?.gt(edges.i(1..)?)?)? {
                bail!(Value, "`bins[{i}]` must be monotonically increasing, when an array");
            }
            return Ok(edges.clone());
        }
        Bins::Edges(edges) if edges.ndim() > 1 => {
            bail!(Value, "`bins[{i}]` must be a scalar or 1d array")
        }
        _ => {}
    }
    let is_small = match bins {
        Bins::Edges(n) => any(&n.lt(1)?)?,
        Bins::Count(n) => *n < 1,
        Bins::Method(_) => false,
    };
    if is_small {
        bail!(Value, "`bins[{i}]` must be positive, when an integer");
    }
    let (first, last) = outer_edges(a, range)?;
    let Some(n) = bin_count(bins)? else {
        bail!(Type, "`bins[{i}]` must be an integer, when a scalar");
    };
    even_edges(&first, &last, n, None)
}

/// How many points with the coordinates `x` and `y` are in each cell of a grid, where `x`
/// belongs to the first axis of the result, and the edges for both dimensions.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::histograms::histogram2d;
///
/// let x = NdArray::from_vec(vec![0.0, 1.0, 2.0]);
/// let y = NdArray::from_vec(vec![0.0, 0.5, 2.0]);
/// let (counts, _, y_edges) = histogram2d(&x, &y, [2, 1])?;
/// assert_eq!(counts.to_vec::<f64>()?, [1.0, 2.0]);
/// assert_eq!(y_edges.to_vec::<f64>()?, [0.0, 2.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn histogram2d(
    x: &NdArray,
    y: &NdArray,
    bins: impl Into<Dimensions>,
) -> Result<(NdArray, NdArray, NdArray)> {
    histogram2d_with(x, y, bins, &HistogramddOpts::default())
}

/// `np.histogram2d(x, y, bins, range, density, weights)`
pub fn histogram2d_with(
    x: &NdArray,
    y: &NdArray,
    bins: impl Into<Dimensions>,
    opts: &Histogram2dOpts,
) -> Result<(NdArray, NdArray, NdArray)> {
    if x.ndim() == 0 || y.ndim() == 0 {
        bail!(Type, "len() of unsized object");
    }
    if x.shape()[0] != y.shape()[0] {
        bail!(Value, "x and y must have the same length.");
    }
    let mut bins = bins.into();
    if let Dimensions::Same(Bins::Method(method)) = &bins
        && method.as_str().len() > 2
    {
        // NumPy takes the string for a sequence of edges.
        bins = Dimensions::Each(vec![asarray(method.as_str())?.into(); 2]);
    } else if let Some(each) = bins.each()?
        && !matches!(each.len(), 1 | 2)
    {
        // The edges for both dimensions.
        let edges = match &bins {
            Dimensions::Same(Bins::Edges(edges)) => edges.clone(),
            _ => {
                let entry = |bins: &Bins| match bins {
                    Bins::Count(n) => asarray(*n),
                    Bins::Edges(edges) => Ok(edges.clone()),
                    Bins::Method(method) => asarray(method.as_str()),
                };
                asarray(each.iter().map(entry).collect::<Result<Vec<_>>>()?)?
            }
        };
        bins = Dimensions::Each(vec![edges.into(); 2]);
    }
    let sample = Sample::Coordinates(vec![x.clone(), y.clone()]);
    let (counts, mut edges) = histogramdd_with(sample, bins, opts)?;
    let (y_edges, x_edges) = (edges.pop(), edges.pop());
    Ok((counts, x_edges.expect("two dimensions"), y_edges.expect("two dimensions")))
}

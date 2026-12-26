//! `histogram`, `histogram_bin_edges` and `histogramdd` (`lib/_histograms_impl.py`),
//! `histogram2d` (`lib/_twodim_base_impl.py`).

mod counting;
mod edges;
mod estimators;
mod multi;

use std::str::FromStr;

use rustynumpy_core::create::{ArrayOpts, array_with};
use rustynumpy_core::pytext::repr_str;
use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{DType, Error, NdArray, Operand, Result, TypeNum, bail, umath};

use crate::statistics::scalars::neighbour_differences;

pub use multi::{
    Dimensions, Histogram2dOpts, HistogramddOpts, Sample, histogram2d, histogram2d_with,
    histogramdd, histogramdd_with,
};

/// Lowest and highest value of a histogram. Plain numbers do not influence the dtype of the
/// edges.
pub type BinRange = (Operand, Operand);

/// The bins of a histogram (`bins=`): a number, an estimator or the edges.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Bins {
    /// This many bins of equal width.
    Count(isize),
    /// Bins of equal width, whose number depends on the data.
    Method(BinEstimator),
    /// The edges of the bins in increasing order, one more than there are bins. An array
    /// without dimensions is a number of bins.
    Edges(NdArray),
}

macro_rules! bins_from_integers {
    ($($t:ty),*) => {$(
        impl From<$t> for Bins {
            fn from(n: $t) -> Bins {
                Bins::Count(rustynumpy_core::args::SignedArg::to_isize(n))
            }
        }
    )*};
}
bins_from_integers!(i32, i64, isize, usize);

impl From<BinEstimator> for Bins {
    fn from(method: BinEstimator) -> Bins {
        Bins::Method(method)
    }
}
impl From<NdArray> for Bins {
    fn from(edges: NdArray) -> Bins {
        Bins::Edges(edges)
    }
}
impl From<&NdArray> for Bins {
    fn from(edges: &NdArray) -> Bins {
        Bins::Edges(edges.clone())
    }
}
impl From<&Bins> for Bins {
    fn from(bins: &Bins) -> Bins {
        bins.clone()
    }
}

/// How to find a width of the bins that suits the data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BinEstimator {
    /// `"auto"`: the smaller width of `Sturges` and `Fd`, where the latter is limited by `Sqrt`.
    Auto,
    /// `"doane"`: Doane's formula, which takes the skewness into account.
    Doane,
    /// `"fd"`: the Freedman-Diaconis rule, based on the distance between the quartiles.
    Fd,
    /// `"rice"`: from the number of elements only.
    Rice,
    /// `"scott"`: Scott's rule, based on the standard deviation.
    Scott,
    /// `"sqrt"`: as many bins as the square root of the number of elements.
    Sqrt,
    /// `"stone"`: Stone's rule, which compares the errors of several numbers of bins.
    Stone,
    /// `"sturges"`: Sturges' formula, from the binary logarithm of the number of elements.
    Sturges,
}

impl BinEstimator {
    /// NumPy's name of the estimator.
    pub fn as_str(self) -> &'static str {
        match self {
            BinEstimator::Auto => "auto",
            BinEstimator::Doane => "doane",
            BinEstimator::Fd => "fd",
            BinEstimator::Rice => "rice",
            BinEstimator::Scott => "scott",
            BinEstimator::Sqrt => "sqrt",
            BinEstimator::Stone => "stone",
            BinEstimator::Sturges => "sturges",
        }
    }
}

impl FromStr for BinEstimator {
    type Err = Error;
    fn from_str(name: &str) -> Result<BinEstimator> {
        use BinEstimator::*;
        let all = [Auto, Doane, Fd, Rice, Scott, Sqrt, Stone, Sturges];
        match all.into_iter().find(|method| method.as_str() == name) {
            Some(method) => Ok(method),
            None => {
                let name = repr_str(&name.chars().map(u32::from).collect::<Vec<_>>());
                bail!(Value, "{name} is not a valid estimator for `bins`")
            }
        }
    }
}

/// Options of [`histogram_with`].
#[derive(Clone, Debug, Default)]
pub struct HistogramOpts {
    /// Lowest and highest value; those of the data by default. Elements outside are ignored.
    /// Without effect if the edges are given.
    pub range: Option<BinRange>,
    /// Return the probability density, whose integral over the range is 1.
    pub density: bool,
    /// How much each element counts, in the shape of the data.
    pub weights: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// Options of [`histogram_bin_edges_with`].
#[derive(Clone, Debug, Default)]
pub struct BinEdgesOpts {
    /// Lowest and highest value; those of the data by default.
    pub range: Option<BinRange>,
    /// Weights of the elements: they only have to have the right shape, but estimators do not
    /// accept them.
    pub weights: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// How many elements of `a` are in each of the `bins`, and the edges of these. The last bin
/// includes its upper edge.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::histograms::{BinEstimator, histogram};
///
/// let a = NdArray::from_vec(vec![1.0, 2.0, 2.5, 5.0]);
/// let (counts, edges) = histogram(&a, 2)?;
/// assert_eq!(counts.to_vec::<i64>()?, [3, 1]);
/// assert_eq!(edges.to_vec::<f64>()?, [1.0, 3.0, 5.0]);
/// assert_eq!(histogram(&a, BinEstimator::Auto)?.0.to_vec::<i64>()?, [2, 1, 1]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn histogram(a: &NdArray, bins: impl Into<Bins>) -> Result<(NdArray, NdArray)> {
    histogram_with(a, bins, &HistogramOpts::default())
}

/// `np.histogram(a, bins, range, density, weights)`
pub fn histogram_with(
    a: &NdArray,
    bins: impl Into<Bins>,
    opts: &HistogramOpts,
) -> Result<(NdArray, NdArray)> {
    let HistogramOpts { range, density, weights, __more: () } = opts;
    let (a, weights) = flat_data(a, weights.as_ref())?;
    let edges = edges::bin_edges(&a, &bins.into(), range.as_ref(), weights.is_some())?;
    let counts = counting::count(&a, weights.as_ref(), &edges)?;
    let edges = edges.edges;
    if !density {
        return Ok((counts, edges));
    }
    let widths = neighbour_differences(&edges)?;
    let widths = array_with(widths, &ArrayOpts { dtype: Some(DType::F64), ..Default::default() })?;
    let density = umath::divide(umath::divide(&counts, widths)?, counts.sum(None)?)?;
    Ok((density, edges))
}

/// The edges that [`histogram`] uses, without counting anything.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::histograms::histogram_bin_edges;
///
/// let a = NdArray::from_vec(vec![0, 0, 0, 1, 2, 3, 3, 4, 5]);
/// let edges = histogram_bin_edges(&a, 5)?;
/// assert_eq!(edges.to_vec::<f64>()?, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn histogram_bin_edges(a: &NdArray, bins: impl Into<Bins>) -> Result<NdArray> {
    histogram_bin_edges_with(a, bins, &BinEdgesOpts::default())
}

/// `np.histogram_bin_edges(a, bins, range, weights)`
pub fn histogram_bin_edges_with(
    a: &NdArray,
    bins: impl Into<Bins>,
    opts: &BinEdgesOpts,
) -> Result<NdArray> {
    let BinEdgesOpts { range, weights, __more: () } = opts;
    let (a, weights) = flat_data(a, weights.as_ref())?;
    Ok(edges::bin_edges(&a, &bins.into(), range.as_ref(), weights.is_some())?.edges)
}

/// `_ravel_and_check_weights`: data and weights without their shape.
fn flat_data(a: &NdArray, weights: Option<&NdArray>) -> Result<(NdArray, Option<NdArray>)> {
    let mut a = a.clone();
    if a.dtype().num() == TypeNum::Bool {
        // Booleans cannot be subtracted.
        warn(
            Category::Runtime,
            "Converting input from bool to <class 'numpy.uint8'> for compatibility.",
        )?;
        a = a.astype(DType::U8)?;
    }
    if weights.is_some_and(|w| w.shape() != a.shape()) {
        bail!(Value, "weights should have the same shape as a.");
    }
    Ok((a.ravel()?, weights.map(|w| w.ravel()).transpose()?))
}

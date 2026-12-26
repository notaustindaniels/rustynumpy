//! `nanquantile` and `nanpercentile` (`lib/_nanfunctions_impl.py`).

use rustynumpy_core::array::{moveaxis, ndindex};
use rustynumpy_core::create::{FullOpts, IntoArray, LikeOpts, empty_like_with, full_with, zeros};
use rustynumpy_core::index::Ellipsis;
use rustynumpy_core::reductions::MeanOpts;
use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{Axis, DType, Index, NdArray, Result, TypeNum, umath};

use super::{differs_from_itself, nanmean_with};
use crate::statistics::QuantileOpts;
use crate::statistics::lanes::{self, Lanes};
use crate::statistics::quantile::{Checked, Quantiles, prepare, unchecked};
use crate::statistics::scalars::write_at;

/// The quantiles `q`, numbers from 0 to 1, of the elements of `a` over `axis` that are not NaN.
/// See [`quantile`](crate::statistics::quantile). The result is NaN, with a warning, where all
/// elements are.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::nanfunctions::nanquantile;
///
/// let a = NdArray::from_vec(vec![3.0, f64::NAN, 1.0]);
/// assert_eq!(nanquantile(&a, 0.25, None)?.item::<f64>()?, 1.5);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn nanquantile(a: &NdArray, q: impl IntoArray, axis: impl Into<Axis>) -> Result<NdArray> {
    nanquantile_with(a, q, axis, &QuantileOpts::default())
}

/// `np.nanquantile(a, q, axis, out, overwrite_input, method, keepdims, weights=weights)`
///
/// If all elements of the first lane are NaN, the result has the dtype of `a`, and quantiles of
/// other lanes are converted to it.
pub fn nanquantile_with(
    a: &NdArray,
    q: impl IntoArray,
    axis: impl Into<Axis>,
    opts: &QuantileOpts,
) -> Result<NdArray> {
    let q = Quantiles::fractions(a, q)?;
    ignoring_nan(a, &q, &prepare(a, axis.into(), opts)?)
}

/// The percentiles `q`, numbers from 0 to 100, of the elements of `a` over `axis` that are not
/// NaN: see [`nanquantile`].
pub fn nanpercentile(a: &NdArray, q: impl IntoArray, axis: impl Into<Axis>) -> Result<NdArray> {
    nanpercentile_with(a, q, axis, &QuantileOpts::default())
}

/// `np.nanpercentile(a, q, axis, out, overwrite_input, method, keepdims, weights=weights)`
pub fn nanpercentile_with(
    a: &NdArray,
    q: impl IntoArray,
    axis: impl Into<Axis>,
    opts: &QuantileOpts,
) -> Result<NdArray> {
    let q = Quantiles::percents(a, q)?;
    ignoring_nan(a, &q, &prepare(a, axis.into(), opts)?)
}

/// `_nanquantile_unchecked`
fn ignoring_nan(a: &NdArray, q: &Quantiles, opts: &Checked) -> Result<NdArray> {
    if a.size() == 0 {
        return mean_of_nothing(a, opts.axis.clone(), opts.out, opts.keepdims);
    }
    let weights = opts.weights.clone();
    lanes::reduce(a, weights, &opts.axis, opts.out, opts.keepdims, |lanes| {
        quantiles_of(lanes, q, opts)
    })
}

/// NumPy leaves empty arrays to `nanmean`, which knows no quantiles: their dimensions are
/// missing in the result.
pub(super) fn mean_of_nothing(
    a: &NdArray,
    axis: Axis,
    out: Option<&NdArray>,
    keepdims: bool,
) -> Result<NdArray> {
    nanmean_with(a, axis, &MeanOpts { out: out.cloned(), keepdims, ..Default::default() })
}

/// `_nanquantile_ureduce_func`
fn quantiles_of(lanes: Lanes, q: &Quantiles, opts: &Checked) -> Result<NdArray> {
    let Lanes { a, weights, axis, is_merged, out } = lanes;
    let quantiles = match (axis, weights) {
        (Some(axis), None) if a.ndim() > 1 => {
            let result =
                along_lanes(&a, axis, |lane| Ok(quantiles_of_lane(lane, None, q, opts)?.values))?;
            let n = q.q.ndim() as isize;
            // NumPy calls merged axes -1 here, which is wrong for quantiles in two dimensions:
            // the second one stays where it is and another axis comes first.
            let first = if is_merged { -1 } else { axis as isize };
            let from: Vec<isize> = (first..first + n).collect();
            let values = moveaxis(&result, from, (0..n).collect::<Vec<isize>>())?;
            Quantized { values, kind: Kind::Array }
        }
        (Some(axis), Some(weights)) if a.ndim() > 1 => {
            let a = moveaxis(&a, axis, -1)?;
            // Weights that belong to the axis alone have length 1 along the others. NumPy does
            // not broadcast them, so that any other lane is out of bounds.
            let weights = moveaxis(&weights, axis, -1)?;
            let outer = &a.shape()[..a.ndim() - 1];
            let result = match out {
                Some(out) => out,
                None => {
                    let shape = q.q.shape().iter().chain(outer).copied().collect::<Vec<_>>();
                    empty_like_with(&a, &LikeOpts { shape: Some(shape), ..Default::default() })?
                }
            };
            for lane in ndindex(outer) {
                let lane: Vec<Index> = lane.iter().map(|&i| Index::from(i)).collect();
                let (values, weights) = (a.index(&lane)?, weights.index(&lane)?);
                let quantiles = quantiles_of_lane(&values, Some(&weights), q, opts)?;
                let target: Vec<Index> =
                    std::iter::once(Ellipsis.into()).chain(lane.iter().cloned()).collect();
                quantiles.write(&result, &target)?;
            }
            return Ok(result);
        }
        (_, weights) => {
            let weights = weights.map(|w| w.ravel()).transpose()?;
            quantiles_of_lane(&a.ravel()?, weights.as_ref(), q, opts)?
        }
    };
    if let Some(out) = out {
        quantiles.write(&out, &[Ellipsis.into()])?;
    }
    Ok(quantiles.values)
}

/// The quantiles of a lane, or of all.
struct Quantized {
    values: NdArray,
    kind: Kind,
}

/// What NumPy has here, which makes a difference when it is assigned to an output.
enum Kind {
    /// An array is cast to the dtype, also one without dimensions.
    Array,
    /// A scalar must be a value of the dtype.
    Scalar,
    /// The same goes for one of the objects of the lane.
    Object,
}

impl Quantized {
    /// `out[index] = self`
    fn write(&self, out: &NdArray, index: &[Index]) -> Result<()> {
        match self.kind {
            Kind::Array => out.set_index(index, &self.values),
            Kind::Scalar => write_at(out, index, &self.values),
            Kind::Object => write_at(out, index, &self.values.astype(DType::OBJECT)?),
        }
    }
}

/// `_nanquantile_1d`
fn quantiles_of_lane(
    lane: &NdArray,
    weights: Option<&NdArray>,
    q: &Quantiles,
    opts: &Checked,
) -> Result<Quantized> {
    let present = remove_nan(lane, weights, opts.overwrite_input)?;
    if present.values.size() == 0 {
        let dtype = if q.q.ndim() == 0 { lane.dtype().to_native() } else { lane.dtype().clone() };
        let opts = FullOpts { dtype: Some(dtype), ..Default::default() };
        let values = full_with(q.q.shape(), f64::NAN, &opts)?;
        let kind = if values.ndim() == 0 { Kind::Scalar } else { Kind::Array };
        return Ok(Quantized { values, kind });
    }
    let opts = Checked {
        axis: Axis::None,
        weights: present.weights,
        out: None,
        overwrite_input: present.may_overwrite,
        method: opts.method,
        keepdims: false,
    };
    let values = unchecked(&present.values, q, &opts)?;
    let kind = if values.ndim() > 0 {
        Kind::Array
    } else if lane.dtype().num() == TypeNum::Object {
        Kind::Object
    } else if opts.weights.is_some() {
        // The method with weights fills an array.
        Kind::Array
    } else {
        Kind::Scalar
    };
    Ok(Quantized { values, kind })
}

/// The elements of a lane that are not NaN.
pub(super) struct Present {
    pub values: NdArray,
    pub weights: Option<NdArray>,
    /// Do the values belong to us, or did the caller allow to change the array?
    pub may_overwrite: bool,
}

/// `_remove_nan_1d`: elements from the end replace NaN, so that the order changes. This happens
/// in the memory of the lane if `overwrite_input` allows it.
pub(super) fn remove_nan(
    lane: &NdArray,
    weights: Option<&NdArray>,
    overwrite_input: bool,
) -> Result<Present> {
    let is_nan = if lane.dtype().num() == TypeNum::Object {
        differs_from_itself(lane)?
    } else {
        umath::isnan(lane)?
    };
    let positions = rustynumpy_core::index::funcs::nonzero(&is_nan)?.remove(0);
    let (n, missing) = (lane.size() as isize, positions.size() as isize);
    if missing == n {
        warn(Category::Runtime, "All-NaN slice encountered")?;
        let empty = |a: &NdArray| a.i(..0);
        return Ok(Present {
            values: empty(lane)?,
            weights: weights.map(empty).transpose()?,
            may_overwrite: true,
        });
    }
    if missing == 0 {
        let (values, weights) = (lane.clone(), weights.cloned());
        return Ok(Present { values, weights, may_overwrite: overwrite_input });
    }
    let keep = umath::invert(is_nan.i(n - missing..)?)?;
    let fill = |a: &NdArray| -> Result<NdArray> {
        let a = if overwrite_input { a.clone() } else { a.copy()? };
        let last = a.i(n - missing..)?.i(&keep)?;
        a.set_i(&positions.i(..last.size() as isize)?, &last)?;
        a.i(..n - missing)
    };
    Ok(Present {
        values: fill(lane)?,
        weights: weights.map(fill).transpose()?,
        may_overwrite: true,
    })
}

/// `np.apply_along_axis`: the results of all lanes, with their dimensions in the place of the
/// axis. Their dtype is that of the first one.
pub(super) fn along_lanes(
    a: &NdArray,
    axis: usize,
    mut function: impl FnMut(&NdArray) -> Result<NdArray>,
) -> Result<NdArray> {
    let a = moveaxis(a, axis, -1)?;
    let outer = &a.shape()[..a.ndim() - 1];
    let mut results: Option<NdArray> = None;
    for lane in ndindex(outer) {
        let lane: Vec<Index> =
            lane.iter().map(|&i| Index::from(i)).chain([Ellipsis.into()]).collect();
        let result = function(&a.index(&lane)?)?;
        let results = match &results {
            Some(results) => results,
            None => {
                let shape: Vec<usize> = outer.iter().chain(result.shape()).copied().collect();
                results.insert(zeros(shape, result.dtype())?)
            }
        };
        results.set_index(&lane, &result)?;
    }
    let results = results.expect("there is at least one lane");
    let inner = results.ndim() - outer.len();
    let from: Vec<isize> = (0..inner).map(|i| (outer.len() + i) as isize).collect();
    let to: Vec<isize> = (0..inner).map(|i| (axis + i) as isize).collect();
    moveaxis(&results, from, to)
}

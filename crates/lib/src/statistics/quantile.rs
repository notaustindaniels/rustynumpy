//! `quantile` and `percentile` (`lib/_function_base_impl.py`).

use rustynumpy_core::args::Casting;
use rustynumpy_core::array::{moveaxis, ndindex};
use rustynumpy_core::create::{IntoArray, LikeOpts, asarray, concatenate, empty_like_with};
use rustynumpy_core::index::Ellipsis;
use rustynumpy_core::index::funcs::TakeOpts;
use rustynumpy_core::manip::take_along_axis;
use rustynumpy_core::reductions::CumsumOpts;
use rustynumpy_core::ufunc::UFuncOpts;
use rustynumpy_core::umath::ufuncs;
use rustynumpy_core::{
    Axis, DType, Index, NdArray, Operand, Result, TypeNum, args, bail, s, umath,
};

use super::average::{matching_weights, normalized};
use super::lanes::{self, Lanes};
use super::method::QuantileMethod;
use super::scalars::{
    self, any, copy_where, is_inexact, native, python_operand, unboxed, unsafe_into, write_at,
};

/// Options of [`quantile_with`], [`percentile_with`] and their relatives that ignore NaN.
#[derive(Clone, Debug, Default)]
pub struct QuantileOpts {
    /// Where the result goes.
    pub out: Option<NdArray>,
    /// Use the memory of the array for the calculation, which reorders its elements.
    pub overwrite_input: bool,
    /// What to do between two elements.
    pub method: QuantileMethod,
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    /// How much each element counts: an array in the shape of `a`, or in that of the axes
    /// that are reduced. Only for the method [`InvertedCdf`](QuantileMethod::InvertedCdf).
    pub weights: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// The quantiles `q`, numbers from 0 to 1, of the elements of `a` over `axis`; `None` stands
/// for all axes. The dimensions of `q` come first in the result. It is NaN if one of the
/// elements is.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::statistics::quantile;
///
/// let a = NdArray::from_vec(vec![3.0, 1.0, 2.0, 4.0]);
/// assert_eq!(quantile(&a, 0.5, None)?.item::<f64>()?, 2.5);
/// assert_eq!(quantile(&a, [0.0, 1.0], None)?.to_vec::<f64>()?, [1.0, 4.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn quantile(a: &NdArray, q: impl IntoArray, axis: impl Into<Axis>) -> Result<NdArray> {
    quantile_with(a, q, axis, &QuantileOpts::default())
}

/// `np.quantile(a, q, axis, out, overwrite_input, method, keepdims, weights=weights)`
pub fn quantile_with(
    a: &NdArray,
    q: impl IntoArray,
    axis: impl Into<Axis>,
    opts: &QuantileOpts,
) -> Result<NdArray> {
    let q = Quantiles::fractions(a, q)?;
    unchecked(a, &q, &prepare(a, axis.into(), opts)?)
}

/// The percentiles `q`, numbers from 0 to 100, of the elements of `a` over `axis`: see
/// [`quantile`].
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::statistics::percentile;
///
/// let a = NdArray::from_vec(vec![10, 7, 4, 3, 2, 1]);
/// assert_eq!(percentile(&a, 50, None)?.item::<f64>()?, 3.5);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn percentile(a: &NdArray, q: impl IntoArray, axis: impl Into<Axis>) -> Result<NdArray> {
    percentile_with(a, q, axis, &QuantileOpts::default())
}

/// `np.percentile(a, q, axis, out, overwrite_input, method, keepdims, weights=weights)`
pub fn percentile_with(
    a: &NdArray,
    q: impl IntoArray,
    axis: impl Into<Axis>,
    opts: &QuantileOpts,
) -> Result<NdArray> {
    let q = Quantiles::percents(a, q)?;
    unchecked(a, &q, &prepare(a, axis.into(), opts)?)
}

/// Checked quantiles between 0 and 1.
pub(crate) struct Quantiles {
    pub q: NdArray,
    /// Python's `float` and `int` do not influence the dtype of the result.
    pub is_weak: bool,
}

impl Quantiles {
    pub fn fractions(a: &NdArray, q: impl IntoArray) -> Result<Quantiles> {
        require_real(a)?;
        let is_weak = is_python_real(&q);
        let q = asarray(q)?;
        if !is_valid(&q)? {
            bail!(Value, "Quantiles must be in the range [0, 1]");
        }
        Ok(Quantiles { q, is_weak })
    }

    pub fn percents(a: &NdArray, q: impl IntoArray) -> Result<Quantiles> {
        require_real(a)?;
        let is_weak = is_python_real(&q);
        let q: Operand = match q.as_weak() {
            Some(q) => q.into(),
            None => asarray(q)?.into(),
        };
        let q = umath::divide(q, 100)?;
        if !is_valid(&q)? {
            bail!(Value, "Percentiles must be in the range [0, 100]");
        }
        Ok(Quantiles { q, is_weak })
    }
}

fn require_real(a: &NdArray) -> Result<()> {
    if a.dtype().num().is_complex() {
        bail!(Type, "a must be an array of real numbers");
    }
    Ok(())
}

fn is_python_real(q: &impl IntoArray) -> bool {
    use rustynumpy_core::operand::WeakScalar::{Float, Int};
    matches!(q.as_weak(), Some(Int(_) | Float(_)))
}

/// Are all quantiles between 0 and 1? NaN is not.
fn is_valid(q: &NdArray) -> Result<bool> {
    let all = |mask: NdArray| rustynumpy_core::dtype_ops::truth_value(&mask);
    if q.ndim() == 1 && q.size() < 10 {
        if q.dtype().num() == TypeNum::Object {
            // Numbers behind an invalid one are not looked at.
            for i in 0..q.size() as isize {
                let q = &q.i(i)?;
                if !(all(umath::less_equal(0.0, q)?)? && all(q.le(1.0)?)?) {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        return Ok(all(q.ge(0.0)?.all(None)?)? && all(q.le(1.0)?.all(None)?)?);
    }
    Ok(all(unboxed(q.min(None)?)?.ge(0)?)? && all(unboxed(q.max(None)?)?.le(1)?)?)
}

/// The options that are left after the checks.
pub(crate) struct Checked<'a> {
    pub axis: Axis,
    pub weights: Option<NdArray>,
    pub out: Option<&'a NdArray>,
    pub overwrite_input: bool,
    pub method: QuantileMethod,
    pub keepdims: bool,
}

/// Check the weights and match them with the axes of `a`.
pub(crate) fn prepare<'a>(a: &NdArray, axis: Axis, opts: &'a QuantileOpts) -> Result<Checked<'a>> {
    let QuantileOpts { out, overwrite_input, method, keepdims, weights, __more: () } = opts;
    let mut checked = Checked {
        axis,
        weights: None,
        out: out.as_ref(),
        overwrite_input: *overwrite_input,
        method: *method,
        keepdims: *keepdims,
    };
    let Some(weights) = weights else { return Ok(checked) };
    if *method != QuantileMethod::InvertedCdf {
        bail!(Value, "Only method 'inverted_cdf' supports weights. Got: {method}.");
    }
    checked.axis = normalized(&checked.axis, a.ndim())?;
    let weights = matching_weights(weights, a, &checked.axis)?;
    if any(&weights.lt(0)?)? {
        bail!(Value, "Weights must be non-negative.");
    }
    checked.weights = Some(weights);
    Ok(checked)
}

/// `_quantile_unchecked`
pub(crate) fn unchecked(a: &NdArray, q: &Quantiles, opts: &Checked) -> Result<NdArray> {
    let weights = opts.weights.clone();
    lanes::reduce(a, weights, &opts.axis, opts.out, opts.keepdims, |lanes| {
        quantiles_of(lanes, q, opts)
    })
}

/// `_quantile_ureduce_func`
fn quantiles_of(lanes: Lanes, q: &Quantiles, opts: &Checked) -> Result<NdArray> {
    if q.q.ndim() > 2 {
        bail!(Value, "q must be a scalar or 1d");
    }
    let Lanes { a, weights, axis, out, .. } = lanes;
    let (a, weights) = match (axis, opts.overwrite_input) {
        (None, true) => (a.ravel()?, weights.map(|w| w.ravel()).transpose()?),
        (None, false) => (a.flatten()?, weights.map(|w| w.flatten()).transpose()?),
        (Some(_), true) => (a, weights),
        (Some(_), false) => (a.copy()?, weights),
    };
    let axis = axis.unwrap_or(0);
    // The sampled axis comes first, where the axes of `q` will be.
    let first = |a: NdArray| if axis == 0 { Ok(a) } else { moveaxis(&a, axis, 0) };
    let a = first(a)?;
    let supports_nans = is_inexact(a.dtype()) || a.dtype().num().is_datetime();
    let (result, a, nans) = match weights {
        None => plain(a, q, opts.method, out.as_ref(), supports_nans)?,
        Some(weights) => weighted(a, first(weights)?, &q.q, out.as_ref(), supports_nans)?,
    };
    let Some(nans) = nans.filter_nan()? else { return Ok(result) };
    let last = a.i(s![-1, Ellipsis])?;
    if result.ndim() == 0 && out.is_none() {
        return native(last.copy()?);
    }
    copy_where(&result, &last, &nans, Casting::SameKind)?;
    Ok(result)
}

/// Which lanes have a NaN; `None` if the dtype has none.
struct Nans(Option<NdArray>);

impl Nans {
    /// `a`: lanes along the first axis whose last element is the largest.
    fn of(a: &NdArray, supported: bool) -> Result<Nans> {
        Ok(Nans(if supported { Some(umath::isnan(a.i(s![-1, Ellipsis])?)?) } else { None }))
    }
    /// The mask, if there is a NaN at all.
    fn filter_nan(self) -> Result<Option<NdArray>> {
        match self.0 {
            Some(mask) if any(&mask)? => Ok(Some(mask)),
            _ => Ok(None),
        }
    }
}

/// Quantiles along the first axis of `a`, which gets partitioned.
fn plain(
    a: NdArray,
    q: &Quantiles,
    method: QuantileMethod,
    out: Option<&NdArray>,
    supports_nans: bool,
) -> Result<(NdArray, NdArray, Nans)> {
    let n = a.shape()[0];
    let index = method.virtual_index(n, &q.q)?;
    let is_integer = index.dtype().num().is_integer();
    if method.is_discrete() || (method == QuantileMethod::Linear && is_integer) {
        let kth = index.ravel()?;
        let kth = if supports_nans {
            concatenate(&[kth, asarray([-1])?.astype(DType::INTP)?], 0)?
        } else {
            kth
        };
        a.partition(kth, 0)?;
        let nans = Nans::of(&a, supports_nans)?;
        let mut result =
            a.take_with(&index, 0, &TakeOpts { out: out.cloned(), ..Default::default() })?;
        if result.ndim() == 0 && out.is_none() {
            result = native(result)?;
        }
        return Ok((result, a, nans));
    }

    let (previous, next) = neighbours(&index, n, is_inexact(a.dtype()))?;
    let mut kth = vec![0, -1];
    kth.extend(previous.to_vec::<i64>()?);
    kth.extend(next.to_vec::<i64>()?);
    kth.sort_unstable();
    kth.dedup();
    a.partition(kth, 0)?;
    let nans = Nans::of(&a, supports_nans)?;
    // One position in one dimension selects a scalar.
    let left = python_operand(a.i(&previous)?)?;
    let right = python_operand(a.i(&next)?)?;
    let gamma = method.gamma(&index, &previous)?;
    let gamma = if q.is_weak {
        // The conversion is exact: Python's numbers give `float64` positions.
        Operand::from(gamma.item::<f64>()?)
    } else {
        let shape = index.shape().iter().map(|&n| n as isize);
        gamma.reshape(shape.chain(vec![1; a.ndim() - 1]).collect::<Vec<isize>>())?.into()
    };
    let result = lerp(&left, &right, &gamma, out)?;
    Ok((result, a, nans))
}

/// `_get_indexes`: the positions before and after the virtual ones.
fn neighbours(index: &NdArray, n: usize, inexact: bool) -> Result<(NdArray, NdArray)> {
    let previous = umath::floor(index)?;
    let next = umath::add(&previous, 1)?;
    let set = |mask: NdArray, to: isize| -> Result<()> {
        if any(&mask)? {
            previous.set_i(&mask, to)?;
            next.set_i(&mask, to)?;
        }
        Ok(())
    };
    set(index.ge(n as isize - 1)?, -1)?;
    set(index.lt(0)?, 0)?;
    if inexact {
        set(umath::isnan(index)?, -1)?;
    }
    Ok((previous.astype(DType::INTP)?, next.astype(DType::INTP)?))
}

/// `_lerp`: linear interpolation that is exact at both ends and monotonic.
fn lerp(a: &Operand, b: &Operand, t: &Operand, out: Option<&NdArray>) -> Result<NdArray> {
    let difference = scalars::subtract(b, a)?;
    let first = match t {
        Operand::Weak(_) => scalars::multiply(&difference, t)?,
        // An array makes this a matter of the ufunc, even without dimensions.
        Operand::Array(_) => umath::multiply(&difference, t)?.into(),
    };
    let first = [a.into(), first];
    let result = match out {
        Some(out) => {
            ufuncs::ADD.call_into(first, out)?;
            out.clone()
        }
        None => ufuncs::ADD.call(first)?,
    };
    let rest = match t {
        Operand::Weak(_) => scalars::subtract(1, t)?,
        Operand::Array(_) => umath::subtract(1, t)?.into(),
    };
    let opts = UFuncOpts {
        mask: Some(umath::greater_equal(t, 0.5)?),
        signature: ufuncs::SUBTRACT.signature_from_dtype(result.dtype().class())?,
        ..unsafe_into(&result)
    };
    ufuncs::SUBTRACT.call_with(&[b.into(), scalars::multiply(difference, rest)?], &opts)?;
    Ok(result)
}

/// The method `inverted_cdf` with weights, along the first axis of `a`.
fn weighted(
    a: NdArray,
    weights: NdArray,
    q: &NdArray,
    out: Option<&NdArray>,
    supports_nans: bool,
) -> Result<(NdArray, NdArray, Nans)> {
    let n = a.shape()[0];
    let order = a.argsort(0)?;
    let a = take_along_axis(&a, &order, 0)?;
    let weights = if weights.shape() == a.shape() {
        take_along_axis(&weights, &order, 0)?
    } else {
        weights.reshape(-1)?.i([Index::from(&order), Ellipsis.into()])?
    };
    let nans = Nans::of(&a, supports_nans)?;

    // The empirical cumulative distribution function.
    let opts = CumsumOpts { dtype: Some(DType::F64.into()), ..Default::default() };
    let mut cdf = weights.cumsum_with(0, &opts)?;
    ufuncs::DIVIDE.call_into([(&cdf).into(), cdf.i(s![-1, Ellipsis])?.into()], &cdf)?;
    if any(&umath::isnan(cdf.i(-1)?)?)? {
        bail!(Value, "Weights included NaN, inf or were all zero.");
    }
    if q.dtype().num().is_float() {
        // The search would find other places for numbers that are rounded differently.
        cdf = cdf.astype(q.dtype())?;
    }
    if any(&cdf.i(s![0, Ellipsis])?.eq(0)?)? {
        // The smallest quantile is the first element with a weight.
        cdf.set_i(cdf.eq(0)?, -1)?;
    }

    let lanes = &a.shape()[1..];
    let shape: Vec<usize> = if q.ndim() > 0 {
        q.shape().iter().chain(lanes).copied().collect()
    } else {
        lanes.to_vec()
    };
    let result = match out {
        None => empty_like_with(&a, &LikeOpts { shape: Some(shape), ..Default::default() })?,
        Some(out) if out.shape() != shape => bail!(
            Value,
            "Wrong shape of argument 'out', shape={} is required; got shape={}.",
            args::fmt_tuple(&shape),
            args::fmt_tuple(out.shape())
        ),
        Some(out) => out.clone(),
    };
    for lane in ndindex(lanes) {
        let lane: Vec<Index> = lane.iter().map(|&i| Index::from(i)).collect();
        let source: Vec<Index> = std::iter::once((..).into()).chain(lane.iter().cloned()).collect();
        let places = cdf.index(&source)?.searchsorted(q)?;
        let places = umath::minimum(places, n as isize - 1)?;
        let values = a.index(&source)?.take(places, 0)?;
        let target: Vec<Index> = std::iter::once(Ellipsis.into()).chain(lane).collect();
        write_at(&result, &target, &values)?;
    }
    Ok((result, a, nans))
}

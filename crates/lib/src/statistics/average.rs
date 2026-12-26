//! `average` and `_weights_are_valid` (`lib/_function_base_impl.py`).

use rustynumpy_core::args::normalize_axis_tuple;
use rustynumpy_core::array::broadcast_to;
use rustynumpy_core::dtype::{ResultArg, result_type};
use rustynumpy_core::reductions::{MeanOpts, SumOpts};
use rustynumpy_core::ufunc::UFuncOpts;
use rustynumpy_core::umath::ufuncs;
use rustynumpy_core::{Axis, DType, NdArray, Operand, Result, TypeNum, bail, err};

use super::scalars::{any, divide, python_operand, type_name, unboxed};

/// Options of [`average_with`].
#[derive(Clone, Debug, Default)]
pub struct AverageOpts {
    /// How much each element counts: an array in the shape of `a`, or in that of the axes
    /// that are averaged.
    pub weights: Option<NdArray>,
    /// Return the sum of the weights, too.
    pub returned: bool,
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Result of [`average_with`].
#[derive(Clone, Debug)]
pub struct AverageResult {
    /// The mean, with weights if there are any.
    pub average: NdArray,
    /// Sum of the weights, or number of elements, if [`AverageOpts::returned`] asks for it.
    pub sum_of_weights: Option<NdArray>,
}

/// Mean of the elements of `a` over `axis`; `None` stands for all axes. This is
/// [`mean`](NdArray::mean), unless [`average_with`] gets weights.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::statistics::{AverageOpts, average, average_with};
///
/// let a = NdArray::from_vec(vec![1.0, 2.0, 3.0]);
/// assert_eq!(average(&a, None)?.item::<f64>()?, 2.0);
/// let weights = Some(NdArray::from_vec(vec![3.0, 0.0, 1.0]));
/// let r = average_with(&a, None, &AverageOpts { weights, ..Default::default() })?;
/// assert_eq!(r.average.item::<f64>()?, 1.5);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn average(a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    Ok(average_with(a, axis, &AverageOpts::default())?.average)
}

/// `np.average(a, axis, weights, returned, keepdims=keepdims)`. Weights whose sum is zero are
/// a `ZeroDivisionError`.
pub fn average_with(
    a: &NdArray,
    axis: impl Into<Axis>,
    opts: &AverageOpts,
) -> Result<AverageResult> {
    let AverageOpts { weights, returned, keepdims, __more: () } = opts;
    let axis = normalized(&axis.into(), a.ndim())?;
    let (average, sum) = match weights {
        None => {
            let mean = MeanOpts { keepdims: *keepdims, ..Default::default() };
            let average = unboxed(a.mean_with(axis, &mean)?)?;
            if average.size() == 0 {
                bail!(ZeroDivision, "division by zero");
            }
            // This is an error for durations even if nobody asks for the number.
            let count = as_type(a.size() as f64 / average.size() as f64, average.dtype())?;
            (average, count)
        }
        Some(weights) => weighted(a, weights, axis, *keepdims)?,
    };
    if !returned {
        return Ok(AverageResult { average, sum_of_weights: None });
    }
    if sum.ndim() == 0 && sum.dtype().num() == TypeNum::Object {
        bail!(Attribute, "'{}' object has no attribute 'shape'", type_name(&sum)?);
    }
    let sum = if sum.shape() != average.shape() {
        broadcast_to(&sum, average.shape())?.copy()?
    } else {
        sum
    };
    Ok(AverageResult { average, sum_of_weights: Some(sum) })
}

fn weighted(
    a: &NdArray,
    weights: &NdArray,
    axis: Axis,
    keepdims: bool,
) -> Result<(NdArray, NdArray)> {
    let weights = matching_weights(weights, a, &axis)?;
    let dtypes = [a, &weights].map(|a| ResultArg::from(a.dtype()));
    // The type of durations is derived from that of integers.
    let num = a.dtype().num();
    let dtype = if num.is_integer() || num.is_bool() || num == TypeNum::TimeDelta {
        result_type(dtypes.into_iter().chain([DType::F64.into()]))?
    } else {
        result_type(dtypes)?
    };
    let opts = SumOpts { dtype: Some(dtype.clone().into()), keepdims, ..Default::default() };
    let sum = weights.sum_with(axis.clone(), &opts)?;
    if any(&sum.eq(0.0)?)? {
        bail!(ZeroDivision, "Weights sum to zero, can't be normalized");
    }
    let opts = UFuncOpts {
        signature: ufuncs::MULTIPLY.signature_from_dtype(dtype)?,
        ..Default::default()
    };
    let product = ufuncs::MULTIPLY.call_with(&[a.into(), (&weights).into()], &opts)?.remove(0);
    if product.ndim() == 0 && product.dtype().num() == TypeNum::Object {
        // The product of two objects is one, not an array.
        bail!(Attribute, "'{}' object has no attribute 'sum'", type_name(&product)?);
    }
    let total = product.sum_with(axis, &SumOpts { keepdims, ..Default::default() })?;
    Ok((divide(python_operand(total)?, python_operand(sum.clone())?)?.to_array()?, sum))
}

/// `dtype.type(value)`
fn as_type(value: f64, dtype: &DType) -> Result<NdArray> {
    if dtype.num().is_datetime() {
        let name = if dtype.kind() == 'm' { "timedelta" } else { "datetime" };
        return Err(err!(Value, "Could not convert object to NumPy {name}"));
    }
    Operand::from(value).to_array()?.astype(DType::builtin(dtype.num()))
}

/// The axes as numbers that count from the front, checked under the name `axis`.
pub(crate) fn normalized(axis: &Axis, ndim: usize) -> Result<Axis> {
    let axes = match axis {
        Axis::None => return Ok(Axis::None),
        Axis::One(axis) => normalize_axis_tuple(&[*axis], ndim, Some("axis"), false)?,
        Axis::Many(axes) => normalize_axis_tuple(axes, ndim, Some("axis"), false)?,
    };
    Ok(Axis::Many(axes.iter().map(|&axis| axis as isize).collect()))
}

/// Weights that can be broadcast to `a`. `axis` is a result of [`normalized`].
pub(crate) fn matching_weights(weights: &NdArray, a: &NdArray, axis: &Axis) -> Result<NdArray> {
    if a.shape() == weights.shape() {
        return Ok(weights.clone());
    }
    let Axis::Many(axes) = axis else {
        bail!(Type, "Axis must be specified when shapes of a and weights differ.");
    };
    if !axes.iter().map(|&axis| a.shape()[axis as usize]).eq(weights.shape().iter().copied()) {
        bail!(Value, "Shape of weights must be consistent with shape of a along specified axis.");
    }
    let mut order: Vec<isize> = (0..axes.len() as isize).collect();
    order.sort_by_key(|&i| axes[i as usize]);
    let ones = a
        .shape()
        .iter()
        .enumerate()
        .map(|(i, &n)| if axes.contains(&(i as isize)) { n as isize } else { 1 });
    weights.transpose(order)?.reshape(ones.collect::<Vec<isize>>())
}

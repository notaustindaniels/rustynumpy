//! Weighted averages (`average` in `ma/extras.py`).

use rustynumpy_core::args::normalize_axis_tuple;
use rustynumpy_core::dtype::{TypeArg, result_type};
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{Axis, DType, NdArray, Result, bail, ufuncs};

use crate::array::{MaCountOpts, asarray};
use crate::functions::args::not;
use crate::functions::moments::scalar_math;
use crate::functions::ufuncs as masked;
use crate::functions::wrap::{MaUFuncOpts, apply, call_ufunc};
use crate::functions::MaSumOpts;
use crate::masks::Mask;
use crate::{MaArg, MaskedArray, MaskedValue};

/// Keyword arguments of [`average_with`].
#[derive(Clone, Debug, Default)]
pub struct AverageOpts {
    /// Axes to average over; all by default.
    pub axis: Axis,
    /// The weight of each element: an array with the shape of `a`, or with that of the axes. By
    /// default all weights are 1.
    pub weights: Option<MaArg>,
    /// Also return the sum of the weights.
    pub returned: bool,
    /// Keep the axes in the result, with length 1. NumPy distinguishes `False` from no value here,
    /// which makes no difference.
    pub keepdims: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Result of [`average_with`].
#[derive(Clone, Debug)]
pub struct AverageResult {
    pub average: MaskedValue,
    /// The sum of the weights of the unmasked elements for each average, which is their number if
    /// there are no weights. It is only there if [`AverageOpts::returned`] asks for it.
    pub sum_of_weights: Option<MaskedValue>,
}

/// Average of the elements along `axis`; `None` stands for all axes. Masked elements do not count.
///
/// ```
/// use rustynumpy_ma::{MaskedArray, extras::average};
/// let x = MaskedArray::with_mask([1.0, 2.0, 4.0], [false, false, true])?;
/// assert_eq!(average(&x, None)?.item::<f64>()?, Some(1.5));
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn average(a: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<MaskedValue> {
    Ok(average_with(a, &AverageOpts { axis: axis.into(), ..Default::default() })?.average)
}

/// `np.ma.average(a, axis, weights, returned, keepdims=keepdims)`
pub fn average_with(a: impl Into<MaArg>, opts: &AverageOpts) -> Result<AverageResult> {
    let a = asarray(a)?;
    let AverageOpts { axis, weights, returned, keepdims, __more: () } = opts;
    let axes = match axis {
        Axis::None => None,
        Axis::One(axis) => Some(normalize_axis_tuple(&[*axis], a.ndim(), Some("axis"), false)?),
        Axis::Many(axes) => Some(normalize_axis_tuple(axes, a.ndim(), Some("axis"), false)?),
    };
    let axis = match &axes {
        None => Axis::None,
        Some(axes) => axes.iter().map(|&axis| axis as isize).collect::<Vec<_>>().into(),
    };
    let sum_opts = MaSumOpts { keepdims: *keepdims, ..Default::default() };
    let (average, scale) = match weights {
        None => {
            let average = a.mean_with(axis.clone(), &sum_opts)?;
            let count = a.count_with(axis, &MaCountOpts::default())?;
            let scale = scalar_type_call(&count, average.data().dtype())?;
            (average, MaskedValue::Value(scale))
        }
        Some(weights) => weighted(&a, axes.as_deref(), axis, asarray(weights)?, &sum_opts)?,
    };
    if !returned {
        return Ok(AverageResult { average, sum_of_weights: None });
    }
    let (data, shape) = (scale.data(), average.data().shape().to_vec());
    let scale = if data.shape() != shape {
        MaskedValue::Value(data.broadcast_to(&shape[..])?.copy()?)
    } else {
        scale
    };
    Ok(AverageResult { average, sum_of_weights: Some(scale) })
}

/// `dtype.type(count)`
fn scalar_type_call(count: &NdArray, dtype: &DType) -> Result<NdArray> {
    if dtype.kind() != 'm' {
        return count.astype(dtype);
    }
    if count.ndim() > 0 {
        bail!(Value, "Could not convert object to NumPy timedelta");
    }
    warnings::warn(
        Category::Deprecation,
        rustynumpy_core::datetime::calendar::GENERIC_UNIT_DEPRECATION,
    )?;
    count.astype("m8")
}

/// The average and the sum of the weights.
fn weighted(
    a: &MaskedArray,
    axes: Option<&[usize]>,
    axis: Axis,
    mut weights: MaskedArray,
    sum_opts: &MaSumOpts,
) -> Result<(MaskedValue, MaskedValue)> {
    let mut dtypes = vec![a.dtype().clone(), weights.dtype().clone()];
    // Time spans are integers here.
    if matches!(a.dtype().kind(), 'b' | 'i' | 'u' | 'm') {
        dtypes.push(DType::F64);
    }
    let dtype = result_type(dtypes)?;
    if a.shape() != weights.shape() {
        let Some(axes) = axes else {
            bail!(Type, "Axis must be specified when shapes of a and weights differ.");
        };
        let lengths = axes.iter().map(|&axis| a.shape()[axis]);
        if !weights.shape().iter().copied().eq(lengths) {
            bail!(Value, "Shape of weights must be consistent with shape of a along specified axis.");
        }
        let mut order: Vec<usize> = (0..axes.len()).collect();
        order.sort_by_key(|&i| axes[i]);
        weights = weights.transpose(order.iter().map(|&i| i as isize).collect::<Vec<_>>())?;
        let shape = a.shape().iter().enumerate();
        let shape: Vec<isize> =
            shape.map(|(i, &n)| if axes.contains(&i) { n as isize } else { 1 }).collect();
        weights = weights.reshape(shape)?;
    }
    if let Mask::Array(mask) = a.mask() {
        let product = masked::MULTIPLY.call(&weights, not(mask)?)?;
        match product {
            MaskedValue::Array(product) => weights = product,
            MaskedValue::Masked => {
                bail!(Value, "output array is read-only")
            }
            product => {
                let class =
                    crate::functions::args::scalar_type_name(product.data().dtype(), true);
                bail!(Attribute, "'{class}' object has no attribute 'mask'");
            }
        }
        let mask = match weights.mask() {
            Mask::NoMask => mask.clone(),
            Mask::Array(m) => rustynumpy_core::umath::bitwise_or(m, mask)?,
        };
        weights.set_mask(mask)?;
    }
    let sum_opts = |dtype: Option<TypeArg>| MaSumOpts { dtype, ..sum_opts.clone() };
    let scale = weights.sum_with(axis.clone(), &sum_opts(Some(dtype.to_type_arg())))?;
    let opts = MaUFuncOpts { dtype: Some(dtype.to_type_arg()), ..Default::default() };
    let product = call_ufunc(&ufuncs::MULTIPLY, &[a.into(), weights.into()], &opts)?.pop();
    let sum = match product.expect("a ufunc returns all outputs") {
        MaskedValue::Array(product) => product.sum_with(axis, &sum_opts(None))?,
        // An element of an array without dimensions.
        product => product,
    };
    Ok((divide(sum, &scale)?, scale))
}

/// `a / b`
fn divide(a: MaskedValue, b: &MaskedValue) -> Result<MaskedValue> {
    match (&a, b) {
        (MaskedValue::Value(a), MaskedValue::Value(b)) => {
            Ok(MaskedValue::Value(scalar_math(&ufuncs::DIVIDE, "scalar divide", a, b)?))
        }
        // A scalar on the left does not know of masks.
        (MaskedValue::Value(_), _) => apply(&ufuncs::DIVIDE, &[a.into(), b.into()]),
        _ => masked::DIVIDE.call(a, b),
    }
}

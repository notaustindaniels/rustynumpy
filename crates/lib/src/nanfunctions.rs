//! Reductions that ignore NaN (`lib/_nanfunctions_impl.py`).

mod median;
mod moments;
mod quantile;

use rustynumpy_core::args::Casting;
use rustynumpy_core::create::{ArrayOpts, array_with};
use rustynumpy_core::reductions::{AnyOpts, ArgmaxOpts, CumsumOpts, MaxOpts, SumOpts};
use rustynumpy_core::ufunc::{ReduceOpts, UFunc, UFuncOpts};
use rustynumpy_core::umath::{self, ufuncs};
use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{Axis, DType, NdArray, Operand, Result, TypeNum, bail};

use crate::statistics::scalars::{any, copy_where, is_inexact, type_name};

pub use median::{nanmedian, nanmedian_with};
pub use moments::{nanmean, nanmean_with, nanstd, nanstd_with, nanvar, nanvar_with};
pub use quantile::{nanpercentile, nanpercentile_with, nanquantile, nanquantile_with};

/// `_replace_nan`: a copy of `a` with `value` instead of NaN, and where NaN was. If the dtype has
/// no NaN, `a` itself without a mask.
fn replace_nan(a: &NdArray, value: impl Into<Operand>) -> Result<(NdArray, Option<NdArray>)> {
    let Some(mask) = nan_mask(a)? else { return Ok((a.clone(), None)) };
    let a = array_with(a, &ArrayOpts::default())?;
    copy_where(&a, value, &mask, Casting::SameKind)?;
    Ok((a, Some(mask)))
}

/// Which elements are NaN; `None` if the dtype is neither inexact nor `object`.
fn nan_mask(a: &NdArray) -> Result<Option<NdArray>> {
    Ok(if a.dtype().num() == TypeNum::Object {
        Some(differs_from_itself(a)?)
    } else if is_inexact(a.dtype()) {
        Some(umath::isnan(a)?)
    } else {
        None
    })
}

/// `np.not_equal(a, a, dtype=bool)`
fn differs_from_itself(a: &NdArray) -> Result<NdArray> {
    let opts = UFuncOpts {
        signature: ufuncs::NOT_EQUAL.signature_from_dtype(DType::BOOL)?,
        ..Default::default()
    };
    Ok(ufuncs::NOT_EQUAL.call_with(&[a.into(), a.into()], &opts)?.remove(0))
}

/// `_copyto`: put `value` where `mask` is true. A result without dimensions that is no array
/// (`is_scalar`) must be a NumPy scalar, not an object.
fn put_where(
    a: &NdArray,
    value: impl Into<Operand>,
    mask: &NdArray,
    is_scalar: bool,
) -> Result<()> {
    if is_scalar && a.dtype().num() == TypeNum::Object {
        bail!(Attribute, "'{}' object has no attribute 'dtype'", type_name(a)?);
    }
    copy_where(a, value, mask, Casting::Unsafe)
}

/// Smallest element of `a` over `axis`, without regard to NaN. The result is NaN, with a
/// warning, where all elements are.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::nanfunctions::nanmin;
///
/// let a = NdArray::from_vec(vec![2.0, f64::NAN, 1.0]);
/// assert_eq!(nanmin(&a, None)?.item::<f64>()?, 1.0);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn nanmin(a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    nanmin_with(a, axis, &MaxOpts::default())
}

/// `np.nanmin(a, axis, out, keepdims, initial, where)`
pub fn nanmin_with(a: &NdArray, axis: impl Into<Axis>, opts: &MaxOpts) -> Result<NdArray> {
    extremum(a, axis.into(), opts, &ufuncs::FMIN, f64::INFINITY, NdArray::min_with)
}

/// Largest element of `a` over `axis`, without regard to NaN: see [`nanmin`].
pub fn nanmax(a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    nanmax_with(a, axis, &MaxOpts::default())
}

/// `np.nanmax(a, axis, out, keepdims, initial, where)`
pub fn nanmax_with(a: &NdArray, axis: impl Into<Axis>, opts: &MaxOpts) -> Result<NdArray> {
    extremum(a, axis.into(), opts, &ufuncs::FMAX, f64::NEG_INFINITY, NdArray::max_with)
}

fn extremum(
    a: &NdArray,
    axis: Axis,
    opts: &MaxOpts,
    ufunc: &UFunc,
    unreachable: f64,
    ordinary: impl FnOnce(&NdArray, Axis, &MaxOpts) -> Result<NdArray>,
) -> Result<NdArray> {
    let MaxOpts { out, keepdims, initial, where_, __more: () } = opts.clone();
    if a.dtype().num() != TypeNum::Object {
        let opts = ReduceOpts { axis, out, keepdims, initial, where_, ..Default::default() };
        let result = ufunc.reduce_with(a, &opts)?;
        // Objects in `out` have no answer to the question, which is an error.
        let num = result.dtype().num();
        let has_nans = is_inexact(result.dtype()) || num.is_datetime() || num == TypeNum::Object;
        if has_nans && any(&umath::isnan(&result)?)? {
            warn(Category::Runtime, "All-NaN slice encountered")?;
        }
        return Ok(result);
    }
    let mask = differs_from_itself(a)?;
    let a = array_with(a, &ArrayOpts::default())?;
    copy_where(&a, unreachable, &mask, Casting::SameKind)?;
    let result = ordinary(&a, axis.clone(), opts)?;
    let mask = mask.all_with(axis, &AnyOpts { keepdims, where_, ..Default::default() })?;
    if any(&mask)? {
        put_where(&result, f64::NAN, &mask, result.ndim() == 0 && out.is_none())?;
        warn(Category::Runtime, "All-NaN axis encountered")?;
    }
    Ok(result)
}

/// Index of the smallest element of `a` along `axis`, without regard to NaN; `None` stands for
/// the flattened array. It is an error if all elements are NaN.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::nanfunctions::nanargmin;
///
/// let a = NdArray::from_vec(vec![f64::NAN, 2.0, 1.0]);
/// assert_eq!(nanargmin(&a, None)?.item::<i64>()?, 2);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn nanargmin(a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    nanargmin_with(a, axis, &ArgmaxOpts::default())
}

/// `np.nanargmin(a, axis, out, keepdims=keepdims)`
pub fn nanargmin_with(a: &NdArray, axis: impl Into<Axis>, opts: &ArgmaxOpts) -> Result<NdArray> {
    let axis = axis.into();
    without_all_nan(a, &axis, f64::INFINITY)?.argmin_with(axis, opts)
}

/// Index of the largest element of `a` along `axis`, without regard to NaN: see [`nanargmin`].
pub fn nanargmax(a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    nanargmax_with(a, axis, &ArgmaxOpts::default())
}

/// `np.nanargmax(a, axis, out, keepdims=keepdims)`
pub fn nanargmax_with(a: &NdArray, axis: impl Into<Axis>, opts: &ArgmaxOpts) -> Result<NdArray> {
    let axis = axis.into();
    without_all_nan(a, &axis, f64::NEG_INFINITY)?.argmax_with(axis, opts)
}

/// `a` with a value that nothing exceeds instead of NaN, unless one of the lanes has nothing
/// else.
fn without_all_nan(a: &NdArray, axis: &Axis, value: f64) -> Result<NdArray> {
    let (a, mask) = replace_nan(a, value)?;
    if let Some(mask) = mask
        && mask.size() > 0
        && any(&mask.all(axis.clone())?)?
    {
        bail!(Value, "All-NaN slice encountered");
    }
    Ok(a)
}

/// Sum of the elements of `a` over `axis`, where NaN counts as 0.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::nanfunctions::nansum;
///
/// let a = NdArray::from_vec(vec![1.0, f64::NAN, 2.0]);
/// assert_eq!(nansum(&a, None)?.item::<f64>()?, 3.0);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn nansum(a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    nansum_with(a, axis, &SumOpts::default())
}

/// `np.nansum(a, axis, dtype, out, keepdims, initial, where)`
pub fn nansum_with(a: &NdArray, axis: impl Into<Axis>, opts: &SumOpts) -> Result<NdArray> {
    replace_nan(a, 0)?.0.sum_with(axis, opts)
}

/// Product of the elements of `a` over `axis`, where NaN counts as 1.
pub fn nanprod(a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    nanprod_with(a, axis, &SumOpts::default())
}

/// `np.nanprod(a, axis, dtype, out, keepdims, initial, where)`
pub fn nanprod_with(a: &NdArray, axis: impl Into<Axis>, opts: &SumOpts) -> Result<NdArray> {
    replace_nan(a, 1)?.0.prod_with(axis, opts)
}

/// Cumulative sums along `axis`, where NaN counts as 0; `None` stands for the flattened array.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::nanfunctions::nancumsum;
///
/// let a = NdArray::from_vec(vec![1.0, f64::NAN, 2.0]);
/// assert_eq!(nancumsum(&a, None)?.to_vec::<f64>()?, [1.0, 1.0, 3.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn nancumsum(a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    nancumsum_with(a, axis, &CumsumOpts::default())
}

/// `np.nancumsum(a, axis, dtype, out)`
pub fn nancumsum_with(a: &NdArray, axis: impl Into<Axis>, opts: &CumsumOpts) -> Result<NdArray> {
    replace_nan(a, 0)?.0.cumsum_with(axis, opts)
}

/// Cumulative products along `axis`, where NaN counts as 1; `None` stands for the flattened
/// array.
pub fn nancumprod(a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    nancumprod_with(a, axis, &CumsumOpts::default())
}

/// `np.nancumprod(a, axis, dtype, out)`
pub fn nancumprod_with(a: &NdArray, axis: impl Into<Axis>, opts: &CumsumOpts) -> Result<NdArray> {
    replace_nan(a, 1)?.0.cumprod_with(axis, opts)
}

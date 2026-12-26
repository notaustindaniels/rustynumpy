//! `nanmedian` (`lib/_nanfunctions_impl.py`, and `_median` in `ma/extras.py`).

use rustynumpy_core::args::{Casting, Order};
use rustynumpy_core::create::concatenate;
use rustynumpy_core::datetime::calendar::GENERIC_UNIT_DEPRECATION;
use rustynumpy_core::dtype::info::iinfo;
use rustynumpy_core::index::Ellipsis;
use rustynumpy_core::index::funcs::where_;
use rustynumpy_core::manip::take_along_axis;
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::reductions::{AnyOpts, SumOpts};
use rustynumpy_core::umath::{self, ufuncs};
use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{Axis, DType, NdArray, Operand, Result, TypeNum, c128, errstate};
use rustynumpy_math::fpe::FpFlags;

use super::quantile::{along_lanes, mean_of_nothing, remove_nan};
use crate::statistics::lanes::{self, Lanes};
use crate::statistics::scalars::{any, copy_where, is_inexact, native, unsafe_into, write};
use crate::statistics::{MedianOpts, median_with};

/// Shorter lanes are sorted all at once.
const FEW: usize = 600;

/// Median of the elements of `a` over `axis` that are not NaN. It is NaN, with a warning, where
/// all elements are.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::nanfunctions::nanmedian;
///
/// let a = NdArray::from_vec(vec![10.0, f64::NAN, 4.0]);
/// assert_eq!(nanmedian(&a, None)?.item::<f64>()?, 7.0);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn nanmedian(a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    nanmedian_with(a, axis, &MedianOpts::default())
}

/// `np.nanmedian(a, axis, out, overwrite_input, keepdims)`
pub fn nanmedian_with(a: &NdArray, axis: impl Into<Axis>, opts: &MedianOpts) -> Result<NdArray> {
    let MedianOpts { out, overwrite_input, keepdims, __more: () } = opts;
    let axis = axis.into();
    if a.size() == 0 {
        return mean_of_nothing(a, axis, out.as_ref(), *keepdims);
    }
    lanes::reduce(a, None, &axis, out.as_ref(), *keepdims, |lanes| {
        let Lanes { a, axis, out, .. } = lanes;
        let result = match axis {
            Some(axis) if a.ndim() > 1 && a.shape()[axis] < FEW => {
                median_of_masked(&a, axis, *overwrite_input)?
            }
            Some(axis) if a.ndim() > 1 => {
                along_lanes(&a, axis, |lane| median_of_lane(lane, *overwrite_input))?
            }
            _ => median_of_lane(&a.ravel()?, *overwrite_input)?,
        };
        if let Some(out) = out {
            write(&out, &result)?;
        }
        Ok(result)
    })
}

/// `_nanmedian1d`
fn median_of_lane(lane: &NdArray, overwrite_input: bool) -> Result<NdArray> {
    let present = remove_nan(lane, None, overwrite_input)?;
    if present.values.size() == 0 {
        return native(lane.i(-1)?.copy()?);
    }
    let opts = MedianOpts { overwrite_input: present.may_overwrite, ..Default::default() };
    median_with(&present.values, None, &opts)
}

/// `_nanmedian_small`: `np.ma.median` of an array whose NaNs are masked. `a` has at least two
/// dimensions.
fn median_of_masked(a: &NdArray, axis: usize, overwrite_input: bool) -> Result<NdArray> {
    let is_inexact = is_inexact(a.dtype());
    let mask = umath::isnan(a)?;
    let largest = largest_value(a.dtype())?;

    // Sort the elements, with those that are masked at the end.
    let keys = a.copy()?;
    let filler = if is_inexact { f64::INFINITY.into() } else { largest.clone() };
    copy_where(&keys, filler, &mask, Casting::Unsafe)?;
    let order = keys.argsort(axis)?;
    let mask = like(&mask, take_along_axis(&mask, &order, axis)?)?;
    let mut sorted = like(a, take_along_axis(a, &order, axis)?)?;
    if overwrite_input {
        a.set_i(Ellipsis, &sorted)?;
        sorted = a.clone();
    }

    // The two elements in the middle: the same one twice if the number is odd.
    let keepdims =
        SumOpts { dtype: Some(DType::INTP.into()), keepdims: true, ..Default::default() };
    let counts = umath::invert(&mask)?.sum_with(axis, &keepdims)?;
    let high = umath::floor_divide(&counts, 2)?;
    let is_odd = umath::remainder(&counts, 2)?.eq(1)?;
    let low = where_(&is_odd, &high, umath::subtract(&high, 1)?)?;
    let places = concatenate(&[low, high], axis)?;
    let mut middle = take_along_axis(&sorted, &places, axis)?;
    let middle_mask = take_along_axis(&mask, &places, axis)?;
    let is_empty = mask.all_with(axis, &AnyOpts { keepdims: true, ..Default::default() })?;
    if any(&middle_mask)? {
        // Infinite elements can be sorted behind masked ones.
        let wrong = umath::logical_and(umath::logical_not(&is_empty)?, &middle_mask)?;
        copy_where(&middle, largest, &wrong, Casting::Unsafe)?;
        copy_where(&middle_mask, false, &wrong, Casting::Unsafe)?;
        middle = filled(middle, 0, &middle_mask)?;
    }

    let mut result = if is_inexact {
        let sum = middle.sum(axis)?;
        ufuncs::DIVIDE.call_with(&[(&sum).into(), 2.0.into()], &unsafe_into(&sum))?;
        sum
    } else {
        mean_of_two(&middle, &middle_mask, axis)?
    };
    let is_empty = is_empty.squeeze(axis)?;
    for _ in 0..is_empty.sum(None)?.item::<i64>()? {
        warn(Category::Runtime, "All-NaN slice encountered")?;
    }
    if a.dtype().kind() == 'm' {
        // The value for empty lanes is made in any case.
        warn(Category::Deprecation, GENERIC_UNIT_DEPRECATION)?;
    }
    if any(&is_empty)? {
        let nan = if a.dtype().kind() == 'm' { not_a_time(a.dtype())? } else { f64::NAN.into() };
        result = filled(result, nan, &is_empty)?;
    }
    Ok(result)
}

/// `np.ma.filled`: a copy with `value` where the elements are masked, or `a` itself if none are.
/// The copy can have other strides.
fn filled(a: NdArray, value: impl Into<Operand>, mask: &NdArray) -> Result<NdArray> {
    if !any(mask)? {
        return Ok(a);
    }
    let copy = a.copy_order(Order::K)?;
    copy_where(&copy, value, mask, Casting::Unsafe)?;
    Ok(copy)
}

/// `sorted` in the memory order of `a`, which NumPy sorts in place. The order of the result
/// follows from it.
fn like(a: &NdArray, sorted: NdArray) -> Result<NdArray> {
    if a.is_c_contiguous() {
        return Ok(sorted);
    }
    let copy = a.copy_order(Order::K)?;
    copy.set_i(Ellipsis, sorted)?;
    Ok(copy)
}

/// `np.ma.mean` of two elements along an axis, for dtypes that are not inexact. Both are masked
/// or none.
fn mean_of_two(middle: &NdArray, mask: &NdArray, axis: usize) -> Result<NdArray> {
    let num = middle.dtype().num();
    let dtype = (num.is_integer() || num.is_bool()).then(|| DType::F64.into());
    let sum = middle.sum_with(axis, &SumOpts { dtype, ..Default::default() })?;
    let sum = umath::multiply(sum, 1.0)?;
    let count = SumOpts { dtype: Some(DType::INTP.into()), ..Default::default() };
    let count = umath::invert(mask)?.sum_with(axis, &count)?;
    errstate::ignoring(FpFlags::DIVIDE | FpFlags::INVALID, || umath::divide(&sum, count))
}

/// `np.ma.minimum_fill_value`: what is not less than any other value.
fn largest_value(dtype: &DType) -> Result<Operand> {
    let num = dtype.num();
    Ok(match num {
        TypeNum::Bool => true.into(),
        _ if num.is_float() => f64::INFINITY.into(),
        _ if num.is_complex() => c128::new(f64::INFINITY, f64::INFINITY).into(),
        _ if num.is_integer() => PyInt::from(iinfo(dtype)?.max).into(),
        _ => NdArray::from_elem(i64::MAX).astype(dtype)?.into(),
    })
}

/// NaT
fn not_a_time(dtype: &DType) -> Result<Operand> {
    Ok(NdArray::from_elem(i64::MIN).astype(dtype)?.into())
}

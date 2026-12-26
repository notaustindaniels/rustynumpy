//! `nanmean`, `nanvar` and `nanstd` (`lib/_nanfunctions_impl.py`).

use rustynumpy_core::args::Casting;
use rustynumpy_core::dtype::TypeArg;
use rustynumpy_core::reductions::{MeanOpts, SumOpts, VarOpts};
use rustynumpy_core::ufunc::UFuncOpts;
use rustynumpy_core::umath::{self, ufuncs};
use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{Axis, DType, NdArray, Operand, Result, bail, errstate};
use rustynumpy_math::fpe::FpFlags;

use super::{put_where, replace_nan};
use crate::statistics::scalars::{self, any, is_inexact, unboxed, unsafe_into};

/// Mean of the elements of `a` over `axis` that are not NaN. It is NaN, with a warning, where
/// there are none.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::nanfunctions::nanmean;
///
/// let a = NdArray::from_vec(vec![1.0, f64::NAN, 2.0]);
/// assert_eq!(nanmean(&a, None)?.item::<f64>()?, 1.5);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn nanmean(a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    nanmean_with(a, axis, &MeanOpts::default())
}

/// `np.nanmean(a, axis, dtype, out, keepdims, where=where)`
pub fn nanmean_with(a: &NdArray, axis: impl Into<Axis>, opts: &MeanOpts) -> Result<NdArray> {
    let axis = axis.into();
    let (a, Some(mask)) = replace_nan(a, 0)? else { return a.mean_with(axis, opts) };
    let MeanOpts { dtype, out, keepdims, where_, __more: () } = opts.clone();
    check_dtypes(dtype.as_ref(), out.as_ref())?;
    let count = SumOpts {
        dtype: Some(DType::INTP.into()),
        keepdims,
        where_: where_.clone(),
        ..Default::default()
    };
    let count = umath::invert(mask)?.sum_with(axis.clone(), &count)?;
    let total = SumOpts { dtype, out: out.clone(), keepdims, where_, ..Default::default() };
    let total = a.sum_with(axis, &total)?;
    let average = divide_by_count(&total, &(&count).into(), out.is_some())?;
    if any(&count.eq(0)?)? {
        warn(Category::Runtime, "Mean of empty slice")?;
    }
    Ok(average)
}

/// Variance of the elements of `a` over `axis` that are not NaN. It is NaN, with a warning,
/// where there are none.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::nanfunctions::nanvar;
///
/// let a = NdArray::from_vec(vec![1.0, f64::NAN, 3.0]);
/// assert_eq!(nanvar(&a, None)?.item::<f64>()?, 1.0);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn nanvar(a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    nanvar_with(a, axis, &VarOpts::default())
}

/// `np.nanvar(a, axis, dtype, out, ddof, keepdims, where=where, mean=mean,
/// correction=correction)`
pub fn nanvar_with(a: &NdArray, axis: impl Into<Axis>, opts: &VarOpts) -> Result<NdArray> {
    let axis = axis.into();
    let (a, Some(mask)) = replace_nan(a, 0)? else { return a.var_with(axis, opts) };
    let VarOpts { dtype, out, mut ddof, keepdims, where_, mean, correction, __more: () } =
        opts.clone();
    check_dtypes(dtype.as_ref(), out.as_ref())?;
    if let Some(correction) = correction {
        if !scalars::is_equal(&ddof, &0.into())? {
            bail!(Value, "ddof and correction can't be provided simultaneously.");
        }
        ddof = correction;
    }
    let sum = SumOpts { keepdims: true, where_: where_.clone(), ..Default::default() };
    let count = SumOpts { dtype: Some(DType::INTP.into()), ..sum.clone() };
    let mut count = umath::invert(&mask)?.sum_with(axis.clone(), &count)?;
    let mean: Operand = match mean {
        Some(mean) => mean,
        None => {
            let total = a.sum_with(axis.clone(), &SumOpts { dtype: dtype.clone(), ..sum })?;
            divide_by_count(&total, &(&count).into(), false)?.into()
        }
    };

    // The squares of the differences, in place.
    let into_a = UFuncOpts { mask: where_.clone(), ..unsafe_into(&a) };
    ufuncs::SUBTRACT.call_with(&[(&a).into(), mean], &into_a)?;
    scalars::copy_where(&a, 0, &mask, Casting::Unsafe)?;
    let into_a = UFuncOpts { casting: Casting::SameKind, ..into_a };
    let squares = if a.dtype().num().is_complex() {
        ufuncs::MULTIPLY.call_with(&[(&a).into(), umath::conjugate(&a)?.into()], &into_a)?;
        a.real()?
    } else {
        ufuncs::MULTIPLY.call_with(&[(&a).into(), (&a).into()], &into_a)?;
        a
    };

    let sum = SumOpts { dtype, out: out.clone(), keepdims, where_, ..Default::default() };
    let var = squares.sum_with(axis.clone(), &sum)?;
    if var.ndim() < count.ndim() {
        count = count.squeeze(axis)?;
    }
    let freedom = scalars::subtract(count, ddof)?;
    let mut var = divide_by_count(&var, &freedom, out.is_some())?;
    let is_bad = umath::less_equal(freedom, 0)?;
    if any(&is_bad)? {
        warn(Category::Runtime, "Degrees of freedom <= 0 for slice.")?;
        if !var.is_writeable() {
            var = var.copy()?;
        }
        put_where(&var, f64::NAN, &is_bad, var.ndim() == 0 && out.is_none())?;
    }
    Ok(var)
}

/// Standard deviation of the elements of `a` over `axis` that are not NaN: the square root of
/// [`nanvar`].
pub fn nanstd(a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    nanstd_with(a, axis, &VarOpts::default())
}

/// `np.nanstd(a, axis, dtype, out, ddof, keepdims, where=where, mean=mean,
/// correction=correction)`
pub fn nanstd_with(a: &NdArray, axis: impl Into<Axis>, opts: &VarOpts) -> Result<NdArray> {
    let var = nanvar_with(a, axis, opts)?;
    if var.ndim() == 0 && opts.out.is_none() {
        // The variance of integers can have any dtype.
        return umath::sqrt(&var)?.astype(var.dtype());
    }
    ufuncs::SQRT.call_into([(&var).into()], &var)?;
    Ok(var)
}

/// The results for inexact input have to be inexact, too.
fn check_dtypes(dtype: Option<&TypeArg>, out: Option<&NdArray>) -> Result<()> {
    let is_exact = |dtype: &TypeArg| {
        dtype.class().type_num().is_none_or(|num| !(num.is_float() || num.is_complex()))
    };
    if dtype.is_some_and(is_exact) {
        bail!(Type, "If a is inexact, then dtype must be inexact");
    }
    if out.is_some_and(|out| !is_inexact(out.dtype())) {
        bail!(Type, "If a is inexact, then out must be inexact");
    }
    Ok(())
}

/// `_divide_by_count`: `a / b` without warnings about the division by zero. Arrays are divided
/// in place, everything else keeps its dtype.
fn divide_by_count(a: &NdArray, b: &Operand, is_array: bool) -> Result<NdArray> {
    errstate::ignoring(FpFlags::DIVIDE | FpFlags::INVALID, || {
        if a.ndim() > 0 || is_array {
            ufuncs::DIVIDE.call_with(&[a.into(), b.clone()], &unsafe_into(a))?;
            return Ok(a.clone());
        }
        if a.dtype().num() == rustynumpy_core::TypeNum::Object {
            // NumPy's integers leave the division of a string to the ufunc.
            let a = match scalars::type_name(a)?.as_str() {
                "str" => a.astype("U".parse::<DType>()?)?,
                "bytes" => a.astype("S".parse::<DType>()?)?,
                _ => unboxed(a.clone())?,
            };
            return scalars::divide(a, b)?.to_array();
        }
        scalars::divide(a, b)?.to_array()?.astype(a.dtype())
    })
}

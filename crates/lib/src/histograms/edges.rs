//! Where the bins are (`_get_outer_edges` and `_get_bin_edges` in `lib/_histograms_impl.py`).

use rustynumpy_core::args::Casting;
use rustynumpy_core::create::{AsarrayOpts, asarray_with};
use rustynumpy_core::dtype::info::{AbstractType, issubdtype};
use rustynumpy_core::dtype::{ResultArg, result_type};
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::manip::{LinspaceOpts, linspace_with};
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::printing::scalar_str;
use rustynumpy_core::pytext::{repr_complex, repr_f64};
use rustynumpy_core::ufunc::UFuncOpts;
use rustynumpy_core::umath::{self, ufuncs};
use rustynumpy_core::{DType, NdArray, Operand, Result, TypeNum, bail, c128};

use super::{BinRange, Bins, estimators};
use crate::statistics::scalars::{
    self, any, divide, integer, is_equal, is_less, python_type, unboxed,
};

/// The edges of bins, and how they were made.
pub(super) struct BinEdges {
    pub edges: NdArray,
    /// Lowest edge, highest edge and number, if all bins have the same width.
    pub uniform: Option<(Operand, Operand, usize)>,
}

/// `_get_outer_edges`
pub(super) fn outer_edges(a: &NdArray, range: Option<&BinRange>) -> Result<(Operand, Operand)> {
    let require_finite = |first: &Operand, last: &Operand, origin: &str| -> Result<()> {
        if !(truth_value(&umath::isfinite(first)?)? && truth_value(&umath::isfinite(last)?)?) {
            bail!(Value, "{origin} range of [{}, {}] is not finite", text(first)?, text(last)?);
        }
        Ok(())
    };
    let (first, last) = match range {
        Some((first, last)) => {
            if let (Operand::Weak(x), Operand::Weak(y)) = (first, last)
                && [x, y].iter().any(|v| matches!(v, WeakScalar::Complex(_)))
            {
                let (x, y) = (python_type(x), python_type(y));
                bail!(Type, "'>' not supported between instances of '{x}' and '{y}'");
            }
            if is_less(last, first)? {
                bail!(Value, "max must be larger than min in range parameter.");
            }
            require_finite(first, last, "supplied")?;
            (first.clone(), last.clone())
        }
        None if a.size() == 0 => (0.into(), 1.into()),
        None => {
            let (first, last) = (unboxed(a.min(None)?)?.into(), unboxed(a.max(None)?)?.into());
            require_finite(&first, &last, "autodetected")?;
            (first, last)
        }
    };
    if is_equal(&first, &last)? {
        return Ok((scalars::subtract(first, 0.5)?, scalars::add(last, 0.5)?));
    }
    Ok((first, last))
}

/// `f"{v}"`, where NumPy's numbers look like those of Python.
fn text(v: &Operand) -> Result<String> {
    Ok(match v {
        Operand::Array(a) if a.dtype().num().is_float() => {
            repr_f64(a.astype(DType::F64)?.item::<f64>()?)
        }
        Operand::Array(a) if a.dtype().num().is_complex() => {
            let v = a.astype(DType::C128)?.item::<c128>()?;
            repr_complex(v.re, v.im)
        }
        Operand::Array(a) => scalar_str(&a.to_scalar()?)?,
        Operand::Weak(WeakScalar::Int(v)) => v.to_string(),
        Operand::Weak(WeakScalar::Float(v)) => repr_f64(*v),
        Operand::Weak(WeakScalar::Complex(v)) => repr_complex(v.re, v.im),
    })
}

/// `_unsigned_subtract`: `a - b`, for signed integers as the unsigned type of the same size,
/// so that the difference of `a >= b` cannot overflow.
pub(super) fn unsigned_subtract(a: &Operand, b: &Operand) -> Result<NdArray> {
    let dtype = result_type([ResultArg::from(a), ResultArg::from(b)])?;
    let unsigned = match dtype.num() {
        TypeNum::Byte => TypeNum::UByte,
        TypeNum::Short => TypeNum::UShort,
        TypeNum::Int => TypeNum::UInt,
        TypeNum::Long => TypeNum::ULong,
        TypeNum::LongLong => TypeNum::ULongLong,
        _ => {
            let signature = ufuncs::SUBTRACT.signature_from_dtype(dtype.class())?;
            let opts = UFuncOpts { signature, ..Default::default() };
            let difference = ufuncs::SUBTRACT.call_with(&[a.clone(), b.clone()], &opts)?.remove(0);
            return unboxed(difference);
        }
    };
    let convert = |v: &Operand| {
        let opts = AsarrayOpts { dtype: Some(dtype.clone()), ..Default::default() };
        asarray_with(v.clone(), &opts).map(Operand::from)
    };
    let opts = UFuncOpts {
        casting: Casting::Unsafe,
        signature: ufuncs::SUBTRACT.signature_from_dtype(DType::builtin(unsigned))?,
        ..Default::default()
    };
    Ok(ufuncs::SUBTRACT.call_with(&[convert(a)?, convert(b)?], &opts)?.remove(0))
}

/// The number of bins that `bins` stands for, if it is a number.
pub(super) fn bin_count(bins: &Bins) -> Result<Option<i128>> {
    match bins {
        Bins::Count(n) => Ok(Some(*n as i128)),
        Bins::Edges(n) if n.ndim() == 0 && n.dtype().num().is_integer() => integer(&n.into()),
        _ => Ok(None),
    }
}

/// The edges of `n` bins of the same width.
pub(super) fn even_edges(
    first: &Operand,
    last: &Operand,
    n: i128,
    dtype: Option<DType>,
) -> Result<NdArray> {
    // `arange` computes its length with floats in NumPy. A length that is rounded to 2**63
    // passes its check but overflows, so that nothing comes out.
    let length = n.saturating_add(1) as f64;
    if length > isize::MAX as f64 {
        bail!(Value, "Maximum allowed size exceeded");
    } else if length == isize::MAX as f64 {
        bail!(Index, "index -1 is out of bounds for axis 0 with size 0");
    }
    let opts = LinspaceOpts { dtype, ..Default::default() };
    Ok(linspace_with(first, last, (n + 1) as isize, &opts)?.samples)
}

/// `_get_bin_edges`
pub(super) fn bin_edges(
    a: &NdArray,
    bins: &Bins,
    range: Option<&BinRange>,
    has_weights: bool,
) -> Result<BinEdges> {
    let (n, first, last, a) = match bins {
        Bins::Method(method) => {
            if has_weights {
                bail!(
                    Type,
                    "Automated estimation of the number of bins is not supported for weighted data"
                );
            }
            let (first, last) = outer_edges(a, range)?;
            let a = if range.is_some() { within(a, None, &first, &last)?.0 } else { a.clone() };
            let n = if a.size() == 0 {
                1i128
            } else {
                let width = estimators::width(*method, &a, &(first.clone(), last.clone()))?;
                count_for_width(&a, width, &first, &last)?
            };
            (n, first, last, a)
        }
        Bins::Edges(edges) if edges.ndim() == 1 => {
            if any(&edges.i(..-1)?.gt(edges.i(1..)?)?)? {
                bail!(Value, "`bins` must increase monotonically, when an array");
            }
            return Ok(BinEdges { edges: edges.clone(), uniform: None });
        }
        Bins::Edges(edges) if edges.ndim() > 1 => {
            bail!(Value, "`bins` must be 1d, when an array")
        }
        _ => {
            let Some(n) = bin_count(bins)? else {
                bail!(Type, "`bins` must be an integer, a string, or an array");
            };
            if n < 1 {
                bail!(Value, "`bins` must be positive, when an integer");
            }
            let (first, last) = outer_edges(a, range)?;
            (n, first, last, a.clone())
        }
    };
    let args = [ResultArg::from(&first), ResultArg::from(&last), ResultArg::from(&a)];
    let mut dtype = result_type(args)?;
    if issubdtype(&dtype, AbstractType::Integer) {
        dtype = result_type([dtype.into(), ResultArg::from(DType::F64)])?;
    }
    let edges = even_edges(&first, &last, n, Some(dtype))?;
    if any(&edges.i(..-1)?.ge(edges.i(1..)?)?)? {
        bail!(Value, "Too many bins for data range. Cannot create {n} finite-sized bins.");
    }
    Ok(BinEdges { edges, uniform: Some((first, last, n as usize)) })
}

/// The elements between the outer edges, and their weights.
pub(super) fn within(
    a: &NdArray,
    weights: Option<NdArray>,
    first: &Operand,
    last: &Operand,
) -> Result<(NdArray, Option<NdArray>)> {
    let keep = a.ge(first)?;
    ufuncs::BITWISE_AND.call_into([(&keep).into(), a.le(last)?.into()], &keep)?;
    if truth_value(&keep.all(None)?)? {
        return Ok((a.clone(), weights));
    }
    Ok((a.i(&keep)?, weights.map(|w| w.i(&keep)).transpose()?))
}

/// How many bins of about this width there are between the outer edges.
fn count_for_width(
    a: &NdArray,
    mut width: Operand,
    first: &Operand,
    last: &Operand,
) -> Result<i128> {
    let is_zero = match &width {
        Operand::Array(width) => !truth_value(width)?,
        width => is_equal(width, &0.into())?,
    };
    if is_zero {
        return Ok(1);
    }
    if issubdtype(a.dtype(), AbstractType::Integer) && is_less(&width, &1.into())? {
        // Narrower bins would leave some of them empty for sure.
        width = 1.into();
    }
    let delta = unsigned_subtract(last, first)?;
    let n = unboxed(umath::ceil(divide(delta, width)?)?)?.astype(DType::F64)?.item::<f64>()?;
    if n.is_nan() {
        bail!(Value, "cannot convert float NaN to integer");
    } else if n.is_infinite() {
        bail!(Overflow, "cannot convert float infinity to integer");
    }
    // Numbers that are too large even for this type lead to the same error.
    Ok(n as i128)
}

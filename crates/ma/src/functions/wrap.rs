//! NumPy's own ufuncs on masked arrays (`MaskedArray.__array_wrap__` in `ma/core.py`).

use rustynumpy_core::args::Casting;
use rustynumpy_core::create::Nested;
use rustynumpy_core::dtype::TypeArg;
use rustynumpy_core::ufunc::{DTypeSignature, UFunc, UFuncOpts};
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{NdArray, Operand, Order, Result, bail, umath};

use super::args::{MaOut, any, copy_where, data_of, first_masked};
use super::domain::Domain;
use crate::masks::{Mask, getmaskarray, mask_or};
use crate::{MaArg, MaskedArray, MaskedValue};

/// Keyword arguments of elementwise functions on masked arrays.
#[derive(Clone, Debug)]
pub struct MaUFuncOpts {
    /// Array for the result. An operand with the same memory keeps the mask that its own handle
    /// has, as views do in NumPy.
    pub out: Option<MaOut>,
    /// `where=`, a boolean array: the elements to compute. Others stay as they are in `out`, and
    /// are zero without it.
    pub where_: Option<NdArray>,
    pub casting: Casting,
    pub order: Order,
    /// Dtype to compute with.
    pub dtype: Option<TypeArg>,
    /// Dtypes of all operands, in place of `dtype`.
    pub signature: DTypeSignature,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MaUFuncOpts {
    fn default() -> Self {
        MaUFuncOpts {
            out: None,
            where_: None,
            casting: Casting::SameKind,
            order: Order::K,
            dtype: None,
            signature: DTypeSignature::new(),
            __more: (),
        }
    }
}

/// Apply a ufunc of NumPy to masked arrays, as `np.cbrt(x)` does. There is a result for each output
/// of the ufunc.
///
/// An element of the result is masked if one of its operands is. The functions that `numpy.ma` has
/// a version of also mask what is outside of their domain, where the data becomes 0 or 1. In
/// contrast to that version, floating point errors cause warnings, plain numbers do not
/// determine the dtype, and the data below the mask is the result of the ufunc.
///
/// ```
/// use rustynumpy_core::ufuncs;
/// use rustynumpy_ma::MaskedArray;
/// use rustynumpy_ma::functions::call_ufunc;
/// let x = MaskedArray::with_mask([1.5, -2.5], [false, true])?;
/// let parts = call_ufunc(&ufuncs::MODF, &[x.into()], &Default::default())?;
/// assert_eq!(parts[1].clone().into_array()?.filled(0)?.to_vec::<f64>()?, [1.0, 0.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn call_ufunc(ufunc: &UFunc, inputs: &[MaArg], opts: &MaUFuncOpts) -> Result<Vec<MaskedValue>> {
    let operands = inputs.iter().map(MaArg::to_operand).collect::<Result<Vec<_>>>()?;
    let results = call(ufunc, &operands, opts)?;
    results.into_iter().map(|r| wrap(Some(ufunc), inputs, r, opts.out.as_ref())).collect()
}

/// [`call_ufunc`] with one output and without options.
pub(super) fn apply(ufunc: &UFunc, inputs: &[MaArg]) -> Result<MaskedValue> {
    let mut out = call_ufunc(ufunc, inputs, &MaUFuncOpts::default())?;
    Ok(out.pop().expect("a ufunc returns all outputs"))
}

/// The ufunc on data without masks.
fn call(ufunc: &UFunc, inputs: &[Operand], opts: &MaUFuncOpts) -> Result<Vec<NdArray>> {
    let MaUFuncOpts { out, where_, casting, order, dtype, signature, __more: () } = opts;
    if out.is_some() && ufunc.nout() != 1 {
        bail!(Type, "'out' must be a tuple of arrays");
    }
    let signature = match dtype {
        None => signature.clone(),
        Some(_) if !signature.is_empty() => {
            bail!(Type, "cannot specify both 'signature' and 'dtype'")
        }
        Some(dtype) => ufunc.signature_from_dtype(dtype.clone())?,
    };
    let opts = UFuncOpts {
        out: out.iter().map(|out| Some(out.data().clone())).collect(),
        mask: where_.clone(),
        casting: *casting,
        order: *order,
        signature,
        ..Default::default()
    };
    Ok(ufunc.call_with(inputs, &opts)?.into_vec())
}

/// Call a ufunc with one output from a function of `numpy.ma`, whose operands are plain arrays. A
/// masked array for the output gets its mask from [`wrap`].
pub(super) fn call_plain(ufunc: &UFunc, inputs: &[&NdArray], opts: &MaUFuncOpts) -> Result<MaOut> {
    let operands: Vec<Operand> = inputs.iter().map(|a| Operand::from(*a)).collect();
    let result = call(ufunc, &operands, opts)?.pop().expect("a ufunc returns all outputs");
    match &opts.out {
        Some(MaOut::Masked(out)) => {
            let inputs: Vec<MaArg> = inputs.iter().map(|a| MaArg::from(*a)).collect();
            Ok(MaOut::Masked(wrap_in_place(Some(ufunc), &inputs, out)?))
        }
        _ => Ok(MaOut::Array(result)),
    }
}

/// Turn the result of a ufunc into what NumPy returns for these operands. `ufunc` is `None` for
/// one without a domain.
pub(super) fn wrap(
    ufunc: Option<&UFunc>,
    inputs: &[MaArg],
    result: NdArray,
    out: Option<&MaOut>,
) -> Result<MaskedValue> {
    match out {
        Some(MaOut::Array(_)) => return Ok(MaskedValue::Value(result)),
        Some(MaOut::Masked(out)) => return Ok(wrap_in_place(ufunc, inputs, out)?.into()),
        None => {}
    }
    let Some(like) = first_masked(inputs) else { return Ok(MaskedValue::Value(result)) };
    let mask = accepted(mask_of(ufunc, inputs, &result))?;
    if let (0, Some(Mask::Array(m))) = (result.ndim(), &mask)
        && truth(m)?
    {
        return Ok(MaskedValue::Masked);
    }
    let mut result = MaskedArray::from_ndarray(result)?;
    result.update_from(&like)?;
    if let Some(mask) = mask {
        result.set_raw_mask(mask);
        result.set_shared_mask(false);
    }
    Ok(result.into())
}

/// The handle that `out` becomes after a ufunc has written to its data.
pub(super) fn wrap_in_place(
    ufunc: Option<&UFunc>,
    inputs: &[MaArg],
    out: &MaskedArray,
) -> Result<MaskedArray> {
    let mut result = out.clone();
    // What NumPy does before it looks at the operands, of which `out` can be one.
    result.set_raw_mask(out.mask().map(|m| m.copy())?);
    if let Some(mask) = accepted(mask_of(ufunc, inputs, out.data()))? {
        result.set_raw_mask(mask);
        result.set_shared_mask(false);
    }
    Ok(result)
}

/// What NumPy makes of a `TypeError` in `__array_wrap__`, such as that for the filler `0.0` in
/// integers: it takes the method for an old one and calls it again without the operands. Then
/// there is no new mask.
fn accepted(mask: Result<Mask>) -> Result<Option<Mask>> {
    match mask {
        Err(e) if e.is_type_error() => {
            warnings::warn(
                Category::Deprecation,
                "__array_wrap__ must accept context and return_scalar arguments (positionally) in \
                 the future. (Deprecated NumPy 2.0)",
            )?;
            Ok(None)
        }
        mask => mask.map(Some),
    }
}

/// The mask of a result, and fillers in the result outside of the domain.
fn mask_of(ufunc: Option<&UFunc>, inputs: &[MaArg], result: &NdArray) -> Result<Mask> {
    let is_core = ufunc.is_some_and(|f| f.signature().is_some());
    let unmasked = inputs.len() > 1 && !is_core && inputs.iter().all(|a| a.mask().is_nomask());
    let mut mask = if unmasked {
        Mask::NoMask
    } else {
        let mut masks = inputs.iter().map(|a| match a {
            MaArg::Nested(Nested::Int(_)) => Ok(NdArray::from_elem(false)),
            a => getmaskarray(a),
        });
        let first = Mask::Array(masks.next().expect("ufuncs have operands")?);
        masks.try_fold(first, |all, m| mask_or(all, m?))?
    };
    if let Some((domain, filler)) = ufunc.and_then(Domain::of) {
        if let (Domain::Tan(_), MaArg::Array(x)) = (&domain, &inputs[0])
            && x.dtype().num().is_complex()
        {
            // This domain is the result of masked operations, which convert the fill value too.
            let real = NdArray::zeros(0, x.data().real()?.dtype())?;
            MaskedArray::from_ndarray(real)?.update_from(x)?;
        }
        let data = inputs.iter().map(data_of).collect::<Result<Vec<_>>>()?;
        let mut outside = domain.excludes(&data.iter().collect::<Vec<_>>())?;
        if let (Mask::Array(m), 1) = (&mask, inputs.len()) {
            outside = umath::logical_or(outside, m)?;
        }
        if any(&outside)? {
            copy_where(result, filler, &outside)?;
            mask = match mask {
                Mask::NoMask => outside.into(),
                Mask::Array(m) => umath::logical_or(m, outside)?.into(),
            };
        }
    }
    Ok(mask)
}

/// `bool(m)`
fn truth(m: &NdArray) -> Result<bool> {
    if m.size() != 1 {
        bail!(
            Value,
            "The truth value of an array with more than one element is ambiguous. Use a.any() \
             or a.all()"
        );
    }
    any(m)
}

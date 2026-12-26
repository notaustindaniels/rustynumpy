//! Covariance and correlation of masked arrays (`_covhelper`, `cov` and `corrcoef` in
//! `ma/extras.py`).

use rustynumpy_core::create;
use rustynumpy_core::linear::products::dot;
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::{DType, ErrorKind, NdArray, NewAxis, Operand, Result, bail, s, umath};

use crate::array::{MaArrayOpts, array_with};
use crate::functions::args::{any, not, quietly};
use crate::functions::ufuncs::{MULTIPLY, SQRT};
use crate::functions::{concatenate, diagonal};
use crate::masks::getmaskarray;
use crate::{MASKED, MaArg, MaskedArray, MaskedValue};

/// Keyword arguments of [`cov_with`].
#[derive(Clone, Debug)]
pub struct MaCovOpts {
    /// More variables and observations, in the form of `x`.
    pub y: Option<MaArg>,
    /// Does each row hold a variable? Otherwise each column does.
    pub rowvar: bool,
    /// Divide by the number of observations N, not by N - 1.
    pub bias: bool,
    /// Without this, masked elements are an error.
    pub allow_masked: bool,
    /// Divide by N - `ddof`, whatever `bias` says. This has to be an integer value.
    pub ddof: Option<Operand>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MaCovOpts {
    fn default() -> Self {
        MaCovOpts {
            y: None,
            rowvar: true,
            bias: false,
            allow_masked: true,
            ddof: None,
            __more: (),
        }
    }
}

/// Keyword arguments of [`corrcoef_with`], as in [`MaCovOpts`].
#[derive(Clone, Debug)]
pub struct MaCorrcoefOpts {
    /// More variables and observations, in the form of `x`.
    pub y: Option<MaArg>,
    /// Does each row hold a variable? Otherwise each column does.
    pub rowvar: bool,
    /// Without this, masked elements are an error.
    pub allow_masked: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MaCorrcoefOpts {
    fn default() -> Self {
        MaCorrcoefOpts { y: None, rowvar: true, allow_masked: true, __more: () }
    }
}

/// The deviations from the means, for each element 1 if it is valid and otherwise 0, and whether
/// rows are the variables.
fn deviations(
    x: impl Into<MaArg>,
    y: Option<&MaArg>,
    rowvar: bool,
    allow_masked: bool,
) -> Result<(MaskedArray, NdArray, bool)> {
    let opts = MaArrayOpts {
        dtype: Some(DType::F64),
        copy: true,
        ndmin: 2,
        ..Default::default()
    };
    let mut x = array_with(x, &opts)?;
    let check = |mask: &NdArray| -> Result<()> {
        if !allow_masked && any(mask)? {
            bail!(Value, "Cannot process masked data.");
        }
        Ok(())
    };
    let mut mask = getmaskarray(&x)?;
    check(&mask)?;
    let rowvar = rowvar || x.shape()[0] == 1;
    if let Some(y) = y {
        let mut y = array_with(y, &MaArrayOpts { copy: false, ..opts })?;
        let mut other = getmaskarray(&y)?;
        check(&other)?;
        if (any(&mask)? || any(&other)?) && y.shape() == x.shape() {
            // Observations count only if they are complete.
            mask = umath::logical_or(&mask, &other)?;
            other = mask.clone();
            for a in [&mut x, &mut y] {
                a.set_raw_mask(mask.clone());
                a.set_shared_mask(false);
            }
        }
        let axis = if rowvar { 0 } else { 1 };
        x = concatenate([x, y], axis)?;
        mask = create::concatenate(&[mask, other], axis)?;
    }
    // Numbers of observations have to be exact.
    let exact_in_f32 = x.shape()[..2].iter().all(|&n| n <= 1 << 24);
    let valid = not(&mask)?.astype(if exact_in_f32 { DType::F32 } else { DType::F64 })?;
    let means = x.mean(if rowvar { 1 } else { 0 })?.into_array()?;
    if rowvar {
        x.isub(means.i(s![.., NewAxis])?)?;
    } else {
        x.isub(means.i(s![NewAxis, ..])?)?;
    }
    Ok((x, valid, rowvar))
}

/// Covariance matrix of the variables in the rows of `x`. A pair of variables is masked if there
/// are not enough observations with both of them.
///
/// ```
/// use rustynumpy_ma::{MaskedArray, extras::cov};
/// let mask = [[false, false, false], [false, false, true]];
/// let x = MaskedArray::with_mask([[0.0, 1.0, 2.0], [2.0, 4.0, 9.0]], mask)?;
/// let c = cov(&x)?.filled(-1.0)?;
/// assert_eq!(c.to_vec::<f64>()?, [1.0, 1.0, 1.0, 2.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn cov(x: impl Into<MaArg>) -> Result<MaskedArray> {
    cov_with(x, &MaCovOpts::default())
}

/// `np.ma.cov(x, y, rowvar, bias, allow_masked, ddof)`
pub fn cov_with(x: impl Into<MaArg>, opts: &MaCovOpts) -> Result<MaskedArray> {
    let MaCovOpts { y, rowvar, bias, allow_masked, ddof, __more: () } = opts;
    if let Some(ddof) = ddof {
        let ddof: f64 = ddof.to_array()?.astype(DType::F64)?.item()?;
        if ddof.is_nan() {
            bail!(Value, "cannot convert float NaN to integer");
        }
        if ddof.is_infinite() {
            bail!(Overflow, "cannot convert float infinity to integer");
        }
        if ddof.trunc() != ddof {
            bail!(Value, "ddof must be an integer");
        }
    }
    let ddof = ddof.clone().unwrap_or(if *bias { 0 } else { 1 }.into());
    let (x, valid, rowvar) = deviations(x, y.as_ref(), *rowvar, *allow_masked)?;
    let x = x.filled(0)?;
    let (count, products) = if rowvar {
        (dot(&valid, &valid.t())?, dot(&x, &x.t())?)
    } else {
        (dot(&valid.t(), &valid)?, dot(&x.t(), &x)?)
    };
    let divisor = umath::subtract(&count, ddof)?;
    let mask = divisor.rich_compare(&0.into(), CmpOp::Le)?;
    let data = quietly(|| umath::divide(&products, &divisor))?;
    array_with(data, &MaArrayOpts { mask: mask.into(), ..Default::default() })?.squeeze(None)
}

/// Correlation coefficients of the variables in the rows of `x`: their covariance divided by both
/// standard deviations. These use all observations of a variable, so that there can be
/// coefficients above 1 if some are masked. The result for a single variable is masked.
pub fn corrcoef(x: impl Into<MaArg>) -> Result<MaskedValue> {
    corrcoef_with(x, &MaCorrcoefOpts::default())
}

/// `np.ma.corrcoef(x, y, rowvar, allow_masked)`
pub fn corrcoef_with(x: impl Into<MaArg>, opts: &MaCorrcoefOpts) -> Result<MaskedValue> {
    let MaCorrcoefOpts { y, rowvar, allow_masked, __more: () } = opts;
    let opts = MaCovOpts {
        y: y.clone(),
        rowvar: *rowvar,
        allow_masked: *allow_masked,
        ..Default::default()
    };
    let mut corr = cov_with(x, &opts)?;
    let std = match diagonal(&corr).and_then(|variances| SQRT.call(variances)) {
        Ok(std) => std,
        Err(e) if e.kind() == ErrorKind::Value => return Ok(MASKED.into()),
        Err(e) => return Err(e),
    };
    corr.itruediv(MULTIPLY.outer(&std, &std)?)?;
    Ok(corr.into())
}


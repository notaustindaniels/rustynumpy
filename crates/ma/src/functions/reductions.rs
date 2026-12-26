//! Sums, products and logical reductions (`MaskedArray.sum` and its neighbours in `ma/core.py`).

use rustynumpy_core::dtype::TypeArg;
use rustynumpy_core::index::funcs::DiagonalOpts;
use rustynumpy_core::reductions::{
    AnyOpts, CumsumOpts, RoundOpts, SumOpts, TraceOpts, power_of_ten,
};
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{Axis, DType, NdArray, Result, bail, ufuncs};

use super::args::{MaOut, any_true, data_of, masked_of, set_out_mask};
use super::ufuncs::unary;
use super::wrap::{MaUFuncOpts, call_ufunc};
use crate::masks::{Mask, check_mask_axis};
use crate::{MaArg, MaskedArray, MaskedValue};

/// Keyword arguments of [`sum_with`], [`prod_with`] and [`mean_with`](super::mean_with).
#[derive(Clone, Debug, Default)]
pub struct MaSumOpts {
    /// Dtype to compute with and of the result, by default as for plain arrays.
    pub dtype: Option<TypeArg>,
    pub out: Option<MaOut>,
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Keyword arguments of [`all_with`] and [`any_with`].
#[derive(Clone, Debug, Default)]
pub struct MaAnyOpts {
    pub out: Option<MaOut>,
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Keyword arguments of [`cumsum_with`] and [`cumprod_with`].
#[derive(Clone, Debug, Default)]
pub struct MaCumsumOpts {
    /// Dtype to compute with and of the result, by default as for plain arrays.
    pub dtype: Option<TypeArg>,
    pub out: Option<MaOut>,
    #[doc(hidden)]
    pub __more: (),
}

/// Keyword arguments of [`trace_with`].
#[derive(Clone, Debug)]
pub struct MaTraceOpts {
    /// Which diagonal: positive ones are above the main diagonal, negative ones below.
    pub offset: isize,
    /// The axes that span the matrices, by default 0 and 1.
    pub axis1: isize,
    pub axis2: isize,
    /// Dtype of the result. As in NumPy, this is `float64` unless something else is asked for,
    /// also for integers.
    pub dtype: Option<DType>,
    pub out: Option<MaOut>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MaTraceOpts {
    fn default() -> Self {
        MaTraceOpts { offset: 0, axis1: 0, axis2: 1, dtype: None, out: None, __more: () }
    }
}

/// Keyword arguments of [`round_with`].
#[derive(Clone, Debug, Default)]
pub struct MaRoundOpts {
    pub out: Option<MaOut>,
    #[doc(hidden)]
    pub __more: (),
}

/// A reduced array with its mask: a scalar or `masked` if no axis is left.
pub(super) fn reduced(result: NdArray, mask: &Mask) -> Result<MaskedValue> {
    if result.ndim() == 0 {
        return Ok(if any_true(mask)? { MaskedValue::Masked } else { MaskedValue::Value(result) });
    }
    let mut result = MaskedArray::from_ndarray(result)?;
    result.set_mask(mask)?;
    Ok(result.into())
}

impl MaskedArray {
    /// Sum of the elements along `axis`; `None` stands for all axes. Where all are masked, the
    /// result is masked.
    ///
    /// ```
    /// use rustynumpy_ma::MaskedArray;
    /// let x = MaskedArray::with_mask([[1, 2], [3, 4]], [[false, true], [false, true]])?;
    /// assert_eq!(x.sum(None)?.item::<i64>()?, Some(4));
    /// assert_eq!(x.sum(0)?.into_array()?.filled(-1)?.to_vec::<i64>()?, [4, -1]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn sum(&self, axis: impl Into<Axis>) -> Result<MaskedValue> {
        self.sum_with(axis, &MaSumOpts::default())
    }
    /// `x.sum(axis, dtype, out, keepdims)`
    pub fn sum_with(&self, axis: impl Into<Axis>, opts: &MaSumOpts) -> Result<MaskedValue> {
        self.sum_like(0, axis.into(), opts, |a, axis, opts| a.sum_with(axis, opts))
    }

    /// Product of the elements along `axis`: see [`MaskedArray::sum`].
    pub fn prod(&self, axis: impl Into<Axis>) -> Result<MaskedValue> {
        self.prod_with(axis, &MaSumOpts::default())
    }
    /// `x.prod(axis, dtype, out, keepdims)`
    pub fn prod_with(&self, axis: impl Into<Axis>, opts: &MaSumOpts) -> Result<MaskedValue> {
        self.sum_like(1, axis.into(), opts, |a, axis, opts| a.prod_with(axis, opts))
    }

    fn sum_like(
        &self,
        neutral: i64,
        axis: Axis,
        opts: &MaSumOpts,
        f: impl FnOnce(&NdArray, Axis, &SumOpts) -> Result<NdArray>,
    ) -> Result<MaskedValue> {
        let MaSumOpts { dtype, out, keepdims, __more: () } = opts;
        let mask = check_mask_axis(self.mask(), axis.clone(), *keepdims)?;
        let opts = SumOpts {
            dtype: dtype.clone(),
            out: out.as_ref().map(|out| out.data().clone()),
            keepdims: *keepdims,
            ..Default::default()
        };
        let result = f(&self.filled(neutral)?, axis, &opts)?;
        match out.clone() {
            None => reduced(result, &mask),
            Some(MaOut::Masked(mut out)) => {
                set_out_mask(&mut out, &mask)?;
                Ok(out.into())
            }
            Some(out) => Ok(out.into()),
        }
    }

    /// Are all elements along `axis` true? `None` stands for all axes. Masked elements do not
    /// count.
    pub fn all(&self, axis: impl Into<Axis>) -> Result<MaskedValue> {
        self.all_with(axis, &MaAnyOpts::default())
    }
    /// `x.all(axis, out, keepdims)`
    pub fn all_with(&self, axis: impl Into<Axis>, opts: &MaAnyOpts) -> Result<MaskedValue> {
        self.any_like(true, axis.into(), opts, |a, axis, opts| a.all_with(axis, opts))
    }

    /// Is an element along `axis` true? `None` stands for all axes. Masked elements do not count.
    pub fn any(&self, axis: impl Into<Axis>) -> Result<MaskedValue> {
        self.any_with(axis, &MaAnyOpts::default())
    }
    /// `x.any(axis, out, keepdims)`
    pub fn any_with(&self, axis: impl Into<Axis>, opts: &MaAnyOpts) -> Result<MaskedValue> {
        self.any_like(false, axis.into(), opts, |a, axis, opts| a.any_with(axis, opts))
    }

    fn any_like(
        &self,
        neutral: bool,
        axis: Axis,
        opts: &MaAnyOpts,
        f: impl FnOnce(&NdArray, Axis, &AnyOpts) -> Result<NdArray>,
    ) -> Result<MaskedValue> {
        let MaAnyOpts { out, keepdims, __more: () } = opts;
        let mask = check_mask_axis(self.mask(), axis.clone(), *keepdims)?;
        let opts = AnyOpts {
            out: out.as_ref().map(|out| out.data().clone()),
            keepdims: *keepdims,
            ..Default::default()
        };
        let result = f(&self.filled(neutral)?, axis, &opts)?;
        match out.clone() {
            None => reduced(result, &mask),
            Some(MaOut::Masked(mut out)) => {
                if out.ndim() > 0 || any_true(&mask)? {
                    out.set_mask(&mask)?;
                }
                Ok(out.into())
            }
            Some(out) => Ok(out.into()),
        }
    }

    /// Sums of more and more elements along `axis`; `None` stands for the flattened array. Masked
    /// elements count as 0 and stay masked.
    pub fn cumsum(&self, axis: impl Into<Axis>) -> Result<MaskedValue> {
        self.cumsum_with(axis, &MaCumsumOpts::default())
    }
    /// `x.cumsum(axis, dtype, out)`
    pub fn cumsum_with(&self, axis: impl Into<Axis>, opts: &MaCumsumOpts) -> Result<MaskedValue> {
        self.cumulative(0, axis.into(), opts, |a, axis, opts| a.cumsum_with(axis, opts))
    }

    /// Products of more and more elements along `axis`: see [`MaskedArray::cumsum`]. Masked
    /// elements count as 1.
    pub fn cumprod(&self, axis: impl Into<Axis>) -> Result<MaskedValue> {
        self.cumprod_with(axis, &MaCumsumOpts::default())
    }
    /// `x.cumprod(axis, dtype, out)`
    pub fn cumprod_with(&self, axis: impl Into<Axis>, opts: &MaCumsumOpts) -> Result<MaskedValue> {
        self.cumulative(1, axis.into(), opts, |a, axis, opts| a.cumprod_with(axis, opts))
    }

    fn cumulative(
        &self,
        neutral: i64,
        axis: Axis,
        opts: &MaCumsumOpts,
        f: impl FnOnce(&NdArray, Axis, &CumsumOpts) -> Result<NdArray>,
    ) -> Result<MaskedValue> {
        let MaCumsumOpts { dtype, out, __more: () } = opts;
        let opts = CumsumOpts {
            dtype: dtype.clone(),
            out: out.as_ref().map(|out| out.data().clone()),
            ..Default::default()
        };
        let result = f(&self.filled(neutral)?, axis, &opts)?;
        let mut result = match out.clone() {
            None => MaskedArray::from_ndarray(result)?,
            Some(MaOut::Masked(out)) => out,
            Some(out) => return Ok(out.into()),
        };
        result.set_mask(self.mask())?;
        Ok(result.into())
    }

    /// Sum of the elements on the diagonal of the first two axes. Masked elements count as 0.
    pub fn trace(&self) -> Result<MaskedValue> {
        self.trace_with(&MaTraceOpts::default())
    }
    /// `x.trace(offset, axis1, axis2, dtype, out)`. Without a mask, the result is a new array even
    /// if `out` is given.
    pub fn trace_with(&self, opts: &MaTraceOpts) -> Result<MaskedValue> {
        let MaTraceOpts { offset, axis1, axis2, ref dtype, ref out, __more: () } = *opts;
        let dtype = dtype.clone().unwrap_or(DType::F64);
        let data_out = out.as_ref().map(|out| out.data().clone());
        if self.mask().is_nomask() {
            let opts = TraceOpts { offset, axis1, axis2, out: data_out, ..Default::default() };
            let result = self.data().trace_with(&opts)?;
            return match out {
                Some(MaOut::Masked(out)) => Ok(out.astype(dtype)?.into()),
                Some(MaOut::Array(out)) => Ok(MaskedValue::Value(out.astype(dtype)?)),
                None if result.ndim() == 0 => Ok(MaskedValue::Value(result.astype(dtype)?)),
                None => {
                    let result = MaskedArray::wrap(result, Mask::NoMask, self)?;
                    Ok(result.astype(dtype)?.into())
                }
            };
        }
        let opts = DiagonalOpts { offset, axis1, axis2, ..Default::default() };
        let diagonal = self.diagonal_with(&opts)?.astype(dtype)?.filled(0)?;
        let opts = SumOpts { out: data_out, ..Default::default() };
        let result = diagonal.sum_with(-1, &opts)?;
        Ok(match out {
            Some(out) => out.clone().into(),
            None => MaskedValue::Value(result),
        })
    }

    /// Round to the given number of decimals, as [`NdArray::round`] does. The result shares the
    /// mask.
    pub fn round(&self, decimals: i32) -> Result<MaskedValue> {
        self.round_with(decimals, &MaRoundOpts::default())
    }
    /// `x.round(decimals, out)`
    pub fn round_with(&self, decimals: i32, opts: &MaRoundOpts) -> Result<MaskedValue> {
        let result = round_data(self.data(), decimals, opts.out.as_ref())?;
        match (&opts.out, result) {
            (None, result) if result.data().ndim() == 0 => Ok(match any_true(self.mask())? {
                true => MaskedValue::Masked,
                false => result.into(),
            }),
            (None, result) => {
                Ok(MaskedArray::wrap(result.data().clone(), self.mask().clone(), self)?.into())
            }
            (Some(_), MaOut::Masked(mut out)) => {
                out.set_mask(self.mask())?;
                Ok(out.into())
            }
            (Some(_), out) => Ok(out.into()),
        }
    }
}

/// `a.round(decimals, out)`, which calls ufuncs with `out`. These change its mask if it has one.
fn round_data(a: &NdArray, decimals: i32, out: Option<&MaOut>) -> Result<MaOut> {
    let Some(MaOut::Masked(out)) = out else {
        let out = out.map(|out| out.data().clone());
        let opts = RoundOpts { out, ..Default::default() };
        return Ok(MaOut::Array(a.round_with(decimals, &opts)?));
    };
    if out.size() != a.size() {
        bail!(Value, "invalid output shape");
    }
    if a.dtype().num().is_complex() {
        // NumPy notices this when it has a result for the real part.
        a.real()?.round(decimals)?;
        bail!(Attribute, "property 'real' of 'MaskedArray' object has no setter");
    }
    if a.dtype().num().is_integer() && decimals >= 0 {
        // No ufunc that could change the mask.
        let data = RoundOpts { out: Some(out.data().clone()), ..Default::default() };
        a.round_with(decimals, &data)?;
        return Ok(MaOut::Masked(out.clone()));
    }
    let step = |ufunc, inputs: &[MaArg], out: &MaskedArray| {
        let opts = MaUFuncOpts { out: Some(out.into()), ..Default::default() };
        call_ufunc(ufunc, inputs, &opts)?.pop().expect("one output").into_array()
    };
    if decimals == 0 {
        return Ok(step(&ufuncs::RINT, &[a.into()], out)?.into());
    }
    let (scale, unscale) = match decimals > 0 {
        true => (&ufuncs::MULTIPLY, &ufuncs::DIVIDE),
        false => (&ufuncs::DIVIDE, &ufuncs::MULTIPLY),
    };
    let factor = power_of_ten(decimals.unsigned_abs());
    // The mask can change from step to step.
    let result = step(scale, &[a.into(), factor.into()], out)?;
    let result = step(&ufuncs::RINT, &[(&result).into()], &result)?;
    Ok(step(unscale, &[(&result).into(), factor.into()], &result)?.into())
}

macro_rules! functions {
    ($($name:ident $name_with:ident $method:ident $method_with:ident $Opts:ident;)*) => {$(
        #[doc = concat!("[`MaskedArray::", stringify!($method), "`] for anything that converts to \
                         a masked array.")]
        pub fn $name(a: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<MaskedValue> {
            masked_of(a)?.$method(axis)
        }
        #[doc = concat!("[`MaskedArray::", stringify!($method_with), "`] for anything that \
                         converts to a masked array.")]
        pub fn $name_with(
            a: impl Into<MaArg>,
            axis: impl Into<Axis>,
            opts: &$Opts,
        ) -> Result<MaskedValue> {
            masked_of(a)?.$method_with(axis, opts)
        }
    )*};
}
functions! {
    sum sum_with sum sum_with MaSumOpts;
    prod prod_with prod prod_with MaSumOpts;
    product product_with prod prod_with MaSumOpts;
    all all_with all all_with MaAnyOpts;
    any any_with any any_with MaAnyOpts;
    cumsum cumsum_with cumsum cumsum_with MaCumsumOpts;
    cumprod cumprod_with cumprod cumprod_with MaCumsumOpts;
}

/// [`MaskedArray::trace`] for anything that converts to a masked array.
pub fn trace(a: impl Into<MaArg>) -> Result<MaskedValue> {
    masked_of(a)?.trace()
}
/// [`MaskedArray::trace_with`] for anything that converts to a masked array.
pub fn trace_with(a: impl Into<MaArg>, opts: &MaTraceOpts) -> Result<MaskedValue> {
    masked_of(a)?.trace_with(opts)
}

/// Round to the given number of decimals: [`MaskedArray::round`] for masked arrays. Others give
/// plain arrays.
pub fn round(a: impl Into<MaArg>, decimals: i32) -> Result<MaskedValue> {
    round_with(a, decimals, &MaRoundOpts::default())
}
/// `np.ma.round(a, decimals, out)`. An `out` with a mask shares that of `a` afterwards.
pub fn round_with(a: impl Into<MaArg>, decimals: i32, opts: &MaRoundOpts) -> Result<MaskedValue> {
    let a = a.into();
    if opts.out.is_none() {
        return match a.as_masked_array() {
            Some(x) => x.round(decimals),
            None => Ok(MaskedValue::Value(data_of(&a)?.round(decimals)?)),
        };
    }
    Ok(match round_data(&data_of(&a)?, decimals, opts.out.as_ref())? {
        MaOut::Masked(mut out) => {
            out.set_raw_mask(a.mask());
            out.into()
        }
        out => out.into(),
    })
}

/// The deprecated name of [`round`].
pub fn round_(a: impl Into<MaArg>, decimals: i32) -> Result<MaskedValue> {
    round_with_(a, decimals, &MaRoundOpts::default())
}
/// The deprecated name of [`round_with`].
pub fn round_with_(a: impl Into<MaArg>, decimals: i32, opts: &MaRoundOpts) -> Result<MaskedValue> {
    let message = "numpy.ma.round_ is deprecated. Use numpy.ma.round instead.";
    warnings::warn(Category::Deprecation, message)?;
    round_with(a, decimals, opts)
}

/// Round to the given number of decimals, with a masked array as result: `np.ma.around(a,
/// decimals)`.
pub fn around(a: impl Into<MaArg>, decimals: i32) -> Result<MaskedValue> {
    around_with(a, decimals, &MaRoundOpts::default())
}
/// `np.ma.around(a, decimals, out)`
pub fn around_with(a: impl Into<MaArg>, decimals: i32, opts: &MaRoundOpts) -> Result<MaskedValue> {
    unary(&a.into(), None, |d| round_data(d, decimals, opts.out.as_ref()))
}

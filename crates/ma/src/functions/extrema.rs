//! Smallest and largest elements (`MaskedArray.min` and its neighbours, `_extrema_operation` in
//! `ma/core.py`).

use std::sync::LazyLock;

use rustynumpy_core::create::ArrayOpts;
use rustynumpy_core::reductions::{ArgmaxOpts, MaxOpts};
use rustynumpy_core::ufunc::UFunc;
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{Axis, Casting, NdArray, Operand, Result, bail, ufuncs};

use super::args::{
    MaOut, any_true, copy_where, filled_default_of, masked_of, scalar_type_name, set_out_mask,
    subtract_scalars, with_raw_mask,
};
use super::selection::where_;
use super::ufuncs::{self as masked, outer_mask};
use super::wrap::{MaUFuncOpts, call_ufunc};
use crate::array::{maximum_fill_value, minimum_fill_value};
use crate::masks::{Mask, check_mask_axis};
use crate::{MaArg, MaskedArray, MaskedValue};

/// Which of the two ends.
#[derive(Clone, Copy, Debug, PartialEq)]
enum End {
    Min,
    Max,
}

impl End {
    /// What loses against every element.
    fn filler(self, a: &MaskedArray) -> Result<Option<MaArg>> {
        let filler = match self {
            End::Min => minimum_fill_value(a)?,
            End::Max => maximum_fill_value(a)?,
        };
        Ok(filler.map(MaArg::from))
    }
}

/// `x.filled(value)`, where `None` is the fill value of the array.
pub(super) fn filled_or_default(x: &MaskedArray, value: Option<MaArg>) -> Result<NdArray> {
    match value {
        Some(value) => x.filled(value),
        None => x.filled_default(),
    }
}

/// Keyword arguments of [`min_with`], [`max_with`] and [`ptp_with`].
#[derive(Clone, Debug, Default)]
pub struct MaMinOpts {
    pub out: Option<MaOut>,
    /// What takes the place of masked elements during the search. By default the value of the
    /// dtype that never wins.
    pub fill_value: Option<MaArg>,
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Keyword arguments of [`argmin_with`] and [`argmax_with`].
#[derive(Clone, Debug, Default)]
pub struct MaArgminOpts {
    /// What takes the place of masked elements during the search: see [`MaMinOpts::fill_value`].
    pub fill_value: Option<MaArg>,
    pub out: Option<NdArray>,
    /// Keep the axis in the result, with length 1.
    pub keepdims: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl MaskedArray {
    /// The smallest element along `axis`; `None` stands for all axes.
    ///
    /// ```
    /// use rustynumpy_ma::MaskedArray;
    /// let x = MaskedArray::with_mask([[3, 1], [5, 4]], [[false, true], [false, false]])?;
    /// assert_eq!(x.min(None)?.item::<i64>()?, Some(3));
    /// assert_eq!(x.min(0)?.into_array()?.data().to_vec::<i64>()?, [3, 4]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn min(&self, axis: impl Into<Axis>) -> Result<MaskedValue> {
        self.min_with(axis, &MaMinOpts::default())
    }
    /// `x.min(axis, out, fill_value, keepdims)`
    pub fn min_with(&self, axis: impl Into<Axis>, opts: &MaMinOpts) -> Result<MaskedValue> {
        self.extremum(End::Min, axis.into(), opts)
    }

    /// The largest element along `axis`; `None` stands for all axes.
    pub fn max(&self, axis: impl Into<Axis>) -> Result<MaskedValue> {
        self.max_with(axis, &MaMinOpts::default())
    }
    /// `x.max(axis, out, fill_value, keepdims)`
    pub fn max_with(&self, axis: impl Into<Axis>, opts: &MaMinOpts) -> Result<MaskedValue> {
        self.extremum(End::Max, axis.into(), opts)
    }

    fn extremum(&self, end: End, axis: Axis, opts: &MaMinOpts) -> Result<MaskedValue> {
        let MaMinOpts { out, fill_value, keepdims, __more: () } = opts;
        let mask = check_mask_axis(self.mask(), axis.clone(), *keepdims)?;
        let fill_value = match fill_value {
            Some(value) => Some(value.clone()),
            None => end.filler(self)?,
        };
        let data = filled_or_default(self, fill_value)?;
        let max_opts = MaxOpts {
            out: out.as_ref().map(|out| out.data().clone()),
            keepdims: *keepdims,
            ..Default::default()
        };
        let result = match end {
            End::Min => data.min_with(axis, &max_opts)?,
            End::Max => data.max_with(axis, &max_opts)?,
        };
        match out.clone() {
            None if result.ndim() == 0 => Ok(match any_true(&mask)? {
                true => MaskedValue::Masked,
                false => MaskedValue::Value(result),
            }),
            None => {
                let mut result = MaskedArray::from_ndarray(result)?;
                result.set_mask(&mask)?;
                if let Mask::Array(m) = &mask
                    && m.ndim() > 0
                {
                    copy_where(result.data(), result.fill_value()?, m)?;
                }
                Ok(result.into())
            }
            Some(MaOut::Masked(mut out)) => {
                set_out_mask(&mut out, &mask)?;
                Ok(out.into())
            }
            Some(MaOut::Array(out)) => {
                if matches!(out.dtype().kind(), 'b' | 'i' | 'u') {
                    bail!(Mask, "Masked data information would be lost in one or more location.");
                }
                let mask = mask.as_array().cloned().unwrap_or_else(|| NdArray::from_elem(false));
                copy_where(&out, f64::NAN, &mask)?;
                Ok(MaskedValue::Value(out))
            }
        }
    }

    /// The distance from the smallest to the largest element along `axis`; `None` stands for all
    /// axes. It wraps around for integers, with a warning if the result is a single number.
    pub fn ptp(&self, axis: impl Into<Axis>) -> Result<MaskedValue> {
        self.ptp_with(axis, &MaMinOpts::default())
    }
    /// `x.ptp(axis, out, fill_value, keepdims)`
    pub fn ptp_with(&self, axis: impl Into<Axis>, opts: &MaMinOpts) -> Result<MaskedValue> {
        let axis = axis.into();
        let without_out = MaMinOpts { out: None, ..opts.clone() };
        let Some(out) = &opts.out else {
            let max = self.max_with(axis.clone(), opts)?;
            let min = self.min_with(axis, opts)?;
            return Ok(match (max, &min) {
                (MaskedValue::Array(mut max), min) => {
                    max.isub(min)?;
                    max.into()
                }
                (MaskedValue::Value(max), MaskedValue::Value(min)) => {
                    MaskedValue::Value(subtract_scalars(&max, min)?)
                }
                (max, _) => max,
            });
        };
        let mut out = out.clone();
        let max = self.max_with(axis.clone(), opts)?;
        // The new mask of the array for the result is part of the handle.
        if let (MaOut::Masked(out), MaskedValue::Array(max)) = (&mut out, &max) {
            *out = max.clone();
        }
        out.set_flat(&max)?;
        let min = self.min_with(axis, &without_out)?;
        let opts =
            MaUFuncOpts { out: Some(out.clone()), casting: Casting::Unsafe, ..Default::default() };
        let current = MaArg::from(MaskedValue::from(out));
        let mut result = call_ufunc(&ufuncs::SUBTRACT, &[current, min.into()], &opts)?;
        Ok(result.pop().expect("a ufunc returns all outputs"))
    }

    /// Position of the smallest element along `axis`, the first one if there are several. `None`
    /// stands for the flattened array. If everything is masked, this is 0.
    pub fn argmin(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        self.argmin_with(axis, &MaArgminOpts::default())
    }
    /// `x.argmin(axis, fill_value, out, keepdims=keepdims)`
    pub fn argmin_with(&self, axis: impl Into<Axis>, opts: &MaArgminOpts) -> Result<NdArray> {
        self.arg_extremum(End::Min, axis.into(), opts)
    }

    /// Position of the largest element along `axis`: see [`MaskedArray::argmin`].
    pub fn argmax(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        self.argmax_with(axis, &MaArgminOpts::default())
    }
    /// `x.argmax(axis, fill_value, out, keepdims=keepdims)`
    pub fn argmax_with(&self, axis: impl Into<Axis>, opts: &MaArgminOpts) -> Result<NdArray> {
        self.arg_extremum(End::Max, axis.into(), opts)
    }

    fn arg_extremum(&self, end: End, axis: Axis, opts: &MaArgminOpts) -> Result<NdArray> {
        let MaArgminOpts { fill_value, out, keepdims, __more: () } = opts;
        let fill_value = match fill_value {
            Some(value) => Some(value.clone()),
            None => end.filler(self)?,
        };
        let data = filled_or_default(self, fill_value)?;
        let opts = ArgmaxOpts { out: out.clone(), keepdims: *keepdims, ..Default::default() };
        match end {
            End::Min => data.argmin_with(axis, &opts),
            End::Max => data.argmax_with(axis, &opts),
        }
    }
}

macro_rules! functions {
    ($($name:ident $name_with:ident $Opts:ident $Out:ty;)*) => {$(
        #[doc = concat!("[`MaskedArray::", stringify!($name), "`] for anything that converts to a \
                         masked array.")]
        pub fn $name(a: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<$Out> {
            masked_of(a)?.$name(axis)
        }
        #[doc = concat!("[`MaskedArray::", stringify!($name_with), "`] for anything that converts \
                         to a masked array.")]
        pub fn $name_with(
            a: impl Into<MaArg>,
            axis: impl Into<Axis>,
            opts: &$Opts,
        ) -> Result<$Out> {
            masked_of(a)?.$name_with(axis, opts)
        }
    )*};
}
functions! {
    min min_with MaMinOpts MaskedValue;
    max max_with MaMinOpts MaskedValue;
    ptp ptp_with MaMinOpts MaskedValue;
    argmin argmin_with MaArgminOpts NdArray;
    argmax argmax_with MaArgminOpts NdArray;
}

/// Keyword arguments of [`amax_with`] and [`amin_with`].
#[derive(Clone, Debug, Default)]
pub struct MaAmaxOpts {
    pub out: Option<MaOut>,
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    /// A bound for the result. Masked arrays do not have this.
    pub initial: rustynumpy_core::ufunc::Initial,
    /// A boolean array: the elements to include. Masked arrays do not have this.
    pub where_: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// `np.ma.amax` and `np.ma.amin` are the functions of NumPy.
fn numpy_extremum(a: MaArg, end: End, axis: Axis, opts: &MaAmaxOpts) -> Result<MaskedValue> {
    let MaAmaxOpts { out, keepdims, initial, where_, __more: () } = opts;
    let Some(x) = a.as_masked_array() else {
        let max_opts = MaxOpts {
            out: out.as_ref().map(|out| out.data().clone()),
            keepdims: *keepdims,
            initial: initial.clone(),
            where_: where_.clone(),
            ..Default::default()
        };
        let data = super::args::data_of(&a)?;
        let result = match end {
            End::Min => data.min_with(axis, &max_opts)?,
            End::Max => data.max_with(axis, &max_opts)?,
        };
        return Ok(match out {
            // The mask of the array is not touched.
            Some(out) => out.clone().into(),
            None => MaskedValue::Value(result),
        });
    };
    let name = if end == End::Min { "min" } else { "max" };
    for (given, keyword) in [
        (!matches!(initial, rustynumpy_core::ufunc::Initial::Default), "initial"),
        (where_.is_some(), "where"),
    ] {
        if given {
            bail!(Type, "MaskedArray.{name}() got an unexpected keyword argument '{keyword}'");
        }
    }
    let opts = MaMinOpts { out: out.clone(), keepdims: *keepdims, ..Default::default() };
    x.extremum(end, axis, &opts)
}

/// The largest element (`np.amax`): [`max`] for masked arrays. Others give a plain array.
pub fn amax(a: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<MaskedValue> {
    numpy_extremum(a.into(), End::Max, axis.into(), &MaAmaxOpts::default())
}
/// `np.amax(a, axis, out, keepdims, initial, where)`
pub fn amax_with(
    a: impl Into<MaArg>,
    axis: impl Into<Axis>,
    opts: &MaAmaxOpts,
) -> Result<MaskedValue> {
    numpy_extremum(a.into(), End::Max, axis.into(), opts)
}
/// The smallest element (`np.amin`): [`min`] for masked arrays. Others give a plain array.
pub fn amin(a: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<MaskedValue> {
    numpy_extremum(a.into(), End::Min, axis.into(), &MaAmaxOpts::default())
}
/// `np.amin(a, axis, out, keepdims, initial, where)`
pub fn amin_with(
    a: impl Into<MaArg>,
    axis: impl Into<Axis>,
    opts: &MaAmaxOpts,
) -> Result<MaskedValue> {
    numpy_extremum(a.into(), End::Min, axis.into(), opts)
}

/// `np.ma.maximum` or `np.ma.minimum`.
#[derive(Debug)]
pub struct MaskedExtremum {
    ufunc: &'static LazyLock<UFunc>,
    end: End,
}

/// `np.ma.maximum`
pub static MAXIMUM: MaskedExtremum = MaskedExtremum { ufunc: &ufuncs::MAXIMUM, end: End::Max };
/// `np.ma.minimum`
pub static MINIMUM: MaskedExtremum = MaskedExtremum { ufunc: &ufuncs::MINIMUM, end: End::Min };

/// The larger one of two elements: `np.ma.maximum(a, b)`.
pub fn maximum(a: impl Into<MaArg>, b: impl Into<MaArg>) -> Result<MaskedArray> {
    MAXIMUM.call(a, b)
}
/// The smaller one of two elements: `np.ma.minimum(a, b)`.
pub fn minimum(a: impl Into<MaArg>, b: impl Into<MaArg>) -> Result<MaskedArray> {
    MINIMUM.call(a, b)
}

impl MaskedExtremum {
    /// The ufunc behind `reduce` and `outer`.
    pub fn ufunc(&self) -> &'static UFunc {
        self.ufunc
    }

    /// The larger or smaller one of two elements: `np.ma.maximum(a, b)`. This is always an array.
    pub fn call(&self, a: impl Into<MaArg>, b: impl Into<MaArg>) -> Result<MaskedArray> {
        let (a, b) = (a.into(), b.into());
        let first = match self.end {
            End::Max => masked::GREATER.call(&a, &b)?,
            End::Min => masked::LESS.call(&a, &b)?,
        };
        where_(first, a, b)
    }

    /// `np.ma.maximum.reduce(target)`: over all axes, with a warning if there is more than one, as
    /// this is going to change in NumPy.
    pub fn reduce(&self, target: impl Into<MaArg>) -> Result<MaskedValue> {
        let target = target.into();
        let data = target.to_ndarray()?;
        if data.ndim() <= 1 {
            return self.reduce_axis(target, 0);
        }
        let name = self.ufunc.name();
        warnings::warn(
            Category::MaskedArrayFuture,
            &format!(
                "In the future the default for ma.{name}.reduce will be axis=0, not the current \
                 None, to match np.{name}.reduce. Explicitly pass 0 or None to silence this \
                 warning."
            ),
        )?;
        self.reduce_axis(target, None)
    }

    /// `np.ma.maximum.reduce(target, axis)`. `None` stands for all axes. In contrast to
    /// [`MaskedArray::max`], masked results keep the data that masked elements were replaced
    /// with, and are arrays without dimensions in place of `masked`.
    pub fn reduce_axis(
        &self,
        target: impl Into<MaArg>,
        axis: impl Into<Axis>,
    ) -> Result<MaskedValue> {
        let (target, axis) = (target.into(), axis.into());
        let Some(x) = target.as_masked_array() else {
            let data = target.to_ndarray_with(&ArrayOpts { copy: None, ..Default::default() })?;
            return Ok(MaskedValue::Value(self.ufunc.reduce(&data, axis)?));
        };
        let Mask::Array(m) = x.mask() else {
            return Ok(
                MaskedArray::wrap(self.ufunc.reduce(x.data(), axis)?, Mask::NoMask, &x)?.into()
            );
        };
        let data = filled_or_default(&x, self.end.filler(&x)?)?;
        let result = self.ufunc.reduce(&data, axis.clone())?;
        let mask = ufuncs::LOGICAL_AND.reduce(m, axis)?;
        // NumPy's scalar `False` is `nomask`.
        let mask = match mask.ndim() == 0 && !mask.item::<bool>()? {
            true => Mask::NoMask,
            false => Mask::Array(mask),
        };
        Ok(with_raw_mask(result, mask)?.into())
    }

    /// The larger or smaller one of all pairs of elements: `np.ma.maximum.outer(a, b)`. As in
    /// NumPy, two single elements are an error.
    pub fn outer(&self, a: impl Into<MaArg>, b: impl Into<MaArg>) -> Result<MaskedValue> {
        let (a, b) = (&a.into(), &b.into());
        let mask = outer_mask(a, b)?;
        let (da, db): (Operand, Operand) =
            (filled_default_of(a)?.into(), filled_default_of(b)?.into());
        let result = self.ufunc.outer(da, db)?;
        if result.ndim() == 0 {
            bail!(
                Attribute,
                "'{}' object has no attribute '_mask' and no __dict__ for setting new attributes",
                scalar_type_name(result.dtype(), true)
            );
        }
        Ok(with_raw_mask(result, mask)?.into())
    }
}

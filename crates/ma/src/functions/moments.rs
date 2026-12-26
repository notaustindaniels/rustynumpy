//! Mean, variance and standard deviation (`MaskedArray.mean` and its neighbours in `ma/core.py`,
//! `_mean` and `_var` in `_core/_methods.py`).

use rustynumpy_core::array::expand_dims;
use rustynumpy_core::dtype::{TypeArg, TypeNum};
use rustynumpy_core::errstate::FpFlags;
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::ufunc::{ReduceOpts, UFunc};
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{
    Axis, Casting, DType, NdArray, Operand, Result, bail, errstate, ufuncs, umath,
};

use super::args::{MaOut, copy_where, data_of, masked_of, set_out_mask};
use super::reductions::MaSumOpts;
use super::ufuncs as masked;
use super::wrap::{MaUFuncOpts, apply, call_ufunc};
use crate::array::MaCountOpts;
use crate::masks::{Mask, mask_or};
use crate::{MaArg, MaskedArray, MaskedValue};

/// Keyword arguments of [`var_with`] and [`std_with`].
#[derive(Clone, Debug)]
pub struct MaVarOpts {
    /// Dtype to compute with and of the result. By default that of the array, but `float64`
    /// for integers.
    pub dtype: Option<TypeArg>,
    pub out: Option<MaOut>,
    /// Delta degrees of freedom: the sum is divided by the number of elements minus `ddof`.
    pub ddof: Operand,
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    /// The mean of the elements, as `mean` returns it with `keepdims`. As in NumPy, `std` does not
    /// use it.
    pub mean: Option<MaArg>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MaVarOpts {
    fn default() -> Self {
        MaVarOpts {
            dtype: None,
            out: None,
            ddof: 0.into(),
            keepdims: false,
            mean: None,
            __more: (),
        }
    }
}

/// `a op b` for two scalars of NumPy, whose errors carry names of their own.
fn scalar_math(ufunc: &UFunc, name: &str, a: &NdArray, b: impl Into<Operand>) -> Result<NdArray> {
    let (mut out, flags) = ufunc.call_status(&[a.into(), b.into()], &Default::default())?;
    errstate::report(name, flags)?;
    Ok(out.pop().expect("a ufunc returns all outputs"))
}

/// `a * b` for two scalars of NumPy. In contrast to the loops of the ufunc, this reports the
/// overflow of integers. It never fuses operations for complex numbers, which matters for the
/// errors of infinite ones.
fn scalar_product(a: &NdArray, b: impl Into<Operand>) -> Result<NdArray> {
    const NAME: &str = "scalar multiply";
    let b = b.into();
    if !a.dtype().num().is_complex() {
        let out = scalar_math(&ufuncs::MULTIPLY, NAME, a, b.clone())?;
        if out.dtype().num().is_integer() {
            let whole = |x: &NdArray| -> Result<i128> {
                Ok(match x.dtype().kind() {
                    'u' => x.item::<u64>()?.into(),
                    _ => x.item::<i64>()?.into(),
                })
            };
            if whole(a)?.checked_mul(whole(&b.to_array()?)?) != Some(whole(&out)?) {
                errstate::report(NAME, FpFlags::OVERFLOW)?;
            }
        }
        return Ok(out);
    }
    let b = b.to_array()?.astype(a.dtype())?;
    let mut flags = FpFlags::default();
    let mut math = |ufunc: &UFunc, a: NdArray, b: NdArray| -> Result<NdArray> {
        let (mut out, new) = ufunc.call_status(&[a.into(), b.into()], &Default::default())?;
        flags |= new;
        Ok(out.pop().expect("a ufunc returns all outputs"))
    };
    let (re, im) = ((a.real()?, b.real()?), (a.imag()?, b.imag()?));
    let real = (
        math(&ufuncs::MULTIPLY, re.0.clone(), re.1.clone())?,
        math(&ufuncs::MULTIPLY, im.0.clone(), im.1.clone())?,
    );
    let imag = (math(&ufuncs::MULTIPLY, re.0, im.1)?, math(&ufuncs::MULTIPLY, im.0, re.1)?);
    let out = NdArray::zeros((), a.dtype())?;
    out.real()?.assign(&math(&ufuncs::SUBTRACT, real.0, real.1)?)?;
    out.imag()?.assign(&math(&ufuncs::ADD, imag.0, imag.1)?)?;
    errstate::report(NAME, flags)?;
    Ok(out)
}

/// `a / b` for two scalars of NumPy, which leave it to the ufunc if the result needs another dtype.
fn scalar_quotient(a: &NdArray, b: &NdArray) -> Result<NdArray> {
    let (mut out, flags) =
        ufuncs::DIVIDE.call_status(&[a.into(), b.into()], &Default::default())?;
    let out = out.pop().expect("a ufunc returns all outputs");
    errstate::report(if out.dtype() == a.dtype() { "scalar divide" } else { "divide" }, flags)?;
    Ok(out)
}

/// What `ufunc.reduce` returns for a masked array: its mask is ignored.
fn plain_reduce(x: &MaskedArray, opts: &ReduceOpts) -> Result<MaskedArray> {
    let mut out = MaskedArray::from_ndarray(ufuncs::ADD.reduce_with(x.data(), opts)?)?;
    out.update_from(x)?;
    Ok(out)
}

/// `np.true_divide(x, count, out=x, casting='unsafe')`, which masks infinite quotients.
fn divide_in_place(x: MaOut, count: &NdArray) -> Result<MaOut> {
    let opts = MaUFuncOpts { out: Some(x.clone()), casting: Casting::Unsafe, ..Default::default() };
    let args = [MaArg::from(MaskedValue::from(x)), MaskedValue::Value(count.clone()).into()];
    Ok(match call_ufunc(&ufuncs::DIVIDE, &args, &opts)?.pop() {
        Some(MaskedValue::Array(x)) => x.into(),
        Some(x) => x.data().into(),
        None => unreachable!("a ufunc returns all outputs"),
    })
}

/// `x.sum(axis)` for the result of an operation.
fn sum_value(x: &MaskedValue, axis: Axis, keepdims: bool) -> Result<MaskedValue> {
    match x {
        MaskedValue::Masked => Ok(MaskedValue::Masked),
        MaskedValue::Array(x) => x.sum_with(axis, &MaSumOpts { keepdims, ..Default::default() }),
        x => Ok(MaskedValue::Value(x.data().sum(axis)?)),
    }
}

impl MaskedArray {
    /// Arithmetic mean of the elements along `axis`; `None` stands for all axes. Masked elements do
    /// not count, and where nothing is left, the result is masked.
    ///
    /// ```
    /// use rustynumpy_ma::MaskedArray;
    /// let x = MaskedArray::with_mask([[1.0, 2.0], [3.0, 4.0]], [[false, true], [false, true]])?;
    /// assert_eq!(x.mean(None)?.item::<f64>()?, Some(2.0));
    /// assert_eq!(x.mean(0)?.into_array()?.filled(-1.0)?.to_vec::<f64>()?, [2.0, -1.0]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn mean(&self, axis: impl Into<Axis>) -> Result<MaskedValue> {
        self.mean_with(axis, &MaSumOpts::default())
    }
    /// `x.mean(axis, dtype, out, keepdims)`
    pub fn mean_with(&self, axis: impl Into<Axis>, opts: &MaSumOpts) -> Result<MaskedValue> {
        let MaSumOpts { dtype, out, keepdims, __more: () } = opts;
        let axis = axis.into();
        let result = if self.mask().is_nomask() {
            self.unmasked_mean(axis, dtype.clone(), *keepdims)?
        } else {
            self.masked_mean(axis, dtype.clone(), *keepdims)?
        };
        let Some(mut out) = out.clone() else { return Ok(result) };
        out.set_flat(&result)?;
        if let MaOut::Masked(out) = &mut out {
            set_out_mask(out, &result.mask())?;
        }
        Ok(out.into())
    }

    fn masked_mean(
        &self,
        axis: Axis,
        dtype: Option<TypeArg>,
        keepdims: bool,
    ) -> Result<MaskedValue> {
        let num = self.dtype().num();
        let half = dtype.is_none() && self.dtype().num() == TypeNum::Half;
        let dtype = match dtype {
            None if num.is_integer() || num.is_bool() => Some(DType::F64.to_type_arg()),
            None if half => Some(DType::F32.to_type_arg()),
            dtype => dtype,
        };
        let sum_opts = MaSumOpts { dtype, keepdims, ..Default::default() };
        let sum = self.sum_with(axis.clone(), &sum_opts)?;
        let count = self.count_with(axis, &MaCountOpts { keepdims, ..Default::default() })?;
        if count.ndim() == 0 && count.item::<i64>()? == 0 {
            return Ok(MaskedValue::Masked);
        }
        let result = match &sum {
            MaskedValue::Value(sum) => {
                MaskedValue::Value(scalar_quotient(&scalar_product(sum, 1.0)?, &count)?)
            }
            sum => masked::DIVIDE.call(masked::MULTIPLY.call(sum, 1.0)?, count)?,
        };
        Ok(match result {
            MaskedValue::Value(a) if half => MaskedValue::Value(a.astype(DType::F16)?),
            MaskedValue::Array(a) if half => a.astype(DType::F16)?.into(),
            result => result,
        })
    }

    /// The number of elements that a reduction combines (`_count_reduce_items`).
    fn count_reduced(&self, axis: &Axis) -> Result<NdArray> {
        let items: usize = match axis {
            Axis::None => self.shape().iter().product(),
            axis => {
                // An axis can occur twice, which only the reduction notices.
                let axes = match axis {
                    Axis::One(axis) => vec![*axis],
                    Axis::Many(axes) => axes.to_vec(),
                    Axis::None => unreachable!(),
                };
                let mut items = 1usize;
                for axis in axes {
                    let axis =
                        rustynumpy_core::args::normalize_axis_index(axis, self.ndim(), None)?;
                    items = items.wrapping_mul(self.shape()[axis]);
                }
                items
            }
        };
        Ok(NdArray::from_elem(items as i64))
    }

    /// `ndarray.mean`, whose ufuncs know the domain of the division.
    fn unmasked_mean(
        &self,
        axis: Axis,
        dtype: Option<TypeArg>,
        keepdims: bool,
    ) -> Result<MaskedValue> {
        let count = self.count_reduced(&axis)?;
        if count.item::<i64>()? == 0 {
            warnings::warn(Category::Runtime, "Mean of empty slice")?;
        }
        let num = self.dtype().num();
        let half = dtype.is_none() && self.dtype().num() == TypeNum::Half;
        let dtype = match dtype {
            None if num.is_integer() || num.is_bool() => Some(DType::F64.to_type_arg()),
            None if half => Some(DType::F32.to_type_arg()),
            dtype => dtype,
        };
        let sum = plain_reduce(self, &ReduceOpts { axis, dtype, keepdims, ..Default::default() })?;
        let MaOut::Masked(mut mean) = divide_in_place(sum.into(), &count)? else {
            unreachable!("the output has a mask");
        };
        if half {
            if mean.ndim() == 0 {
                return Ok(MaskedValue::Value(mean.data().astype(DType::F16)?));
            }
            mean = mean.astype(DType::F16)?;
        }
        mean.index(&[])
    }

    /// Variance of the elements along `axis`, the mean of the squared distances from the mean;
    /// `None` stands for all axes. Where no element is left after subtracting
    /// [`ddof`](MaVarOpts::ddof), the result is masked.
    pub fn var(&self, axis: impl Into<Axis>) -> Result<MaskedValue> {
        self.var_with(axis, &MaVarOpts::default())
    }
    /// `x.var(axis, dtype, out, ddof, keepdims, mean)`
    pub fn var_with(&self, axis: impl Into<Axis>, opts: &MaVarOpts) -> Result<MaskedValue> {
        let axis = axis.into();
        let Mask::Array(mask) = self.mask() else {
            let result = self.unmasked_var(axis, opts)?;
            return Ok(match &opts.out {
                Some(MaOut::Masked(_)) => {
                    let mut out = result.into_array()?;
                    out.set_mask(Mask::NoMask)?;
                    out.into()
                }
                Some(_) => result,
                None => result.into_array_item()?,
            });
        };
        let MaVarOpts { dtype, out, ddof, keepdims, mean, __more: () } = opts;
        let keepdims = *keepdims;
        let count =
            self.count_with(axis.clone(), &MaCountOpts { keepdims, ..Default::default() })?;
        let count = umath::subtract(count, ddof.clone())?;
        let mean = match mean {
            Some(mean) => mean.clone(),
            None => {
                let opts = MaSumOpts { dtype: dtype.clone(), keepdims: true, ..Default::default() };
                self.mean_with(axis.clone(), &opts)?.into()
            }
        };
        let distance = masked::SUBTRACT.call(self, mean)?;
        let squares = if self.dtype().num().is_complex() {
            match apply(&ufuncs::ABSOLUTE, &[distance.into()])? {
                MaskedValue::Value(d) => {
                    MaskedValue::Value(scalar_math(&ufuncs::POWER, "scalar power", &d, 2)?)
                }
                d => super::power(d, 2)?,
            }
        } else {
            match distance {
                MaskedValue::Array(mut d) => {
                    d.imul(d.clone())?;
                    d.into()
                }
                MaskedValue::Value(d) => MaskedValue::Value(scalar_product(&d, &d)?),
                d => d,
            }
        };
        let sum = sum_value(&squares, axis.clone(), keepdims)?;
        let var = masked::DIVIDE.call(sum, &count)?;
        let var = match var {
            MaskedValue::Array(var) => {
                let opts = rustynumpy_core::reductions::AnyOpts { keepdims, ..Default::default() };
                let nothing = count.rich_compare(&0.into(), CmpOp::Le)?;
                let mask = mask_or(mask.all_with(axis, &opts)?, nothing)?;
                MaskedArray::wrap(var.data().clone(), mask, self)?.into()
            }
            MaskedValue::Masked => {
                return Ok(match out.clone() {
                    None => MaskedValue::Masked,
                    Some(MaOut::Masked(mut out)) => {
                        out.set_flat(0)?;
                        out.set_mask(true)?;
                        out.into()
                    }
                    Some(MaOut::Array(out)) => {
                        if matches!(out.dtype().kind(), 'b' | 'i' | 'u') {
                            bail!(
                                Mask,
                                "Masked data information would be lost in one or more location."
                            );
                        }
                        copy_where(&out, f64::NAN, &NdArray::from_elem(true))?;
                        MaskedValue::Value(out)
                    }
                });
            }
            var => var,
        };
        let Some(mut out) = out.clone() else { return Ok(var) };
        out.set_flat(&var)?;
        if let MaOut::Masked(out) = &mut out {
            if let MaskedValue::Value(var) = &var {
                bail!(
                    Attribute,
                    "'{}' object has no attribute 'mask'",
                    super::args::scalar_type_name(var.dtype(), true)
                );
            }
            out.set_mask(var.mask())?;
        }
        Ok(out.into())
    }

    /// `ndarray.var` (`_core._methods._var`). The operations on the way find elements outside of
    /// the domain of the division, and mask them.
    fn unmasked_var(&self, axis: Axis, opts: &MaVarOpts) -> Result<MaskedValue> {
        let MaVarOpts { dtype, out, ddof, keepdims, mean, __more: () } = opts;
        let count = self.count_reduced(&axis)?;
        let too_few = umath::greater_equal(ddof.clone(), &count)?;
        if too_few.size() != 1 {
            bail!(
                Value,
                "The truth value of an array with more than one element is ambiguous. Use \
                 a.any() or a.all()"
            );
        }
        if super::args::any(&too_few)? {
            warnings::warn(Category::Runtime, "Degrees of freedom <= 0 for slice")?;
        }
        let num = self.dtype().num();
        let dtype = match dtype {
            None if num.is_integer() || num.is_bool() => Some(DType::F64.to_type_arg()),
            dtype => dtype.clone(),
        };
        let reduce = |out: Option<NdArray>, keepdims: bool| ReduceOpts {
            axis: axis.clone(),
            dtype: dtype.clone(),
            keepdims,
            out,
            ..Default::default()
        };
        let mean = match mean {
            Some(mean) => mean.clone(),
            None => {
                let sum = plain_reduce(self, &reduce(None, true))?;
                MaskedValue::from(divide_in_place(sum.into(), &count)?).into()
            }
        };
        let mut x = apply(&ufuncs::SUBTRACT, &[self.into(), mean])?.into_array()?;
        let in_place = |ufunc: &UFunc, inputs: &[MaArg], out: &MaskedArray| {
            let opts = MaUFuncOpts { out: Some(out.into()), ..Default::default() };
            let mut result = call_ufunc(ufunc, inputs, &opts)?;
            result.pop().expect("a ufunc returns all outputs").into_array()
        };
        if num.is_float() || num.is_integer() {
            x = in_place(&ufuncs::SQUARE, &[(&x).into()], &x)?;
        } else if x.dtype().num().is_complex() && x.dtype().is_native() {
            if !x.mask().is_nomask() {
                // The mask of the parts would need two elements for each one.
                bail!(
                    Value,
                    "Changing the dtype to a subarray type is only supported if the total \
                     itemsize is unchanged"
                );
            }
            let (re, im) = (x.data().real()?, x.data().imag()?);
            // Both parts in one call, which reports an error once.
            let parts = x.data().view_dtype(DType::subarray(re.dtype().clone(), &[2])?)?;
            ufuncs::SQUARE.call_into([(&parts).into()], &parts)?;
            ufuncs::ADD.call_into([(&re).into(), im.into()], &re)?;
            x = MaskedArray::from_ndarray(re)?;
        } else {
            let conjugate = apply(&ufuncs::CONJUGATE, &[(&x).into()])?;
            x = in_place(&ufuncs::MULTIPLY, &[(&x).into(), conjugate.into()], &x)?.real()?;
        }
        let sum = match out {
            None => plain_reduce(&x, &reduce(None, *keepdims))?.into(),
            Some(out) => {
                ufuncs::ADD.reduce_with(x.data(), &reduce(Some(out.data().clone()), *keepdims))?;
                out.clone()
            }
        };
        let count = umath::maximum(umath::subtract(count, ddof.clone())?, 0)?;
        Ok(divide_in_place(sum, &count)?.into())
    }

    /// Standard deviation of the elements along `axis`, the square root of the
    /// [variance](MaskedArray::var).
    pub fn std(&self, axis: impl Into<Axis>) -> Result<MaskedValue> {
        self.std_with(axis, &MaVarOpts::default())
    }
    /// `x.std(axis, dtype, out, ddof, keepdims, mean)`
    pub fn std_with(&self, axis: impl Into<Axis>, opts: &MaVarOpts) -> Result<MaskedValue> {
        // NumPy's method accepts the mean, but does not hand it on.
        let var = self.var_with(axis, &MaVarOpts { mean: None, ..opts.clone() })?;
        if opts.out.is_none() {
            return if var.is_masked() { Ok(var) } else { masked::SQRT.call(var) };
        }
        let out = match &var {
            MaskedValue::Array(out) => MaOut::from(out),
            out => out.data().into(),
        };
        let opts = MaUFuncOpts { out: Some(out), casting: Casting::Unsafe, ..Default::default() };
        let mut std = call_ufunc(&ufuncs::POWER, &[var.into(), 0.5.into()], &opts)?;
        Ok(std.pop().expect("a ufunc returns all outputs"))
    }

    /// Distances of the elements from their [mean](MaskedArray::mean) along `axis`; `None`
    /// stands for all axes.
    ///
    /// ```
    /// use rustynumpy_ma::MaskedArray;
    /// let x = MaskedArray::with_mask([1.0, 2.0, 3.0], [false, false, true])?;
    /// assert_eq!(x.anom(None)?.into_array()?.compressed()?.to_vec::<f64>()?, [-0.5, 0.5]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn anom(&self, axis: impl Into<Axis>) -> Result<MaskedValue> {
        self.anom_with(axis, &MaAnomOpts::default())
    }
    /// `x.anom(axis, dtype)`
    pub fn anom_with(&self, axis: impl Into<Axis>, opts: &MaAnomOpts) -> Result<MaskedValue> {
        let axis = axis.into();
        let mean_opts = MaSumOpts { dtype: opts.dtype.clone(), ..Default::default() };
        let mut mean = self.mean_with(axis.clone(), &mean_opts)?;
        let first = match &axis {
            Axis::None | Axis::One(0) => true,
            Axis::One(_) => false,
            Axis::Many(axes) => axes.is_empty(),
        };
        if !first {
            mean = match mean {
                MaskedValue::Value(mean) => MaskedValue::Value(expand_dims(&mean, axis)?),
                mean => mean.into_array()?.map(|a| expand_dims(a, axis.clone()))?.into(),
            };
        }
        masked::SUBTRACT.call(self, mean)
    }
}

/// Keyword arguments of [`anom_with`].
#[derive(Clone, Debug, Default)]
pub struct MaAnomOpts {
    /// Dtype for the mean: see [`MaSumOpts::dtype`].
    pub dtype: Option<TypeArg>,
    #[doc(hidden)]
    pub __more: (),
}

impl MaskedValue {
    /// `x[()]`: arrays without dimensions become elements.
    fn into_array_item(self) -> Result<MaskedValue> {
        match self {
            MaskedValue::Array(a) => a.index(&[]),
            x => Ok(x),
        }
    }
}

macro_rules! functions {
    ($($name:ident $name_with:ident $method:ident $method_with:ident $Opts:ident;)*) => {$(
        #[doc = concat!("[`MaskedArray::", stringify!($method), "`] for anything that converts to \
                         a masked array.")]
        pub fn $name(a: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<MaskedValue> {
            $name_with(a, axis, &$Opts::default())
        }
        #[doc = concat!("[`MaskedArray::", stringify!($method_with), "`] for anything that \
                         converts to a masked array. As in NumPy, this fails for the constant \
                         `masked`.")]
        pub fn $name_with(
            a: impl Into<MaArg>,
            axis: impl Into<Axis>,
            opts: &$Opts,
        ) -> Result<MaskedValue> {
            let a = a.into();
            if a.is_masked_constant() {
                // The number of its elements is not an array.
                bail!(Attribute, "'int' object has no attribute 'shape'");
            }
            masked_of(a)?.$method_with(axis, opts)
        }
    )*};
}
functions! {
    mean mean_with mean mean_with MaSumOpts;
    var var_with var var_with MaVarOpts;
    std std_with std std_with MaVarOpts;
    anom anom_with anom anom_with MaAnomOpts;
    anomalies anomalies_with anom anom_with MaAnomOpts;
}

/// `np.ma.power(a, b)`: `a ** b` for all elements. Those without a finite result are masked and
/// get the fill value. Integers to a negative power are an error.
///
/// ```
/// use rustynumpy_ma::functions::power;
/// let y = power([4.0, -4.0], 0.5)?.into_array()?;
/// assert_eq!(y.filled(0.0)?.to_vec::<f64>()?, [2.0, 0.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn power(a: impl Into<MaArg>, b: impl Into<MaArg>) -> Result<MaskedValue> {
    use rustynumpy_core::index::funcs::where_;

    let (a, b) = (a.into(), b.into());
    let mask = mask_or(a.mask(), b.mask())?;
    let (da, db) = (data_of(&a)?, data_of(&b)?);
    let result = super::args::quietly(|| {
        let power = umath::power(&da, db)?;
        match &mask {
            Mask::NoMask => where_(false, &da, power),
            Mask::Array(m) => where_(m, &da, power),
        }
    })?;
    let invalid = umath::logical_not(umath::isfinite(&result)?)?;
    if result.ndim() == 0 && (!mask.is_nomask() || super::args::any(&invalid)?) {
        return Ok(MaskedValue::Masked);
    }
    let mut result = MaskedArray::from_ndarray(result)?;
    if let Some(a) = a.as_masked_array() {
        result.update_from(&a)?;
    }
    if let Mask::Array(m) = &mask {
        result.set_raw_mask(umath::logical_or(m, &invalid)?);
    }
    if super::args::any(&invalid)? {
        if result.mask().is_nomask() {
            result.set_raw_mask(invalid.clone());
        }
        copy_where(result.data(), result.fill_value()?, &invalid)?;
    }
    Ok(result.into())
}

/// `np.ma.power(a, b, third)`, which is always a `MaskError`: masked arrays do not have this.
pub fn power_mod(
    _a: impl Into<MaArg>,
    _b: impl Into<MaArg>,
    _third: impl Into<MaArg>,
) -> Result<MaskedValue> {
    bail!(Mask, "3-argument power not supported.")
}

//! `mean`, `var` and `std` (`_mean`, `_var`, `_std` in `_core/_methods.py`).

use rustynumpy_math::fpe::{self, FpFlags};

use self::spread::Spread;
use super::{Single, free_functions};
use crate::args::{Axis, Casting, normalize_axis_index};
use crate::array::{NdArray, broadcast_to};
use crate::dtype::{DType, TypeArg, TypeNum, can_cast_dtypes};
use crate::dtype_ops::truth_value;
use crate::error::Result;
use crate::operand::{Operand, WeakScalar};
use crate::ufunc::{ReduceOpts, UFuncOpts};
use crate::umath::ufuncs;
use crate::warnings::{self, Category};
use crate::{bail, errstate};

mod spread;

/// Keyword arguments of [`mean_with`].
#[derive(Clone, Debug, Default)]
pub struct MeanOpts {
    /// Dtype to compute with and of the result. By default that of the array, but `float64`
    /// for integers. Half precision is computed with single precision.
    pub dtype: Option<TypeArg>,
    pub out: Option<NdArray>,
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    /// A boolean array: the elements to include.
    pub where_: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// Keyword arguments of [`var_with`] and [`std_with`].
#[derive(Clone, Debug)]
pub struct VarOpts {
    /// Dtype to compute with and of the result. By default that of the array, but `float64`
    /// for integers.
    pub dtype: Option<TypeArg>,
    pub out: Option<NdArray>,
    /// Delta degrees of freedom: the sum is divided by the number of elements minus `ddof`.
    pub ddof: Operand,
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    /// A boolean array: the elements to include.
    pub where_: Option<NdArray>,
    /// The mean of the elements, as `mean` returns it with `keepdims`.
    pub mean: Option<Operand>,
    /// Another name of `ddof`.
    pub correction: Option<Operand>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for VarOpts {
    fn default() -> Self {
        VarOpts {
            dtype: None,
            out: None,
            ddof: 0.into(),
            keepdims: false,
            where_: None,
            mean: None,
            correction: None,
            __more: (),
        }
    }
}

impl NdArray {
    /// Arithmetic mean of the elements over `axis`; `None` stands for all axes. The mean of
    /// nothing is NaN, with a warning.
    ///
    /// ```
    /// use rustynumpy_core::NdArray;
    ///
    /// let a = NdArray::from_vec(vec![1i64, 2, 6]);
    /// assert_eq!(a.mean(None)?.item::<f64>()?, 3.0);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn mean(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        self.mean_with(axis, &MeanOpts::default())
    }
    /// [`NdArray::mean`] with keyword arguments.
    pub fn mean_with(&self, axis: impl Into<Axis>, opts: &MeanOpts) -> Result<NdArray> {
        mean_of(self, axis.into(), opts)
    }

    /// Variance of the elements over `axis`: the mean of the squared distances from the mean.
    /// See [`VarOpts::ddof`] for the variance of a sample.
    pub fn var(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        self.var_with(axis, &VarOpts::default())
    }
    /// [`NdArray::var`] with keyword arguments.
    pub fn var_with(&self, axis: impl Into<Axis>, opts: &VarOpts) -> Result<NdArray> {
        variance(self, axis.into(), opts)
    }

    /// Standard deviation of the elements over `axis`: the square root of the variance.
    pub fn std(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        self.std_with(axis, &VarOpts::default())
    }
    /// [`NdArray::std`] with keyword arguments.
    pub fn std_with(&self, axis: impl Into<Axis>, opts: &VarOpts) -> Result<NdArray> {
        let result = variance(self, axis.into(), opts)?;
        if !is_scalar(&result, &opts.out) {
            ufuncs::SQRT.call_into([(&result).into()], &result)?;
            return Ok(result);
        }
        let dtype = result.dtype().clone();
        back_to(ufuncs::SQRT.call([result.into()])?, &dtype)
    }
}

free_functions! {
    /// Arithmetic mean of the elements of `a` over `axis`: see [`NdArray::mean`].
    mean mean_with(axis: impl Into<Axis>) MeanOpts;
    /// Variance of the elements of `a` over `axis`: see [`NdArray::var`].
    var var_with(axis: impl Into<Axis>) VarOpts;
    /// Standard deviation of the elements of `a` over `axis`: see [`NdArray::std`].
    std std_with(axis: impl Into<Axis>) VarOpts;
}

/// Is this result a scalar in NumPy? Errors have other names then, and it is not an output
/// that has to keep its dtype.
fn is_scalar(result: &NdArray, out: &Option<NdArray>) -> bool {
    out.is_none() && result.ndim() == 0
}

/// Convert a new scalar: `dtype.type(value)`. That of an object is whatever came out.
fn back_to(value: NdArray, dtype: &DType) -> Result<NdArray> {
    if value.dtype().num() == dtype.num() || dtype.num() == TypeNum::Object {
        return Ok(value);
    }
    value.astype(DType::builtin(dtype.num()))
}

/// How many elements each result is made of (`_count_reduce_items`).
enum Count {
    /// The same number everywhere.
    Same(usize),
    /// Counted under a mask, in the shape of the result.
    Each(NdArray),
}

impl Count {
    fn new(a: &NdArray, axis: &Axis, keepdims: bool, where_: Option<&NdArray>) -> Result<Count> {
        if let Some(mask) = where_ {
            let mask = broadcast_to(mask, a.shape())?;
            let opts = ReduceOpts {
                axis: axis.clone(),
                dtype: Some(TypeArg::Class(DType::INTP.class())),
                keepdims,
                ..<_>::default()
            };
            return Ok(Count::Each(ufuncs::ADD.reduce_with(&mask, &opts)?));
        }
        let length = |axis: &isize| -> Result<usize> {
            Ok(a.shape()[normalize_axis_index(*axis, a.ndim(), None)?])
        };
        // An axis that is given twice is an error of the reduction that follows.
        Ok(Count::Same(match axis {
            Axis::None => a.size(),
            Axis::One(axis) => length(axis)?,
            Axis::Many(axes) => {
                let lengths = axes.iter().map(length).collect::<Result<Vec<usize>>>()?;
                lengths.into_iter().fold(1, usize::saturating_mul)
            }
        }))
    }

    fn to_array(&self) -> NdArray {
        match self {
            Count::Same(n) => NdArray::from_elem(*n as i64),
            Count::Each(n) => n.clone(),
        }
    }
}

/// `ufuncs.true_divide(a, b, out=a, casting="unsafe")`
fn divide_in_place(a: &NdArray, b: NdArray) -> Result<()> {
    let opts = UFuncOpts {
        out: smallvec::smallvec![Some(a.clone())],
        casting: Casting::Unsafe,
        ..<_>::default()
    };
    ufuncs::DIVIDE.call_with(&[a.into(), b.into()], &opts).map(drop)
}

/// `total / n` for the single result of a sum, in the dtype `to`. By default a NumPy scalar
/// keeps its type; what comes out of a Python object stays as it is.
fn divide_scalar(total: NdArray, n: NdArray, to: Option<DType>) -> Result<NdArray> {
    let total = Single::new(total)?;
    let to = match &total {
        Single::Numpy(total) => to.or_else(|| Some(total.dtype().clone())),
        _ => to,
    };
    // Arithmetic on scalars has a name of its own for its errors. It takes place if one type
    // can hold both operands; for others, and for NumPy's booleans, NumPy calls the ufunc.
    let is_scalar_math = match &total {
        Single::Numpy(total) => {
            let (x, y) = (total.dtype(), n.dtype());
            let can_cast = |x, y| can_cast_dtypes(x, y, Casting::Safe);
            x.num().is_number() && !x.num().is_bool() && (can_cast(x, y) || can_cast(y, x))
        }
        Single::Bool(_) | Single::Number(WeakScalar::Int(_)) => true,
        Single::Number(WeakScalar::Float(_)) => n.dtype().num().is_float(),
        Single::Number(WeakScalar::Complex(_)) | Single::Other(_) => false,
    };
    let total = match total {
        Single::Bool(v) => Operand::Weak(WeakScalar::Int(i64::from(v).into())),
        total => total.into_operand(),
    };
    let (mut out, flags) = ufuncs::DIVIDE.call_status(&[total, n.into()], &<_>::default())?;
    errstate::report(if is_scalar_math { "scalar divide" } else { "divide" }, flags)?;
    let quotient = out.pop().expect("a ufunc returns all outputs");
    match to {
        Some(to) => back_to(quotient, &to),
        None => Ok(quotient),
    }
}

/// `total / n` in the memory of `total`, if that is a new scalar whose division cannot cause
/// an error.
fn divide_at_once(total: &NdArray, n: usize) -> bool {
    if n == 0 {
        return false;
    }
    let p = total.data_ptr();
    // SAFETY (both blocks): a new array with one element of this type, which nobody else
    // knows.
    match total.dtype().num() {
        TypeNum::Double => unsafe {
            let sum = p.cast::<f64>().read();
            let mean = sum / n as f64;
            let fine = mean.abs() >= f64::MIN_POSITIVE || sum == 0.0;
            if fine {
                p.cast::<f64>().write(mean);
            }
            fine
        },
        TypeNum::Float => unsafe {
            let sum = p.cast::<f32>().read();
            let mean = (sum as f64 / n as f64) as f32;
            let fine = mean.abs() >= f32::MIN_POSITIVE || sum == 0.0;
            if fine {
                p.cast::<f32>().write(mean);
            }
            fine
        },
        _ => false,
    }
}

/// Are integers and booleans, which are computed with `float64` by default. Durations
/// are integers to Python, and ufuncs ignore the dtype for them.
fn is_integral(num: TypeNum) -> bool {
    num.is_integer() || num.is_bool() || num == TypeNum::TimeDelta
}

/// Integers in a row as `float64`, if the reduction would convert all of them at once in its
/// buffer. This saves the preparation of that buffer, which takes longer than the rest.
fn few_integers(a: &NdArray, axis: &Axis) -> Result<Option<NdArray>> {
    let num = a.dtype().num();
    let in_a_row =
        a.is_c_contiguous() || a.is_f_contiguous() || matches!(a.strides(), [step] if *step > 0);
    if !(num.is_integer() || num.is_bool()) || !in_a_row || !covers_all(axis, a.ndim()) {
        return Ok(None);
    }
    let fits = a.size() > 0 && a.size() <= errstate::current()?.bufsize;
    if fits { a.astype(DType::F64).map(Some) } else { Ok(None) }
}

fn class(num: TypeNum) -> Option<TypeArg> {
    Some(TypeArg::Class(num.into()))
}

fn mean_of(a: &NdArray, axis: Axis, opts: &MeanOpts) -> Result<NdArray> {
    let MeanOpts { dtype, out, keepdims, where_, __more: () } = opts;
    let count = Count::new(a, &axis, *keepdims, where_.as_ref())?;
    let empty = match &count {
        Count::Same(n) => *n == 0,
        Count::Each(n) => truth_value(&n.eq(0)?.any(None)?)?,
    };
    if empty {
        warnings::warn(Category::Runtime, "Mean of empty slice")?;
    }
    let num = a.dtype().num();
    let half = dtype.is_none() && num == TypeNum::Half;
    let dtype = match dtype {
        Some(dtype) => Some(dtype.clone()),
        None if is_integral(num) => class(TypeNum::Double),
        None if half => class(TypeNum::Float),
        None => None,
    };
    let converted = match (&opts.dtype, where_) {
        (None, None) => few_integers(a, &axis)?,
        _ => None,
    };
    let a = converted.as_ref().unwrap_or(a);
    let sum_opts = ReduceOpts {
        axis,
        dtype,
        out: out.clone(),
        keepdims: *keepdims,
        where_: where_.clone(),
        ..<_>::default()
    };
    let total = ufuncs::ADD.reduce_with(a, &sum_opts)?;
    if is_scalar(&total, out) {
        if let Count::Same(n) = count
            && !half
            && divide_at_once(&total, n)
        {
            return Ok(total);
        }
        return divide_scalar(total, count.to_array(), half.then_some(DType::F16));
    }
    divide_in_place(&total, count.to_array())?;
    if half && out.is_none() { total.astype(DType::F16) } else { Ok(total) }
}

fn variance(a: &NdArray, axis: Axis, opts: &VarOpts) -> Result<NdArray> {
    let VarOpts { dtype, out, ddof, keepdims, where_, mean, correction, __more: () } = opts;
    let ddof = match correction {
        None => ddof,
        Some(correction) => {
            let is_zero = match ddof {
                Operand::Weak(WeakScalar::Int(n)) => n.is_zero(),
                ddof => !truth_value(&ufuncs::NOT_EQUAL.call([ddof.clone(), 0.into()])?)?,
            };
            if !is_zero {
                bail!(Value, "ddof and correction can't be provided simultaneously.");
            }
            correction
        }
    };
    let count = Count::new(a, &axis, *keepdims, where_.as_ref())?;
    let few_ddof = match ddof {
        Operand::Weak(WeakScalar::Int(n)) => n.as_i64().and_then(|n| usize::try_from(n).ok()),
        _ => None,
    };

    // The degrees of freedom.
    let divisor = match (&count, few_ddof) {
        (Count::Same(n), Some(ddof)) => {
            if ddof >= *n {
                too_few()?;
            }
            Count::Same(n.saturating_sub(ddof))
        }
        _ => {
            let n = count.to_array();
            let few = n.le(ddof)?;
            let few = if where_.is_some() { few.any(None)? } else { few };
            if truth_value(&few)? {
                too_few()?;
            }
            return general_variance(a, axis, opts, &count, || {
                let free = ufuncs::SUBTRACT.call([count.to_array().into(), ddof.clone()])?;
                ufuncs::MAXIMUM.call([free.into(), 0.into()])
            });
        }
    };
    let Count::Same(divisor) = divisor else { unreachable!("made above") };
    if dtype.is_none()
        && out.is_none()
        && mean.is_none()
        && !keepdims
        && divisor > 0
        && covers_all(&axis, a.ndim())
    {
        let converted = few_integers(a, &axis)?;
        if let Some(spread) = Spread::of(converted.as_ref().unwrap_or(a))
            && let Some(variance) = spread.variance(divisor)?
        {
            return Ok(variance);
        }
    }
    general_variance(a, axis, opts, &count, || Ok(NdArray::from_elem(divisor as i64)))
}

/// Is this a reduction to a single element, without a mistake in the axes?
fn covers_all(axis: &Axis, ndim: usize) -> bool {
    match axis {
        Axis::None => true,
        // `Count::new` has checked it.
        Axis::One(_) => ndim <= 1,
        Axis::Many(_) => false,
    }
}

#[cold]
fn too_few() -> Result<()> {
    warnings::warn(Category::Runtime, "Degrees of freedom <= 0 for slice")
}

fn general_variance(
    a: &NdArray,
    axis: Axis,
    opts: &VarOpts,
    count: &Count,
    divisor: impl FnOnce() -> Result<NdArray>,
) -> Result<NdArray> {
    let VarOpts { dtype, out, keepdims, where_, mean, .. } = opts;
    let num = a.dtype().num();
    let dtype = match dtype {
        None if is_integral(num) => class(TypeNum::Double),
        dtype => dtype.clone(),
    };
    let sum_opts = ReduceOpts {
        axis,
        dtype,
        out: None,
        keepdims: true,
        where_: where_.clone(),
        ..<_>::default()
    };
    let mean = match mean {
        Some(mean) => mean.clone(),
        None => {
            let total = ufuncs::ADD.reduce_with(a, &sum_opts)?;
            let n = count.to_array();
            if total.ndim() == 0 {
                divide_scalar(total, n, None)?.into()
            } else {
                let n = if n.ndim() == 0 { n } else { n.reshape(total.shape())? };
                divide_in_place(&total, n)?;
                total.into()
            }
        }
    };

    let x = ufuncs::SUBTRACT.call([a.into(), mean])?;
    let squares = if num.is_float() || num.is_integer() || num == TypeNum::TimeDelta {
        ufuncs::SQUARE.call_into([(&x).into()], &x)?;
        x
    } else if x.dtype().num().is_complex() {
        let part = x.real()?.dtype().clone();
        let parts = x.view_dtype(DType::subarray(part, &[2])?)?;
        ufuncs::SQUARE.call_into([(&parts).into()], &parts)?;
        let (real, imag) = (x.real()?, x.imag()?);
        ufuncs::ADD.call_into([(&real).into(), imag.into()], &real)?;
        real
    } else {
        let conjugate = ufuncs::CONJUGATE.call([(&x).into()])?;
        ufuncs::MULTIPLY.call_into([(&x).into(), conjugate.into()], &x)?;
        let real = x.real()?;
        // The real part of an array without dimensions is the object itself.
        if num == TypeNum::Object && real.ndim() == 0 {
            Single::new(real)?.into_array()?
        } else {
            real
        }
    };

    let sum_opts = ReduceOpts { out: out.clone(), keepdims: *keepdims, ..sum_opts };
    let total = ufuncs::ADD.reduce_with(&squares, &sum_opts)?;
    let divisor = divisor()?;
    if is_scalar(&total, out) {
        return divide_scalar(total, divisor, None);
    }
    divide_in_place(&total, divisor)?;
    Ok(total)
}

/// Did a loop raise an error that somebody wants to know about?
fn raised_errors(flags: FpFlags) -> Result<bool> {
    let ignored = FpFlags::UNDERFLOW;
    Ok(!flags.is_empty()
        && (!flags.difference(ignored).is_empty()
            || errstate::current()?.under != errstate::ErrMode::Ignore))
}

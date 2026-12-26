//! Reductions with a ufunc: `sum`, `prod`, `max`, `min`, `any`, `all` and `ptp`
//! (`_core/_methods.py`, `_core/fromnumeric.py`).

use smallvec::smallvec;

use super::{Single, free_functions};
use crate::args::Axis;
use crate::array::NdArray;
use crate::dtype::{TypeArg, TypeNum};
use crate::error::Result;
use crate::operand::Operand;
use crate::ufunc::{Initial, ReduceOpts, UFunc, UFuncOpts};
use crate::umath::ufuncs;

/// Keyword arguments of [`sum_with`] and [`prod_with`].
#[derive(Clone, Debug, Default)]
pub struct SumOpts {
    /// Dtype to compute with and of the result. By default that of the array, except that
    /// booleans and integers of less than 64 bits are added up as `int64` or `uint64`.
    pub dtype: Option<TypeArg>,
    pub out: Option<NdArray>,
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    pub initial: Initial,
    /// A boolean array: the elements to include.
    pub where_: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// Keyword arguments of [`max_with`] and [`min_with`].
#[derive(Clone, Debug, Default)]
pub struct MaxOpts {
    pub out: Option<NdArray>,
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    /// The result of an empty selection, and a bound for all others.
    pub initial: Initial,
    /// A boolean array: the elements to include. This needs `initial`.
    pub where_: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// Keyword arguments of [`any_with`] and [`all_with`].
#[derive(Clone, Debug, Default)]
pub struct AnyOpts {
    /// Dtype of the result, `bool` by default. Only the methods have this in NumPy.
    pub dtype: Option<TypeArg>,
    pub out: Option<NdArray>,
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    /// A boolean array: the elements to include.
    pub where_: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// Keyword arguments of [`ptp_with`].
#[derive(Clone, Debug, Default)]
pub struct PtpOpts {
    pub out: Option<NdArray>,
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    #[doc(hidden)]
    pub __more: (),
}

fn sum_like(ufunc: &UFunc, a: &NdArray, axis: Axis, opts: &SumOpts) -> Result<NdArray> {
    let SumOpts { dtype, out, keepdims, initial, where_, __more: () } = opts;
    let opts = ReduceOpts {
        axis,
        dtype: dtype.clone(),
        out: out.clone(),
        keepdims: *keepdims,
        initial: initial.clone(),
        where_: where_.clone(),
        ..<_>::default()
    };
    ufunc.reduce_with(a, &opts)
}

fn extremum(ufunc: &UFunc, a: &NdArray, axis: Axis, opts: &MaxOpts) -> Result<NdArray> {
    let MaxOpts { out, keepdims, initial, where_, __more: () } = opts;
    let opts = ReduceOpts {
        axis,
        out: out.clone(),
        keepdims: *keepdims,
        initial: initial.clone(),
        where_: where_.clone(),
        ..<_>::default()
    };
    ufunc.reduce_with(a, &opts)
}

fn truth(ufunc: &UFunc, a: &NdArray, axis: Axis, opts: &AnyOpts) -> Result<NdArray> {
    let AnyOpts { dtype, out, keepdims, where_, __more: () } = opts;
    let opts = ReduceOpts {
        axis,
        dtype: Some(dtype.clone().unwrap_or(TypeArg::Class(TypeNum::Bool.into()))),
        out: out.clone(),
        keepdims: *keepdims,
        where_: where_.clone(),
        ..<_>::default()
    };
    ufunc.reduce_with(a, &opts)
}

impl NdArray {
    /// Sum of the elements over `axis`; `None` stands for all axes.
    ///
    /// ```
    /// use rustynumpy_core::NdArray;
    ///
    /// let a = NdArray::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0])?;
    /// assert_eq!(a.sum(None)?.item::<f64>()?, 10.0);
    /// assert_eq!(a.sum(0)?.to_vec::<f64>()?, [4.0, 6.0]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn sum(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        self.sum_with(axis, &SumOpts::default())
    }
    /// [`NdArray::sum`] with keyword arguments.
    pub fn sum_with(&self, axis: impl Into<Axis>, opts: &SumOpts) -> Result<NdArray> {
        sum_like(&ufuncs::ADD, self, axis.into(), opts)
    }

    /// Product of the elements over `axis`.
    pub fn prod(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        self.prod_with(axis, &SumOpts::default())
    }
    /// [`NdArray::prod`] with keyword arguments.
    pub fn prod_with(&self, axis: impl Into<Axis>, opts: &SumOpts) -> Result<NdArray> {
        sum_like(&ufuncs::MULTIPLY, self, axis.into(), opts)
    }

    /// Largest element over `axis`, or NaN if there is one. An error if there are no elements.
    pub fn max(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        self.max_with(axis, &MaxOpts::default())
    }
    /// [`NdArray::max`] with keyword arguments.
    pub fn max_with(&self, axis: impl Into<Axis>, opts: &MaxOpts) -> Result<NdArray> {
        extremum(&ufuncs::MAXIMUM, self, axis.into(), opts)
    }

    /// Smallest element over `axis`, or NaN if there is one. An error if there are no elements.
    pub fn min(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        self.min_with(axis, &MaxOpts::default())
    }
    /// [`NdArray::min`] with keyword arguments.
    pub fn min_with(&self, axis: impl Into<Axis>, opts: &MaxOpts) -> Result<NdArray> {
        extremum(&ufuncs::MINIMUM, self, axis.into(), opts)
    }

    /// Is any element over `axis` true? NaN is true.
    pub fn any(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        self.any_with(axis, &AnyOpts::default())
    }
    /// [`NdArray::any`] with keyword arguments.
    pub fn any_with(&self, axis: impl Into<Axis>, opts: &AnyOpts) -> Result<NdArray> {
        truth(&ufuncs::LOGICAL_OR, self, axis.into(), opts)
    }

    /// Are all elements over `axis` true? Also if there are none.
    pub fn all(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        self.all_with(axis, &AnyOpts::default())
    }
    /// [`NdArray::all`] with keyword arguments.
    pub fn all_with(&self, axis: impl Into<Axis>, opts: &AnyOpts) -> Result<NdArray> {
        truth(&ufuncs::LOGICAL_AND, self, axis.into(), opts)
    }

    /// Difference of the largest and the smallest element over `axis`, in the dtype of the
    /// array: that of signed integers can overflow.
    pub fn ptp(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        self.ptp_with(axis, &PtpOpts::default())
    }
    /// [`NdArray::ptp`] with keyword arguments.
    pub fn ptp_with(&self, axis: impl Into<Axis>, opts: &PtpOpts) -> Result<NdArray> {
        let PtpOpts { out, keepdims, __more: () } = opts;
        let (axis, keepdims) = (axis.into(), *keepdims);
        let opts = MaxOpts { out: out.clone(), keepdims, ..<_>::default() };
        let max = extremum(&ufuncs::MAXIMUM, self, axis.clone(), &opts)?;
        let opts = MaxOpts { keepdims, ..<_>::default() };
        let min = extremum(&ufuncs::MINIMUM, self, axis, &opts)?;
        // References: a ufunc may write to an operand that it gets for itself, but the
        // result has its own layout.
        let operand = |a: &NdArray, is_scalar: bool| -> Result<Operand> {
            match a.dtype().num() {
                TypeNum::Object | TypeNum::VString if is_scalar => {
                    Ok(Single::new(a.clone())?.into_operand())
                }
                _ => Ok(a.into()),
            }
        };
        let operands =
            [operand(&max, out.is_none() && max.ndim() == 0)?, operand(&min, min.ndim() == 0)?];
        let Some(out) = out else { return ufuncs::SUBTRACT.call(operands) };
        let opts = UFuncOpts { out: smallvec![Some(out.clone())], ..<_>::default() };
        ufuncs::SUBTRACT.call_with(&operands, &opts)?;
        Ok(out.clone())
    }
}

free_functions! {
    /// Sum of the elements of `a` over `axis`: see [`NdArray::sum`].
    sum sum_with(axis: impl Into<Axis>) SumOpts;
    /// Product of the elements of `a` over `axis`: see [`NdArray::prod`].
    prod prod_with(axis: impl Into<Axis>) SumOpts;
    /// Largest element of `a` over `axis`: see [`NdArray::max`].
    max max_with(axis: impl Into<Axis>) MaxOpts;
    /// Smallest element of `a` over `axis`: see [`NdArray::min`].
    min min_with(axis: impl Into<Axis>) MaxOpts;
    /// Is any element of `a` over `axis` true? See [`NdArray::any`].
    any any_with(axis: impl Into<Axis>) AnyOpts;
    /// Are all elements of `a` over `axis` true? See [`NdArray::all`].
    all all_with(axis: impl Into<Axis>) AnyOpts;
    /// Difference of the largest and the smallest element of `a` over `axis`: see
    /// [`NdArray::ptp`].
    ptp ptp_with(axis: impl Into<Axis>) PtpOpts;
}
pub use max as amax;
pub use max_with as amax_with;
pub use min as amin;
pub use min_with as amin_with;

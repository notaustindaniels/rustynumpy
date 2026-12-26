//! `cumsum`, `cumprod`, `cumulative_sum` and `cumulative_prod` (`PyArray_CumSum`,
//! `PyArray_CumProd` in `multiarray/calculation.c`, `_cumulative_func` in
//! `_core/fromnumeric.py`).

use super::{check_axis, free_functions, type_number_only};
use crate::args::Axis;
use crate::array::{NdArray, atleast_1d};
use crate::bail;
use crate::create::{LikeOpts, concat, full_like_with};
use crate::dtype::TypeArg;
use crate::error::Result;
use crate::index::{Index, Slice};
use crate::ufunc::{AccumulateOpts, UFunc};
use crate::umath::ufuncs;

/// Keyword arguments of [`cumsum_with`] and [`cumprod_with`].
#[derive(Clone, Debug, Default)]
pub struct CumsumOpts {
    /// Dtype to compute with and of the result. By default that of the array, except that
    /// booleans and integers of less than 64 bits are added up as `int64` or `uint64`.
    pub dtype: Option<TypeArg>,
    pub out: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// Keyword arguments of [`cumulative_sum_with`] and [`cumulative_prod_with`].
#[derive(Clone, Debug, Default)]
pub struct CumulativeSumOpts {
    /// Required for arrays with more than one dimension.
    pub axis: Axis,
    /// See [`CumsumOpts::dtype`].
    pub dtype: Option<TypeArg>,
    pub out: Option<NdArray>,
    /// Put the sum (0) or product (1) of no elements first.
    pub include_initial: bool,
    #[doc(hidden)]
    pub __more: (),
}

fn accumulate(ufunc: &UFunc, a: &NdArray, axis: Axis, opts: &CumsumOpts) -> Result<NdArray> {
    let CumsumOpts { dtype, out, __more: () } = opts;
    let (a, axis) = check_axis(a, &axis)?;
    let opts = AccumulateOpts {
        axis: axis.into(),
        dtype: type_number_only(dtype),
        out: out.clone(),
        ..<_>::default()
    };
    ufunc.accumulate_with(&a, &opts)
}

impl NdArray {
    /// Sums of the first 1, 2, ... elements along `axis`. `None` flattens the array.
    pub fn cumsum(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        self.cumsum_with(axis, &CumsumOpts::default())
    }
    /// [`NdArray::cumsum`] with keyword arguments.
    pub fn cumsum_with(&self, axis: impl Into<Axis>, opts: &CumsumOpts) -> Result<NdArray> {
        accumulate(&ufuncs::ADD, self, axis.into(), opts)
    }

    /// Products of the first 1, 2, ... elements along `axis`. `None` flattens the array.
    pub fn cumprod(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        self.cumprod_with(axis, &CumsumOpts::default())
    }
    /// [`NdArray::cumprod`] with keyword arguments.
    pub fn cumprod_with(&self, axis: impl Into<Axis>, opts: &CumsumOpts) -> Result<NdArray> {
        accumulate(&ufuncs::MULTIPLY, self, axis.into(), opts)
    }
}

free_functions! {
    /// Sums of the first 1, 2, ... elements of `a` along `axis`: see [`NdArray::cumsum`].
    cumsum cumsum_with(axis: impl Into<Axis>) CumsumOpts;
    /// Products of the first 1, 2, ... elements of `a` along `axis`: see [`NdArray::cumprod`].
    cumprod cumprod_with(axis: impl Into<Axis>) CumsumOpts;
}

/// Sums of the first 1, 2, ... elements of a vector, as the array API standard defines them.
/// Arrays with more dimensions need [`CumulativeSumOpts::axis`].
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_core::reductions::{CumulativeSumOpts, cumulative_sum_with};
///
/// let a = NdArray::from_vec(vec![1i64, 2, 3]);
/// let opts = CumulativeSumOpts { include_initial: true, ..Default::default() };
/// assert_eq!(cumulative_sum_with(&a, &opts)?.to_vec::<i64>()?, [0, 1, 3, 6]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn cumulative_sum(x: &NdArray) -> Result<NdArray> {
    cumulative_sum_with(x, &CumulativeSumOpts::default())
}
/// [`cumulative_sum`] with keyword arguments.
pub fn cumulative_sum_with(x: &NdArray, opts: &CumulativeSumOpts) -> Result<NdArray> {
    cumulative(&ufuncs::ADD, 0, x, opts)
}

/// Products of the first 1, 2, ... elements of a vector: see [`cumulative_sum`].
pub fn cumulative_prod(x: &NdArray) -> Result<NdArray> {
    cumulative_prod_with(x, &CumulativeSumOpts::default())
}
/// [`cumulative_prod`] with keyword arguments.
pub fn cumulative_prod_with(x: &NdArray, opts: &CumulativeSumOpts) -> Result<NdArray> {
    cumulative(&ufuncs::MULTIPLY, 1, x, opts)
}

fn cumulative(
    ufunc: &UFunc,
    identity: i64,
    x: &NdArray,
    opts: &CumulativeSumOpts,
) -> Result<NdArray> {
    let CumulativeSumOpts { axis, dtype, out, include_initial, __more: () } = opts;
    let x = atleast_1d(x);
    let axis = match axis {
        Axis::None if x.ndim() >= 2 => bail!(
            Value,
            "For arrays which have more than one dimension ``axis`` argument is required."
        ),
        Axis::None => Axis::One(0),
        axis => axis.clone(),
    };
    let opts =
        |out| AccumulateOpts { axis: axis.clone(), dtype: dtype.clone(), out, ..<_>::default() };
    // Below the axis is the position in a list of lengths or slices.
    let ndim = x.ndim() as isize;
    let position = || match axis {
        Axis::One(axis) if (-ndim..ndim).contains(&axis) => Ok(axis.rem_euclid(ndim) as usize),
        Axis::Many(_) => bail!(Type, "list indices must be integers or slices, not tuple"),
        _ => bail!(Index, "list assignment index out of range"),
    };
    let Some(out) = out.as_ref().filter(|_| *include_initial) else {
        let result = ufunc.accumulate_with(&x, &opts(out.clone()))?;
        if !include_initial {
            return Ok(result);
        }
        let axis = position()?;
        let mut shape = x.shape().to_vec();
        shape[axis] = 1;
        let like = LikeOpts { shape: Some(shape), ..<_>::default() };
        return concat(&[full_like_with(&result, identity, &like)?, result], axis);
    };

    let at = position()?;
    let part = |entry: Index| {
        let mut index = vec![Index::from(..); x.ndim()];
        index[at] = entry;
        index
    };
    let rest = Slice { start: Some(1), ..Slice::default() };
    ufunc.accumulate_with(&x, &opts(Some(out.i(part(rest.into()))?)))?;
    out.set_i(part(Index::Int(0)), identity)?;
    Ok(out.clone())
}

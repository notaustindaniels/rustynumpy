//! `stack`, `vstack`, `hstack`, `unstack` (`_core/shape_base.py`), `column_stack`
//! and `dstack` (`lib/_shape_base_impl.py`).

use std::borrow::Borrow;

use super::at_axis;
use crate::args::{Axis, Casting, normalize_axis_index};
use crate::array::{NdArray, atleast_1d, atleast_2d, atleast_3d, moveaxis};
use crate::bail;
use crate::create::{ConcatenateOpts, concatenate, concatenate_with};
use crate::dtype::DType;
use crate::error::Result;
use crate::index::Index;

/// Options of [`vstack_with`] and [`hstack_with`].
#[derive(Clone, Debug)]
pub struct JoinOpts {
    /// Dtype of the result; the common one of the arrays by default.
    pub dtype: Option<DType>,
    /// Rule that the conversion to that dtype must obey.
    pub casting: Casting,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for JoinOpts {
    fn default() -> Self {
        JoinOpts { dtype: None, casting: Casting::SameKind, __more: () }
    }
}

impl JoinOpts {
    fn concatenate(&self, arrays: &[NdArray], axis: isize) -> Result<NdArray> {
        let opts = ConcatenateOpts {
            dtype: self.dtype.clone(),
            casting: self.casting,
            ..Default::default()
        };
        concatenate_with(arrays, axis, &opts)
    }
}

/// Options of [`stack_with`].
#[derive(Clone, Debug)]
pub struct StackOpts {
    /// Where to put the result. It must have the right shape, and excludes `dtype`.
    pub out: Option<NdArray>,
    /// Dtype of the result; the common one of the arrays by default.
    pub dtype: Option<DType>,
    /// Rule that the conversion to `dtype` or `out` must obey.
    pub casting: Casting,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for StackOpts {
    fn default() -> Self {
        StackOpts { out: None, dtype: None, casting: Casting::SameKind, __more: () }
    }
}

/// Join arrays of the same shape along a new axis, which is at the position `axis`
/// of the result.
///
/// ```
/// use rustynumpy_core::{NdArray, manip::stack};
/// let (a, b) = (NdArray::from_vec(vec![1, 2, 3]), NdArray::from_vec(vec![4, 5, 6]));
/// assert_eq!(stack(&[&a, &b], 0)?.shape(), [2, 3]);
/// assert_eq!(stack(&[&a, &b], -1)?.to_vec::<i32>()?, [1, 4, 2, 5, 3, 6]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn stack<A: Borrow<NdArray>>(arrays: &[A], axis: impl Into<Axis>) -> Result<NdArray> {
    stack_with(arrays, axis, &StackOpts::default())
}

/// `np.stack(arrays, axis, out, dtype=dtype, casting=casting)`
pub fn stack_with<A: Borrow<NdArray>>(
    arrays: &[A],
    axis: impl Into<Axis>,
    opts: &StackOpts,
) -> Result<NdArray> {
    let Some(first) = arrays.first() else { bail!(Value, "need at least one array to stack") };
    let first = first.borrow();
    if arrays.iter().any(|a| a.borrow().shape() != first.shape()) {
        bail!(Value, "all input arrays must have the same shape");
    }
    let axis = axis.into().single(first.ndim() + 1)?;
    let index = at_axis(axis, Index::NewAxis);
    let expanded =
        arrays.iter().map(|a| a.borrow().index(&index)).collect::<Result<Vec<NdArray>>>()?;
    let opts = ConcatenateOpts {
        out: opts.out.clone(),
        dtype: opts.dtype.clone(),
        casting: opts.casting,
        ..Default::default()
    };
    concatenate_with(&expanded, axis, &opts)
}

/// Put arrays on top of each other: join them along the first axis. Those with
/// fewer than two dimensions count as rows.
pub fn vstack<A: Borrow<NdArray>>(arrays: &[A]) -> Result<NdArray> {
    vstack_with(arrays, &JoinOpts::default())
}

/// `np.vstack(arrays, dtype=dtype, casting=casting)`
pub fn vstack_with<A: Borrow<NdArray>>(arrays: &[A], opts: &JoinOpts) -> Result<NdArray> {
    let arrays: Vec<NdArray> = arrays.iter().map(|a| atleast_2d(a.borrow())).collect();
    opts.concatenate(&arrays, 0)
}

/// Put arrays next to each other: join them along the second axis, or along the
/// only one if the first array has just one dimension.
pub fn hstack<A: Borrow<NdArray>>(arrays: &[A]) -> Result<NdArray> {
    hstack_with(arrays, &JoinOpts::default())
}

/// `np.hstack(arrays, dtype=dtype, casting=casting)`
pub fn hstack_with<A: Borrow<NdArray>>(arrays: &[A], opts: &JoinOpts) -> Result<NdArray> {
    let arrays: Vec<NdArray> = arrays.iter().map(|a| atleast_1d(a.borrow())).collect();
    let flat = arrays.first().is_some_and(|a| a.ndim() == 1);
    opts.concatenate(&arrays, if flat { 0 } else { 1 })
}

/// Make a matrix of columns. Arrays with two or more dimensions are joined along the
/// second axis as they are.
pub fn column_stack<A: Borrow<NdArray>>(arrays: &[A]) -> Result<NdArray> {
    let column = |a: &A| {
        let a = a.borrow();
        if a.ndim() < 2 { atleast_2d(a).t() } else { a.clone() }
    };
    concatenate(&arrays.iter().map(column).collect::<Vec<NdArray>>(), 1)
}

/// Join arrays along the third axis. Shapes `(m, n)` count as `(m, n, 1)`, and `(n,)`
/// as `(1, n, 1)`.
pub fn dstack<A: Borrow<NdArray>>(arrays: &[A]) -> Result<NdArray> {
    concatenate(&arrays.iter().map(|a| atleast_3d(a.borrow())).collect::<Vec<NdArray>>(), 2)
}

/// Views of all the parts of `x` along `axis`, the inverse of [`stack`]. The elements of a
/// one-dimensional array are copies, because NumPy returns scalars.
pub fn unstack(x: &NdArray, axis: impl Into<Axis>) -> Result<Vec<NdArray>> {
    if x.ndim() == 0 {
        bail!(Value, "Input array must be at least 1-d.");
    }
    let x = moveaxis(x, axis, 0)?;
    if x.ndim() == 1 {
        return (0..x.shape()[0] as isize).map(|i| x.i(i)).collect();
    }
    parts(&x)
}

/// The entries of an array along its first axis.
pub(super) fn parts(x: &NdArray) -> Result<Vec<NdArray>> {
    normalize_axis_index(0, x.ndim(), None)?;
    let (shape, strides) = (&x.shape()[1..], &x.strides()[1..]);
    let step = x.strides()[0];
    (0..x.shape()[0] as isize)
        .map(|i| x.view_layout(i * step, shape.into(), strides.into()))
        .collect()
}

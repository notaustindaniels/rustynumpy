//! Functions that select, count or replace elements (`multiarray/item_selection.c`,
//! `multiarray/compiled_base.c`, `PyArray_Where` in `multiarray/multiarraymodule.c`,
//! `numpy/_core/numeric.py`, `numpy/lib/_function_base_impl.py`).

mod choose;
mod count;
mod diagonal;
mod mode;
mod nonzero;
mod put;
mod ravel;
mod repeat;
mod take;
mod where_;

pub use choose::{ChooseOpts, choose, choose_with};
pub use count::{CountNonzeroOpts, count_nonzero, count_nonzero_with};
pub use diagonal::{DiagonalOpts, diagonal, diagonal_with};
pub use mode::{ClipMode, ClipModes};
pub(crate) use nonzero::nonzero as nonzero_positions;
pub use nonzero::{argwhere, flatnonzero, nonzero};
pub use put::{PutOpts, place, put, put_with, putmask};
pub use ravel::{
    RavelMultiIndexOpts, ravel_multi_index, ravel_multi_index_signed, ravel_multi_index_with,
    unravel_index, unravel_index_order, unravel_index_signed,
};
pub use repeat::repeat;
pub use take::{CompressOpts, TakeOpts, compress, compress_with, extract, take, take_with};
pub use where_::{Where, WhereOpts, where_, where_with};

use crate::args::{Axis, Casting, Order, normalize_axis_index};
use crate::array::overlap::arrays_overlap;
use crate::array::require_cast;
use crate::array::{AstypeOpts, NdArray};
use crate::create::{ArrayOpts, IntoArray, Nested, array_with};
use crate::dtype::DType;
use crate::error::Result;
use crate::index::check_iteration;
use crate::operand::Operand;

/// Several arrays of numbers for one parameter: the items of an array along its first
/// axis, or a list of arrays and numbers.
///
/// Made from `&NdArray`, slices and vectors of whatever converts to [`Operand`].
#[derive(Clone, Debug)]
pub enum Sequence {
    Array(NdArray),
    List(Vec<Operand>),
}

impl Sequence {
    /// The items; `None` for an array without axes.
    pub fn items(self) -> Option<Vec<Operand>> {
        match self {
            Sequence::List(items) => Some(items),
            Sequence::Array(a) => {
                let count = *a.shape().first()?;
                let (shape, strides) = (&a.shape()[1..], &a.strides()[1..]);
                let item = |i: usize| {
                    let data = a.data_ptr().wrapping_offset(i as isize * a.strides()[0]);
                    // SAFETY: part of the array along the first axis.
                    let view = unsafe {
                        a.view_raw(data, a.dtype().clone(), shape.into(), strides.into())
                    };
                    Operand::Array(view)
                };
                Some((0..count).map(item).collect())
            }
        }
    }
}

impl From<NdArray> for Sequence {
    fn from(a: NdArray) -> Sequence {
        Sequence::Array(a)
    }
}
impl From<&NdArray> for Sequence {
    fn from(a: &NdArray) -> Sequence {
        Sequence::Array(a.clone())
    }
}
impl<A: Into<Operand>> From<Vec<A>> for Sequence {
    fn from(items: Vec<A>) -> Sequence {
        Sequence::List(items.into_iter().map(Into::into).collect())
    }
}
impl<A: Into<Operand>, const N: usize> From<[A; N]> for Sequence {
    fn from(items: [A; N]) -> Sequence {
        Sequence::List(items.into_iter().map(Into::into).collect())
    }
}
impl<A: Clone + Into<Operand>> From<&[A]> for Sequence {
    fn from(items: &[A]) -> Sequence {
        Sequence::List(items.iter().cloned().map(Into::into).collect())
    }
}
impl<A: Clone + Into<Operand>> From<&Vec<A>> for Sequence {
    fn from(items: &Vec<A>) -> Sequence {
        items.as_slice().into()
    }
}

/// `value` as an array of `dtype` that is contiguous, aligned and in native byte order as
/// far as `dtype` is. Arrays must allow the conversion according to `casting`; Python
/// values are converted like list elements (`PyArray_FromAny`).
fn converted(value: impl IntoArray, dtype: &DType, casting: Casting) -> Result<NdArray> {
    let nested = value.into_nested();
    if let Nested::Array(a) = &nested {
        require_cast(a.dtype(), dtype, casting, a.ndim() == 0)?;
        if a.dtype().is_same(dtype) && a.is_c_contiguous() && a.is_aligned() {
            return Ok(a.clone());
        }
        return a.astype_with(dtype, &AstypeOpts { order: Order::C, ..Default::default() });
    }
    array_with(nested, &ArrayOpts { dtype: Some(dtype.clone()), ..Default::default() })
}

/// Positions as contiguous array.
fn positions(value: impl IntoArray, casting: Casting) -> Result<NdArray> {
    converted(value, &DType::INTP, casting)
}

/// The elements of a contiguous, aligned array of positions. Nobody may write to the
/// array while the slice is in use.
///
/// # Safety
/// `a` must come from [`positions`] and not share memory with anything that changes.
unsafe fn as_positions(a: &NdArray) -> &[isize] {
    debug_assert!(a.is_c_contiguous() && a.is_aligned() && a.itemsize() == size_of::<isize>());
    if a.size() == 0 {
        // Arrays without elements count as aligned wherever they are.
        return &[];
    }
    // SAFETY: see above.
    unsafe { std::slice::from_raw_parts(a.data_ptr() as *const isize, a.size()) }
}

/// Positions that stay the same while elements of `dtype` are replaced: releasing objects
/// can run code that changes any array.
fn detached(positions: NdArray, dtype: &DType) -> Result<NdArray> {
    if dtype.is_refcounted() { positions.copy() } else { Ok(positions) }
}

/// The array and axis to work on, with all elements in C order. Without an axis the array
/// is flattened (`PyArray_CheckAxis`).
fn along(a: &NdArray, axis: impl Into<Axis>) -> Result<(NdArray, usize)> {
    let axis = axis.into();
    let flat = axis.is_none() || a.ndim() == 0;
    let a = if flat && a.ndim() != 1 { a.ravel()? } else { a.clone() };
    let axis = match axis {
        Axis::None => 0,
        Axis::One(axis) => normalize_axis_index(axis, a.ndim(), None)?,
        axis => axis.single(a.ndim())?,
    };
    let a = if a.is_c_contiguous() && a.is_aligned() { a } else { a.copy()? };
    Ok((a, axis))
}

/// Does `out` share memory with `a`, although it is not the same handle for the caller?
fn overlap(a: &NdArray, b: &NdArray) -> bool {
    arrays_overlap(a, b)
}

/// A copy of `a` that is written instead of `a`, if its elements are not contiguous and
/// aligned (`NPY_ARRAY_CARRAY | NPY_ARRAY_WRITEBACKIFCOPY`).
fn writeback_copy(a: &NdArray) -> Result<Option<NdArray>> {
    if !a.is_writeable() {
        crate::bail!(Value, "WRITEBACKIFCOPY base is read-only");
    }
    a.require_writeable("output array")?;
    if a.is_c_contiguous() && a.is_aligned() {
        return Ok(None);
    }
    a.copy_order(Order::C).map(Some)
}

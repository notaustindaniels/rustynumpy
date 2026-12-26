//! `take_along_axis` and `put_along_axis` (`lib/_shape_base_impl.py`).

use super::count_to;
use crate::args::{Axis, NewShape};
use crate::array::NdArray;
use crate::bail;
use crate::create::IntoArray;
use crate::dtype::DType;
use crate::dtype::info::{AbstractType, issubdtype};
use crate::error::Result;
use crate::index::Index;

/// Index with `indices` for one axis, while the other axes keep their positions.
fn matching_index(shape: &[usize], indices: &NdArray, axis: usize) -> Result<Vec<Index>> {
    if !issubdtype(indices.dtype(), AbstractType::Integer) {
        bail!(Index, "`indices` must be an integer array");
    }
    if shape.len() != indices.ndim() {
        bail!(Value, "`indices` and `arr` must have the same number of dimensions");
    }
    let entry = |(i, &n): (usize, &usize)| {
        if i == axis {
            return Ok(Index::Array(indices.clone()));
        }
        let mut ones = NewShape::from_elem(1, shape.len());
        ones[i] = -1;
        Ok(Index::Array(count_to(n as isize, &DType::INTP)?.reshape(&ones[..])?))
    };
    shape.iter().enumerate().map(entry).collect()
}

fn require_flat(indices: &NdArray) -> Result<()> {
    if indices.ndim() != 1 {
        bail!(Value, "when axis=None, `indices` must have a single dimension.");
    }
    Ok(())
}

/// Take elements by their positions along `axis`. `indices` has as many dimensions as
/// `a`, and its other axes are matched with those of `a`: such arrays are the results
/// of `argsort`, or of `argmax` with `keepdims`. Without an axis, `indices` has one
/// dimension and refers to all elements in C order.
///
/// ```
/// use rustynumpy_core::{NdArray, manip::take_along_axis};
/// let a = NdArray::from_shape_vec([2, 3], vec![10, 30, 20, 60, 40, 50])?;
/// let largest = NdArray::from_shape_vec([2, 1], vec![1, 0])?;
/// assert_eq!(take_along_axis(&a, &largest, 1)?.to_vec::<i32>()?, [30, 60]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn take_along_axis(a: &NdArray, indices: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    let axis = axis.into();
    if axis.is_none() {
        require_flat(indices)?;
        let a = a.ravel()?;
        return a.index(&matching_index(a.shape(), indices, 0)?);
    }
    let axis = axis.single(a.ndim())?;
    a.index(&matching_index(a.shape(), indices, axis)?)
}

/// Replace elements by their positions along `axis`, the inverse of
/// [`take_along_axis`]. The values are broadcast to the shape that this would return.
///
/// Without an axis, this only works for C-contiguous arrays, as in NumPy: others fail
/// as if they were read-only.
pub fn put_along_axis(
    a: &NdArray,
    indices: &NdArray,
    values: impl IntoArray,
    axis: impl Into<Axis>,
) -> Result<()> {
    let axis = axis.into();
    if axis.is_none() {
        require_flat(indices)?;
        let mut flat = a.ravel()?;
        if !a.is_c_contiguous() {
            flat.set_writeable(false)?;
        }
        return flat.set_index(&matching_index(flat.shape(), indices, 0)?, values);
    }
    let axis = axis.single(a.ndim())?;
    a.set_index(&matching_index(a.shape(), indices, axis)?, values)
}

//! Indexing with integers, slices, `...` and new axes (`mapping.c`).

use super::Index;
use crate::args::{Dims, MAXDIMS, Strides};
use crate::array::NdArray;
use crate::create::{self, IntoArray};
use crate::error::Result;
use crate::operand::Operand;

/// `a[index]` for an index without arrays and field names. The result is a view,
/// unless there is an integer for every axis: a single element is a copy, except
/// for elements with fields, which NumPy keeps connected to the array.
pub(super) fn get(a: &NdArray, index: &[Index]) -> Result<NdArray> {
    let v = view(a, index)?;
    if is_element(a, index) && !a.dtype().has_fields() { v.copy() } else { Ok(v) }
}

/// `a[index] = value` for an index without arrays and field names.
pub(super) fn set(a: &NdArray, index: &[Index], value: impl IntoArray) -> Result<()> {
    a.require_writeable("assignment destination")?;
    let v = view(a, index)?;
    match value.as_weak() {
        Some(value) => v.assign_operand(&Operand::Weak(value)),
        None if is_element(a, index) => create::assign_element(&v, &value.into_nested()),
        None => create::assign_value(&v, value.into_nested()),
    }
}

/// Is there an integer for every axis, and nothing else?
fn is_element(a: &NdArray, index: &[Index]) -> bool {
    index.len() == a.ndim() && index.iter().all(|i| matches!(i, Index::Int(_)))
}

/// View of the part of `a` that the index selects.
pub(super) fn view(a: &NdArray, index: &[Index]) -> Result<NdArray> {
    if index.len() > 2 * MAXDIMS {
        crate::bail!(Index, "too many indices for array");
    }
    let (mut removed, mut slices, mut ellipses, mut added) = (0, 0, 0, 0);
    for entry in index {
        match entry {
            Index::Int(_) => removed += 1,
            Index::Slice(_) => slices += 1,
            Index::Ellipsis => ellipses += 1,
            Index::NewAxis => added += 1,
            Index::Array(_) | Index::Field(_) | Index::Fields(_) => {}
        }
    }
    if ellipses > 1 {
        crate::bail!(Index, "an index can only have a single ellipsis ('...')");
    }
    let used = removed + slices;
    if used > a.ndim() {
        crate::bail!(
            Index,
            "too many indices for array: array is {}-dimensional, but {used} were indexed",
            a.ndim()
        );
    }
    let ndim = a.ndim() - removed + added;
    if ndim > MAXDIMS {
        crate::bail!(
            Index,
            "number of dimensions must be within [0, {MAXDIMS}], indexing result would have {ndim}"
        );
    }
    let (mut shape, mut strides) = (Dims::new(), Strides::new());
    let (mut offset, mut axis) = (0isize, 0);
    let keep = |shape: &mut Dims, strides: &mut Strides, axis: usize| {
        shape.push(a.shape()[axis]);
        strides.push(a.strides()[axis]);
    };
    for entry in index {
        match *entry {
            Index::NewAxis => {
                shape.push(1);
                strides.push(0);
            }
            Index::Ellipsis => {
                for _ in used..a.ndim() {
                    keep(&mut shape, &mut strides, axis);
                    axis += 1;
                }
            }
            Index::Int(i) => {
                let n = a.shape()[axis] as isize;
                if i < -n || i >= n {
                    crate::bail!(Index, "index {i} is out of bounds for axis {axis} with size {n}");
                }
                offset += (if i < 0 { i + n } else { i }) * a.strides()[axis];
                axis += 1;
            }
            Index::Slice(s) => {
                let (start, step, count) = s.indices(a.shape()[axis])?;
                if count == 0 {
                    // As in NumPy: no offset, and the old stride.
                    strides.push(a.strides()[axis]);
                } else {
                    offset += start * a.strides()[axis];
                    strides.push(a.strides()[axis].wrapping_mul(step));
                }
                shape.push(count);
                axis += 1;
            }
            Index::Array(_) | Index::Field(_) | Index::Fields(_) => {
                unreachable!("not a basic index")
            }
        }
    }
    while axis < a.ndim() {
        keep(&mut shape, &mut strides, axis);
        axis += 1;
    }
    // SAFETY: every element of the view is an element of the array, or there are none.
    Ok(unsafe {
        a.view_raw(a.data_ptr().wrapping_offset(offset), a.dtype().clone(), shape, strides)
    })
}

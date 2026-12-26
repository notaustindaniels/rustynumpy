//! `reshape`, `ravel` and `flatten` (`shape.c`).

use crate::alloc::{Allocated, sorted_stride_perm};
use crate::dims::{Dims, MAXDIMS, copy_dims, shape_string};
use crate::error::{Error, Result};
use crate::flags::{CopyMode, Order};
use crate::raw::{RawArray, strides_for};
use crate::transfer;
use smallvec::SmallVec;
use std::ops::Deref;

/// The elements of an array in another shape.
#[derive(Debug)]
pub enum Reshaped {
    /// They are still in the memory of that array.
    View(RawArray),
    Copy(Allocated),
}

impl Deref for Reshaped {
    type Target = RawArray;

    fn deref(&self) -> &RawArray {
        match self {
            Reshaped::View(view) => view,
            Reshaped::Copy(copy) => copy,
        }
    }
}

/// How to give an array another shape (`_reshape_with_copy_arg`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Reshape {
    pub shape: Dims,
    pub strides: Dims,
    /// If the elements cannot stay where they are, the order in which they have to be copied
    /// to contiguous memory first: [`C`](Order::C) or [`F`](Order::F). The strides are for
    /// the copy then.
    pub copy: Option<Order>,
    /// The order that the strides were made for, if they were.
    order: Option<Order>,
}

impl Reshape {
    /// One length may be negative, which stands for whatever is left. `order` is the order in
    /// which the elements are taken from the array and put into the new shape.
    pub fn new(array: &RawArray, shape: &[isize], order: Order, copy: CopyMode) -> Result<Reshape> {
        let order = match order {
            Order::Keep => {
                return Err(Error::value("order 'K' is not permitted for reshaping"));
            }
            order => without_any(array, order),
        };
        if copy != CopyMode::Always && *shape == array.shape[..] {
            return Ok(Reshape {
                shape: copy_dims(&array.shape),
                strides: copy_dims(&array.strides),
                copy: None,
                order: None,
            });
        }
        let shape = resolve_shape(shape, array.size())?;
        if shape.len() > MAXDIMS {
            return Err(Error::value(format!(
                "number of dimensions must be within [0, {MAXDIMS}]"
            )));
        }
        let has_order = match order {
            Order::F => array.is_f_contiguous(),
            _ => array.is_c_contiguous(),
        };
        if copy != CopyMode::Always && !has_order {
            if let Some(strides) = nocopy_strides(array, &shape, order) {
                return Ok(Reshape {
                    shape,
                    strides,
                    copy: None,
                    order: None,
                });
            }
            if copy == CopyMode::Never {
                return Err(Error::value(
                    "Unable to avoid creating a copy while reshaping.",
                ));
            }
        }
        let must_copy = copy == CopyMode::Always || !has_order;
        Ok(Reshape {
            strides: strides_for(&shape, array.itemsize(), order),
            shape,
            copy: must_copy.then_some(order),
            order: Some(order),
        })
    }

    /// The array in the new shape, or the copy of it, if it has to be copied.
    pub fn view(&self, array: &RawArray) -> RawArray {
        let mut view = array.with_layout(&self.shape, &self.strides);
        if let Some(order) = self.order {
            view.set_order(order);
        }
        view
    }

    /// Does it.
    ///
    /// # Safety
    /// `array` must be the array that this was made for, and readable.
    pub unsafe fn run(&self, array: &RawArray) -> Result<Reshaped> {
        let Some(order) = self.copy else {
            return Ok(Reshaped::View(self.view(array)));
        };
        // SAFETY: guaranteed by the caller.
        let mut copy = unsafe { transfer::to_new(array, &array.dtype, order)? };
        copy.set_layout(&self.shape, &self.strides);
        Ok(Reshaped::Copy(copy))
    }
}

/// `arr.reshape(shape, order=order, copy=copy)`, see [`Reshape::new`].
///
/// # Safety
/// The array must be readable.
pub unsafe fn reshape(
    array: &RawArray,
    shape: &[isize],
    order: Order,
    copy: CopyMode,
) -> Result<Reshaped> {
    // SAFETY: guaranteed by the caller.
    unsafe { Reshape::new(array, shape, order, copy)?.run(array) }
}

/// The view that `arr.shape = shape` makes out of an array (`array_shape_set_internal`).
pub fn with_shape(array: &RawArray, shape: &[isize]) -> Result<RawArray> {
    let reshape = Reshape::new(array, shape, Order::C, CopyMode::IfNeeded)?;
    if reshape.copy.is_some() {
        return Err(Error::attribute(
            "Incompatible shape for in-place modification. Use `.reshape()` to make a copy \
             with the desired shape.",
        ));
    }
    Ok(array.with_layout(&reshape.shape, &reshape.strides))
}

/// [`Any`](Order::Any) means Fortran order for arrays that have it, but not C order.
fn without_any(array: &RawArray, order: Order) -> Order {
    match order {
        Order::Any if array.is_fortran() => Order::F,
        Order::Any => Order::C,
        order => order,
    }
}

/// A shape for `size` elements, where at most one length is negative and gets replaced by what
/// is left (`_fix_unknown_dimension`).
pub fn resolve_shape(shape: &[isize], size: usize) -> Result<Dims> {
    let size = size as isize;
    let mismatch = || {
        Error::value(format!(
            "cannot reshape array of size {size} into shape {}",
            shape_string(shape)
        ))
    };
    let (mut known, mut unknown) = (1isize, None);
    for (axis, &len) in shape.iter().enumerate() {
        if len >= 0 {
            known = known.checked_mul(len).ok_or_else(mismatch)?;
        } else if unknown.replace(axis).is_some() {
            return Err(Error::value("can only specify one unknown dimension"));
        }
    }
    let mut shape = Dims::from_slice(shape);
    match unknown {
        Some(axis) if known != 0 && size % known == 0 => shape[axis] = size / known,
        None if size == known => {}
        _ => return Err(mismatch()),
    }
    Ok(shape)
}

/// The strides with which the elements of an array, in C or Fortran order, have another shape
/// without being moved, if there are such strides (`_attempt_nocopy_reshape`). There are none
/// if the shape is not for the same number of elements.
///
/// The order says how to go through the axes. It has nothing to do with the places of the
/// elements in memory.
pub fn nocopy_strides(array: &RawArray, shape: &[isize], order: Order) -> Option<Dims> {
    let is_fortran = order == Order::F;
    if resolve_shape(shape, array.size()).ok()?[..] != *shape {
        return None;
    }
    if array.size() == 0 {
        return Some(strides_for(shape, array.itemsize(), order));
    }
    // Axes of length 1 have no effect, but their strides do not matter either.
    let old: SmallVec<[(isize, isize); 4]> = array
        .shape
        .iter()
        .copied()
        .zip(array.strides.iter().copied())
        .filter(|axis| axis.0 != 1)
        .collect();
    let mut strides = Dims::from_elem(0, shape.len());
    // Find groups of old and of new axes with the same number of elements. The old ones have
    // to be contiguous among themselves.
    let (mut old_start, mut start) = (0, 0);
    while start < shape.len() && old_start < old.len() {
        let (mut old_end, mut end) = (old_start + 1, start + 1);
        let (mut old_size, mut size) = (old[old_start].0, shape[start]);
        while size != old_size {
            if size < old_size {
                size *= shape[end];
                end += 1;
            } else {
                old_size *= old[old_end].0;
                old_end += 1;
            }
        }
        let group = &old[old_start..old_end];
        let is_contiguous = group.windows(2).all(|axes| {
            let ((first_len, first), (last_len, last)) = (axes[0], axes[1]);
            if is_fortran {
                last == first_len.wrapping_mul(first)
            } else {
                first == last_len.wrapping_mul(last)
            }
        });
        if !is_contiguous {
            return None;
        }
        if is_fortran {
            strides[start] = group[0].1;
            for axis in start + 1..end {
                strides[axis] = strides[axis - 1].wrapping_mul(shape[axis - 1]);
            }
        } else {
            strides[end - 1] = group[group.len() - 1].1;
            for axis in (start + 1..end).rev() {
                strides[axis - 1] = strides[axis].wrapping_mul(shape[axis]);
            }
        }
        (old_start, start) = (old_end, end);
    }
    // The remaining axes have length 1.
    let rest = match start.checked_sub(1) {
        None => array.itemsize() as isize,
        Some(last) if is_fortran => strides[last].wrapping_mul(shape[last]),
        Some(last) => strides[last],
    };
    strides[start..].fill(rest);
    Some(strides)
}

/// All elements of an array along one axis, if they already lie in this order in memory without
/// gaps. [`Keep`](Order::Keep) is satisfied with any order. Otherwise [`flatten`] makes a copy.
pub fn flat_view(array: &RawArray, order: Order) -> Option<RawArray> {
    let has_order = match order {
        Order::C => array.is_c_contiguous(),
        Order::F => array.is_f_contiguous(),
        Order::Any => array.is_c_contiguous() || array.is_f_contiguous(),
        Order::Keep => {
            array.is_c_contiguous() || array.is_f_contiguous() || has_contiguous_axes(array)
        }
    };
    let itemsize = array.itemsize() as isize;
    has_order.then(|| array.with_layout(&[array.size() as isize], &[itemsize]))
}

/// Whether an array is contiguous with its axes in some order.
fn has_contiguous_axes(array: &RawArray) -> bool {
    let mut stride = array.itemsize() as isize;
    for &axis in sorted_stride_perm(&array.strides).iter().rev() {
        let len = array.shape[axis];
        if len != 1 {
            if array.strides[axis] != stride {
                return false;
            }
            stride = stride.wrapping_mul(len);
        }
    }
    true
}

/// `arr.ravel(order)` (`PyArray_Ravel`): the elements along one axis, copied only if
/// [`flat_view`] does not find them in the right order.
///
/// # Safety
/// The array must be readable.
pub unsafe fn ravel(array: &RawArray, order: Order) -> Result<Reshaped> {
    match flat_view(array, order) {
        Some(view) => Ok(Reshaped::View(view)),
        // SAFETY: guaranteed by the caller.
        None => unsafe { flatten(array, order).map(Reshaped::Copy) },
    }
}

/// `arr.flatten(order)` (`PyArray_Flatten`): a copy of the elements along one axis.
/// [`Keep`](Order::Keep) takes them in the order in which they lie in memory.
///
/// # Safety
/// The array must be readable.
pub unsafe fn flatten(array: &RawArray, order: Order) -> Result<Allocated> {
    let shape = [array.size() as isize];
    let flat = Allocated::uninit(&shape, array.dtype.clone(), Order::C)?;
    // SAFETY: guaranteed by the caller. The new array has as many elements.
    unsafe { transfer::copy_as_flat(&flat, array, without_any(array, order))? };
    Ok(flat)
}

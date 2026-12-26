//! Strides for new arrays, and for arrays of the caller's memory (`shape.c`, `arrayobject.c`,
//! `getset.c`).

use super::axes::AxisList;
use crate::dims::Dims;
use crate::error::{Error, Result};
use crate::flags::ArrayFlags;
use crate::overlap::offset_bounds;
use crate::raw::RawArray;
use std::borrow::Borrow;
use std::ops::Range;

/// The axes of several arrays with `ndim` axes from the largest to the smallest stride, for a
/// result that is laid out like them (`PyArray_CreateMultiSortedStridePerm`). `nditer` goes by
/// the same rules: Axes stay in C order where the arrays contradict each other or say nothing.
pub fn common_stride_order<A: Borrow<RawArray>>(arrays: &[A], ndim: usize) -> AxisList {
    let mut order: AxisList = (0..ndim).collect();
    for i in 1..ndim {
        let axis = order[i];
        let mut position = i;
        for j in (0..i).rev() {
            let other = order[j];
            let mut is_larger = arrays
                .iter()
                .map(Borrow::borrow)
                .filter(|array| array.shape[axis] != 1 && array.shape[other] != 1)
                .map(|array| {
                    array.strides[axis].wrapping_abs() > array.strides[other].wrapping_abs()
                })
                .peekable();
            if is_larger.peek().is_none() {
                // Nobody knows about these two, but there may be more to say about the next.
                continue;
            }
            if !is_larger.all(|is_larger| is_larger) {
                break;
            }
            position = j;
        }
        order[position..=i].rotate_right(1);
    }
    order
}

/// Strides of an array without gaps whose axes have this order in memory, from the outermost
/// to the innermost one.
pub fn strides_in_order(shape: &[isize], itemsize: usize, order: &[usize]) -> Dims {
    let mut strides = Dims::from_elem(0, shape.len());
    let mut stride = itemsize as isize;
    for &axis in order.iter().rev() {
        strides[axis] = stride;
        stride = stride.wrapping_mul(shape[axis]);
    }
    strides
}

/// Whether all elements of an array with these strides lie in `memory`, a range of bytes
/// counted from the first element (`PyArray_CheckStrides`).
pub fn strides_fit(
    shape: &[isize],
    strides: &[isize],
    itemsize: usize,
    memory: Range<isize>,
) -> bool {
    let (mut low, mut high) = (0isize, 0isize);
    if !shape.contains(&0) {
        high = itemsize as isize;
        for (&len, &stride) in shape.iter().zip(strides) {
            let reach = len.checked_sub(1).and_then(|n| stride.checked_mul(n));
            let bound = match reach {
                Some(..0) => &mut low,
                _ => &mut high,
            };
            let Some(sum) = reach.and_then(|reach| bound.checked_add(reach)) else {
                return false;
            };
            *bound = sum;
        }
    }
    memory.start <= low && high <= memory.end
}

/// The bytes that `owner` extends over, counted from the first element of `array`.
fn memory_of(owner: &RawArray, array: &RawArray) -> Range<isize> {
    let (low, high) = offset_bounds(&owner.shape, &owner.strides, owner.itemsize());
    let distance = owner.data.addr().wrapping_sub(array.data.addr()) as isize;
    distance.wrapping_add(low)..distance.wrapping_add(high)
}

/// Whether the elements of an array still are where `owner`, the array with the memory, has
/// references. Another element of the owner has them at the same distance from its start.
fn stays_on_references(array: &RawArray, strides: &[isize], owner: &RawArray) -> bool {
    let is_whole_elements = |stride: isize| {
        owner.flags.contains(ArrayFlags::OWNDATA) && stride % owner.itemsize() as isize == 0
    };
    let mut axes = array.shape.iter().zip(&array.strides).zip(strides);
    array.size() == 0
        || axes.all(|((&len, &old), &new)| len == 1 || new == old || is_whole_elements(new))
}

/// What `arr.strides = strides` makes of an array (`array_strides_set`). Its elements may not
/// leave the memory of `owner`, the array at the end of the chain of bases, or if that has a
/// buffer as its base the bytes of the `buffer`, which are counted from the first element.
///
/// NumPy takes any bytes that elements get to for references, which this refuses.
pub fn with_strides(
    array: &RawArray,
    strides: &[isize],
    owner: &RawArray,
    buffer: Option<Range<isize>>,
) -> Result<RawArray> {
    if strides.len() != array.ndim() {
        return Err(Error::value(format!(
            "strides must be  same length as shape ({})",
            array.ndim()
        )));
    }
    let memory = buffer.unwrap_or_else(|| memory_of(owner, array));
    if !strides_fit(&array.shape, strides, array.itemsize(), memory) {
        return Err(Error::value(
            "strides is not compatible with available memory",
        ));
    }
    if array.dtype.has_refs() && !stays_on_references(array, strides, owner) {
        return Err(Error::value(
            "strides is not compatible with the references in memory",
        ));
    }
    let mut layout = array.clone();
    layout.strides = Dims::from_slice(strides);
    layout.update_flags();
    Ok(layout)
}

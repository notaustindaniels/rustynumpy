//! Choosing, removing and rearranging axes (`shape.c`, `conversion_utils.c`,
//! `multiarraymodule.c`).

use crate::dims::{Dims, normalize_axis};
use crate::error::{Error, Result};
use crate::flags::Order;
use crate::raw::RawArray;
use smallvec::SmallVec;

/// Numbers of axes, counted from the first one.
pub type AxisList = SmallVec<[usize; 4]>;

/// For every axis of an array whether it is meant.
pub type AxisFlags = SmallVec<[bool; 8]>;

/// Marks the axes that a tuple selects, which may count from the end but not name an axis twice
/// (`PyArray_ConvertMultiAxis`).
pub fn mark_axes(axes: &[isize], ndim: usize) -> Result<AxisFlags> {
    let mut marked = AxisFlags::from_elem(false, ndim);
    for &axis in axes {
        if std::mem::replace(&mut marked[normalize_axis(axis, ndim)?], true) {
            return Err(Error::value("duplicate value in 'axis'"));
        }
    }
    Ok(marked)
}

/// Marks a single axis. An array without axes accepts 0 and -1, for which there is nothing to
/// mark.
pub fn mark_axis(axis: isize, ndim: usize) -> Result<AxisFlags> {
    match axis {
        0 | -1 if ndim == 0 => Ok(AxisFlags::new()),
        axis => mark_axes(&[axis], ndim),
    }
}

/// Checks the argument of `arr.transpose(axes)`, which has to name each axis once, possibly
/// counted from the end (`PyArray_Transpose`).
pub fn permutation(axes: &[isize], ndim: usize) -> Result<AxisList> {
    if axes.len() != ndim {
        return Err(Error::value("axes don't match array"));
    }
    let mut seen = AxisFlags::from_elem(false, ndim);
    axes.iter()
        .map(|&axis| {
            // Converted to a C int.
            let axis = normalize_axis(axis as i32 as isize, ndim)?;
            match std::mem::replace(&mut seen[axis], true) {
                true => Err(Error::value("repeated axis in transpose")),
                false => Ok(axis),
            }
        })
        .collect()
}

/// `arr.transpose(axes)`, or `arr.T` without axes.
pub fn transpose(array: &RawArray, axes: Option<&[isize]>) -> Result<RawArray> {
    let shuffled = match axes {
        None => array.reversed(),
        Some(axes) => array.transpose(&permutation(axes, array.ndim())?),
    };
    Ok(shuffled.with_layout(&shuffled.shape, &shuffled.strides))
}

/// `arr.swapaxes(axis1, axis2)` (`PyArray_SwapAxes`)
pub fn swap_axes(array: &RawArray, axis1: isize, axis2: isize) -> Result<RawArray> {
    let ndim = array.ndim();
    let find = |axis: isize, name: &'static str| {
        normalize_axis(axis, ndim)
            .map_err(|_| Error::axis_with_prefix(axis, ndim, Some(name.into())))
    };
    let (axis1, axis2) = (find(axis1, "axis1")?, find(axis2, "axis2")?);
    let (mut shape, mut strides) = (array.shape.clone(), array.strides.clone());
    shape.swap(axis1, axis2);
    strides.swap(axis1, axis2);
    Ok(array.with_layout(&shape, &strides))
}

/// `arr.mT`: exchanges the last two axes (`PyArray_MatrixTranspose`).
pub fn matrix_transpose(array: &RawArray) -> Result<RawArray> {
    if array.ndim() < 2 {
        return Err(Error::value("matrix transpose with ndim < 2 is undefined"));
    }
    swap_axes(array, -2, -1)
}

/// `arr.squeeze(axis)`: removes the marked axes, which must have length 1
/// (`PyArray_SqueezeSelected`), or all of this length (`PyArray_Squeeze`).
///
/// NumPy returns the array itself if this leaves all axes in place.
pub fn squeeze(array: &RawArray, axes: Option<&[bool]>) -> Result<RawArray> {
    let is_unit = array.shape.iter().map(|&len| len == 1);
    let Some(marked) = axes else {
        return Ok(remove_axes(array, &is_unit.collect::<AxisFlags>()));
    };
    if marked
        .iter()
        .zip(is_unit)
        .any(|(&marked, is_unit)| marked && !is_unit)
    {
        return Err(Error::value(
            "cannot select an axis to squeeze out which has size not equal to one",
        ));
    }
    Ok(remove_axes(array, marked))
}

/// The array at index 0 of the marked axes, without these (`PyArray_RemoveAxesInPlace`). They
/// must not have length 0.
pub fn remove_axes(array: &RawArray, marked: &[bool]) -> RawArray {
    let (shape, strides): (Dims, Dims) = array
        .shape
        .iter()
        .zip(&array.strides)
        .zip(marked)
        .filter(|(_, marked)| !**marked)
        .map(|((len, stride), _)| (*len, *stride))
        .unzip();
    array.with_layout(&shape, &strides)
}

/// Adds axes of length 1 in front until there are `ndim`, like `np.array(arr, ndmin=ndim)`
/// (`_prepend_ones`). Their strides are those of an array without gaps, in `order` or that of
/// the array.
pub fn prepend_ones(array: &RawArray, ndim: usize, order: Order) -> RawArray {
    let missing = ndim.saturating_sub(array.ndim());
    let stride = match (array.shape.first(), array.strides.first()) {
        (Some(&len), Some(&stride)) if order != Order::F && !array.is_fortran() => {
            stride.wrapping_mul(len)
        }
        _ => array.itemsize() as isize,
    };
    let mut shape = Dims::from_elem(1, missing);
    shape.extend_from_slice(&array.shape);
    let mut strides = Dims::from_elem(stride, missing);
    strides.extend_from_slice(&array.strides);
    array.with_layout(&shape, &strides)
}

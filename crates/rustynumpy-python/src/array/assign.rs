//! Copying Python objects into arrays.

use super::coercion;
use super::object::might_be_written;
use crate::prelude::*;
use crate::support::convert::CopyMode;
use rustynumpy_core::dtype::DTypeClass;
use rustynumpy_core::transfer;

/// `dst[...] = src` for arrays (`PyArray_AssignArray`).
pub fn assign_array(
    dst: &Arr<'_>,
    src: &RawArray,
    mask: Option<&RawArray>,
    casting: Casting,
) -> PyResult<()> {
    let target = dst.raw();
    // Nothing happens if both are the same, so that even a read-only array will do.
    if src.ndim() == 0 || !transfer::is_same_view(&target, src) {
        might_be_written(dst)?;
    }
    // SAFETY: the array can be written to if it says so.
    unsafe { transfer::assign_array(&target, src, mask, casting).or_raise() }
}

/// `dst[...] = src` for any object (`PyArray_CopyObject`).
///
/// NumPy leaves it to the caller to check whether `dst` is read-only if the object is neither
/// an array nor broadcast. This fails then.
pub fn copy_object<'py>(dst: &Arr<'py>, src: &Obj<'py>) -> PyResult<()> {
    // SAFETY: the array can be written to if it says so.
    unsafe { copy(&dst.raw(), Some(dst), src) }
}

/// Like [`copy_object`] for engine arrays.
///
/// # Safety
/// `dst` must be writable if it says so, and stay so while Python code runs.
pub unsafe fn copy_object_to(dst: &RawArray, src: &Obj<'_>) -> PyResult<()> {
    // SAFETY: guaranteed by the caller.
    unsafe { copy(dst, None, src) }
}

/// `object` is the array for `dst`, unless this belongs to the engine alone.
unsafe fn copy<'py>(dst: &RawArray, object: Option<&Arr<'py>>, src: &Obj<'py>) -> PyResult<()> {
    let assign = |array: &RawArray| match object {
        Some(object) => assign_array(object, array, None, Casting::Unsafe),
        // SAFETY: guaranteed by the caller.
        None => unsafe { transfer::assign_array(dst, array, None, Casting::Unsafe).or_raise() },
    };
    let class = Some(DTypeClass::Num(dst.dtype.num()));
    let found = coercion::discover(src, dst.ndim(), class, Some(&dst.dtype), CopyMode::IfNeeded)?;
    if let Some(array) = found.single_array() {
        return assign(&array.raw());
    }
    if found.shape == dst.shape && dst.is_writeable() {
        let subclass = object.filter(|array| !array.is_base_class() && !found.is_scalar());
        // SAFETY: guaranteed by the caller.
        return unsafe {
            match subclass {
                Some(array) => coercion::assign_from_cache_to(array, found),
                None => fill(dst, src, found),
            }
        };
    }
    let order = if dst.is_f_contiguous() {
        Order::F
    } else {
        Order::C
    };
    let temporary = Allocated::uninit(&found.shape, dst.dtype.clone(), order).or_raise()?;
    // SAFETY: a new array of the right shape.
    unsafe { fill(temporary.raw(), src, found)? };
    assign(temporary.raw())
}

unsafe fn fill(dst: &RawArray, src: &Obj<'_>, found: coercion::Discovery<'_>) -> PyResult<()> {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if found.is_scalar() {
            coercion::pack(&dst.dtype, src, dst.data)
        } else {
            coercion::assign_from_cache(dst, found)
        }
    }
}

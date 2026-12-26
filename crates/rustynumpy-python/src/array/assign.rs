//! Copying Python objects into arrays.

use super::coercion;
use crate::prelude::*;
use crate::support::convert::CopyMode;
use rustynumpy_core::dtype::DTypeClass;
use rustynumpy_core::transfer;

/// `dst[...] = src` for any object (`PyArray_CopyObject`).
pub fn copy_object<'py>(dst: &Arr<'py>, src: &Obj<'py>) -> PyResult<()> {
    let subclass = (!dst.is_base_class()).then_some(dst);
    // SAFETY: the caller has checked that the array can be written to.
    unsafe { copy(&dst.raw(), subclass, src) }
}

/// `dst[...] = src`, unless `dst` is read-only.
pub fn copy_into<'py>(dst: &Arr<'py>, src: &Obj<'py>) -> PyResult<()> {
    dst.require_writeable("assignment destination")?;
    copy_object(dst, src)
}

/// Like [`copy_object`] for engine arrays.
///
/// # Safety
/// `dst` must be writable, and stay so while Python code runs.
pub unsafe fn copy_object_to(dst: &RawArray, src: &Obj<'_>) -> PyResult<()> {
    // SAFETY: guaranteed by the caller.
    unsafe { copy(dst, None, src) }
}

/// `subclass` is the object for `dst` if it is of a subclass of `ndarray`.
unsafe fn copy<'py>(dst: &RawArray, subclass: Option<&Arr<'py>>, src: &Obj<'py>) -> PyResult<()> {
    let class = Some(DTypeClass::Num(dst.dtype.num()));
    let found = coercion::discover(src, dst.ndim(), class, Some(&dst.dtype), CopyMode::IfNeeded)?;
    // SAFETY: guaranteed by the caller; temporary arrays have the right shape.
    unsafe {
        if let Some(array) = found.single_array() {
            return transfer::assign_array(dst, &array.raw(), None, Casting::Unsafe).or_raise();
        }
        if found.shape == dst.shape {
            return match subclass {
                Some(array) if !found.is_scalar() => coercion::assign_from_cache_to(array, found),
                _ => fill(dst, src, found),
            };
        }
        let order = if dst.is_f_contiguous() {
            Order::F
        } else {
            Order::C
        };
        let temporary = Allocated::uninit(&found.shape, dst.dtype.clone(), order).or_raise()?;
        fill(temporary.raw(), src, found)?;
        transfer::assign_array(dst, temporary.raw(), None, Casting::Unsafe).or_raise()
    }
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

/// `dst[...] = src` for arrays, casting whatever is needed
/// (`PyArray_CopyInto`).
pub fn copy_array(dst: &Arr<'_>, src: &Arr<'_>) -> PyResult<()> {
    // SAFETY: the caller has checked that the array can be written to.
    unsafe { transfer::assign_array(&dst.raw(), &src.raw(), None, Casting::Unsafe).or_raise() }
}

/// `dst[...] = src` for an `out` argument, which only allows casts to the same kind
/// (`PyArray_AssignArray` with `NPY_DEFAULT_ASSIGN_CASTING`).
pub fn copy_array_same_kind(dst: &Arr<'_>, src: &Arr<'_>) -> PyResult<()> {
    dst.require_writeable("assignment destination")?;
    // SAFETY: the array can be written to.
    unsafe { transfer::assign_array(&dst.raw(), &src.raw(), None, Casting::SameKind).or_raise() }
}

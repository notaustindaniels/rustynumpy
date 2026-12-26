//! Copies of object references, and casts to and from `object`.
//!
//! What it means to turn an element into an object or the other way round is up to the
//! host. Ported from the beginning of `multiarray/dtype_transfer.c`.

use super::{LoopFlags, Request, Transfer};
use crate::dtype::{DType, TypeNum};
use crate::error::Result;
use crate::object::{self, ObjPtr};

/// The cast between two dtypes at least one of which is `object`.
pub(super) fn find(request: &Request<'_>) -> Box<dyn Transfer> {
    let Request { src, dst, .. } = *request;
    match (src.num(), dst.num()) {
        (TypeNum::Object, TypeNum::Object) => Box::new(CopyObjects),
        (TypeNum::Object, _) => Box::new(FromObject(dst.clone())),
        _ => Box::new(ToObject(src.clone())),
    }
}

// Python signals errors in other ways than by floating point flags.
const FLAGS: LoopFlags = LoopFlags::NEEDS_HOST
    .with(LoopFlags::NO_FP_ERRORS)
    .with(LoopFlags::UNALIGNED_OK);

/// `_strided_to_strided_copy_references`
struct CopyObjects;

impl Transfer for CopyObjects {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        let vtable = object::vtable()?;
        for i in 0..n as isize {
            // SAFETY: the caller vouches for both runs. The new reference is taken before
            // the old one is given up, because they may be to the same object.
            unsafe {
                let object = src.offset(i * ss).cast::<ObjPtr>().read_unaligned();
                if !object.is_null() {
                    (vtable.incref)(object);
                }
                let old = replace(dst.offset(i * ds), object);
                if !old.is_null() {
                    (vtable.decref)(old);
                }
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        FLAGS
    }
}

/// Stores a reference and returns the one that was there before.
///
/// # Safety
/// `item` must be a valid object element, which need not be aligned.
#[inline]
unsafe fn replace(item: *mut u8, object: ObjPtr) -> ObjPtr {
    let item = item.cast::<ObjPtr>();
    // SAFETY: guaranteed by the caller.
    unsafe {
        let old = item.read_unaligned();
        item.write_unaligned(object);
        old
    }
}

/// `_strided_to_strided_any_to_object`
struct ToObject(DType);

impl Transfer for ToObject {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        let vtable = object::vtable()?;
        for i in 0..n as isize {
            let item = dst.wrapping_offset(i * ds);
            // SAFETY: the caller vouches for both runs. The old object is released last, because
            // that can run code which uses this element. NumPy empties it first, and does not
            // notice what has been stored since then.
            unsafe {
                let object = (vtable.getitem)(&self.0, src.offset(i * ss));
                let old = replace(item, *object.as_ref().unwrap_or(&std::ptr::null_mut()));
                if !old.is_null() {
                    (vtable.decref)(old);
                }
                object?;
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        FLAGS
    }
}

/// `strided_to_strided_object_to_any`
struct FromObject(DType);

impl Transfer for FromObject {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        let vtable = object::vtable()?;
        for i in 0..n as isize {
            let item = dst.wrapping_offset(i * ds);
            // SAFETY: the caller vouches for both runs.
            unsafe {
                let object = src.offset(i * ss).cast::<ObjPtr>().read_unaligned();
                if object.is_null() {
                    // Memory that has not been filled yet counts as None.
                    let none = (vtable.none)();
                    let result = (vtable.setitem)(&self.0, none, item);
                    (vtable.decref)(none);
                    result?;
                } else {
                    (vtable.setitem)(&self.0, object, item)?;
                }
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        FLAGS
    }
}

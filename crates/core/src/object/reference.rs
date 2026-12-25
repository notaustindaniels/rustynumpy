//! Owned references to object elements.

use std::fmt;

use super::{RawObject, runtime};

/// Owned reference to an object; null stands for `None`.
///
/// Neither `Send` nor `Sync`: an object can be or contain an `NdArray`.
pub struct ObjectRef(RawObject);

impl ObjectRef {
    /// `None`
    pub const NONE: ObjectRef = ObjectRef(std::ptr::null_mut());

    /// Take ownership of a pointer returned by the runtime.
    ///
    /// # Safety
    /// `raw` must be an owned reference (or null).
    #[inline]
    pub unsafe fn from_owned(raw: RawObject) -> ObjectRef {
        ObjectRef(raw)
    }
    /// Create a new reference to a borrowed pointer.
    ///
    /// # Safety
    /// `raw` must be alive (or null).
    #[inline]
    pub unsafe fn from_borrowed(raw: RawObject) -> ObjectRef {
        if !raw.is_null() {
            unsafe { runtime().incref(raw) };
        }
        ObjectRef(raw)
    }
    /// New reference to the element stored at `slot`.
    ///
    /// # Safety
    /// `slot` must hold an initialised object element.
    #[inline]
    pub unsafe fn load(slot: *const u8) -> ObjectRef {
        unsafe { ObjectRef::from_borrowed((slot as *const RawObject).read_unaligned()) }
    }
    /// Move this reference into the element at `slot`. The element it replaces
    /// is released last, because that may run arbitrary code.
    ///
    /// # Safety
    /// `slot` must hold an initialised object element.
    #[inline]
    pub unsafe fn store(self, slot: *mut u8) {
        unsafe {
            let slot = slot as *mut RawObject;
            let old = slot.read_unaligned();
            slot.write_unaligned(self.into_raw());
            drop(ObjectRef(old));
        }
    }
    #[inline]
    pub fn as_raw(&self) -> RawObject {
        self.0
    }
    /// Give up ownership without releasing the reference.
    #[inline]
    pub fn into_raw(self) -> RawObject {
        let raw = self.0;
        std::mem::forget(self);
        raw
    }
}

impl Clone for ObjectRef {
    fn clone(&self) -> Self {
        unsafe { ObjectRef::from_borrowed(self.0) }
    }
}
impl Drop for ObjectRef {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { runtime().decref(self.0) };
        }
    }
}
/// `repr(object)`
impl fmt::Debug for ObjectRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(runtime().repr(self).as_deref().unwrap_or("<object>"))
    }
}

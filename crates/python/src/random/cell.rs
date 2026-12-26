//! A field that holds a Python object and can be replaced through a shared reference.

use std::cell::Cell;
use std::ptr;

use pyo3::ffi;
use pyo3::prelude::*;

use crate::runtime::Object;
use crate::runtime::types::Visit;

/// An object or nothing.
pub struct ObjectCell(Cell<*mut ffi::PyObject>);

impl ObjectCell {
    pub const fn empty() -> ObjectCell {
        ObjectCell(Cell::new(ptr::null_mut()))
    }

    pub fn new(object: Object<'_>) -> ObjectCell {
        ObjectCell(Cell::new(object.into_ptr()))
    }

    /// The object, with a reference of its own: code that runs later may replace the field.
    #[inline]
    pub fn get<'py>(&self, py: Python<'py>) -> Option<Object<'py>> {
        // SAFETY: null or an object that the field owns.
        unsafe { Bound::from_borrowed_ptr_or_opt(py, self.0.get()) }
    }

    /// The object, or `None`.
    #[inline]
    pub fn or_none<'py>(&self, py: Python<'py>) -> Object<'py> {
        self.get(py).unwrap_or_else(|| py.None().into_bound(py))
    }

    /// Releases the old object, which can run Python code.
    pub fn set(&self, py: Python<'_>, object: Option<Object<'_>>) {
        let new = object.map_or(ptr::null_mut(), Bound::into_ptr);
        let old = self.0.replace(new);
        // SAFETY: null or a reference that the field owned.
        drop(unsafe { Bound::from_owned_ptr_or_opt(py, old) });
    }

    pub fn traverse(&self, visit: &mut Visit) {
        // SAFETY: null or an object that the field owns.
        unsafe { visit.raw(self.0.get()) };
    }

    /// Forget the object, for `tp_clear` and `tp_dealloc`.
    pub fn clear(&self) {
        let old = self.0.replace(ptr::null_mut());
        // SAFETY: null or a reference that the field owned. Fields belong to instances, which are
        // only released by an attached thread.
        unsafe { ffi::Py_XDECREF(old) };
    }
}

impl Drop for ObjectCell {
    fn drop(&mut self) {
        self.clear();
    }
}

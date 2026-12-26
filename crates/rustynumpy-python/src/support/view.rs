//! Buffers of Python objects.

use crate::prelude::*;
use std::ffi::c_int;
use std::ops::Deref;

/// A buffer of an object, which is released when this is dropped.
///
/// The struct is in a box because it may have pointers to itself, for example if the shape is
/// the length of the buffer.
pub struct View(Box<ffi::Py_buffer>);

impl View {
    pub fn of(obj: &Obj<'_>, flags: c_int) -> PyResult<View> {
        let mut view = Box::new(ffi::Py_buffer::new());
        // SAFETY: a live object, and a struct that is only used if the call succeeds.
        match unsafe { ffi::PyObject_GetBuffer(obj.as_ptr(), &mut *view, flags) } {
            0 => Ok(View(view)),
            _ => Err(PyErr::fetch(obj.py())),
        }
    }

    /// A buffer that can be written to, or else one that is only read. Tells which it is.
    pub fn writeable_or_not(obj: &Obj<'_>, flags: c_int) -> PyResult<(View, bool)> {
        match View::of(obj, flags | ffi::PyBUF_WRITABLE) {
            Ok(view) => Ok((view, true)),
            Err(_) => Ok((View::of(obj, flags)?, false)),
        }
    }

    /// The memory of a buffer without gaps.
    pub fn bytes(&self) -> &[u8] {
        match self.len {
            0 => &[],
            // SAFETY: the memory is there until the buffer is released.
            len => unsafe { std::slice::from_raw_parts(self.buf.cast(), len as usize) },
        }
    }
}

impl Deref for View {
    type Target = ffi::Py_buffer;

    fn deref(&self) -> &ffi::Py_buffer {
        &self.0
    }
}

impl Drop for View {
    fn drop(&mut self) {
        // SAFETY: filled by `PyObject_GetBuffer` and released once.
        unsafe { ffi::PyBuffer_Release(&mut *self.0) }
    }
}

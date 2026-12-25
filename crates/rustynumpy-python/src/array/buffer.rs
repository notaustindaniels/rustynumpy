//! The buffer protocol (`buffer.c`).

use crate::prelude::*;
use crate::support::todo;
use std::ffi::{c_int, c_void};

pub unsafe fn array_getbuffer(_a: &Arr<'_>, _view: *mut ffi::Py_buffer, _flags: c_int) -> PyResult<()> {
    Err(todo("buffer"))
}

pub unsafe fn scalar_getbuffer(_a: &Obj<'_>, _view: *mut ffi::Py_buffer, _flags: c_int) -> PyResult<()> {
    Err(todo("buffer"))
}

pub unsafe fn release_info(_info: *mut c_void) {}

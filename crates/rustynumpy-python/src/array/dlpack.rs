//! DLPack exchange (`dlpack.c`).

use crate::prelude::*;
use crate::support::todo;

pub fn dlpack<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.__dlpack__"))
}

pub fn dlpack_device<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.__dlpack_device__"))
}

pub fn from_dlpack<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("from_dlpack"))
}

pub fn register_dtype<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("_register_dlpack_dtype"))
}

pub fn registry_replace<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("_dlpack_registry_replace"))
}

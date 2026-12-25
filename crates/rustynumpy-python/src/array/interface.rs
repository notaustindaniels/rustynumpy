//! The `__array_interface__` and `__array_struct__` protocols (`getset.c`,
//! `common.c`, `ctors.c`).

use crate::prelude::*;
use crate::support::todo;

pub fn interface<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.__array_interface__"))
}

pub fn struct_<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.__array_struct__"))
}

//! String functions of the module (`multiarraymodule.c`, `string_ufuncs.cpp`).

use crate::prelude::*;
use crate::support::todo;

pub fn compare_chararrays<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("compare_chararrays"))
}

pub fn vec_string<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("_vec_string"))
}

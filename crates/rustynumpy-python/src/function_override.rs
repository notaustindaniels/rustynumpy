//! `__array_function__` dispatch (`arrayfunction_override.c`).

use crate::prelude::*;
use crate::support::todo;

pub fn get_implementing_args<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("_get_implementing_args"))
}

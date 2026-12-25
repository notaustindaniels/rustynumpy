//! Number formatting (`dragon4.c`, `multiarraymodule.c`).

use crate::prelude::*;
use crate::support::todo;

pub fn format_longfloat<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("format_longfloat"))
}

pub fn dragon4_positional<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("dragon4_positional"))
}

pub fn dragon4_scientific<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("dragon4_scientific"))
}

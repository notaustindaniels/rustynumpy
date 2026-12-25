//! Casting and promotion functions (`convert_datatype.c`, `multiarraymodule.c`).

use crate::prelude::*;
use crate::support::todo;

pub fn can_cast<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("can_cast"))
}

pub fn promote_types<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("promote_types"))
}

pub fn min_scalar_type<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("min_scalar_type"))
}

pub fn result_type<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("result_type"))
}

pub fn get_castingimpl<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("_get_castingimpl"))
}

pub fn is_view_safe_cast<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("_is_view_safe_cast"))
}

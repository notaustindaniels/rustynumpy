//! Business days (`datetime_busday.c`, `datetime_busdaycal.c`).

use crate::prelude::*;
use crate::support::todo;

pub fn busday_offset<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("busday_offset"))
}

pub fn busday_count<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("busday_count"))
}

pub fn is_busday<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("is_busday"))
}

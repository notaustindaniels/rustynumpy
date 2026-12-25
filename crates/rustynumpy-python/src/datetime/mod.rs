//! Datetime functions of the module (`datetime.c`, `datetime_strings.c`).

pub mod convert;

use crate::prelude::*;
use crate::support::todo;

pub fn datetime_data<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("datetime_data"))
}

pub fn datetime_as_string<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("datetime_as_string"))
}

pub fn set_datetimeparse_function<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("set_datetimeparse_function"))
}

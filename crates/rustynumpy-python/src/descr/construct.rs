//! Creating dtypes from Python objects (`descriptor.c`).

use crate::prelude::*;
use crate::support::todo;

pub fn dtype_new<'py>(_cls: &Bound<'py, PyType>, _args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    Err(todo("dtype()"))
}

pub fn class_new<'py>(_cls: &Bound<'py, PyType>, _args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    Err(todo("DType()"))
}

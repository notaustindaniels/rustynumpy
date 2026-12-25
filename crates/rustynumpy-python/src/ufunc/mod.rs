//! `numpy.ufunc` objects.

use crate::prelude::*;
use crate::support::todo;

pub fn lookup<'py>(_py: Python<'py>, name: &str) -> PyResult<Obj<'py>> {
    Err(todo(name))
}

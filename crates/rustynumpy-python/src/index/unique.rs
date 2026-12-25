//! Hash-based `unique` (`unique.cpp`).

use crate::prelude::*;
use crate::support::todo;

pub fn unique_hash<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("_unique_hash"))
}

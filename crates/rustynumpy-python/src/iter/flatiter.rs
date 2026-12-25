//! `arr.flat` (`iterators.c`).

use crate::prelude::*;
use crate::support::todo;

/// Creates `arr.flat` (`PyArray_IterNew`).
pub fn new<'py>(array: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = array;
    Err(todo("ndarray.flat"))
}

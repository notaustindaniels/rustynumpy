//! Copying Python objects into arrays.

use crate::prelude::*;
use crate::support::todo;

pub fn copy_object<'py>(_dst: &Arr<'py>, _src: &Obj<'py>) -> PyResult<()> {
    Err(todo("copy_object"))
}

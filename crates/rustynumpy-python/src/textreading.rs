//! `np.loadtxt`'s parser (`textreading/`).

use crate::prelude::*;
use crate::support::todo;

pub fn load_from_filelike<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("_load_from_filelike"))
}

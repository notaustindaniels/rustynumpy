//! `np.nditer` (`nditer_pywrap.c`).

use crate::prelude::*;
use crate::support::todo;

pub fn nested_iters<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("nested_iters"))
}

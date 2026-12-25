//! `shares_memory` and `may_share_memory` (`mem_overlap.c`).

use crate::prelude::*;
use crate::support::todo;

pub fn shares_memory<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("shares_memory"))
}

pub fn may_share_memory<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("may_share_memory"))
}

//! Constructors of the scalar types (`scalartypes.c.src`, `@name@_arrtype_new`).

use crate::prelude::*;
use crate::support::todo;

/// `tp_new` for a concrete scalar type.
pub fn slot_for(num: TypeNum) -> ffi::newfunc {
    let _ = num;
    slot!(new create)
}

pub fn create<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (cls, args);
    Err(todo("creating"))
}

pub fn scalars<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (cls, args);
    Err(todo("scalars"))
}

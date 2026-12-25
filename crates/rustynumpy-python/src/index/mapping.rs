//! Indexing with `arr[...]` (`mapping.c`).

use crate::prelude::*;
use crate::support::todo;

/// `arr[key]`
pub fn subscript<'py>(slf: &Arr<'py>, key: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, key);
    Err(todo("ndarray.__getitem__"))
}

/// `arr[key] = value`; `del arr[key]` is an error.
pub fn assign_subscript<'py>(slf: &Arr<'py>, key: &Obj<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let _ = (slf, key, value);
    Err(todo("ndarray.__setitem__"))
}

/// `arr[i]` through the sequence protocol, as iteration uses it.
pub fn item<'py>(slf: &Arr<'py>, index: isize) -> PyResult<Obj<'py>> {
    let _ = (slf, index);
    Err(todo("ndarray.__getitem__"))
}

//! Selecting, sorting and accumulating (`item_selection.c`, `calculation.c`).

use crate::prelude::*;
use crate::support::todo;

pub fn argmax<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.argmax"))
}

pub fn argmin<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.argmin"))
}

pub fn argpartition<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.argpartition"))
}

pub fn argsort<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.argsort"))
}

pub fn choose<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.choose"))
}

pub fn compress<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.compress"))
}

pub fn diagonal<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.diagonal"))
}

pub fn nonzero<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.nonzero"))
}

pub fn partition<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.partition"))
}

pub fn put<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.put"))
}

pub fn repeat<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.repeat"))
}

pub fn round<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.round"))
}

pub fn searchsorted<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.searchsorted"))
}

pub fn sort<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.sort"))
}

pub fn take<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.take"))
}

pub fn trace<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.trace"))
}

pub fn cumsum<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.cumsum"))
}

pub fn cumprod<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.cumprod"))
}

pub fn conjugate<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.conjugate"))
}

pub fn dot<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.dot"))
}

pub fn count_nonzero<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("count_nonzero"))
}

pub fn where_<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("where"))
}

pub fn lexsort<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("lexsort"))
}

pub fn putmask<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (py, args);
    Err(todo("putmask"))
}

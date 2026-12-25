//! Basic object protocol of arrays (`arrayobject.c`).

use super::ArrayObject;
use crate::prelude::*;
use crate::support::todo;
use pyo3::basic::CompareOp;

pub fn new<'py>(_cls: &Bound<'py, PyType>, _args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    Err(todo("ndarray()"))
}
pub fn repr<'py>(_a: &Arr<'py>) -> PyResult<Obj<'py>> {
    Err(todo("repr"))
}
pub fn str<'py>(_a: &Arr<'py>) -> PyResult<Obj<'py>> {
    Err(todo("str"))
}
pub fn iter<'py>(_a: &Arr<'py>) -> PyResult<Obj<'py>> {
    Err(todo("iter"))
}
pub fn richcompare<'py>(_a: &Arr<'py>, _b: &Obj<'py>, _op: CompareOp) -> PyResult<Obj<'py>> {
    Err(todo("compare"))
}
pub fn len(_a: &Arr<'_>) -> PyResult<usize> {
    Err(todo("len"))
}
pub fn contains(_a: &Arr<'_>, _b: &Obj<'_>) -> PyResult<bool> {
    Err(todo("in"))
}
pub fn require_writeable(_a: &Arr<'_>, _name: &str) -> PyResult<()> {
    Err(todo("writeable"))
}
pub unsafe fn release_buffer_info(_a: *mut ArrayObject) {}
pub unsafe fn discard_or_resolve_writeback(_py: Python<'_>, _a: *mut ArrayObject) {}

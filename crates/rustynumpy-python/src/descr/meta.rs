//! `_DTypeMeta`, the type of dtype classes (`dtypemeta.c`).

use crate::prelude::*;

fn meta_flags(cls: &Bound<'_, PyType>) -> u64 {
    // SAFETY: the attributes are only reachable on instances of the metaclass.
    unsafe { (*cls.as_ptr().cast::<super::DTypeMetaObject>()).flags }
}

fn flag<'py>(cls: &Bound<'py, PyType>, bit: u64) -> PyResult<Obj<'py>> {
    Ok(PyBool::new(cls.py(), meta_flags(cls) & bit != 0)
        .to_owned()
        .into_any())
}

pub fn is_abstract<'py>(cls: &Bound<'py, PyType>) -> PyResult<Obj<'py>> {
    flag(cls, super::DT_ABSTRACT)
}

pub fn is_legacy<'py>(cls: &Bound<'py, PyType>) -> PyResult<Obj<'py>> {
    flag(cls, super::DT_LEGACY)
}

pub fn is_parametric<'py>(cls: &Bound<'py, PyType>) -> PyResult<Obj<'py>> {
    flag(cls, super::DT_PARAMETRIC)
}

pub fn is_numeric<'py>(cls: &Bound<'py, PyType>) -> PyResult<Obj<'py>> {
    flag(cls, super::DT_NUMERIC)
}

/// Dtype classes cannot be created from Python.
pub fn new<'py>(_cls: &Bound<'py, PyType>, _args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    Err(pyo3::exceptions::PyTypeError::new_err(
        "Preliminary-API: Cannot subclass DType.",
    ))
}

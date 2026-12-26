//! `numpy.nditer`, `numpy.flatiter` and `numpy.broadcast`.

use pyo3::exceptions::PyNotImplementedError;
use pyo3::prelude::*;

use crate::runtime::Object;

/// `array.flat` (`PyArray_IterNew`)
pub fn flatiter<'py>(_array: &Object<'py>) -> PyResult<Object<'py>> {
    Err(PyNotImplementedError::new_err("numpy.flatiter is not ported yet"))
}

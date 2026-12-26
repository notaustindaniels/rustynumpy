//! `repr`, `str` and `format` (`_core/src/multiarray/strfuncs.c`).

use pyo3::exceptions::PyRuntimeError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyAny;

use super::this;
use crate::parse_tuple;
use crate::runtime::args::required;
use crate::runtime::imports::{self, Import};
use crate::runtime::{Object, caused_by};
use crate::scalars;

fn call<'py>(slf: &Object<'py>, function: &'static Import, name: &str) -> PyResult<Object<'py>> {
    let py = slf.py();
    let function = function.get(py).map_err(|cause| {
        let message = format!("Unable to configure default ndarray.{name}");
        caused_by(py, PyRuntimeError::new_err(message), cause)
    })?;
    function.call1((slf,))
}

pub(super) fn repr<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    call(slf, &imports::DEFAULT_ARRAY_REPR, "__repr__")
}

pub(super) fn str<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    call(slf, &imports::DEFAULT_ARRAY_STR, "__str__")
}

/// `__format__(format, /)`: that of the scalar for arrays without dimensions.
pub(super) fn format<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"O:__format__", format: required());
    let py = slf.py();
    if this(slf).borrow().ndim() == 0 {
        let mut scalar = scalars::from_array0d(slf)?;
        // An array in place of the scalar would only end up here again.
        if super::is_array(&scalar) {
            scalar = super::convert::natural(slf)?;
        }
        // SAFETY: valid objects; the call returns a new reference or an exception.
        return unsafe {
            Bound::from_owned_ptr_or_err(py, ffi::PyObject_Format(scalar.as_ptr(), format.as_ptr()))
        };
    }
    py.get_type::<PyAny>().call_method1("__format__", (slf, format))
}

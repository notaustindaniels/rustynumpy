//! Attributes that NumPy looks up on other objects, such as `__array_priority__`
//! (`_core/src/common/get_attr_string.h`, `PyArray_GetPriority` in `multiarraymodule.c`,
//! `_core/src/common/binop_override.h`).

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyComplex, PyFloat, PyInt, PyString};

use super::{NDARRAY, is_exact};
use crate::runtime::Object;
use crate::scalars;

/// `ndarray.__array_priority__` (`NPY_PRIORITY`)
pub const PRIORITY: f64 = 0.0;
/// The priority of scalars (`NPY_SCALAR_PRIORITY`).
pub const SCALAR_PRIORITY: f64 = -1_000_000.0;

/// Is the object an instance of exactly one of the types that cannot have NumPy's special methods?
/// (`_is_basic_python_type`)
#[inline]
pub fn is_basic(object: &Object<'_>) -> bool {
    // SAFETY: the addresses of static types are compared.
    unsafe {
        let ty = ffi::Py_TYPE(object.as_ptr());
        let basic = [
            &raw mut ffi::PyLong_Type,
            &raw mut ffi::PyFloat_Type,
            &raw mut ffi::PyBool_Type,
            &raw mut ffi::PyComplex_Type,
            &raw mut ffi::PyList_Type,
            &raw mut ffi::PyTuple_Type,
            &raw mut ffi::PyDict_Type,
            &raw mut ffi::PySet_Type,
            &raw mut ffi::PyFrozenSet_Type,
            &raw mut ffi::PyUnicode_Type,
            &raw mut ffi::PyBytes_Type,
            &raw mut ffi::PySlice_Type,
        ];
        basic.contains(&ty)
            || object.is_none()
            || object.as_ptr() == ffi::Py_Ellipsis()
            || object.as_ptr() == ffi::Py_NotImplemented()
    }
}

/// Is it exactly a NumPy scalar, a Python number, `str` or `bytes`?
/// Subclasses are none. (`PyArray_CheckAnyScalarExact`)
#[inline]
pub fn is_any_scalar(object: &Object<'_>) -> bool {
    object.is_exact_instance_of::<PyInt>()
        || object.is_exact_instance_of::<PyFloat>()
        || object.is_exact_instance_of::<PyBool>()
        || object.is_exact_instance_of::<PyComplex>()
        || object.is_exact_instance_of::<PyString>()
        || object.is_exact_instance_of::<PyBytes>()
        || scalars::is_exact_scalar(object)
}

/// `type(object).name`, or `None` if there is no such attribute
/// (`PyArray_LookupSpecial`).
pub fn on_type<'py>(
    object: &Object<'py>,
    name: &Bound<'py, PyString>,
) -> PyResult<Option<Object<'py>>> {
    if is_basic(object) { Ok(None) } else { object.get_type().getattr_opt(name) }
}

/// `object.name`, or `None` if there is no such attribute (`PyArray_LookupSpecial_OnInstance`).
pub fn on_instance<'py>(
    object: &Object<'py>,
    name: &Bound<'py, PyString>,
) -> PyResult<Option<Object<'py>>> {
    if is_basic(object) { Ok(None) } else { object.getattr_opt(name) }
}

/// `object.__array_priority__` as a number, and `default` if that fails (`PyArray_GetPriority`).
pub fn priority(object: &Object<'_>, default: f64) -> f64 {
    if is_exact(object) {
        return PRIORITY;
    }
    if is_any_scalar(object) {
        return SCALAR_PRIORITY;
    }
    match on_instance(object, pyo3::intern!(object.py(), "__array_priority__")) {
        Ok(Some(value)) => value.extract().unwrap_or(default),
        _ => default,
    }
}

/// Should `slf <op> other` be left to `other`? (`binop_should_defer`)
///
/// `other` says so with `__array_ufunc__ = None`; if it has no such attribute, by a higher
/// `__array_priority__`. In-place operations are only left to it in the second case.
pub fn should_defer(slf: &Object<'_>, other: &Object<'_>, inplace: bool) -> bool {
    let (own, others) = (slf.get_type_ptr(), other.get_type_ptr());
    if own == others || others == NDARRAY.as_ptr() || is_any_scalar(other) {
        return false;
    }
    let py = slf.py();
    // Errors of the lookup are not reported: the operation itself will meet them again.
    if let Ok(Some(hook)) = on_type(other, pyo3::intern!(py, "__array_ufunc__")) {
        return !inplace && hook.is_none();
    }
    // A subclass whose method Python has tried before does not get another chance.
    // SAFETY: both are types.
    if unsafe { ffi::PyType_IsSubtype(others, own) } != 0 {
        return false;
    }
    priority(slf, SCALAR_PRIORITY) < priority(other, SCALAR_PRIORITY)
}

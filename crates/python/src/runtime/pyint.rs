//! Python's `int` and [`PyInt`].

use std::ffi::c_int;

use num_bigint::BigInt;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyInt as PythonInt;
use rustynumpy_core::pyint::PyInt;

use super::call::Object;

/// The value of an `int`, or of an instance of a subclass.
#[inline]
pub fn from_python(object: &Bound<'_, PythonInt>) -> PyResult<PyInt> {
    let mut overflow: c_int = 0;
    // SAFETY: an int, for which the call cannot fail.
    let small = unsafe { ffi::PyLong_AsLongLongAndOverflow(object.as_ptr(), &mut overflow) };
    if overflow == 0 {
        return Ok(PyInt::from(small));
    }
    Ok(PyInt::from(object.extract::<BigInt>()?))
}

/// The value of any object with `__index__`.
pub fn from_index(object: &Object<'_>) -> PyResult<PyInt> {
    if let Ok(int) = object.cast::<PythonInt>() {
        return from_python(int);
    }
    // SAFETY: a valid object.
    let index =
        unsafe { Bound::from_owned_ptr_or_err(object.py(), ffi::PyNumber_Index(object.as_ptr()))? };
    from_python(index.cast::<PythonInt>()?)
}

/// A new `int`.
#[inline]
pub fn to_python<'py>(py: Python<'py>, value: &PyInt) -> PyResult<Object<'py>> {
    // SAFETY: the calls return new references or set an exception.
    unsafe {
        let made = if let Some(small) = value.as_i64() {
            ffi::PyLong_FromLongLong(small)
        } else if let Some(unsigned) = value.as_u64() {
            ffi::PyLong_FromUnsignedLongLong(unsigned)
        } else {
            return Ok(value.to_bigint().into_pyobject(py)?.into_any());
        };
        Bound::from_owned_ptr_or_err(py, made)
    }
}

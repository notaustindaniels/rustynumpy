//! Conversions of arguments: the ones Cython compiles into `random/*.pyx` for C types, and those
//! for arrays (`PyArray_FROM_OTF`).

use std::ffi::c_int;

use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyList, PyType};
use rustynumpy_core::args::{Casting, Dims};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::DType;
use rustynumpy_random::common;
pub use rustynumpy_random::common::elements;

use crate::coerce::converters;
use crate::runtime::{Object, OrRaise};
use crate::{array, coerce, dtype, scalars};

/// The `int` for a number, with the fraction cut off (`__Pyx_PyNumber_Long`).
fn integer<'py>(object: &Object<'py>) -> PyResult<Object<'py>> {
    if object.is_instance_of::<PyInt>() {
        return Ok(object.clone());
    }
    // SAFETY: a type, and a valid object for the function.
    unsafe {
        let class = object.get_type();
        // Strings have no such slot, although `int` accepts them.
        if ffi::PyType_GetSlot(class.as_type_ptr(), ffi::Py_nb_int).is_null() {
            return Err(PyTypeError::new_err("an integer is required"));
        }
        Bound::from_owned_ptr_or_err(object.py(), ffi::PyNumber_Long(object.as_ptr()))
    }
}

/// `<int64_t>object`
pub fn int64(object: &Object<'_>) -> PyResult<i64> {
    let value = integer(object)?;
    // SAFETY: an `int`; -1 with an exception is an error.
    let value = unsafe { ffi::PyLong_AsLong(value.as_ptr()) };
    match (value, PyErr::occurred(object.py())) {
        (-1, true) => Err(PyErr::fetch(object.py())),
        _ => Ok(value),
    }
}

/// `<int>object`
pub fn int(object: &Object<'_>) -> PyResult<c_int> {
    c_int::try_from(int64(object)?)
        .map_err(|_| PyOverflowError::new_err("value too large to convert to int"))
}

/// `<uint64_t>object`
pub fn uint64(object: &Object<'_>) -> PyResult<u64> {
    unsigned(object, "uint64_t")
}

/// `<uint32_t>object`
pub fn uint32(object: &Object<'_>) -> PyResult<u32> {
    u32::try_from(unsigned(object, "uint32_t")?)
        .map_err(|_| PyOverflowError::new_err("value too large to convert to uint32_t"))
}

fn unsigned(object: &Object<'_>, name: &str) -> PyResult<u64> {
    let value = integer(object)?;
    if value.lt(0)? {
        let message = format!("can't convert negative value to {name}");
        return Err(PyOverflowError::new_err(message));
    }
    // SAFETY: as in `int64`.
    let value = unsafe { ffi::PyLong_AsUnsignedLong(value.as_ptr()) };
    match (value, PyErr::occurred(object.py())) {
        (u64::MAX, true) => Err(PyErr::fetch(object.py())),
        _ => Ok(value),
    }
}

/// `<Py_ssize_t>object`: only for objects with `__index__`.
pub fn index(object: &Object<'_>) -> PyResult<isize> {
    // SAFETY: a valid object, then an `int`; -1 with an exception is an error.
    let value = unsafe {
        let value = ffi::PyNumber_Index(object.as_ptr());
        ffi::PyLong_AsSsize_t(Bound::from_owned_ptr_or_err(object.py(), value)?.as_ptr())
    };
    match (value, PyErr::occurred(object.py())) {
        (-1, true) => Err(PyErr::fetch(object.py())),
        _ => Ok(value),
    }
}

/// `PyFloat_AsDouble`
#[inline]
pub fn double(object: &Object<'_>) -> PyResult<f64> {
    // SAFETY: a valid object; -1 with an exception is an error.
    let value = unsafe { ffi::PyFloat_AsDouble(object.as_ptr()) };
    match value == -1.0 && PyErr::occurred(object.py()) {
        true => Err(PyErr::fetch(object.py())),
        false => Ok(value),
    }
}

/// How an f-string shows an object.
pub fn formatted(object: &Object<'_>) -> PyResult<String> {
    // SAFETY: a valid object; without a format, the empty one is taken.
    let shown = unsafe {
        let shown = ffi::PyObject_Format(object.as_ptr(), std::ptr::null_mut());
        Bound::from_owned_ptr_or_err(object.py(), shown)
    }?;
    Ok(shown.str()?.to_string_lossy().into_owned())
}

/// The dimensions for an argument `size`, as `np.empty(size)` reads them.
pub fn shape(size: &Object<'_>) -> PyResult<Dims> {
    array::make::lengths(&converters::shape(size)?)
}

/// The array that an object is or brings along when it is asked for one of type `dtype`: what is
/// cast by the rules for arrays, while other objects are converted element by element.
pub fn existing(object: &Object<'_>, dtype: &DType) -> PyResult<Option<NdArray>> {
    if let Some(array) = array::extract(object) {
        return Ok(Some(array));
    }
    let py = object.py();
    if scalars::is_scalar(object)
        || object.is_instance_of::<PyType>()
        || object.is_exact_instance_of::<PyList>()
    {
        return Ok(None);
    }
    let Some(method) = object.getattr_opt(intern!(py, "__array__"))? else {
        return Ok(None);
    };
    let made = method.call1((dtype::object(py, dtype)?,))?;
    match array::extract(&made) {
        Some(array) => Ok(Some(array)),
        None => Err(PyValueError::new_err("object __array__ method not producing an array")),
    }
}

/// A list of Python floats as an array, the most common one that is not an array yet.
fn floats(object: &Object<'_>) -> Option<NdArray> {
    let list = object.cast_exact::<PyList>().ok()?;
    let value = |item: Object<'_>| item.cast_exact::<PyFloat>().ok().map(|item| item.value());
    list.iter().map(value).collect::<Option<Vec<f64>>>().map(NdArray::from_vec)
}

/// `PyArray_FROM_OTF(object, dtype, NPY_ARRAY_ALIGNED)`: arrays are only converted if the rule
/// `casting` allows it.
pub fn to_array(object: &Object<'_>, dtype: &DType, casting: Casting) -> PyResult<NdArray> {
    match existing(object, dtype)? {
        Some(array) => cast(&array, dtype, casting),
        None => {
            if dtype.is_equivalent(&DType::F64)
                && let Some(array) = floats(object)
            {
                return Ok(array);
            }
            let array = coerce::to_array(object, Some(dtype))?;
            // Objects can have an own idea of memory.
            if array.is_aligned() { Ok(array) } else { array.copy().or_raise() }
        }
    }
}

/// The array with another dtype and aligned memory; itself if possible.
pub fn cast(array: &NdArray, dtype: &DType, casting: Casting) -> PyResult<NdArray> {
    common::cast(array, dtype, casting).or_raise()
}

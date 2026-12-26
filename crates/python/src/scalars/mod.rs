//! NumPy scalars (`_core/src/multiarray/scalartypes.c.src`, `scalarapi.c`).
//!
//! As long as the scalar types are not there, arrays without dimensions take their place.

pub mod types;

use pyo3::prelude::*;
use rustynumpy_core::args::{Dims, Strides};
use rustynumpy_core::dtype::{DType, TypeNum};

use crate::array;
use crate::runtime::{Object, OrRaise, objects};

/// Is the object an instance of `numpy.generic` (`PyArray_IsScalar(object, Generic)`)?
pub fn is_scalar(_object: &Object<'_>) -> bool {
    false
}

/// The scalar for an array without dimensions (`PyArray_ToScalar`).
pub fn from_array0d<'py>(array: &Object<'py>) -> PyResult<Object<'py>> {
    let handle = array::this(array).handle();
    // SAFETY: the only element of the array.
    unsafe { from_ptr(handle.dtype(), handle.data_ptr(), array) }
}

/// The scalar for an element (`PyArray_Scalar`). Objects are returned as they are, and elements with
/// fields stay a view of the array.
///
/// # Safety
/// `at` must be the address of an element of the array `base`, and `dtype` that of the element.
pub unsafe fn from_ptr<'py>(
    dtype: &DType,
    at: *mut u8,
    base: &Object<'py>,
) -> PyResult<Object<'py>> {
    let py = base.py();
    if dtype.num() == TypeNum::Object {
        // SAFETY: passed on.
        return unsafe { objects::load(py, dtype, at) };
    }
    let handle = array::this(base).handle();
    // SAFETY: a single element of the array.
    let element = unsafe { handle.view_raw(at, dtype.clone(), Dims::new(), Strides::new()) };
    if dtype.has_fields() {
        return array::create(py, &array::NDARRAY.get(py)?, element, None, Some(base.clone()));
    }
    array::new(py, element.copy().or_raise()?)
}

//! NumPy scalars (`_core/src/multiarray/scalartypes.c.src`, `scalarapi.c`).
//!
//! As long as the scalar types are not there, arrays without dimensions take their place.

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};
use rustynumpy_core::args::{Dims, Strides};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::{DType, Field, TypeNum};
use rustynumpy_core::scalar::Scalar;
use rustynumpy_core::storage::Storage;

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

/// The natural object of an element that is not a plain number, for `ObjectRuntime::load`: a tuple
/// for elements with fields, and `bytes` or `str` for texts.
///
/// # Safety
/// `at` must hold an element of `dtype`.
pub unsafe fn load_other<'py>(
    py: Python<'py>,
    dtype: &DType,
    at: *const u8,
) -> PyResult<Object<'py>> {
    if let Some(fields) = dtype.fields() {
        let load = |f: &Field| {
            // SAFETY: fields lie inside the element.
            unsafe { objects::load(py, &f.dtype, at.add(f.offset)) }
        };
        let values = fields.iter().map(load).collect::<PyResult<Vec<_>>>()?;
        return Ok(PyTuple::new(py, values)?.into_any());
    }
    // SAFETY: the memory is only read, before this function returns: every value is a copy.
    let element = unsafe {
        let storage = Storage::foreign(at.cast_mut(), dtype.itemsize(), false, Box::new(()));
        let storage = storage.with_references(dtype);
        let (data, shape, strides) = (storage.as_ptr(), Dims::new(), Strides::new());
        match dtype.subarray_parts() {
            None => NdArray::from_raw_parts(storage, data, dtype.clone(), shape, strides, false),
            Some((base, sub)) => {
                let whole = NdArray::zeros(sub, base).or_raise()?;
                let strides = whole.strides().into();
                NdArray::from_raw_parts(storage, data, base.clone(), sub.into(), strides, false)
            }
        }
    };
    if dtype.subarray_parts().is_some() {
        return array::new(py, element.copy().or_raise()?);
    }
    match element.to_scalar().or_raise()? {
        Scalar::Void(value) => {
            let bytes = value.tobytes(rustynumpy_core::args::Order::C).or_raise()?;
            Ok(PyBytes::new(py, &bytes).into_any())
        }
        value => objects::natural_object(py, &value),
    }
}

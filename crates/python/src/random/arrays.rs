//! What `random/*.pyx` finds out about `size` and other objects with functions of NumPy and Python.

use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyTuple};
use rustynumpy_core::args::Casting;
use rustynumpy_core::dtype::DType;

use super::convert::{self, elements};
use crate::runtime::Object;
use crate::{array, coerce};

/// `numpy.name`
pub fn numpy<'py>(py: Python<'py>, name: &str) -> PyResult<Object<'py>> {
    py.import(intern!(py, "numpy"))?.getattr(name)
}

/// `np.prod(size, dtype=np.intp)`
pub fn product(size: &Object<'_>) -> PyResult<i64> {
    if size.is_exact_instance_of::<PyInt>() {
        return convert::int64(size);
    }
    let array = convert::cast(&coerce::to_array(size, None)?, &DType::I64, Casting::Unsafe)?;
    Ok(elements::<i64>(&array).fold(1, i64::wrapping_mul))
}

/// `np.prod(size) == 0`
pub fn product_is_zero(size: &Object<'_>) -> PyResult<bool> {
    if size.is_exact_instance_of::<PyInt>() {
        return size.eq(0);
    }
    let array = coerce::to_array(size, None)?;
    let num = array.dtype().num();
    if num.is_integer() || num.is_bool() {
        let array = convert::cast(&array, &DType::I64, Casting::Unsafe)?;
        return Ok(elements::<i64>(&array).fold(1, i64::wrapping_mul) == 0);
    }
    if num.is_float() {
        let array = convert::cast(&array, &DType::F64, Casting::Unsafe)?;
        return Ok(elements::<f64>(&array).product::<f64>() == 0.0);
    }
    numpy(size.py(), "prod")?.call1((size,))?.eq(0)
}

/// `isinstance(object, (int, np.integer))`
pub fn is_integer(object: &Object<'_>) -> PyResult<bool> {
    if object.is_instance_of::<PyInt>() {
        return Ok(true);
    }
    match object.py().import("numpy")?.getattr_opt("integer")? {
        Some(class) => object.is_instance(&class),
        None => Ok(false),
    }
}

/// `operator.index(object)`
pub fn index<'py>(object: &Object<'py>) -> PyResult<Object<'py>> {
    // SAFETY: a valid object.
    unsafe { Bound::from_owned_ptr_or_err(object.py(), pyo3::ffi::PyNumber_Index(object.as_ptr())) }
}

/// The dimensions of an array with a row of length `d` for each element that `size` asks for:
/// `(operator.index(size), d)`, or else `tuple(size) + (d,)`.
pub fn rows<'py>(size: &Object<'py>, d: usize) -> PyResult<Bound<'py, PyTuple>> {
    match index(size) {
        Ok(n) => (n, d).into_pyobject(size.py()),
        Err(_) => with_last(size, d),
    }
}

/// `tuple(size) + (d,)`
pub fn with_last<'py>(size: &Object<'py>, d: usize) -> PyResult<Bound<'py, PyTuple>> {
    let mut items = size.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    items.push(d.into_pyobject(size.py())?.into_any());
    PyTuple::new(size.py(), items)
}

/// `np.isscalar(object)` for sizes.
pub fn is_scalar(object: &Object<'_>) -> bool {
    use pyo3::types::{PyBytes, PyComplex, PyString};
    crate::scalars::is_scalar(object)
        || object.is_instance_of::<PyInt>()
        || object.is_instance_of::<PyFloat>()
        || object.is_instance_of::<PyComplex>()
        || object.is_instance_of::<PyString>()
        || object.is_instance_of::<PyBytes>()
}

/// Is the object an array of floating point numbers that are not `float64`, whose conversion can
/// explain why probabilities do not sum to 1?
pub fn is_other_float(object: &Object<'_>) -> bool {
    array::extract(object).is_some_and(|array| {
        array.dtype().num().is_float() && !array.dtype().is_equivalent(&DType::F64)
    })
}

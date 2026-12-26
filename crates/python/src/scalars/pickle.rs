//! Pickling of scalars (`gentype_reduce`, `gentype_dump` in
//! `_core/src/multiarray/scalartypes.c.src`), and `numpy._core.multiarray.scalar`, which pickles
//! call (`array_scalar` in `multiarraymodule.c`).

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::{DType, TypeNum};

use super::{buffer, dtype_object_of, dtype_of, layout, to_array_object, void_class};
use crate::array::{self, convert::has_references};
use crate::dtype;
use crate::parse_tuple;
use crate::runtime::args::{optional, required, typed};
use crate::runtime::{Object, OrRaise, imports};

/// `__reduce__()`: `scalar(dtype, bytes)`, or `scalar(dtype, array)` if there are objects inside.
pub(super) fn reduce<'py>(slf: &Object<'py>, _: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let function = imports::SCALAR.get(py)?;
    let dtype = dtype_of(slf)?;
    let descr = dtype_object_of(slf)?;
    if has_references(&dtype) {
        let array = to_array_object(slf)?;
        return Ok((function, (descr, array)).into_pyobject(py)?.into_any());
    }
    let at = buffer::address(slf)?;
    // SAFETY: the value of the scalar, which has the size of its dtype. No code runs that could
    // change it before it is copied.
    let bytes = match dtype.itemsize() {
        0 => PyBytes::new(py, b""),
        size => PyBytes::new(py, unsafe { std::slice::from_raw_parts(at, size) }),
    };
    Ok((function, (descr, bytes)).into_pyobject(py)?.into_any())
}

const PROTOCOL: i32 = 2;

/// `dump(file, /)`
pub(super) fn dump<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"O:dump", file: required());
    imports::DUMP.get(slf.py())?.call1((slf, file, PROTOCOL))?;
    Ok(slf.py().None().into_bound(slf.py()))
}

/// `dumps()`
pub(super) fn dumps<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"",);
    imports::DUMPS.get(slf.py())?.call1((slf, PROTOCOL))
}

/// `numpy._core.multiarray.scalar(dtype, obj=<zeros>)`
pub(crate) fn scalar<'py>(
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = args.py();
    parse_tuple!(args, kwargs, c"O!|O:scalar", [c"dtype", c"obj"],
        dtype: typed(&dtype::DTYPE.get(py)?), obj: optional());
    let Some((descr, dtype)) = dtype.and_then(|d| dtype::of(&d).cloned().map(|own| (d, own)))
    else {
        return Err(PyTypeError::new_err("scalar() needs a dtype"));
    };
    match dtype.num() {
        TypeNum::Object => {
            return Err(PyTypeError::new_err("Cannot unpickle a scalar with object dtype."));
        }
        TypeNum::VString => {
            return Err(PyTypeError::new_err("Cannot unpickle a StringDType scalar"));
        }
        _ => {}
    }
    if has_references(&dtype) {
        let Some(array) = obj.filter(|obj| array::NDARRAY.is_exact(obj)) else {
            return Err(PyRuntimeError::new_err(
                "Unpickling NPY_LIST_PICKLE (structured void) scalar requires an array.  \
                 The pickle file may be corrupted?",
            ));
        };
        if !array::this(&array).borrow().dtype().is_equivalent(&dtype) {
            return Err(PyRuntimeError::new_err(
                "Pickled array is not compatible with requested scalar dtype.  \
                 The pickle file may be corrupted?",
            ));
        }
        let handle = array::this(&array).handle();
        if handle.size() == 0 {
            return Err(PyValueError::new_err("the pickled array has no element"));
        }
        // SAFETY: the first element of an array that has one.
        return unsafe { super::from_ptr(&dtype, handle.data_ptr(), &array) };
    }

    // NumPy changes the dtype itself in this case, so that `np.dtype('S5')` has one byte afterwards.
    let is_empty_void = obj.is_none() && dtype.num() == TypeNum::Void && dtype.itemsize() == 0;
    let dtype = if is_empty_void { DType::void(1) } else { dtype };
    let element = NdArray::zeros((), &dtype).or_raise()?;
    if let Some(obj) = obj {
        // Python 2 wrote bytes that Python 3 reads as text.
        let encoded = match obj.cast::<PyString>() {
            Ok(text) => {
                // SAFETY: a string; the call returns a new reference or sets an exception.
                let bytes = unsafe {
                    Bound::from_owned_ptr_or_err(py, ffi::PyUnicode_AsLatin1String(text.as_ptr()))
                };
                bytes.map_err(|_| {
                    PyValueError::new_err(
                        "Failed to encode Numpy scalar data string to latin1,\n\
                         pickle.load(a, encoding='latin1') is assumed if unpickling.",
                    )
                })?
            }
            Err(_) => obj,
        };
        let Ok(bytes) = encoded.cast::<PyBytes>() else {
            return Err(PyTypeError::new_err("initializing object must be a bytes object"));
        };
        let bytes = bytes.as_bytes();
        if bytes.len() < dtype.itemsize() {
            return Err(PyValueError::new_err("initialization string is too small"));
        }
        // SAFETY: a new element of this size, without references.
        unsafe {
            element.data_ptr().copy_from_nonoverlapping(bytes.as_ptr(), dtype.itemsize());
        }
    }
    if dtype.num() == TypeNum::Void && dtype.has_fields() {
        // Nobody else has this memory.
        return layout::make_void(&void_class(py, &dtype)?, element, descr, None);
    }
    let array = array::new(py, element)?;
    if !is_empty_void {
        array::keep_dtype_object(&array, &descr);
    }
    super::from_array0d(&array)
}

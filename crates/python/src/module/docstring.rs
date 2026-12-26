//! `add_docstring`: NumPy keeps the docstrings of its compiled functions and types in Python files
//! and attaches them when it is imported (`arr_add_docstring` in
//! `_core/src/multiarray/compiled_base.c`).

use std::ffi::{CStr, CString, c_char, c_void};

use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::ffi;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyString, PyType};

use crate::parse_args;
use crate::runtime::args::any;
use crate::runtime::{Args, Object};

const DIFFERENT: &str = "already has a different docstring";

/// Set the docstring that `field` points to, if there is none.
///
/// # Safety
/// `field` and `name` must be those of a definition that Python can only change while it runs in
/// another thread. The definition must live as long as the string.
unsafe fn fill(field: *mut *const c_char, name: *const c_char, doc: &CStr) -> PyResult<()> {
    unsafe {
        if (*field).is_null() {
            // Never freed: nobody knows who still looks at the definition.
            *field = doc.to_owned().into_raw();
            return Ok(());
        }
        if CStr::from_ptr(*field) != doc {
            let name = CStr::from_ptr(name).to_string_lossy();
            return Err(PyRuntimeError::new_err(format!("{name} method {DIFFERENT}")));
        }
        Ok(())
    }
}

/// `add_docstring(obj, docstring, /)`
pub fn add_docstring<'py>(module: &Object<'py>, args: &[Object<'py>]) -> PyResult<Object<'py>> {
    let py = module.py();
    let args = Args::positional_only(py, args);
    let none = Ok(py.None().into_bound(py));
    if py.import(intern!(py, "sys"))?.getattr("flags")?.getattr("optimize")?.extract::<i64>()? > 1 {
        return none;
    }
    parse_args!(args, "add_docstring", object: "" => any, text: "" => any);
    let Ok(text) = text.cast::<PyString>() else {
        return Err(PyTypeError::new_err("argument docstring of add_docstring should be a str"));
    };
    // SAFETY: every branch checks the type of the object before it reads the structure that belongs
    // to it. The definitions are writable: NumPy's own are, and so are those of `new_function` and
    // `TypeBuilder`.
    unsafe {
        let doc = ffi::PyUnicode_AsUTF8AndSize(text.as_ptr(), std::ptr::null_mut());
        if doc.is_null() {
            return Err(PyErr::fetch(py));
        }
        // Up to the first NUL, like every C string.
        let doc = CStr::from_ptr(doc);
        let raw = object.as_ptr();
        let is = |ty: *mut ffi::PyTypeObject| ffi::Py_TYPE(raw) == ty;
        if is(&raw mut ffi::PyCFunction_Type) {
            let definition = (*(raw as *mut ffi::PyCFunctionObject)).m_ml;
            fill(&raw mut (*definition).ml_doc, (*definition).ml_name, doc)?;
        } else if let Ok(ty) = object.cast::<PyType>() {
            type_docstring(ty, text, doc)?;
        } else if is(&raw mut ffi::PyMemberDescr_Type) {
            let definition = (*(raw as *mut ffi::PyMemberDescrObject)).d_member;
            fill(&raw mut (*definition).doc, (*definition).name, doc)?;
        } else if is(&raw mut ffi::PyGetSetDescr_Type) {
            let definition = (*(raw as *mut ffi::PyGetSetDescrObject)).d_getset;
            fill(&raw mut (*definition).doc, (*definition).name, doc)?;
        } else if is(&raw mut ffi::PyMethodDescr_Type) {
            let definition = (*(raw as *mut ffi::PyMethodDescrObject)).d_method;
            fill(&raw mut (*definition).ml_doc, (*definition).ml_name, doc)?;
        } else {
            let name = intern!(py, "__doc__");
            let old = object.getattr(name).ok().filter(|old| !old.is_none());
            if let Some(old) = old {
                let order = ffi::PyUnicode_Compare(old.as_ptr(), text.as_ptr());
                if let Some(error) = PyErr::take(py) {
                    return Err(error);
                }
                if order != 0 {
                    return Err(PyRuntimeError::new_err(format!("object {DIFFERENT}")));
                }
            }
            if object.setattr(name, text).is_err() {
                return Err(PyTypeError::new_err("Cannot set a docstring for that object"));
            }
        }
    }
    none
}

/// The docstring of a type goes into `tp_doc` and into its `__dict__`.
unsafe fn type_docstring(
    ty: &Bound<'_, PyType>,
    text: &Bound<'_, PyString>,
    doc: &CStr,
) -> PyResult<()> {
    let py = ty.py();
    unsafe {
        let raw = ty.as_type_ptr();
        if (*raw).tp_doc.is_null() {
            // Python frees the docstring of the types that are made while it runs.
            let bytes = doc.to_bytes_with_nul();
            let copy = if (*raw).tp_flags & ffi::Py_TPFLAGS_HEAPTYPE != 0 {
                // The allocator that `type_dealloc` uses.
                #[cfg(Py_3_13)]
                let memory = ffi::PyMem_Malloc(bytes.len());
                #[cfg(not(Py_3_13))]
                let memory = ffi::PyObject_Malloc(bytes.len());
                memory
            } else {
                CString::from(doc).into_raw() as *mut c_void
            };
            if copy.is_null() {
                return Err(pyo3::exceptions::PyMemoryError::new_err(()));
            }
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), copy as *mut u8, bytes.len());
            (*raw).tp_doc = copy as *const c_char;
        } else {
            let mut current = (*raw).tp_doc;
            fill(&mut current, (*raw).tp_name, doc)?;
        }
        if let Some(dict) = Bound::from_borrowed_ptr_or_opt(py, (*raw).tp_dict) {
            // `None` is what Python puts there for a type without a docstring.
            let dict = dict.cast_into::<pyo3::types::PyDict>()?;
            let name = intern!(py, "__doc__");
            if dict.get_item(name)?.is_some_and(|old| old.is_none()) {
                dict.set_item(name, text)?;
                ffi::PyType_Modified(raw);
            }
        }
    }
    Ok(())
}

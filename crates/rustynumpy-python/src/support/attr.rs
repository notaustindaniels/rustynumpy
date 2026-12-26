//! Looking up NumPy's special attributes (`get_attr_string.h`).

use crate::prelude::*;

/// Whether objects of this type cannot have any of NumPy's special attributes
/// (`_is_basic_python_type`).
fn is_basic(ty: *mut ffi::PyTypeObject) -> bool {
    // SAFETY: only takes addresses of the interpreter's types.
    unsafe {
        [
            &raw mut ffi::PyBool_Type,
            &raw mut ffi::PyLong_Type,
            &raw mut ffi::PyFloat_Type,
            &raw mut ffi::PyComplex_Type,
            &raw mut ffi::PyList_Type,
            &raw mut ffi::PyTuple_Type,
            &raw mut ffi::PyDict_Type,
            &raw mut ffi::PySet_Type,
            &raw mut ffi::PyFrozenSet_Type,
            &raw mut ffi::PyUnicode_Type,
            &raw mut ffi::PyBytes_Type,
            &raw mut ffi::PySlice_Type,
            ffi::Py_TYPE(ffi::Py_None()),
            ffi::Py_TYPE(ffi::Py_Ellipsis()),
            ffi::Py_TYPE(ffi::Py_NotImplemented()),
        ]
        .contains(&ty)
    }
}

/// Looks an attribute up on the instance (`PyArray_LookupSpecial_OnInstance`),
/// which NumPy does for the array protocols.
#[inline]
pub fn special_on_instance<'py>(
    obj: &Obj<'py>,
    name: &Bound<'py, PyString>,
) -> PyResult<Option<Obj<'py>>> {
    // SAFETY: a live object.
    if is_basic(unsafe { ffi::Py_TYPE(obj.as_ptr()) }) {
        return Ok(None);
    }
    obj.getattr_opt(name)
}

/// Looks an attribute up on the type (`PyArray_LookupSpecial`), as Python does
/// for special methods.
#[inline]
pub fn special<'py>(obj: &Obj<'py>, name: &Bound<'py, PyString>) -> PyResult<Option<Obj<'py>>> {
    let ty = obj.get_type();
    if is_basic(ty.as_type_ptr()) {
        return Ok(None);
    }
    ty.getattr_opt(name)
}

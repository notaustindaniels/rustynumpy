//! `numpy.object_` (`object_arrtype_*` in `_core/src/multiarray/scalartypes.c.src`).
//!
//! The constructor returns the object itself, so that instances only come from C code. They pass
//! everything on to the object inside.

use std::ffi::c_int;

use pyo3::exceptions::PyTypeError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::runtime::{Object, Slot, slot};

/// `PyObjectScalarObject`
#[repr(C)]
pub(super) struct ObjectScalar {
    head: ffi::PyObject,
    value: *mut ffi::PyObject,
}

/// The object inside. Instances without one stand for `None`.
fn inner<'py>(slf: &Object<'py>) -> Object<'py> {
    let py = slf.py();
    // SAFETY: the slots are only called for instances of the type, which own the reference.
    unsafe {
        let value = (*slf.as_ptr().cast::<ObjectScalar>()).value;
        Bound::from_borrowed_ptr_or_opt(py, value).unwrap_or_else(|| py.None().into_bound(py))
    }
}

/// The result of a function of the C API that returns a new reference.
///
/// # Safety
/// The pointer must be such a reference, or null with an exception set.
unsafe fn made<'py>(py: Python<'py>, object: *mut ffi::PyObject) -> PyResult<Object<'py>> {
    // SAFETY: passed on.
    unsafe { Bound::from_owned_ptr_or_err(py, object) }
}

/// The attribute of the object, or else that of the scalar. Methods of its class that change how
/// attributes are looked up are not used.
fn getattr<'py>(slf: &Object<'py>, name: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    // SAFETY: valid objects.
    unsafe {
        made(py, ffi::PyObject_GenericGetAttr(inner(slf).as_ptr(), name.as_ptr()))
            .or_else(|_| made(py, ffi::PyObject_GenericGetAttr(slf.as_ptr(), name.as_ptr())))
    }
}

fn setattr<'py>(
    slf: &Object<'py>,
    name: &Object<'py>,
    value: Option<&Object<'py>>,
) -> PyResult<()> {
    let value = value.map_or(std::ptr::null_mut(), |value| value.as_ptr());
    let set = |object: &Object<'py>| {
        // SAFETY: valid objects; null deletes the attribute.
        match unsafe { ffi::PyObject_GenericSetAttr(object.as_ptr(), name.as_ptr(), value) } {
            0 => Ok(()),
            _ => Err(PyErr::fetch(slf.py())),
        }
    };
    set(&inner(slf)).or_else(|_| set(slf))
}

fn get_buffer(slf: &Object<'_>, view: &mut ffi::Py_buffer, flags: c_int) -> PyResult<()> {
    let object = inner(slf);
    // SAFETY: a valid object and a buffer to fill in, which refers to the object itself after this.
    unsafe {
        let class = object.get_type_ptr();
        match (*class).tp_as_buffer.as_ref().and_then(|procs| procs.bf_getbuffer) {
            None => Err(PyTypeError::new_err("expected a readable buffer object")),
            Some(get) => match get(object.as_ptr(), view, flags) {
                0 => Ok(()),
                _ => Err(PyErr::fetch(slf.py())),
            },
        }
    }
}

/// Only for objects whose buffers belong to yet another object: the others release their own.
fn release_buffer(slf: &Object<'_>, view: &mut ffi::Py_buffer) {
    let object = inner(slf);
    // SAFETY: a buffer that this object gave out.
    unsafe {
        let class = object.get_type_ptr();
        if let Some(release) = (*class).tp_as_buffer.as_ref().and_then(|b| b.bf_releasebuffer) {
            release(object.as_ptr(), view);
        }
    }
}

pub(super) static SLOTS: &[Slot] = &[
    slot::tp_hash(|slf| inner(slf).hash()),
    slot::tp_call(|slf, args, kwargs| {
        let kwargs = kwargs.map(|kwargs| kwargs.cast::<PyDict>()).transpose()?;
        inner(slf).call(args.cast::<PyTuple>()?, kwargs)
    }),
    slot::tp_getattro(getattr),
    slot::tp_setattro(setattr),
    slot::mp_length(|slf| inner(slf).len().map(|n| n as isize)),
    slot::mp_subscript(|slf, key| inner(slf).get_item(key)),
    slot::mp_ass_subscript(|slf, key, value| match value {
        Some(value) => inner(slf).set_item(key, value),
        None => inner(slf).del_item(key),
    }),
    slot::sq_length(|slf| inner(slf).len().map(|n| n as isize)),
    slot::sq_contains(|slf, item| inner(slf).contains(item)),
    // SAFETY: valid objects; the functions return new references or set an exception.
    slot::sq_concat(|slf, other| unsafe {
        made(slf.py(), ffi::PySequence_Concat(inner(slf).as_ptr(), other.as_ptr()))
    }),
    // SAFETY: as above.
    slot::sq_repeat(|slf, count| unsafe {
        made(slf.py(), ffi::PySequence_Repeat(inner(slf).as_ptr(), count))
    }),
    // SAFETY: as above.
    slot::sq_inplace_concat(|slf, other| unsafe {
        made(slf.py(), ffi::PySequence_InPlaceConcat(inner(slf).as_ptr(), other.as_ptr()))
    }),
    // SAFETY: as above.
    slot::sq_inplace_repeat(|slf, count| unsafe {
        made(slf.py(), ffi::PySequence_InPlaceRepeat(inner(slf).as_ptr(), count))
    }),
    slot::bf_getbuffer(get_buffer),
    slot::bf_releasebuffer(release_buffer),
];

/// Give up the object inside, when the scalar goes away.
///
/// # Safety
/// The object must be an instance of the type that nobody uses any more.
pub(super) unsafe fn clear(object: *mut ffi::PyObject) {
    // SAFETY: the caller promises the type; the reference belongs to the scalar.
    unsafe { ffi::Py_XDECREF((*object.cast::<ObjectScalar>()).value) }
}

//! Docstrings of native objects.
//!
//! NumPy adds most of its documentation from Python, with `add_docstring`. This is for the
//! rest, which its C and Cython code contains.

use crate::prelude::*;
use std::ffi::{CStr, c_char};
use std::ptr::null;

/// Names of methods, attributes or functions with their docstrings, which start with a
/// signature for `inspect` if possible. The empty name stands for the class or module
/// itself.
pub type Docs = [(&'static str, &'static CStr)];

fn doc_of(docs: &'static Docs, name: &CStr) -> *const c_char {
    docs.iter()
        .find(|(key, _)| key.as_bytes() == name.to_bytes())
        .map_or(null(), |(_, doc)| doc.as_ptr())
}

/// The documentation of a class.
pub fn class_doc(docs: &'static Docs) -> *const c_char {
    doc_of(docs, c"")
}

/// Adds documentation to a table made by `methods!`.
pub fn document(table: *mut ffi::PyMethodDef, docs: &'static Docs) -> *mut ffi::PyMethodDef {
    // SAFETY: our own null-terminated table, which no type uses yet.
    unsafe {
        let mut entry = table;
        while !(*entry).ml_name.is_null() {
            (*entry).ml_doc = doc_of(docs, CStr::from_ptr((*entry).ml_name));
            entry = entry.add(1);
        }
    }
    table
}

/// Adds documentation to a table made by `getset!`. The signatures at the
/// beginning are only for methods.
pub fn document_attributes(
    table: *mut ffi::PyGetSetDef,
    docs: &'static Docs,
) -> *mut ffi::PyGetSetDef {
    // SAFETY: as in `document`.
    unsafe {
        let mut entry = table;
        while !(*entry).name.is_null() {
            let doc = doc_of(docs, CStr::from_ptr((*entry).name));
            if !doc.is_null() {
                let text = CStr::from_ptr(doc).to_bytes();
                let separator = b"\n--\n\n";
                let start = text
                    .windows(separator.len())
                    .position(|window| window == separator)
                    .map_or(0, |position| position + separator.len());
                (*entry).doc = doc.add(start);
            }
            entry = entry.add(1);
        }
    }
    table
}

/// Documents a module and the functions it already has.
pub fn document_functions(m: &Bound<'_, PyModule>, docs: &'static Docs) -> PyResult<()> {
    for (name, doc) in docs {
        if name.is_empty() {
            m.setattr("__doc__", doc.to_str().expect("documentation is UTF-8"))?;
            continue;
        }
        let function = m.getattr(*name)?;
        if function.is_instance_of::<pyo3::types::PyCFunction>() {
            // SAFETY: `functions!` leaks its method tables, which are writable.
            unsafe {
                (*(*function.as_ptr().cast::<ffi::PyCFunctionObject>()).m_ml).ml_doc = doc.as_ptr();
            }
        }
    }
    Ok(())
}

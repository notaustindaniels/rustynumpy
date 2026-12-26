//! Python strings and the texts of the core crates.

use std::ffi::c_int;

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyString;

use super::call::Object;

/// A string of code points, which may be surrogates.
pub fn from_code_points<'py>(py: Python<'py>, text: &[u32]) -> PyResult<Object<'py>> {
    // SAFETY: Python reads `len` code points and checks that they are at most 0x10ffff.
    unsafe {
        let made = ffi::PyUnicode_FromKindAndData(
            ffi::PyUnicode_4BYTE_KIND as c_int,
            text.as_ptr().cast(),
            text.len() as isize,
        );
        Bound::from_owned_ptr_or_err(py, made)
    }
}

/// `repr(object)`, cut to `limit` characters like `%.100R` in `PyErr_Format`.
pub fn short_repr(object: &Object<'_>, limit: usize) -> PyResult<String> {
    Ok(lossy(&object.repr()?).chars().take(limit).collect())
}

/// The text with each surrogate, which Rust strings cannot hold, replaced by U+FFFD.
pub fn lossy(text: &Bound<'_, PyString>) -> String {
    if let Ok(text) = text.to_str() {
        return text.to_owned();
    }
    (0..text.len().unwrap_or(0) as isize)
        // SAFETY: the index is in range.
        .map(|i| unsafe { ffi::PyUnicode_ReadChar(text.as_ptr(), i) })
        .map(|c| char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER))
        .collect()
}

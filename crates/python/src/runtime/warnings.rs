//! Warnings of the core crates, issued as Python warnings.

use std::ffi::CString;

use pyo3::exceptions as exc;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyType;
use rustynumpy_core::warnings::{self as core_warnings, Category};

use super::errors::OrCore;
use super::imports;

/// The class of a category.
pub fn category_class(py: Python<'_>, category: Category) -> PyResult<Bound<'_, PyType>> {
    let imported = match category {
        Category::Runtime => return Ok(py.get_type::<exc::PyRuntimeWarning>()),
        Category::Deprecation => return Ok(py.get_type::<exc::PyDeprecationWarning>()),
        Category::PendingDeprecation => {
            return Ok(py.get_type::<exc::PyPendingDeprecationWarning>());
        }
        Category::Future => return Ok(py.get_type::<exc::PyFutureWarning>()),
        Category::User => return Ok(py.get_type::<exc::PyUserWarning>()),
        Category::Syntax => return Ok(py.get_type::<exc::PySyntaxWarning>()),
        Category::Import => return Ok(py.get_type::<exc::PyImportWarning>()),
        Category::Complex => &imports::COMPLEX_WARNING,
        Category::VisibleDeprecation => &imports::VISIBLE_DEPRECATION_WARNING,
        Category::Rank => &imports::RANK_WARNING,
        Category::Conversion => &imports::CONVERSION_WARNING,
        Category::MaskedArrayFuture => &imports::MASKED_ARRAY_FUTURE_WARNING,
        other => {
            let name = other.python_name();
            return Err(exc::PySystemError::new_err(format!("no Python class for {name}")));
        }
    };
    Ok(imported.get(py)?.cast::<PyType>()?.clone())
}

/// `PyErr_WarnEx(category, message, 1)`: `Err` if a filter makes it an exception, in which case the
/// caller has to stop.
pub fn warn(py: Python<'_>, category: Category, message: &str) -> PyResult<()> {
    warn_at(py, category, message, 1)
}

/// [`warn`] with a stack level other than 1.
pub fn warn_at(py: Python<'_>, category: Category, message: &str, level: isize) -> PyResult<()> {
    let class = category_class(py, category)?;
    // C strings end at the first NUL; so does the text of a warning from NumPy.
    let text = message.split('\0').next().unwrap_or_default();
    let text = CString::new(text).unwrap_or_default();
    // SAFETY: a class and a C string.
    let failed = unsafe { ffi::PyErr_WarnEx(class.as_ptr(), text.as_ptr(), level) } < 0;
    if failed { Err(PyErr::fetch(py)) } else { Ok(()) }
}

/// Issue the warnings of the core crates through Python. Can be called again.
pub(super) fn install() {
    core_warnings::set_handler(Some(|category, message| {
        Python::attach(|py| warn(py, category, message)).or_core()
    }));
}

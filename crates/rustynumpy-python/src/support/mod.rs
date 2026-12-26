//! What the rest of the crate needs from CPython, independent of NumPy.

mod args;
pub mod attr;
pub mod binop;
pub mod calls;
pub mod convert;
pub mod docs;
mod errors;
mod gil;
mod recursion;
pub mod slots;
mod types;
mod view;

pub use args::{Args, OwnedArgs};
pub use errors::{OrRaise, deprecated, foreign, runtime_warning, to_pyerr, warn_hook, warn_with};
pub use gil::{detach_if, detach_unless};
pub use recursion::{Recursion, release};
pub use slots::leak_table;
pub use types::{Collect, Field, Instance, StaticType, check_exact, py_type_name, type_name_of};
pub use view::View;

use pyo3::ffi::PyObject;

/// All calls of this extension.
pub static CALLS: calls::Calls = calls::Calls::new();

/// The name of the Python package this module belongs to, as a literal.
#[cfg(not(feature = "as-numpy"))]
macro_rules! package {
    () => {
        "rustynumpy"
    };
}
#[cfg(feature = "as-numpy")]
macro_rules! package {
    () => {
        "numpy"
    };
}
pub(crate) use package;

/// `*const c_char` for a name inside the package: `qualified!(".ndarray")`.
macro_rules! qualified {
    ($rest:literal) => {
        concat!($crate::support::package!(), $rest, "\0")
            .as_ptr()
            .cast::<std::ffi::c_char>()
    };
}
pub(crate) use qualified;

/// The name of something in this package as `&str`: `full_name!(".ndarray")`.
macro_rules! full_name {
    ($rest:literal) => {
        concat!($crate::support::package!(), $rest)
    };
}
pub(crate) use full_name;

/// Imports an attribute of a module of this package once and keeps it
/// (`npy_cache_import_runtime`): `imported!(py, "._core._internal", "_ctypes")?`.
macro_rules! imported {
    ($py:expr, $module:literal, $attr:literal) => {{
        static CELL: pyo3::sync::PyOnceLock<pyo3::Py<pyo3::PyAny>> = pyo3::sync::PyOnceLock::new();
        CELL.import($py, concat!($crate::support::package!(), $module), $attr)
    }};
}
pub(crate) use imported;

/// Like [`imported!`] for modules outside the package.
macro_rules! imported_from {
    ($py:expr, $module:literal, $attr:literal) => {{
        static CELL: pyo3::sync::PyOnceLock<pyo3::Py<pyo3::PyAny>> = pyo3::sync::PyOnceLock::new();
        CELL.import($py, $module, $attr)
    }};
}
pub(crate) use imported_from;

/// Declares functions of Python that PyO3 does not know. On Windows, every version of Python has a library of
/// its own.
macro_rules! python_functions {
    ($($functions:tt)*) => {
        #[cfg_attr(all(windows, not(Py_3_13)), link(name = "python312", kind = "raw-dylib"))]
        #[cfg_attr(all(windows, Py_3_13, not(Py_3_14)), link(name = "python313", kind = "raw-dylib"))]
        #[cfg_attr(all(windows, Py_3_14, not(Py_3_15)), link(name = "python314", kind = "raw-dylib"))]
        #[cfg_attr(all(windows, Py_3_15), link(name = "python315", kind = "raw-dylib"))]
        unsafe extern "C" {
            $($functions)*
        }
    };
}
pub(crate) use python_functions;

python_functions! {
    /// A method: the function with its first argument.
    pub fn PyMethod_New(function: *mut PyObject, slf: *mut PyObject) -> *mut PyObject;
}

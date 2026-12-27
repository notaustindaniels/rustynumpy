//! NumPy's C API, which extension modules find through capsules.

use crate::prelude::*;
use std::ffi::{CStr, c_void};
use std::ptr::null_mut;

/// What `import_array()` asks for is a capsule without a name.
const NAME: &CStr = c"the C API of NumPy is not implemented";

/// Adds `_ARRAY_API` and `_UFUNC_API`.
///
/// The function tables are not implemented: C extensions that were compiled
/// against NumPy cannot use this module's arrays. The attributes exist because
/// Python code looks at them. `import_array()` fails with an exception, because
/// it does not get the content of a capsule that has a name.
pub fn add_to_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.setattr("_ARRAY_API", empty_table(m.py())?)?;
    m.setattr("_UFUNC_API", empty_table(m.py())?)
}

fn empty_table(py: Python<'_>) -> PyResult<Obj<'_>> {
    struct Table([*mut c_void; 1]);
    // SAFETY: never written to.
    unsafe impl Sync for Table {}
    static TABLE: Table = Table([null_mut()]);

    // SAFETY: the name and the table live forever.
    unsafe {
        let table = TABLE.0.as_ptr().cast_mut().cast();
        Bound::from_owned_ptr_or_err(py, ffi::PyCapsule_New(table, NAME.as_ptr(), None))
    }
}

/// Trampoline for entry points whose signatures are not Python type slots.
/// The caller holds the interpreter lock. Preserve a Python exception and
/// never let a panic unwind through an extension's C stack.
pub(super) fn boundary<T>(failure: T, f: impl FnOnce(Python<'_>) -> PyResult<T>) -> T {
    Python::attach(|py| {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _call = crate::support::CALLS.begin();
            f(py)
        }));
        match result {
            Ok(Ok(value)) => value,
            Ok(Err(err)) => {
                err.restore(py);
                failure
            }
            Err(_) => {
                pyo3::exceptions::PyRuntimeError::new_err("panic in NumPy C API").restore(py);
                failure
            }
        }
    })
}

pub(super) fn casting(value: i32) -> PyResult<Casting> {
    Ok(match value {
        0 => Casting::No,
        1 => Casting::Equiv,
        2 => Casting::Safe,
        3 => Casting::SameKind,
        4 => Casting::Unsafe,
        68 => Casting::SameValue,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "invalid casting rule",
            ));
        }
    })
}

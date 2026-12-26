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

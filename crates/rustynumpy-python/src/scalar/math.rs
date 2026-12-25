//! Fast arithmetic on scalars (`scalarmath.c.src`) and the generic fallback
//! through arrays.

use crate::prelude::*;

/// Number protocol shared by all scalars.
pub fn generic_table() -> ffi::PyNumberMethods {
    // SAFETY: null slots are valid.
    unsafe { std::mem::zeroed() }
}

/// Number protocol of a concrete type; null to inherit from `generic`.
pub fn table_for(num: TypeNum) -> *mut ffi::PyNumberMethods {
    let _ = num;
    std::ptr::null_mut()
}

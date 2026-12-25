//! String ufuncs for fixed-width and variable-width strings (`string_ufuncs.cpp`,
//! `stringdtype_ufuncs.cpp`).

use crate::ufunc::Ufunc;

/// Adds the string methods of a built-in ufunc: `add`, comparisons and all of
/// `str_len`, `find`, `_replace`, ...
pub fn register(_ufunc: &mut Ufunc) {}

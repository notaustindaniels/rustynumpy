//! Python's `repr` and `str` of arrays as `Debug` and `Display` (`_core/arrayprint.py`).

use std::fmt;

use super::NdArray;
use crate::printing::{array_repr, array_str, write_or_error};

/// `repr(a)`, following the active [print options](crate::printing::set_printoptions). If a
/// formatter or the text of an object fails, the error becomes the text; use [`array_repr`] to
/// get it as an error.
impl fmt::Debug for NdArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_or_error(f, array_repr(self))
    }
}

/// `str(a)`; see [`Debug`](#impl-Debug-for-NdArray) and [`array_str`].
impl fmt::Display for NdArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_or_error(f, array_str(self))
    }
}

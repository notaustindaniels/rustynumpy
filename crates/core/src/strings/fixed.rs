//! Ufunc loops for `S` and `U` arrays (`string_ufuncs.cpp`).

use crate::ufunc::UFuncBuilder;

/// See [`loops`](crate::loops).
pub(crate) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    let _ = (ufunc, b);
}

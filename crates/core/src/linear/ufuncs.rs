//! Loops of `matmul`, `vecdot`, `matvec` and `vecmat`.

use crate::ufunc::UFuncBuilder;

/// See [`loops`](crate::loops).
pub(crate) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    let _ = (ufunc, b);
}

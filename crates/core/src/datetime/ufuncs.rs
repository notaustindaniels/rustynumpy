//! Ufunc loops for `datetime64` and `timedelta64` (`loops.c.src`).

use crate::ufunc::UFuncBuilder;

/// See [`loops`](crate::loops).
pub(crate) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    let _ = (ufunc, b);
}

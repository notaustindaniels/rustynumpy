//! Division, remainder, sign, absolute value and other arithmetic on numbers.

use crate::ufunc::UFuncBuilder;

/// See [`loops`](crate::loops).
pub(crate) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    let _ = (ufunc, b);
}

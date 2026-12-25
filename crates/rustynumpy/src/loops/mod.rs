//! Inner loops of the numeric, datetime and object ufuncs (`loops*.c.src`,
//! `matmul.c.src`, `clip.cpp`).

use crate::ufunc::{LoopFn, Ufunc};

/// The loop of a built-in ufunc for a type string such as `"dd->d"`. Every pair
/// that occurs in [`crate::ufunc::definitions`] has one.
pub fn get(_ufunc: &str, _types: &str) -> Option<LoopFn> {
    None
}

/// Adds the methods that cannot be described by a type string, such as those of
/// `real` and `imag`.
pub fn register(_ufunc: &mut Ufunc) {}

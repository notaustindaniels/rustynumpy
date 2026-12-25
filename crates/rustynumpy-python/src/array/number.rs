//! Operators of arrays (`number.c`).

use crate::prelude::*;

pub fn table() -> ffi::PyNumberMethods {
    // SAFETY: null slots are allowed.
    unsafe { std::mem::zeroed() }
}

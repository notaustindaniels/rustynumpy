//! `numpy._core._simd`: NumPy's own tests of its universal intrinsics (`_core/src/_simd/_simd.c`).

use super::cpu;
use super::table::{Entry, Module, missing_function, missing_object};

/// The module.
pub static MODULE: Module = Module::new(c"numpy._core._simd", &[ENTRIES]).before(cpu::init);

#[rustfmt::skip]
static ENTRIES: &[Entry] = &[
    missing_function(c"get_floatstatus"),
    missing_function(c"clear_floatstatus"),
    missing_object(c"targets"),
    missing_object(c"X86_V3"),
    missing_object(c"X86_V4"),
    missing_object(c"baseline"),
];

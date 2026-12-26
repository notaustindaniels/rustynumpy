//! `numpy._core._simd`: NumPy's own tests of its universal intrinsics (`_core/src/_simd/_simd.c`).

use super::cpu;
use super::table::{Entry, Module, function};
use crate::testmods::simd;

/// The module. `targets` and the modules in it are added by [`simd::attach`].
pub static MODULE: Module =
    Module::new(c"numpy._core._simd", &[ENTRIES]).before(cpu::init).after(simd::attach);

static ENTRIES: &[Entry] = &[function(simd::GET_FLOATSTATUS), function(simd::CLEAR_FLOATSTATUS)];

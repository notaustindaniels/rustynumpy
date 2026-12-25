//! Kernels for NumPy's fixed-width string dtypes `S` and `U`.
//!
//! Ported from `_core/src/umath/{string_buffer.h, string_fastsearch.h,
//! string_ufuncs.cpp}`.
//!
//! * [`ops`](self) functions work on single strings given as slices of
//!   [`CodeUnit`]s (`u8` for `S`, native `u32` for `U`).
//! * [`loops`] contains the strided inner loops of the ufuncs, and
//!   [`loops::loop_specs`] the table of all of them with their operand types
//!   and result size rules.
//! * [`fastsearch`] is the substring search everything is based on.
//!
//! Byte-swapped `U` data has to be converted to native order by the caller;
//! NumPy's loops require canonical descriptors, too.

pub mod fastsearch;
pub mod loops;
pub(crate) mod ops;
mod unit;
mod writer;

pub use ops::*;
pub use unit::CodeUnit;
pub use writer::FieldWriter;

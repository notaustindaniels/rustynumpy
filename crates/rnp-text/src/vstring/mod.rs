//! StringDType: storage of variable-width UTF-8 strings and everything the
//! ufuncs do with them.
//!
//! Ported from `_core/src/multiarray/stringdtype/{static_string.c,
//! static_string.h, utf8_utils.c, utf8_utils.h}`, the null handling of
//! `dtype.c` in the same directory, and
//! `_core/src/umath/stringdtype_ufuncs.cpp`.
//!
//! * [`storage`] holds [`PackedString`], the array element, and [`Allocator`],
//!   the memory behind it.
//! * [`ops`] operates on single strings.
//! * [`nulls`] knows what each ufunc does with null strings.
//! * [`loops`] puts these together to the inner loops of the ufuncs.  They work
//!   with any implementation of [`Storage`].
//! * [`utf8`] has the encoding helpers.

pub mod loops;
pub mod nulls;
pub mod ops;
pub mod storage;
pub mod utf8;

pub use nulls::{NullAction, NullKind, NullPolicy};
pub use storage::{Allocator, AllocatorGuard, PackedString, Storage, StorageError};

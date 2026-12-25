//! Strings: `numpy.strings`, `numpy.char` and `StringDType`.
//!
//! `buffer`, `search` and `unicode` work on plain memory. `fixed` holds the ufunc
//! loops for `S` and `U` arrays, `vstring` everything about `StringDType`.

pub mod buffer;
pub mod chararray;
pub mod fixed;
pub mod search;
pub mod unicode;
pub mod vstring;

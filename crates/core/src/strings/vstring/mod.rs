//! `StringDType`: variable-width UTF-8 strings with optional missing values.

mod element;
pub(crate) mod ufuncs;

pub use element::{duplicate, get, release, set};

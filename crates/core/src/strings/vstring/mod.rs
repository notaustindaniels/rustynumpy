//! `StringDType`: variable-width UTF-8 strings with optional missing values.

mod element;
pub(crate) mod setitem;
pub(crate) mod ufuncs;
pub(crate) mod value;

pub use element::{Element, copy, duplicate, get, release, set};

//! NumPy's string kernels, StringDType storage and text-file parsing in Rust.

mod error;
pub mod strings;
pub mod textread;
pub mod unicode;
pub mod vstring;

pub use error::{Error, ErrorKind, Result};

//! The compiled modules of NumPy, as one Python extension library.
//!
//! NumPy's Python files stay as they are. In place of each of its 19 compiled modules they find this
//! library, which exports a `PyInit_` function for every one of them. [`module`] holds the tables of
//! the names in each module, [`runtime`] what is not NumPy but glue between Python and Rust, and the
//! other directories the functions and types, which convert their arguments and call the core
//! crates.

pub mod array;
pub mod coerce;
pub mod dtype;
pub mod fft;
pub mod index;
pub mod linalg;
pub mod module;
pub mod nditer;
pub mod random;
pub mod runtime;
pub mod scalars;
pub mod testmods;
pub mod ufunc;

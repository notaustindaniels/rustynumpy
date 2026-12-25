//! CPython extension module.
//!
//! The module mirrors NumPy's compiled modules so that NumPy's Python code runs
//! on top of the `rustynumpy` crate without changes.

#![allow(clippy::missing_safety_doc)]

mod support;
#[macro_use]
mod prelude;

mod array;
mod busday;
mod casting;
mod datetime;
mod descr;
mod format;
mod function_override;
mod index;
mod iter;
mod overlap;
mod products;
mod scalar;
mod strings;
mod textreading;
mod ufunc;

use prelude::*;

#[pymodule(gil_used = true)]
fn _rust(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}

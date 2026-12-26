//! Everything the extension needs that is not NumPy: calls between C and Rust, types, arguments,
//! errors, warnings, error states and object elements.
//!
//! | module | what it is for |
//! |---|---|
//! | [`call`] | functions Python calls; panics and errors become exceptions |
//! | [`defs`] | tables of methods, properties and slots |
//! | [`types`] | making types, memory of instances |
//! | [`args`] | parsing arguments, plain converters |
//! | [`errors`] | errors of the core crates as exceptions and back |
//! | [`warnings`], [`errstate`] | warnings; `np.errstate` |
//! | [`objects`], [`pyint`], [`text`] | object elements, integers and strings |
//! | [`imports`] | objects of NumPy's Python files |
//! | [`hooks`] | functions that later parts provide to this one |

pub mod args;
pub mod call;
pub mod defs;
pub mod errors;
pub mod errstate;
#[cfg(unix)]
pub mod files;
pub mod hooks;
pub mod imports;
pub mod objects;
pub mod pyint;
pub mod text;
pub mod types;
pub mod warnings;

use pyo3::prelude::*;

pub use args::any;
pub use call::{Args, Object, ffi_call};
pub use defs::{Member, Method, Property, Slot, slot};
pub use errors::{OrCore, OrRaise, caused_by};
pub use types::{Payload, StaticType, TypeBuilder};

/// Connect the core crates to Python. Every module of the library calls this when it starts,
/// because each can be the first one; only the first call does something.
///
/// Nothing here imports NumPy's Python files or leaves something half done: after a failed
/// `import numpy` the next one finds everything as it should be.
pub fn install(py: Python<'_>) -> PyResult<()> {
    objects::install()?;
    warnings::install();
    errstate::install(py)
}

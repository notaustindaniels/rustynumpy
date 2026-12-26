//! Names used throughout the crate.

pub use pyo3::prelude::*;
pub use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PyString, PyTuple, PyType};
pub use pyo3::{Borrowed, PyTypeInfo, ffi, intern};
pub use rustynumpy_core::alloc::Allocated;
pub use rustynumpy_core::dims::Dims;
pub use rustynumpy_core::dtype::{DType, TypeNum};
pub use rustynumpy_core::error::{Error, ErrorKind};
pub use rustynumpy_core::flags::{ArrayFlags, Casting, Order};
pub use rustynumpy_core::raw::RawArray;
pub use smallvec::SmallVec;

pub use crate::array::{ArrayMethods, Pinned, PyArray, Raw};
pub use crate::descr::{DescrMethods, PyDescr};
pub use crate::support::{Args, OrRaise};
// Macros are only visible within the crate.
pub(crate) use crate::support::slots::{functions, getset, methods, slot};
pub(crate) use crate::support::{full_name, imported, imported_from, package, qualified};

/// Any Python object.
pub type Obj<'py> = Bound<'py, PyAny>;
/// An `ndarray` or an instance of a subclass.
pub type Arr<'py> = Bound<'py, PyArray>;
/// A `dtype`.
pub type Descr<'py> = Bound<'py, PyDescr>;

//! The type `numpy.dtype`, its metaclass and the DType classes.

use pyo3::exceptions::PyTypeError;
use pyo3::types::PyType;

use crate::runtime::{StaticType, TypeBuilder, slot};

/// `numpy._DTypeMeta`, the type of `numpy.dtype` and of all classes in `numpy.dtypes`.
pub static DTYPE_META: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy._DTypeMeta")
        .base(&py.get_type::<PyType>())
        .slots(&[slot::tp_new(|_, _, _| {
            Err(PyTypeError::new_err("Preliminary-API: Cannot subclass DType."))
        })])
        .build(py)
});

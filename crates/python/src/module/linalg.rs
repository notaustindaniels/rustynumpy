//! `numpy.linalg._umath_linalg` and `numpy.linalg.lapack_lite`
//! (`linalg/umath_linalg.cpp`, `linalg/lapack_litemodule.c`).

use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyType};

use super::table::{Entry, Module, missing_function, missing_ufunc, object, text};
use crate::runtime::Object;

/// `numpy.linalg._umath_linalg`
pub static UMATH_LINALG: Module =
    Module::new(c"numpy.linalg._umath_linalg", &[UMATH_LINALG_ENTRIES]).once_per_process();
/// `numpy.linalg.lapack_lite`
pub static LAPACK_LITE: Module =
    Module::new(c"numpy.linalg.lapack_lite", &[LAPACK_LITE_ENTRIES]).once_per_process();

/// The exception that `lapack_lite` raises for arguments LAPACK would not understand.
pub fn lapack_error(py: Python<'_>) -> PyResult<Object<'_>> {
    static CLASS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    let base = py.get_type::<PyException>();
    let class = CLASS.get_or_try_init(py, || {
        PyErr::new_type(py, c"numpy.linalg.lapack_lite.LapackError", None, Some(&base), None)
    })?;
    Ok(class.bind(py).clone().into_any())
}

fn ilp64(py: Python<'_>) -> PyResult<Object<'_>> {
    Ok(PyBool::new(py, true).to_owned().into_any())
}

#[rustfmt::skip]
static UMATH_LINALG_ENTRIES: &[Entry] = &[
    text(c"__version__", "0.1.5"),
    missing_ufunc(c"slogdet", 1, 2),
    missing_ufunc(c"det", 1, 1),
    missing_ufunc(c"eigh_lo", 1, 2),
    missing_ufunc(c"eigh_up", 1, 2),
    missing_ufunc(c"eigvalsh_lo", 1, 1),
    missing_ufunc(c"eigvalsh_up", 1, 1),
    missing_ufunc(c"solve", 2, 1),
    missing_ufunc(c"solve1", 2, 1),
    missing_ufunc(c"inv", 1, 1),
    missing_ufunc(c"cholesky_lo", 1, 1),
    missing_ufunc(c"cholesky_up", 1, 1),
    missing_ufunc(c"svd", 1, 1),
    missing_ufunc(c"svd_s", 1, 3),
    missing_ufunc(c"svd_f", 1, 3),
    missing_ufunc(c"eig", 1, 2),
    missing_ufunc(c"eigvals", 1, 1),
    missing_ufunc(c"qr_r_raw", 1, 1),
    missing_ufunc(c"qr_reduced", 2, 1),
    missing_ufunc(c"qr_complete", 2, 1),
    missing_ufunc(c"lstsq", 3, 4),
    object(c"_ilp64", ilp64),
];

#[rustfmt::skip]
static LAPACK_LITE_ENTRIES: &[Entry] = &[
    missing_function(c"dgelsd"),
    missing_function(c"dgeqrf"),
    missing_function(c"dorgqr"),
    missing_function(c"zgelsd"),
    missing_function(c"zgeqrf"),
    missing_function(c"zungqr"),
    missing_function(c"xerbla"),
    object(c"LapackError", lapack_error),
    object(c"_ilp64", ilp64),
];

//! `numpy.linalg._umath_linalg` and `numpy.linalg.lapack_lite`
//! (`linalg/umath_linalg.cpp`, `linalg/lapack_litemodule.c`).

use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyType};
use rustynumpy_linalg::gufuncs::{factor, spectral};

use super::table::{Entry, Module, function, object, own_ufunc, text};
use crate::linalg;
use crate::runtime::{Method, Object};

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
    own_ufunc(c"slogdet", &factor::SLOGDET, "slogdet on the last two dimensions and broadcast on the rest. \nResults in two arrays, one with sign and the other with log of the determinants. \n    \"(m,m)->(),()\" \n"),
    own_ufunc(c"det", &factor::DET, "det of the last two dimensions and broadcast on the rest. \n    \"(m,m)->()\" \n"),
    own_ufunc(c"eigh_lo", &spectral::EIGH_LO, "eigh on the last two dimension and broadcast to the rest, using lower triangle \nResults in a vector of eigenvalues and a matrix with theeigenvectors. \n    \"(m,m)->(m),(m,m)\" \n"),
    own_ufunc(c"eigh_up", &spectral::EIGH_UP, "eigh on the last two dimension and broadcast to the rest, using upper triangle. \nResults in a vector of eigenvalues and a matrix with the eigenvectors. \n    \"(m,m)->(m),(m,m)\" \n"),
    own_ufunc(c"eigvalsh_lo", &spectral::EIGVALSH_LO, "eigh on the last two dimension and broadcast to the rest, using lower triangle. \nResults in a vector of eigenvalues and a matrix with theeigenvectors. \n    \"(m,m)->(m)\" \n"),
    own_ufunc(c"eigvalsh_up", &spectral::EIGVALSH_UP, "eigvalsh on the last two dimension and broadcast to the rest, using upper triangle. \nResults in a vector of eigenvalues and a matrix with theeigenvectors.\n    \"(m,m)->(m)\" \n"),
    own_ufunc(c"solve", &factor::SOLVE, "solve the system a x = b, on the last two dimensions, broadcast to the rest. \nResults in a matrices with the solutions. \n    \"(m,m),(m,n)->(m,n)\" \n"),
    own_ufunc(c"solve1", &factor::SOLVE1, "solve the system a x = b, for b being a vector, broadcast in the outer dimensions. \nResults in vectors with the solutions. \n    \"(m,m),(m)->(m)\" \n"),
    own_ufunc(c"inv", &factor::INV, "compute the inverse of the last two dimensions and broadcast to the rest. \nResults in the inverse matrices. \n    \"(m,m)->(m,m)\" \n"),
    own_ufunc(c"cholesky_lo", &factor::CHOLESKY_LO, "cholesky decomposition of hermitian positive-definite matrices,\nusing lower triangle. Broadcast to all outer dimensions.\n    \"(m,m)->(m,m)\"\n"),
    own_ufunc(c"cholesky_up", &factor::CHOLESKY_UP, "cholesky decomposition of hermitian positive-definite matrices,\nusing upper triangle. Broadcast to all outer dimensions.\n    \"(m,m)->(m,m)\"\n"),
    own_ufunc(c"svd", &spectral::SVD, "Singular values of array with shape (m, n).\nReturn value is 1-d array with shape (min(m, n),)."),
    own_ufunc(c"svd_s", &spectral::SVD_S, "svd (full_matrices=False)"),
    own_ufunc(c"svd_f", &spectral::SVD_F, "svd (full_matrices=True)"),
    own_ufunc(c"eig", &spectral::EIG, "eig on the last two dimension and broadcast to the rest. \nResults in a vector with the  eigenvalues and a matrix with the eigenvectors. \n    \"(m,m)->(m),(m,m)\" \n"),
    own_ufunc(c"eigvals", &spectral::EIGVALS, "eigvals on the last two dimension and broadcast to the rest. \nResults in a vector of eigenvalues. \n"),
    own_ufunc(c"qr_r_raw", &factor::QR_R_RAW, "Compute TAU vector for the last two dimensions \nand broadcast to the rest. \n"),
    own_ufunc(c"qr_reduced", &factor::QR_REDUCED, "Compute Q matrix for the last two dimensions \nand broadcast to the rest. \n"),
    own_ufunc(c"qr_complete", &factor::QR_COMPLETE, "Compute Q matrix for the last two dimensions \nand broadcast to the rest. For m > n. \n"),
    own_ufunc(c"lstsq", &spectral::LSTSQ, "least squares on the last two dimensions and broadcast to the rest."),
    object(c"_ilp64", ilp64),
];

#[rustfmt::skip]
static LAPACK_LITE_ENTRIES: &[Entry] = &[
    function(Method::varargs(c"dgelsd", linalg::dgelsd)),
    function(Method::varargs(c"dgeqrf", linalg::dgeqrf)),
    function(Method::varargs(c"dorgqr", linalg::dorgqr)),
    function(Method::varargs(c"zgelsd", linalg::zgelsd)),
    function(Method::varargs(c"zgeqrf", linalg::zgeqrf)),
    function(Method::varargs(c"zungqr", linalg::zungqr)),
    function(Method::varargs(c"xerbla", linalg::xerbla)),
    object(c"LapackError", lapack_error),
    object(c"_ilp64", ilp64),
];

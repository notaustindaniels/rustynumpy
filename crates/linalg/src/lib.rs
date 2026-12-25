//! Linear algebra: a port of `numpy.linalg`.
//!
//! `lapack` holds the numerical kernels, `gufuncs` wraps them as generalized ufuncs
//! (`numpy.linalg._umath_linalg`), and the remaining modules are the public functions.

pub mod basic;
pub mod gufuncs;
pub mod lapack;
pub mod norms;
pub mod spectral;

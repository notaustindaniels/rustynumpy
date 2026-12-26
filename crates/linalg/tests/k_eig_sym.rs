//! Tests of `lapack::eig_symmetric`, the eigenvalues of symmetric and Hermitian matrices.
//!
//! `golden` compares with real `numpy.linalg.eigh` and `eigvalsh` and with the LAPACK library
//! these call; `properties` checks the definition for more matrices, and what may not be
//! touched.

#[path = "k_lapack/support.rs"]
#[macro_use]
#[allow(dead_code, unused_macros)]
mod support;

#[path = "k_eig_sym/golden.rs"]
mod golden;
#[path = "k_eig_sym/matrices.rs"]
mod matrices;
#[path = "k_eig_sym/properties.rs"]
mod properties;

//! Tests of `lapack::svd`: `gesdd`, `gelsd` and the routines below them.
//!
//! `golden` compares with `numpy.linalg.svd`, `numpy.linalg.lstsq` and the LAPACK library
//! they call; `properties` checks definitions like `U * S * V^H = A` for all small
//! sizes, special matrices and the limits of the number range.

#[path = "k_lapack/support.rs"]
#[macro_use]
#[allow(dead_code, unused_macros)] // Shared with `k_lapack`.
mod support;

#[path = "k_svd/golden.rs"]
mod golden;
#[path = "k_svd/matrices.rs"]
mod matrices;
#[path = "k_svd/properties.rs"]
mod properties;

//! Tests of the shared LAPACK layer: `lapack::util`, `lapack::householder` and
//! `lapack::factor`.
//!
//! `golden_util` and `golden_factor` compare with the LAPACK library real NumPy
//! calls; `properties` checks definitions like `Q * R = A` for many more sizes,
//! and what happens at the limits of the number range; `rounding` compares bits where
//! rounding is visible in NumPy, and numbers that are not finite.

#[path = "k_lapack/support.rs"]
#[macro_use]
mod support;

#[path = "k_lapack/golden_factor.rs"]
mod golden_factor;
#[path = "k_lapack/golden_util.rs"]
mod golden_util;
#[path = "k_lapack/properties.rs"]
mod properties;
#[path = "k_lapack/rounding.rs"]
mod rounding;

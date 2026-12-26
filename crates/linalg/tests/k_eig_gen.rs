//! Tests of `lapack::eig_general`.
//!
//! `golden_steps`, `golden_geev` and `golden_multishift` compare with the LAPACK library real NumPy
//! calls; `properties` checks definitions like `A * v = lambda * v` for many matrices, the
//! large sizes, and what happens with numbers that are not finite.

#[path = "k_lapack/support.rs"]
#[macro_use]
#[allow(dead_code, unused_macros)]
mod support;

#[path = "k_eig_gen/golden_geev.rs"]
mod golden_geev;
#[path = "k_eig_gen/golden_multishift.rs"]
mod golden_multishift;
#[path = "k_eig_gen/golden_steps.rs"]
mod golden_steps;
#[path = "k_eig_gen/properties.rs"]
mod properties;

/// Whether this is the unoptimised build, for which large matrices take too long. (The
/// optimised one for tests has debug assertions as well.)
fn unoptimised() -> bool {
    let path = std::env::current_exe().expect("path of the test");
    path.components().any(|c| c.as_os_str() == "debug")
}

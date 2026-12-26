//! Linear algebra kernels: BLAS and LAPACK replacements for `numpy.linalg`.

pub mod blas;
pub mod lapack;
pub mod scalar;
pub mod umath;
pub mod view;

pub use scalar::{Real, Scalar};
pub use view::{Mat, Vct};

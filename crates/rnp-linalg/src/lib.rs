//! Linear algebra for NumPy arrays of `f32`, `f64`, `c64` and `c128`, without BLAS or
//! LAPACK.
//!
//! This crate stands in for the libraries behind `matmul`, `dot` and `numpy.linalg`:
//! OpenBLAS, or the subset NumPy ships as `numpy/linalg/lapack_lite/f2c_*.c`.
//!
//! * [`blas`]: matrix products and other operations on strided operands.
//! * [`lapack`]: decompositions, linear systems, least squares and eigenvalues.
//! * [`umath`]: the generalized ufuncs of `numpy/linalg/umath_linalg.cpp`, ready to be
//!   registered.
//!
//! The algorithms and conventions are those of LAPACK 3.12, so results agree with NumPy's
//! up to rounding, including the signs of singular vectors and the order of eigenvalues
//! as far as LAPACK determines them.
//!
//! Matrices are passed as [`Mat`], a column-major view:
//!
//! ```
//! use rnp_linalg::{Mat, lapack};
//!
//! // 2x + y = 3 and x + 3y = 5.
//! let mut a = [2.0, 1.0, 1.0, 3.0];
//! let mut b: [f64; 2] = [3.0, 5.0];
//! let mut pivots = [0; 2];
//! lapack::gesv(Mat::packed(&mut a, 2, 2), &mut pivots, Mat::packed(&mut b, 2, 1))?;
//! assert!((b[0] - 0.8).abs() < 1e-15 && (b[1] - 1.4).abs() < 1e-15);
//! # Ok::<(), lapack::Error>(())
//! ```

#![warn(missing_docs)]

pub mod blas;
pub mod lapack;
#[cfg(feature = "replay")]
#[doc(hidden)]
pub mod replay;
pub mod scalar;
pub mod umath;
pub mod view;

pub use scalar::{Real, Scalar};
pub use view::{Mat, Vct};

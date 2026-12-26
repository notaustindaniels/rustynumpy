//! The LAPACK drivers behind `numpy.linalg`, and their building blocks.
//!
//! NumPy ships them as `numpy/linalg/lapack_lite/f2c_lapack.c` and
//! `f2c_{s,d,c,z}_lapack.c`, which are LAPACK 3.2.2 translated to C; its binary releases
//! use OpenBLAS with LAPACK 3.12 instead. Where the two differ, the port follows the
//! newer one.
//!
//! All functions are safe and generic over the element type. Matrices are column-major
//! views ([`Mat`](crate::Mat)), which are overwritten as in LAPACK and must not overlap;
//! work space is allocated as needed. Indices count from zero.
//!
//! Every iteration is bounded, so input with NaN or infinity terminates. As in LAPACK
//! the outcome is an [`Error`], NaN or, now and then, meaningless numbers.

pub(crate) mod bdsdc;
pub(crate) mod bdsqr;
pub(crate) mod bidiag;
pub(crate) mod cholesky;
pub(crate) mod geev;
pub(crate) mod gelsd;
pub(crate) mod gesdd;
pub(crate) mod hessenberg;
pub(crate) mod householder;
pub(crate) mod hqr;
pub(crate) mod lasq;
pub(crate) mod lu;
pub(crate) mod rotations;
pub(crate) mod secular;
pub(crate) mod stedc;
pub(crate) mod steqr;
pub(crate) mod syevd;
pub(crate) mod trevc;
pub(crate) mod tridiag;

pub use cholesky::{potrf, potrs};
pub use geev::geev;
pub use gelsd::gelsd;
pub use gesdd::{SvdVectors, gesdd};
pub use householder::{geqrf, orgqr, ormqr};
pub use lu::{gesv, getrf, getri, getrs};
pub use syevd::heevd;

/// Why a LAPACK routine could not deliver a result.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    /// This diagonal element of a triangular factor is exactly zero.
    Singular(usize),
    /// The leading minor of this order is not positive definite.
    NotPositiveDefinite(usize),
    /// An iteration did not converge; the number is LAPACK's `INFO`.
    NoConvergence(usize),
    /// The input contains a value the algorithm cannot handle, such as NaN.
    BadInput,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::Singular(i) => write!(f, "diagonal element {i} of a factor is zero"),
            Error::NotPositiveDefinite(n) => {
                write!(f, "the leading minor of order {n} is not positive definite")
            }
            Error::NoConvergence(info) => write!(f, "no convergence (info = {info})"),
            Error::BadInput => write!(f, "the input contains NaN or infinity"),
        }
    }
}

impl core::error::Error for Error {}

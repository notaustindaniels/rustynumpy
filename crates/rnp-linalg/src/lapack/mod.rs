//! LAPACK drivers and their building blocks.

mod lu;

pub use lu::{gesv, getrf, getri, getrs};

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

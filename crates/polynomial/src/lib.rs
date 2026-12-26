//! Polynomials in six bases: a port of `numpy.polynomial` (`numpy/polynomial/__init__.py`).
//!
//! Every basis has a module with functions that work with arrays of coefficients, like
//! [`polynomial::polyadd`], and a series class that also has a domain, a window and operators, like
//! [`Polynomial`](polynomial::Polynomial). All classes are [`Series`](series::Series) of a
//! [`Basis`](basis::Basis); its [module](basis) says how to add one.

pub mod basis;
pub mod chebyshev;
pub mod functions;
pub mod generic;
pub mod hermite;
pub mod hermite_e;
mod identifier;
pub mod laguerre;
pub mod legendre;
pub mod num;
pub mod number;
pub mod ops;
pub mod polynomial;
pub mod polyutils;
pub mod series;
pub mod text;

pub use chebyshev::Chebyshev;
pub use polynomial::Polynomial;
pub use series::{PrintStyle, set_default_printstyle};

//! `np.polynomial`: polynomials in six bases.
//!
//! There is a type for each basis, like [`Polynomial`] for sums of powers and [`Chebyshev`]. These
//! are the easiest way to calculate with polynomials, and to fit one to data:
//!
//! ```
//! use rustynumpy as np;
//! use np::polynomial::Polynomial;
//!
//! let p = Polynomial::new([1, 2, 3], ())?; // 1 + 2 x + 3 x**2
//! assert_eq!(p.eval([0, 1, 2])?, [1, 6, 17]);
//! assert_eq!(p.deriv(())?.coef(), [2, 6]);
//! assert_eq!((&p * [0, 1]).coef(), [0, 1, 2, 3]); // times x
//! # Ok::<(), np::Error>(())
//! ```
//!
//! The modules have functions for arrays of coefficients, from the lowest degree:
//!
//! | | the basis |
//! |---|---|
//! | [`polynomial`] | powers |
//! | [`chebyshev`] | Chebyshev polynomials |
//! | [`legendre`] | Legendre polynomials |
//! | [`laguerre`] | Laguerre polynomials |
//! | [`hermite`] | Hermite polynomials of the physicists |
//! | [`hermite_e`] | Hermite polynomials of the theory of probability |
//! | [`polyutils`] | (helpers for all of them) |

mod algorithms;
pub mod chebyshev;
pub(crate) mod format;
mod functions;
pub mod hermite;
pub mod hermite_e;
pub mod laguerre;
pub mod legendre;
pub(crate) mod operands;
#[allow(clippy::module_inception)]
pub mod polynomial;
pub mod polyutils;
mod rules;
mod series;

use crate::args::options::options;

pub use format::{PrintStyle, set_default_printstyle};
pub use operands::{Argument, Operative};
pub use series::Series;

/// `np.polynomial.Polynomial`: a sum of powers. [`Series`] has the methods.
pub type Polynomial = Series<polynomial::PowerBasis>;

/// `np.polynomial.Chebyshev`: a series of Chebyshev polynomials. [`Series`] has the methods.
pub type Chebyshev = Series<chebyshev::ChebyshevBasis>;

/// `np.polynomial.Legendre`: a series of Legendre polynomials. [`Series`] has the methods.
pub type Legendre = Series<legendre::LegendreBasis>;

/// `np.polynomial.Laguerre`: a series of Laguerre polynomials. [`Series`] has the methods.
pub type Laguerre = Series<laguerre::LaguerreBasis>;

/// `np.polynomial.Hermite`: a series of Hermite polynomials, those of the physicists. [`Series`]
/// has the methods.
pub type Hermite = Series<hermite::HermiteBasis>;

/// `np.polynomial.HermiteE`: a series of Hermite polynomials, those of the theory of probability.
/// [`Series`] has the methods.
pub type HermiteE = Series<hermite_e::HermiteEBasis>;

/// The basis of a [`Series`]: [`polynomial::PowerBasis`], [`chebyshev::ChebyshevBasis`],
/// [`legendre::LegendreBasis`], [`laguerre::LaguerreBasis`], [`hermite::HermiteBasis`] or
/// [`hermite_e::HermiteEBasis`].
///
/// This trait cannot be implemented by other crates.
pub trait Basis: rules::Rules {}

options! {
    /// Options of the functions that evaluate a series, like
    /// [`polyval`](polynomial::polyval). `tensor` can also be given directly.
    Val from value(tensor: bool) {
        /// `tensor=`: whether each column of the coefficients is evaluated at all points, instead
        /// of broadcasting the columns against the points.
        tensor: value(bool) = true;
    }
}

options! {
    /// Options of the functions for derivatives, like [`polyder`](polynomial::polyder). The number
    /// of derivatives can also be given directly.
    Der from integer(m) {
        /// `m=`: how many derivatives to take.
        m: integer = 1;
        /// `scl=`: a factor for the result of each derivative, for a linear change of the variable.
        scl: number;
        /// `axis=`: the axis of the degrees.
        axis: integer = 0;
    }
}

options! {
    /// Options of the functions for integrals, like [`polyint`](polynomial::polyint). The number of
    /// integrations can also be given directly.
    Int from integer(m) {
        /// `m=`: how many times to integrate.
        m: integer = 1;
        /// `k=`: the values of the integrals at `lbnd`: that of the first one, that of the second
        /// one, and so on. Those that are missing are 0.
        k: array;
        /// `lbnd=`: the lower bound of the integrals, 0 by default.
        lbnd: number;
        /// `scl=`: a factor for each integral before the constant is added, for a linear change of
        /// the variable.
        scl: number;
        /// `axis=`: the axis of the degrees.
        axis: integer = 0;
    }
}

options! {
    /// The variable of a polynomial: options of [`Series::new`], and of the other functions that make
    /// a [`Series`]. The domain can also be given directly.
    Domain from array(domain) {
        /// `domain=`: the interval that is mapped to the window, with two numbers.
        domain: array;
        /// `window=`: the interval in which the polynomials of the basis are used, with two
        /// numbers.
        window: array;
        /// `symbol=`: the name of the variable in texts, `x` by default.
        symbol: some_into(String);
    }
}

options! {
    /// Options of [`Series::integ`]. The number of integrations can also be given directly.
    Integ from integer(m) {
        /// `m=`: how many times to integrate.
        m: integer = 1;
        /// `k=`: the values of the integrals at `lbnd`: that of the first one, that of the second
        /// one, and so on. Those that are missing are 0.
        k: array;
        /// `lbnd=`: the lower bound of the integrals, 0 by default.
        lbnd: number;
    }
}

options! {
    /// Options of [`Series::linspace`]. The number of points can also be given directly.
    Linspace from integer(n) {
        /// `n=`: how many points there are.
        n: integer = 100;
        /// `domain=`: the first and the last point, by default those of the domain of the
        /// polynomial.
        domain: array;
    }
}

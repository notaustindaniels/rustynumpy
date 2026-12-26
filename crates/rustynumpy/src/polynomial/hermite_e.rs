//! `np.polynomial.hermite_e`: series of Hermite polynomials, those of the theory of probability
//! (`numpy/polynomial/hermite_e.py`).
//!
//! These are orthogonal on the whole line, where `x` has the weight `exp(-x**2 / 2)`: the normal
//! distribution. The module [`hermite`](super::hermite) has those of the physicists.
//!
//! ```
//! # use rustynumpy as np;
//! use np::polynomial::hermite_e::{herme2poly, hermeval};
//! let c = [0, 0, 1]; // He2
//! assert_eq!(herme2poly(c)?, [-1, 0, 1]); // x**2 - 1
//! assert_eq!(hermeval([0, 1], c, ())?, [-1, 0]);
//! # Ok::<(), np::Error>(())
//! ```

use super::algorithms::{
    self, add, count, count_along, from_power, spread, sub, symmetric, to_power, with_zero,
};
use super::functions::{functions, imports::*};
use super::hermite::{gauss, scales};
use super::solving;
use rustynumpy_core as engine;

/// The basis of [`HermiteE`](super::HermiteE): the Hermite polynomials of the theory of
/// probability.
#[derive(Clone, Copy, Debug, Default)]
pub struct HermiteEBasis;

impl super::Basis for HermiteEBasis {}

impl Rules for HermiteEBasis {
    const CLASS: &'static str = "HermiteE";
    const LETTER: Option<&'static str> = Some("He");
    const HAS_REAL_ROOTS: bool = false;

    fn next(n: f64, x: &Array, previous: &Array, before: &Array) -> Array {
        previous * x - before * (n - 1.0)
    }

    fn descend<P: Point>(n: f64, x: &P, c: P, c0: P, c1: P) -> (P, P) {
        (c - c1.clone() * (n - 1.0), c0 + c1 * x.clone())
    }

    fn times_x(c: &Array) -> engine::Result<Array> {
        spread(c, c, &(c * count_along(c, 0.0, 1.0)?))
    }

    fn descend_series(
        n: f64,
        c: &Array,
        c0: &Array,
        c1: &Array,
        raised: &Array,
    ) -> engine::Result<(Array, Array)> {
        Ok((sub(c, &(c1 * (n - 1.0)))?, add(c0, raised)?))
    }

    fn derivative(c: Array) -> engine::Result<Array> {
        let c = c.get(1..)?;
        Ok(count_along(&c, 1.0, 1.0)? * c)
    }

    fn integral(c: &Array) -> engine::Result<Array> {
        with_zero(c, &(c / count_along(c, 1.0, 1.0)?))
    }

    fn companion(c: &Array) -> engine::Result<Array> {
        let n = c.size() - 1;
        let beside = crate::sqrt(count(n - 1, 1.0, 1.0, &crate::float64)?)?;
        let mut matrix = symmetric(&beside, &c.dtype())?;
        *matrix.slice_mut((.., -1))? -= scales(n, 1.0)? * c.get(..-1)? / c.get(-1)?;
        Ok(matrix)
    }
}

functions! {
    HermiteEBasis in "hermite_e", HermiteE, "a HermiteE series", "HermiteE polynomials";
    hermedomain hermezero hermeone;
    hermex: [i64; 2] = [0, 1];
    hermeline = [1.0, 2.0];
    hermeadd hermesub;
    hermemulx = [2, 7, 2, 3];
    hermemul = [13, 24, 26, 8, 3];
    hermediv hermepow, "it is 16";
    hermeval = 14;
    hermeval2d hermeval3d hermevalnd hermegrid2d hermegrid3d;
    hermevander = [[1, 2, 3], [1, 3, 8]];
    hermevander2d hermevander3d;
    hermeder = [2, 6];
    hermeint = [1, 1, 1, 1];
    hermefromroots = [0, 0, 1];
    hermecompanion = [[0.0, 0.667], [1.0, -0.667]];
    hermeroots hermefit hermefit_full;
    hermetrim;
}

/// `np.polynomial.hermite_e.poly2herme(pol)`: a sum of powers as a HermiteE series.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::hermite_e::poly2herme;
/// assert_eq!(poly2herme([-1, 0, 1])?, [0, 0, 1]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If it is empty, has more than one dimension, or does not consist of numbers.
#[track_caller]
pub fn poly2herme(pol: impl ArrayLike) -> Result<Array> {
    Ok(from_power::<HermiteEBasis>(&pol.asarray())?)
}

/// `np.polynomial.hermite_e.herme2poly(c)`: a HermiteE series as a sum of powers.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::hermite_e::herme2poly;
/// assert_eq!(herme2poly([0, 0, 1])?, [-1, 0, 1]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If it is empty, has more than one dimension, or does not consist of numbers.
#[track_caller]
pub fn herme2poly(c: impl ArrayLike) -> Result<Array> {
    Ok(to_power::<HermiteEBasis>(&c.asarray())?)
}

/// `np.polynomial.hermite_e.hermeweight(x)`: the function with which HermiteE polynomials are
/// orthogonal on the whole line: `exp(-x**2 / 2)`.
///
/// # Errors
/// If these are no numbers.
#[track_caller]
pub fn hermeweight(x: impl ArrayLike) -> Result<Array> {
    crate::exp(crate::multiply(-0.5, crate::power(x, 2)?)?)
}

/// `np.polynomial.hermite_e.hermegauss(deg)`: points and weights for the integral of a function
/// times `exp(-x**2 / 2)` on the whole line (Gauss-HermiteE quadrature). It is exact for
/// polynomials up to the degree `2 * deg - 1`.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::hermite_e::hermegauss;
/// let (x, w) = hermegauss(5)?;
/// let integral = (&w * &x * &x).sum(())?;
/// assert!(np::allclose(integral, (2.0 * np::pi).sqrt(), ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the number is not positive.
#[track_caller]
pub fn hermegauss(deg: impl Integer) -> Result<(Array, Array)> {
    Ok(gauss::<HermiteEBasis>(deg.to_isize(), 1.0)?)
}

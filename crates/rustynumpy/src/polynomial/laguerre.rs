//! `np.polynomial.laguerre`: series of Laguerre polynomials (`numpy/polynomial/laguerre.py`).
//!
//! These are orthogonal on the interval from 0 to infinity, where `x` has the weight `exp(-x)`.
//!
//! ```
//! # use rustynumpy as np;
//! use np::polynomial::laguerre::{lag2poly, lagval};
//! let c = [0, 0, 1]; // L2
//! assert_eq!(lag2poly(c)?, [1.0, -2.0, 0.5]); // (x**2 - 4 x + 2) / 2
//! assert_eq!(lagval([0, 1], c, ())?, [1.0, -0.5]);
//! # Ok::<(), np::Error>(())
//! ```

use super::algorithms::{self, add, add_to, count, from_power, spread, sub, symmetric, to_power};
use super::functions::{functions, imports::*};
use super::solving;
use rustynumpy_core as engine;

/// The basis of [`Laguerre`](super::Laguerre): the Laguerre polynomials.
#[derive(Clone, Copy, Debug, Default)]
pub struct LaguerreBasis;

impl super::Basis for LaguerreBasis {}

impl Rules for LaguerreBasis {
    const CLASS: &'static str = "Laguerre";
    const LETTER: Option<&'static str> = Some("L");
    const DOMAIN: [f64; 2] = [0.0, 1.0];
    const HAS_REAL_ROOTS: bool = true;

    fn line(off: ArrayView<'_>, scl: ArrayView<'_>) -> engine::Result<Array> {
        Ok(crate::stack([off + &scl, -scl], ())?)
    }

    fn first<P: Point>(x: P) -> P {
        -x + 1.0
    }

    fn next(n: f64, x: &Array, previous: &Array, before: &Array) -> Array {
        (previous * (2.0 * n - 1.0 - x) - before * (n - 1.0)) / n
    }

    fn descend<P: Point>(n: f64, x: &P, c: P, c0: P, c1: P) -> (P, P) {
        (
            c - c1.clone() * (n - 1.0) / n,
            c0 + c1 * (-x.clone() + (2.0 * n - 1.0)) / n,
        )
    }

    fn times_x(c: &Array) -> engine::Result<Array> {
        let k = count(c.size(), 0.0, 1.0, &c.dtype())?;
        let mut product = spread(c, &-(c * (&k + 1.0)), &-(c * &k))?;
        add_to(&mut product, 0..c.size(), &(c * (k * 2.0 + 1.0)))?;
        Ok(product)
    }

    fn times_first(c: &Array, raised: Array) -> engine::Result<Array> {
        sub(c, &raised)
    }

    fn descend_series(
        n: f64,
        c: &Array,
        c0: &Array,
        c1: &Array,
        raised: &Array,
    ) -> engine::Result<(Array, Array)> {
        let raised = sub(&((2.0 * n - 1.0) * c1), raised)?;
        Ok((sub(c, &(c1 * (n - 1.0) / n))?, add(c0, &(raised / n))?))
    }

    fn derivative(mut c: Array) -> engine::Result<Array> {
        for k in (2..c.shape()[0]).rev() {
            let upper = c.get(k)?.copy()?;
            add_to(&mut c, k - 1..k, &upper)?;
        }
        let c = c.get(1..)?;
        Ok(-c)
    }

    fn integral(c: &Array) -> engine::Result<Array> {
        let n = c.shape()[0];
        let mut integral = crate::concatenate((c.get(..1)?, -c), 0)?;
        add_to(&mut integral, 1..n, &c.get(1..)?)?;
        Ok(integral)
    }

    fn companion(c: &Array) -> engine::Result<Array> {
        let n = c.size() - 1;
        let beside = count(n - 1, -1.0, -1.0, &crate::float64)?;
        let mut matrix = symmetric(&beside, &c.dtype())?;
        let middle = count(n, 1.0, 2.0, &crate::float64)?;
        matrix.view_mut()?.into_diagonal(0)?.assign(middle)?;
        *matrix.slice_mut((.., -1))? += c.get(..-1)? / c.get(-1)? * n;
        Ok(matrix)
    }

    fn single_root(c0: ArrayView<'_>, c1: ArrayView<'_>) -> Array {
        1 + c0 / c1
    }
}

functions! {
    LaguerreBasis in "laguerre", Laguerre, "a Laguerre series", "Laguerre polynomials";
    lagdomain lagzero lagone;
    lagx: [i64; 2] = [1, -1];
    lagline = [3.0, -2.0];
    lagadd lagsub;
    lagmulx = [-1, -1, 11, -9];
    lagmul = [10, 4, 16, -12, 18];
    lagdiv lagpow, "it is 16";
    lagval = -4;
    lagval2d lagval3d lagvalnd laggrid2d laggrid3d;
    lagvander = [[1.0, -1.0, -1.0], [1.0, -2.0, -0.5]];
    lagvander2d lagvander3d;
    lagder = [-5, -3];
    lagint = [1, 1, 1, -3];
    lagfromroots = [1, -4, 2];
    lagcompanion = [[1.0, -0.333], [-1.0, 4.333]];
    lagroots lagfit lagfit_full;
    lagtrim;
}

/// `np.polynomial.laguerre.poly2lag(pol)`: a sum of powers as a Laguerre series.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::laguerre::poly2lag;
/// assert_eq!(poly2lag([1.0, -2.0, 0.5])?, [0, 0, 1]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If it is empty, has more than one dimension, or does not consist of numbers.
#[track_caller]
pub fn poly2lag(pol: impl ArrayLike) -> Result<Array> {
    Ok(from_power::<LaguerreBasis>(&pol.asarray())?)
}

/// `np.polynomial.laguerre.lag2poly(c)`: a Laguerre series as a sum of powers.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::laguerre::lag2poly;
/// assert_eq!(lag2poly([0, 0, 1])?, [1.0, -2.0, 0.5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If it is empty, has more than one dimension, or does not consist of numbers.
#[track_caller]
pub fn lag2poly(c: impl ArrayLike) -> Result<Array> {
    Ok(to_power::<LaguerreBasis>(&c.asarray())?)
}

/// `np.polynomial.laguerre.lagweight(x)`: the function with which Laguerre polynomials are
/// orthogonal between 0 and infinity: `exp(-x)`.
///
/// # Errors
/// If these are no numbers.
#[track_caller]
pub fn lagweight(x: impl ArrayLike) -> Result<Array> {
    crate::exp(crate::negative(x)?)
}

/// `np.polynomial.laguerre.laggauss(deg)`: points and weights for the integral of a function times
/// `exp(-x)` from 0 to infinity (Gauss-Laguerre quadrature). It is exact for polynomials up to the
/// degree `2 * deg - 1`.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::laguerre::laggauss;
/// let (x, w) = laggauss(5)?;
/// let integral = (&w * &x * &x).sum(())?;
/// assert!(np::allclose(integral, 2, ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the number is not positive.
#[track_caller]
pub fn laggauss(deg: impl Integer) -> Result<(Array, Array)> {
    let (x, weights) = solving::gauss::<LaguerreBasis>(deg.to_isize())?;
    let sum = weights.sum(())?;
    Ok((x, weights / sum))
}

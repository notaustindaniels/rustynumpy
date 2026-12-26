//! `np.polynomial.hermite`: series of Hermite polynomials, those of the physicists
//! (`numpy/polynomial/hermite.py`).
//!
//! These are orthogonal on the whole line, where `x` has the weight `exp(-x**2)`. The module
//! [`hermite_e`](super::hermite_e) has those of the theory of probability.
//!
//! ```
//! # use rustynumpy as np;
//! use np::polynomial::hermite::{herm2poly, hermval};
//! let c = [0, 0, 1]; // H2
//! assert_eq!(herm2poly(c)?, [-2, 0, 4]); // 4 x**2 - 2
//! assert_eq!(hermval([0, 1], c, ())?, [-2, 2]);
//! # Ok::<(), np::Error>(())
//! ```

use super::algorithms::{
    self, add, count, count_along, from_power, spread, sub, symmetric, to_power, with_zero,
};
use super::functions::{functions, imports::*};
use super::solving;
use crate::linalg::eigvalsh;
use rustynumpy_core as engine;
use std::f64::consts::PI;

/// The basis of [`Hermite`](super::Hermite): the Hermite polynomials of the physicists.
#[derive(Clone, Copy, Debug, Default)]
pub struct HermiteBasis;

impl super::Basis for HermiteBasis {}

impl Rules for HermiteBasis {
    const CLASS: &'static str = "Hermite";
    const LETTER: Option<&'static str> = Some("H");
    const HAS_REAL_ROOTS: bool = true;

    fn line(off: ArrayView<'_>, scl: ArrayView<'_>) -> engine::Result<Array> {
        Ok(crate::stack([off.into_owned(), scl / 2], ())?)
    }

    fn first<P: Point>(x: P) -> P {
        x * 2.0
    }

    fn factor<P: Point>(x: P) -> P {
        x * 2.0
    }

    fn next(n: f64, x2: &Array, previous: &Array, before: &Array) -> Array {
        previous * x2 - before * (2.0 * (n - 1.0))
    }

    fn descend<P: Point>(n: f64, x2: &P, c: P, c0: P, c1: P) -> (P, P) {
        (c - c1.clone() * (2.0 * (n - 1.0)), c0 + c1 * x2.clone())
    }

    fn times_x(c: &Array) -> engine::Result<Array> {
        spread(c, &(c / 2.0), &(c * count_along(c, 0.0, 1.0)?))
    }

    fn times_first(_: &Array, raised: Array) -> engine::Result<Array> {
        Ok(raised * 2.0)
    }

    fn descend_series(
        n: f64,
        c: &Array,
        c0: &Array,
        c1: &Array,
        raised: &Array,
    ) -> engine::Result<(Array, Array)> {
        Ok((
            sub(c, &(c1 * (2.0 * (n - 1.0))))?,
            add(c0, &(raised * 2.0))?,
        ))
    }

    fn derivative(c: Array) -> engine::Result<Array> {
        let c = c.get(1..)?;
        Ok(count_along(&c, 2.0, 2.0)? * c)
    }

    fn integral(c: &Array) -> engine::Result<Array> {
        with_zero(c, &(c / count_along(c, 2.0, 2.0)?))
    }

    fn companion(c: &Array) -> engine::Result<Array> {
        let n = c.size() - 1;
        let beside = crate::sqrt(count(n - 1, 0.5, 0.5, &crate::float64)?)?;
        let mut matrix = symmetric(&beside, &c.dtype())?;
        *matrix.slice_mut((.., -1))? -= scales(n, 2.0)? * c.get(..-1)? / (2.0 * c.get(-1)?);
        Ok(matrix)
    }

    fn single_root(c0: ArrayView<'_>, c1: ArrayView<'_>) -> Array {
        -0.5 * c0 / c1
    }
}

/// What makes the companion matrix of a Hermite series symmetric, except for its last column:
/// the products of `1 / sqrt(factor * k)` for `k` from `i + 1` to `n - 1`.
pub(super) fn scales(n: usize, factor: f64) -> engine::Result<Array> {
    let numbers = count(n - 1, (n - 1) as f64, -1.0, &crate::float64)?;
    let steps = crate::concatenate(([1.0], 1.0 / crate::sqrt(factor * numbers)?), 0)?;
    Ok(crate::flip(crate::cumprod(steps, ())?, ())?.into_owned())
}

functions! {
    HermiteBasis in "hermite", Hermite, "a Hermite series", "Hermite polynomials";
    hermdomain hermzero hermone;
    hermx: [f64; 2] = [0.0, 0.5];
    hermline = [1.0, 1.0];
    hermadd hermsub;
    hermmulx = [2.0, 6.5, 1.0, 1.5];
    hermmul = [35, 40, 38, 8, 3];
    hermdiv hermpow, "it is 16";
    hermval = 51;
    hermval2d hermval3d hermvalnd hermgrid2d hermgrid3d;
    hermvander = [[1, 4, 14], [1, 6, 34]];
    hermvander2d hermvander3d;
    hermder = [4, 12];
    hermint = [1.0, 0.5, 0.5, 0.5];
    hermfromroots = [-0.5, 0.0, 0.25];
    hermcompanion = [[0.0, 0.589], [0.707, -0.333]];
    hermroots hermfit hermfit_full;
    hermtrim;
}

/// `np.polynomial.hermite.poly2herm(pol)`: a sum of powers as a Hermite series.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::hermite::poly2herm;
/// assert_eq!(poly2herm([-2, 0, 4])?, [0, 0, 1]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If it is empty, has more than one dimension, or does not consist of numbers.
#[track_caller]
pub fn poly2herm(pol: impl ArrayLike) -> Result<Array> {
    Ok(from_power::<HermiteBasis>(&pol.asarray())?)
}

/// `np.polynomial.hermite.herm2poly(c)`: a Hermite series as a sum of powers.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::hermite::herm2poly;
/// assert_eq!(herm2poly([0, 0, 1])?, [-2, 0, 4]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If it is empty, has more than one dimension, or does not consist of numbers.
#[track_caller]
pub fn herm2poly(c: impl ArrayLike) -> Result<Array> {
    Ok(to_power::<HermiteBasis>(&c.asarray())?)
}

/// `np.polynomial.hermite.hermweight(x)`: the function with which Hermite polynomials are
/// orthogonal on the whole line: `exp(-x**2)`.
///
/// # Errors
/// If these are no numbers.
#[track_caller]
pub fn hermweight(x: impl ArrayLike) -> Result<Array> {
    crate::exp(crate::negative(crate::power(x, 2)?)?)
}

/// `np.polynomial.hermite.hermgauss(deg)`: points and weights for the integral of a function times
/// `exp(-x**2)` on the whole line (Gauss-Hermite quadrature). It is exact for polynomials up to the
/// degree `2 * deg - 1`.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::hermite::hermgauss;
/// let (x, w) = hermgauss(5)?;
/// let integral = (&w * &x * &x).sum(())?;
/// assert!(np::allclose(integral, np::pi.sqrt() / 2.0, ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the number is not positive.
#[track_caller]
pub fn hermgauss(deg: impl Integer) -> Result<(Array, Array)> {
    Ok(gauss::<HermiteBasis>(deg.to_isize(), 2.0)?)
}

/// The value of a Hermite polynomial divided by the root of its norm. `factor` is 2 for those of
/// the physicists and 1 for the other ones.
fn normed(x: &Array, n: usize, factor: f64) -> engine::Result<Array> {
    let norm = (2.0 / factor * PI).sqrt().sqrt();
    if n == 0 {
        return Ok(crate::full(x.shape(), 1.0 / norm, ())?);
    }
    let (mut c0, mut c1) = (crate::array(0.0), crate::array(1.0 / norm));
    for k in (2..=n).rev() {
        let k = k as f64;
        let next = c0 + &c1 * x * (factor / k).sqrt();
        c0 = -c1 * ((k - 1.0) / k).sqrt();
        c1 = next;
    }
    Ok(c0 + c1 * x * factor.sqrt())
}

/// The points and weights of a Gauss-Hermite quadrature, like
/// [`gauss`](super::solving::gauss). But the polynomials are normed, since their values are too
/// large otherwise.
pub(super) fn gauss<B: Rules>(degree: isize, factor: f64) -> engine::Result<(Array, Array)> {
    let degree = algorithms::positive(degree)?;
    let mut c = crate::zeros(degree + 1, ())?;
    c.set(degree, 1)?;
    let mut x = eigvalsh(algorithms::companion::<B>(&c)?, ())?;
    let slope = normed(&x, degree - 1, factor)? * (factor * degree as f64).sqrt();
    x -= normed(&x, degree, factor)? / slope;
    let before = solving::scaled(normed(&x, degree - 1, factor)?)?;
    let weights = 1.0 / (&before * &before);
    solving::symmetric_rule(&x, &weights, (2.0 / factor * PI).sqrt())
}

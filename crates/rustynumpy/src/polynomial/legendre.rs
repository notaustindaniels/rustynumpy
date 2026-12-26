//! `np.polynomial.legendre`: series of Legendre polynomials (`numpy/polynomial/legendre.py`).
//!
//! These are orthogonal on the interval from -1 to 1, where all of them count the same.
//!
//! ```
//! # use rustynumpy as np;
//! use np::polynomial::legendre::{leg2poly, legval};
//! let c = [0, 0, 1]; // P2
//! assert_eq!(leg2poly(c)?, [-0.5, 0.0, 1.5]); // (3 x**2 - 1) / 2
//! assert_eq!(legval([0, 1], c, ())?, [-0.5, 1.0]);
//! # Ok::<(), np::Error>(())
//! ```

use super::algorithms::{
    self, add, add_to, count, count_along, from_power, spread, sub, symmetric, to_power, with_zero,
};
use super::functions::{functions, imports::*};
use super::solving;
use rustynumpy_core as engine;

/// The basis of [`Legendre`](super::Legendre): the Legendre polynomials.
#[derive(Clone, Copy, Debug, Default)]
pub struct LegendreBasis;

impl super::Basis for LegendreBasis {}

impl Rules for LegendreBasis {
    const CLASS: &'static str = "Legendre";
    const LETTER: Option<&'static str> = Some("P");
    const HAS_REAL_ROOTS: bool = false;

    fn next(n: f64, x: &Array, previous: &Array, before: &Array) -> Array {
        (previous * x * (2.0 * n - 1.0) - before * (n - 1.0)) / n
    }

    fn descend<P: Point>(n: f64, x: &P, c: P, c0: P, c1: P) -> (P, P) {
        (
            c - c1.clone() * ((n - 1.0) / n),
            c0 + c1 * x.clone() * ((2.0 * n - 1.0) / n),
        )
    }

    fn times_x(c: &Array) -> engine::Result<Array> {
        let k = count(c.size(), 0.0, 1.0, &c.dtype())?;
        let sum = &k * 2.0 + 1.0;
        spread(c, &(c * (&k + 1.0) / &sum), &(c * &k / &sum))
    }

    fn descend_series(
        n: f64,
        c: &Array,
        c0: &Array,
        c1: &Array,
        raised: &Array,
    ) -> engine::Result<(Array, Array)> {
        Ok((
            sub(c, &(c1 * (n - 1.0) / n))?,
            add(c0, &(raised * (2.0 * n - 1.0) / n))?,
        ))
    }

    fn derivative(mut c: Array) -> engine::Result<Array> {
        for k in (3..c.shape()[0]).rev() {
            let upper = c.get(k)?.copy()?;
            add_to(&mut c, k - 2..k - 1, &upper)?;
        }
        let c = c.get(1..)?;
        Ok(count_along(&c, 1.0, 2.0)? * c)
    }

    fn integral(c: &Array) -> engine::Result<Array> {
        let parts = c / count_along(c, 1.0, 2.0)?;
        let mut integral = with_zero(c, &parts)?;
        add_to(&mut integral, 1..c.shape()[0] - 1, &-parts.get(2..)?)?;
        Ok(integral)
    }

    fn companion(c: &Array) -> engine::Result<Array> {
        let n = c.size() - 1;
        let scale = 1.0 / crate::sqrt(count(n, 1.0, 2.0, &crate::float64)?)?;
        let k = count(n - 1, 1.0, 1.0, &crate::float64)?;
        let beside = k * scale.get(..-1)? * scale.get(1..)?;
        let mut matrix = symmetric(&beside, &c.dtype())?;
        let factor = n as f64 / (2 * n - 1) as f64;
        *matrix.slice_mut((.., -1))? -=
            c.get(..-1)? / c.get(-1)? * (&scale / scale.get(-1)?) * factor;
        Ok(matrix)
    }
}

functions! {
    LegendreBasis in "legendre", Legendre, "a Legendre series", "Legendre polynomials";
    legdomain legzero legone;
    legx: [i64; 2] = [0, 1];
    legline = [1.0, 2.0];
    legadd legsub;
    legmulx = [0.667, 2.2, 1.333, 1.8];
    legmul = [4.933, 11.2, 13.524, 4.8, 1.543];
    legdiv legpow, "it is 16";
    legval = 21.5;
    legval2d legval3d legvalnd leggrid2d leggrid3d;
    legvander = [[1.0, 2.0, 5.5], [1.0, 3.0, 13.0]];
    legvander2d legvander3d;
    legder = [2, 9];
    legint = [0.333, 0.4, 0.667, 0.6];
    legfromroots = [-0.667, 0.0, 0.667];
    legcompanion = [[0.0, 0.192], [0.577, -0.444]];
    legroots legfit legfit_full;
    legtrim;
}

/// `np.polynomial.legendre.poly2leg(pol)`: a sum of powers as a Legendre series.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::legendre::poly2leg;
/// assert_eq!(poly2leg([-0.5, 0.0, 1.5])?, [0, 0, 1]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If it is empty, has more than one dimension, or does not consist of numbers.
#[track_caller]
pub fn poly2leg(pol: impl ArrayLike) -> Result<Array> {
    Ok(from_power::<LegendreBasis>(&pol.asarray())?)
}

/// `np.polynomial.legendre.leg2poly(c)`: a Legendre series as a sum of powers.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::legendre::leg2poly;
/// assert_eq!(leg2poly([0, 0, 1])?, [-0.5, 0.0, 1.5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If it is empty, has more than one dimension, or does not consist of numbers.
#[track_caller]
pub fn leg2poly(c: impl ArrayLike) -> Result<Array> {
    Ok(to_power::<LegendreBasis>(&c.asarray())?)
}

/// `np.polynomial.legendre.legweight(x)`: the function with which Legendre polynomials are
/// orthogonal, which is 1 everywhere.
///
/// # Errors
/// If these are no numbers.
#[track_caller]
pub fn legweight(x: impl ArrayLike) -> Result<Array> {
    crate::add(crate::multiply(x, 0.0)?, 1.0)
}

/// `np.polynomial.legendre.leggauss(deg)`: points and weights for the integral of a function from
/// -1 to 1 (Gauss-Legendre quadrature). It is exact for polynomials up to the degree `2 * deg - 1`.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::legendre::leggauss;
/// let (x, w) = leggauss(5)?;
/// let integral = (&w * &x * &x).sum(())?;
/// assert!(np::allclose(integral, 2.0 / 3.0, ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the number is not positive.
#[track_caller]
pub fn leggauss(deg: impl Integer) -> Result<(Array, Array)> {
    let (x, weights) = solving::gauss::<LegendreBasis>(deg.to_isize())?;
    Ok(solving::symmetric_rule(&x, &weights, 2.0)?)
}

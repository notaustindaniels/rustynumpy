//! `np.polynomial.polynomial`: sums of powers, with the lowest power first
//! (`numpy/polynomial/polynomial.py`).
//!
//! ```
//! # use rustynumpy as np;
//! use np::polynomial::polynomial::{polyint, polyval};
//! let c = [1, 2, 3]; // 1 + 2 x + 3 x**2
//! assert_eq!(polyval(2, c, ())?, 17);
//! assert_eq!(polyint(c, ())?, [0, 1, 1, 1]); // x + x**2 + x**3
//! # Ok::<(), np::Error>(())
//! ```
//!
//! The functions with the same names in the main module, like [`np::polyval`](crate::polyval),
//! begin with the highest power.

use super::algorithms::{self, add, count_along, repeated, with_zero};
use super::functions::{functions, imports::*};
use super::solving;
use crate::Kind;
use rustynumpy_core as engine;
use rustynumpy_core::Error;

/// The basis of [`Polynomial`](super::Polynomial): the powers of `x`.
#[derive(Clone, Copy, Debug, Default)]
pub struct PowerBasis;

impl super::Basis for PowerBasis {}

impl Rules for PowerBasis {
    const CLASS: &'static str = "Polynomial";
    const LETTER: Option<&'static str> = None;
    const MAXPOWER: Option<isize> = None;
    const HAS_REVERSED_COMPANION: bool = false;
    const HAS_REAL_ROOTS: bool = true;

    fn next(_: f64, x: &Array, previous: &Array, _: &Array) -> Array {
        previous * x
    }

    fn descend<P: Point>(_: f64, x: &P, c: P, c0: P, c1: P) -> (P, P) {
        (c, c0 + c1 * x.clone())
    }

    /// The scheme of Horner, which begins with the last coefficient plus `0 * x`.
    fn evaluate<P: Point>(x: P, c: &[P]) -> P {
        let [rest @ .., last] = c else {
            unreachable!("there is at least one coefficient");
        };
        let value = last.clone() + x.clone() * 0.0;
        let coefficients = rest.iter().rev();
        coefficients.fold(value, |value, c| c.clone() + value * x.clone())
    }

    fn times_x(c: &Array) -> engine::Result<Array> {
        with_zero(c, c)
    }

    fn descend_series(
        _: f64,
        c: &Array,
        c0: &Array,
        _: &Array,
        raised: &Array,
    ) -> engine::Result<(Array, Array)> {
        Ok((c.clone(), add(c0, raised)?))
    }

    fn multiply(c1: Array, c2: Array) -> engine::Result<Array> {
        Ok(crate::convolve(c1, c2, ())?)
    }

    fn power(c: &Array, exponent: isize) -> engine::Result<Array> {
        repeated(c, exponent, |a, b| Ok(crate::convolve(a, b, ())?))
    }

    fn divide(mut c1: Array, c2: Array) -> engine::Result<(Array, Array)> {
        let len = c2.size() - 1;
        let last = c2.get(-1)?;
        let divisor = c2.get(..-1)? / &last;
        for k in (0..c1.size() - len).rev() {
            let product = &divisor * c1.get(k + len)?;
            *c1.slice_mut(k..k + len)? -= product;
        }
        Ok((c1.get(len..)? / last, c1.get(..len)?.into_owned()))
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
        let mut matrix = crate::zeros((n, n), c.dtype())?;
        matrix.view_mut()?.into_diagonal(-1)?.fill(1)?;
        *matrix.slice_mut((.., -1))? -= c.get(..-1)? / c.get(-1)?;
        Ok(matrix)
    }
}

functions! {
    PowerBasis in "polynomial", Polynomial, "a sum of powers", "powers";
    polydomain polyzero polyone;
    polyx: [i64; 2] = [0, 1];
    polyline = [1.0, 2.0];
    polyadd polysub;
    polymulx = [0, 1, 2, 3];
    polymul = [3, 8, 14, 8, 3];
    polydiv polypow, "there is no limit";
    polyval = 17;
    polyval2d polyval3d polyvalnd polygrid2d polygrid3d;
    polyvander = [[1, 2, 4], [1, 3, 9]];
    polyvander2d polyvander3d;
    polyder = [2, 6];
    polyint = [0, 1, 1, 1];
    polyfromroots = [-1, 0, 1];
    polycompanion = [[0.0, -0.333], [1.0, -0.667]];
    polyroots polyfit polyfit_full;
    polytrim;
}

/// `np.polynomial.polynomial.polyvalfromroots(x, r, tensor)`: the product of `x - root` for all
/// roots, at some points.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::polynomial::polyvalfromroots;
/// assert_eq!(polyvalfromroots([0, 1, 5], [1, 2], ())?, [2, 0, 12]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The roots of several polynomials can be the columns of `r`. What `tensor` does then is described
/// for [`polyval`].
///
/// # Errors
/// If these are no numbers, or their shapes do not fit together.
#[track_caller]
pub fn polyvalfromroots(
    x: impl ArrayLike,
    r: impl ArrayLike,
    tensor: impl Into<Val>,
) -> Result<Array> {
    let mut r = crate::atleast_1d(r.asarray());
    if r.dtype().kind().is_integer() || r.dtype().kind() == Kind::Bool {
        r = r.astype(crate::float64)?.into();
    }
    let ndim = x.asarray().ndim();
    if tensor.into().tensor {
        let mut shape = r.shape().to_vec();
        shape.resize(r.ndim() + ndim, 1);
        r = r.reshape(shape)?;
    } else if ndim > 0 && ndim >= r.ndim() {
        return Err(Error::value("x.ndim must be < r.ndim when tensor == False"))?;
    }
    crate::prod(crate::subtract(x, r)?, 0)
}

//! Power series: `numpy/polynomial/polynomial.py`.
//!
//! This module is the model for other bases, see [`basis`](crate::basis).
//!
//! ```
//! use rustynumpy_polynomial::polynomial::{Polynomial, polymul, polyval};
//! let c = polymul([1, 1], [1, 2])?; // (1 + x) (1 + 2x)
//! assert_eq!(c.to_vec::<f64>()?, [1.0, 3.0, 2.0]);
//! assert_eq!(polyval(2.0, &c)?.item::<f64>()?, 15.0);
//! assert_eq!(Polynomial::new(&c)?.roots()?.to_vec::<f64>()?, [-1.0, -0.5]);
//! # Ok::<(), rustynumpy_core::Error>(())
//! ```

use rustynumpy_core::create::IntoArray;
use rustynumpy_core::linear::products::convolve;
use rustynumpy_core::{NdArray, Operand, Result, bail, s, ufuncs, umath};

use crate::basis::Basis;
use crate::generic::{self, Division, RootsPlan, begin_division, diagonal_from, row, set_row};
use crate::num::Num;
use crate::number;
use crate::polyutils::{trimseq, two_series};
use crate::series::Series;

/// Power series, a class with operators, domain and window: `numpy.polynomial.Polynomial`.
pub type Polynomial = Series<PolynomialBasis>;

/// The powers of x.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolynomialBasis {}

impl Basis for PolynomialBasis {
    const CLASS_NAME: &'static str = "Polynomial";
    const MODULE: &'static str = "polynomial";
    const BASIS_NAME: Option<&'static str> = None;
    const DOMAIN: [f64; 2] = [-1.0, 1.0];
    const POW_LIMIT: Option<i64> = None;
    const ROOTS: RootsPlan = RootsPlan { reversed: false, real: true };

    fn line(off: &Operand, scl: &Operand) -> Result<NdArray> {
        generic::line(off, scl)
    }

    fn mulx_series(c: &NdArray) -> Result<NdArray> {
        let product = NdArray::zeros(c.size() + 1, c.dtype())?;
        set_row(&product, 0, number::multiply(&row(c, 0)?, &0.into())?)?;
        product.i(1..)?.assign(c)?;
        Ok(product)
    }

    fn mul(c1: impl IntoArray, c2: impl IntoArray) -> Result<NdArray> {
        let (c1, c2) = two_series(c1, c2)?;
        trimseq(convolve(c1, c2)?)
    }

    fn div(c1: impl IntoArray, c2: impl IntoArray) -> Result<(NdArray, NdArray)> {
        let (c1, c2) = match begin_division(c1, c2)? {
            Division::Done(quotient, remainder) => return Ok((quotient, remainder)),
            Division::Open(c1, c2) => (c1, c2),
        };
        let steps = c1.size() - c2.size();
        let scale = row(&c2, -1)?;
        let c2 = umath::true_divide(c2.i(..-1)?, &scale)?;
        for i in (0..=steps).rev() {
            let last = i + c2.size();
            let part = c1.i(i..last)?;
            let product = umath::multiply(&c2, row(&c1, last as isize)?)?;
            ufuncs::SUBTRACT.call_into([(&part).into(), product.into()], &part)?;
        }
        let quotient = umath::true_divide(c1.i(c2.size()..)?, scale)?;
        Ok((quotient, trimseq(c1.i(..c2.size())?)?))
    }

    fn pow(c: impl IntoArray, pow: impl Into<Operand>, maxpower: Option<i64>) -> Result<NdArray> {
        generic::pow(|a, b| convolve(a, b), c, pow, maxpower)
    }

    fn eval<K: Basis>(x: &Num<K>, c: &[Num<K>]) -> Result<Num<K>> {
        let (last, lower) = c.split_last().expect("there is a coefficient");
        // Horner's scheme. The zero gives the first value the shape and dtype of the points.
        let mut value = last.add(&x.mul(0)?)?;
        for c in lower.iter().rev() {
            value = c.add(&value.mul(x)?)?;
        }
        Ok(value)
    }

    fn der_step(c: &NdArray) -> Result<NdArray> {
        let mut shape = c.shape().to_vec();
        shape[0] -= 1;
        let der = NdArray::zeros(shape, c.dtype())?;
        for j in (1..c.shape()[0] as isize).rev() {
            set_row(&der, j - 1, number::multiply(&j.into(), &row(c, j)?)?)?;
        }
        Ok(der)
    }

    fn int_step(c: &NdArray) -> Result<NdArray> {
        let mut shape = c.shape().to_vec();
        shape[0] += 1;
        let int = NdArray::zeros(shape, c.dtype())?;
        set_row(&int, 0, number::multiply(&row(c, 0)?, &0.into())?)?;
        set_row(&int, 1, row(c, 0)?)?;
        for j in 1..c.shape()[0] as isize {
            set_row(&int, j + 1, number::divide(&row(c, j)?, &(j + 1).into())?)?;
        }
        Ok(int)
    }

    fn vander_fill(v: &NdArray, x: &NdArray, deg: usize) -> Result<()> {
        v.i(1)?.assign(x)?;
        for i in 2..=deg {
            ufuncs::MULTIPLY.call_into([v.i(i - 1)?.into(), x.into()], &v.i(i)?)?;
        }
        Ok(())
    }

    fn companion_matrix(c: &NdArray, n: usize) -> Result<NdArray> {
        let mat = NdArray::zeros([n, n], c.dtype())?;
        diagonal_from(&mat, n)?.set_i(.., 1)?;
        let last = mat.i(s![.., -1])?;
        ufuncs::SUBTRACT.call_into([(&last).into(), generic::monic(c)?.into()], &last)?;
        Ok(mat)
    }
}

crate::basis_functions! {
    basis: PolynomialBasis;
    series: "a power series";
    constants: POLYDOMAIN, POLYZERO, POLYONE, POLYX = [0, 1];
    arithmetic: polyline, polyfromroots, polyadd, polysub, polymulx, polymul, polydiv, polypow,
        polypow_with, polytrim, polytrim_with;
    values: polyval, polyval_with, polyval2d, polyval3d, polyvalnd, polygrid2d, polygrid3d;
    calculus: polyder, polyder_with, polyint, polyint_with;
    fits: polyvander, polyvander2d, polyvander3d, polyfit, polyfit_with, polycompanion, polyroots;
}

/// The values at the points `x` of the polynomials with the roots `r` and highest coefficient 1.
///
/// If `r` has several axes, there is one polynomial for each index of the axes after the first,
/// and the result has these axes, followed by those of `x`.
///
/// ```
/// use rustynumpy_polynomial::polynomial::polyvalfromroots;
/// assert_eq!(polyvalfromroots(4.0, [1.0, 2.0])?.item::<f64>()?, 6.0);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn polyvalfromroots(x: impl Into<Operand>, r: impl IntoArray) -> Result<NdArray> {
    polyvalfromroots_with(x, r, &ValOpts::default())
}

/// Like [`polyvalfromroots`], with options.
pub fn polyvalfromroots_with(
    x: impl Into<Operand>,
    r: impl IntoArray,
    opts: &ValOpts,
) -> Result<NdArray> {
    let x = x.into();
    let mut r = generic::inexact(r, false)?;
    let ndim = x.shape().len();
    if opts.tensor {
        let mut shape = r.shape().to_vec();
        shape.resize(r.ndim() + ndim, 1);
        r = r.reshape(shape)?;
    } else if ndim > 0 && ndim >= r.ndim() {
        bail!(Value, "x.ndim must be < r.ndim when tensor == False");
    }
    umath::subtract(x, r)?.prod(0)
}

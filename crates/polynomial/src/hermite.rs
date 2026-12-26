//! Hermite series, "physicists'" kind: `numpy/polynomial/hermite.py`.
//!
//! ```
//! use rustynumpy_polynomial::hermite::{Hermite, herm2poly, hermval};
//! assert_eq!(herm2poly([0, 0, 1])?.to_vec::<f64>()?, [-2.0, 0.0, 4.0]);
//! assert_eq!(hermval(1.0, [1, 2, 3])?.item::<f64>()?, 11.0);
//! assert_eq!(Hermite::new([0, 1])?.call(0.5)?.item::<f64>()?, 1.0);
//! # Ok::<(), rustynumpy_core::Error>(())
//! ```

use std::f64::consts::PI;

use rustynumpy_core::create::{IntoArray, array};
use rustynumpy_core::{NdArray, Operand, Result, umath};

use crate::basis::Basis;
use crate::generic::{RootsPlan, add_to_row, diagonal_from, row, set_row};
use crate::num::Num;
use crate::number::{divide, equals, multiply, negative};
use crate::polynomial::{polyadd, polymulx, polysub};
use crate::polyutils::one_series;
use crate::recurrence::{self, like_rows, subtract_from_last};
use crate::series::Series;

/// Hermite series, a class with operators, domain and window: `numpy.polynomial.Hermite`.
pub type Hermite = Series<HermiteBasis>;

/// The Hermite polynomials H, which are orthogonal with the weight `exp(-x**2)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HermiteBasis {}

impl Basis for HermiteBasis {
    const CLASS_NAME: &'static str = "Hermite";
    const MODULE: &'static str = "hermite";
    const BASIS_NAME: Option<&'static str> = Some("H");
    const DOMAIN: [f64; 2] = [-1.0, 1.0];
    const ROOTS: RootsPlan = RootsPlan { reversed: true, real: true };

    fn line(off: &Operand, scl: &Operand) -> Result<NdArray> {
        if equals(scl, 0)? {
            return array([off.clone()]);
        }
        array([off.clone(), divide(scl, &2.into())?])
    }

    fn mulx_series(c: &NdArray) -> Result<NdArray> {
        let product = NdArray::zeros(c.size() + 1, c.dtype())?;
        let first = row(c, 0)?;
        set_row(&product, 0, multiply(&first, &0.into())?)?;
        set_row(&product, 1, divide(&first, &2.into())?)?;
        for i in 1..c.size() as isize {
            let c = row(c, i)?;
            set_row(&product, i + 1, divide(&c, &2.into())?)?;
            add_to_row(&product, i - 1, &multiply(&c, &i.into())?)?;
        }
        Ok(product)
    }

    fn mul(c1: impl IntoArray, c2: impl IntoArray) -> Result<NdArray> {
        let step = |c: &NdArray, c0: &NdArray, c1: &NdArray, nd: i64| {
            let next = Self::sub(c, umath::multiply(c1, 2 * (nd - 1))?)?;
            Ok((next, Self::add(c0, umath::multiply(Self::mulx(c1)?, 2)?)?))
        };
        let last = |c0: &_, c1: &_| Self::add(c0, umath::multiply(Self::mulx(c1)?, 2)?);
        recurrence::mul(c1, c2, step, last)
    }

    fn eval<K: Basis>(x: &Num<K>, c: &[Num<K>]) -> Result<Num<K>> {
        let x2 = x.mul(2)?;
        let (c0, c1) = recurrence::eval(c, |c, c0, c1, nd| {
            Ok((c.sub(c1.mul(2 * (nd - 1))?)?, c0.add(c1.mul(&x2)?)?))
        })?;
        c0.add(c1.mul(&x2)?)
    }

    fn der_step(c: &NdArray) -> Result<NdArray> {
        let der = like_rows(c, -1)?;
        for j in (1..c.shape()[0] as isize).rev() {
            set_row(&der, j - 1, multiply(&(2 * j).into(), &row(c, j)?)?)?;
        }
        Ok(der)
    }

    fn int_step(c: &NdArray) -> Result<NdArray> {
        let int = like_rows(c, 1)?;
        set_row(&int, 0, multiply(&row(c, 0)?, &0.into())?)?;
        for j in 0..c.shape()[0] as isize {
            set_row(&int, j + 1, divide(&row(c, j)?, &(2 * (j + 1)).into())?)?;
        }
        Ok(int)
    }

    fn vander_fill(v: &NdArray, x: &NdArray, deg: usize) -> Result<()> {
        let x2 = umath::multiply(x, 2)?;
        v.i(1)?.assign(&x2)?;
        for i in 2..=deg {
            let upper = umath::multiply(v.i(i - 1)?, &x2)?;
            v.set_i(i, umath::subtract(upper, umath::multiply(v.i(i - 2)?, 2 * (i - 1))?)?)?;
        }
        Ok(())
    }

    fn linear_root(c0: &Operand, c1: &Operand) -> Result<Operand> {
        divide(&multiply(&(-0.5).into(), c0)?, c1)
    }

    fn companion_matrix(c: &NdArray, n: usize) -> Result<NdArray> {
        let mat = NdArray::zeros([n, n], c.dtype())?;
        let beside: Vec<f64> = (1..n).map(|i| (0.5 * i as f64).sqrt()).collect();
        let beside = NdArray::from_vec(beside);
        diagonal_from(&mat, 1)?.assign(&beside)?;
        diagonal_from(&mat, n)?.assign(&beside)?;
        let last = umath::multiply(companion_scale(n, 2.0), c.i(..-1)?)?;
        let highest = multiply(&2.0.into(), &row(c, -1)?)?;
        subtract_from_last(&mat, umath::true_divide(last, highest)?)?;
        Ok(mat)
    }
}

/// The scale that makes the companion matrix of a single Hermite polynomial symmetric. `factor` is
/// 2 for the basis H and 1 for He.
pub(crate) fn companion_scale(n: usize, factor: f64) -> NdArray {
    let mut scl = vec![1.0; n];
    for i in (0..n - 1).rev() {
        scl[i] = scl[i + 1] * (1.0 / (factor * (i + 1) as f64).sqrt());
    }
    NdArray::from_vec(scl)
}

crate::basis_functions! {
    basis: HermiteBasis;
    series: "a Hermite series";
    constants: HERMDOMAIN, HERMZERO, HERMONE, HERMX: f64 = [0.0, 0.5];
    arithmetic: hermline, hermfromroots, hermadd, hermsub, hermmulx, hermmul, hermdiv, hermpow,
        hermpow_with, hermtrim, hermtrim_with;
    values: hermval, hermval_with, hermval2d, hermval3d, hermvalnd, hermgrid2d, hermgrid3d;
    calculus: hermder, hermder_with, hermint, hermint_with;
    fits: hermvander, hermvander2d, hermvander3d, hermfit, hermfit_with, hermcompanion, hermroots;
}

/// The coefficients of a power series as those of a Hermite series.
///
/// ```
/// use rustynumpy_polynomial::hermite::poly2herm;
/// assert_eq!(poly2herm([-2, 0, 4])?.to_vec::<f64>()?, [0.0, 0.0, 1.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn poly2herm(pol: impl IntoArray) -> Result<NdArray> {
    recurrence::from_powers::<HermiteBasis>(pol)
}

/// The coefficients of a Hermite series as those of a power series.
pub fn herm2poly(c: impl IntoArray) -> Result<NdArray> {
    let c = one_series(c)?;
    if c.size() == 1 {
        return Ok(c);
    }
    if c.size() == 2 {
        set_row(&c, 1, multiply(&row(&c, 1)?, &2.into())?)?;
        return Ok(c);
    }
    let times_2x = |c: Operand| umath::multiply(polymulx(c)?, 2);
    let (c0, c1) = recurrence::to_powers(&c, |c, c0, c1, i| {
        let next = polysub(c.clone(), multiply(c1, &(2 * (i - 1)).into())?)?;
        Ok((next, polyadd(c0.clone(), times_2x(c1.clone())?)?))
    })?;
    polyadd(c0, times_2x(c1)?)
}

/// Points and weights of Gauss-Hermite quadrature: the sum of `w * f(x)` is the integral of
/// `exp(-x**2) * f(x)` over all numbers, exact up to rounding for polynomials up to the degree
/// `2 * deg - 1`.
pub fn hermgauss(deg: impl Into<Operand>) -> Result<(NdArray, NdArray)> {
    recurrence::hermite_gauss::<HermiteBasis>(&deg.into(), PI.sqrt(), 2.0)
}

/// The weight function `exp(-x**2)` of the Hermite polynomials.
pub fn hermweight(x: impl Into<Operand>) -> Result<NdArray> {
    umath::exp(negative(&recurrence::square(&x.into())?)?)
}

//! Hermite series, "probabilists'" kind: `numpy/polynomial/hermite_e.py`.
//!
//! ```
//! use rustynumpy_polynomial::hermite_e::{HermiteE, herme2poly, hermeval};
//! assert_eq!(herme2poly([0, 0, 1])?.to_vec::<f64>()?, [-1.0, 0.0, 1.0]);
//! assert_eq!(hermeval(1.0, [1, 2, 3])?.item::<f64>()?, 3.0);
//! assert_eq!(HermiteE::new([0, 1])?.call(0.5)?.item::<f64>()?, 0.5);
//! # Ok::<(), rustynumpy_core::Error>(())
//! ```

use std::f64::consts::PI;

use rustynumpy_core::array::moveaxis;
use rustynumpy_core::create::IntoArray;
use rustynumpy_core::{NdArray, Operand, Result, args, umath};

use crate::basis::Basis;
use crate::generic::{self, RootsPlan, add_to_row, as_int, diagonal_from, inexact, row, set_row};
use crate::hermite::companion_scale;
use crate::num::Num;
use crate::number::{divide, multiply};
use crate::polynomial::{polyadd, polymulx, polysub};
use crate::polyutils::one_series;
use crate::recurrence::{self, like_rows, subtract_from_last};
use crate::series::Series;

/// Hermite series, a class with operators, domain and window: `numpy.polynomial.HermiteE`.
pub type HermiteE = Series<HermiteEBasis>;

/// The Hermite polynomials He, which are orthogonal with the weight `exp(-x**2 / 2)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HermiteEBasis {}

impl Basis for HermiteEBasis {
    const CLASS_NAME: &'static str = "HermiteE";
    const MODULE: &'static str = "hermite_e";
    const BASIS_NAME: Option<&'static str> = Some("He");
    const DOMAIN: [f64; 2] = [-1.0, 1.0];
    const ROOTS: RootsPlan = RootsPlan { reversed: true, real: false };

    fn line(off: &Operand, scl: &Operand) -> Result<NdArray> {
        generic::line(off, scl)
    }

    fn mulx_series(c: &NdArray) -> Result<NdArray> {
        let product = NdArray::zeros(c.size() + 1, c.dtype())?;
        let first = row(c, 0)?;
        set_row(&product, 0, multiply(&first, &0.into())?)?;
        set_row(&product, 1, first)?;
        for i in 1..c.size() as isize {
            let c = row(c, i)?;
            add_to_row(&product, i - 1, &multiply(&c, &i.into())?)?;
            set_row(&product, i + 1, c)?;
        }
        Ok(product)
    }

    fn mul(c1: impl IntoArray, c2: impl IntoArray) -> Result<NdArray> {
        let step = |c: &NdArray, c0: &NdArray, c1: &NdArray, nd: i64| {
            let next = Self::sub(c, umath::multiply(c1, nd - 1)?)?;
            Ok((next, Self::add(c0, Self::mulx(c1)?)?))
        };
        recurrence::mul(c1, c2, step, |c0, c1| Self::add(c0, Self::mulx(c1)?))
    }

    fn eval<K: Basis>(x: &Num<K>, c: &[Num<K>]) -> Result<Num<K>> {
        let (c0, c1) = recurrence::eval(c, |c, c0, c1, nd| {
            Ok((c.sub(c1.mul(nd - 1)?)?, c0.add(c1.mul(x)?)?))
        })?;
        c0.add(c1.mul(x)?)
    }

    fn der_step(c: &NdArray) -> Result<NdArray> {
        let der = like_rows(c, -1)?;
        for j in (1..c.shape()[0] as isize).rev() {
            set_row(&der, j - 1, multiply(&j.into(), &row(c, j)?)?)?;
        }
        Ok(der)
    }

    /// If nothing is left of the series, `hermeder` returns the zeros with the axis of the
    /// coefficients in front. It is the only one of these functions that does so.
    fn der(c: impl IntoArray, opts: &generic::DerOpts) -> Result<NdArray> {
        let c = inexact(c, false)?;
        let der = generic::der(Self::der_step, &c, opts)?;
        let count = as_int(&opts.m, "the order of derivation")?;
        let axis = args::normalize_axis_index(as_int(&opts.axis, "the axis")?, c.ndim(), None)?;
        if count > 0 && count as usize >= c.shape()[axis] {
            return moveaxis(&der, axis as isize, 0);
        }
        Ok(der)
    }

    fn int_step(c: &NdArray) -> Result<NdArray> {
        let int = like_rows(c, 1)?;
        set_row(&int, 0, multiply(&row(c, 0)?, &0.into())?)?;
        set_row(&int, 1, row(c, 0)?)?;
        for j in 1..c.shape()[0] as isize {
            set_row(&int, j + 1, divide(&row(c, j)?, &(j + 1).into())?)?;
        }
        Ok(int)
    }

    fn vander_fill(v: &NdArray, x: &NdArray, deg: usize) -> Result<()> {
        v.i(1)?.assign(x)?;
        for i in 2..=deg {
            let upper = umath::multiply(v.i(i - 1)?, x)?;
            v.set_i(i, umath::subtract(upper, umath::multiply(v.i(i - 2)?, i - 1)?)?)?;
        }
        Ok(())
    }

    fn companion_matrix(c: &NdArray, n: usize) -> Result<NdArray> {
        let mat = NdArray::zeros([n, n], c.dtype())?;
        let beside = NdArray::from_vec((1..n).map(|i| (i as f64).sqrt()).collect::<Vec<f64>>());
        diagonal_from(&mat, 1)?.assign(&beside)?;
        diagonal_from(&mat, n)?.assign(&beside)?;
        let last = umath::multiply(companion_scale(n, 1.0), c.i(..-1)?)?;
        subtract_from_last(&mat, umath::true_divide(last, row(c, -1)?)?)?;
        Ok(mat)
    }
}

crate::basis_functions! {
    basis: HermiteEBasis;
    series: "a HermiteE series";
    constants: HERMEDOMAIN, HERMEZERO, HERMEONE, HERMEX = [0, 1];
    arithmetic: hermeline, hermefromroots, hermeadd, hermesub, hermemulx, hermemul, hermediv,
        hermepow, hermepow_with, hermetrim, hermetrim_with;
    values: hermeval, hermeval_with, hermeval2d, hermeval3d, hermevalnd, hermegrid2d, hermegrid3d;
    calculus: hermeder, hermeder_with, hermeint, hermeint_with;
    fits: hermevander, hermevander2d, hermevander3d, hermefit, hermefit_with, hermecompanion,
        hermeroots;
}

/// The coefficients of a power series as those of a HermiteE series.
///
/// ```
/// use rustynumpy_polynomial::hermite_e::poly2herme;
/// assert_eq!(poly2herme([-1, 0, 1])?.to_vec::<f64>()?, [0.0, 0.0, 1.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn poly2herme(pol: impl IntoArray) -> Result<NdArray> {
    recurrence::from_powers::<HermiteEBasis>(pol)
}

/// The coefficients of a HermiteE series as those of a power series.
pub fn herme2poly(c: impl IntoArray) -> Result<NdArray> {
    let c = one_series(c)?;
    if c.size() < 3 {
        return Ok(c);
    }
    let (c0, c1) = recurrence::to_powers(&c, |c, c0, c1, i| {
        let next = polysub(c.clone(), multiply(c1, &(i - 1).into())?)?;
        Ok((next, polyadd(c0.clone(), polymulx(c1.clone())?)?))
    })?;
    polyadd(c0, polymulx(c1)?)
}

/// Points and weights of Gauss-HermiteE quadrature: the sum of `w * f(x)` is the integral of
/// `exp(-x**2 / 2) * f(x)` over all numbers, exact up to rounding for polynomials up to the degree
/// `2 * deg - 1`.
pub fn hermegauss(deg: impl Into<Operand>) -> Result<(NdArray, NdArray)> {
    recurrence::hermite_gauss::<HermiteEBasis>(&deg.into(), (2.0 * PI).sqrt(), 1.0)
}

/// The weight function `exp(-x**2 / 2)` of the HermiteE polynomials.
pub fn hermeweight(x: impl Into<Operand>) -> Result<NdArray> {
    umath::exp(multiply(&(-0.5).into(), &recurrence::square(&x.into())?)?)
}

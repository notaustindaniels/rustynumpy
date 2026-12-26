//! Laguerre series: `numpy/polynomial/laguerre.py`.
//!
//! ```
//! use rustynumpy_polynomial::laguerre::{Laguerre, lag2poly, lagval};
//! assert_eq!(lag2poly([0, 0, 1])?.to_vec::<f64>()?, [1.0, -2.0, 0.5]);
//! assert_eq!(lagval(1.0, [1, 2, 3])?.item::<f64>()?, -0.5);
//! assert_eq!(Laguerre::new([0, 1])?.call(0.5)?.item::<f64>()?, 0.5);
//! # Ok::<(), rustynumpy_core::Error>(())
//! ```

use rustynumpy_core::create::{IntoArray, array};
use rustynumpy_core::{NdArray, Operand, Result, s, ufuncs, umath};

use crate::basis::Basis;
use crate::generic::{self, RootsPlan, add_to_row, diagonal_from, row, set_row, subtract_from_row};
use crate::num::Num;
use crate::number::{add, divide, equals, multiply, negative};
use crate::polynomial::{polyadd, polymulx, polysub};
use crate::polyutils::one_series;
use crate::recurrence::{self, like_rows};
use crate::series::Series;

/// Laguerre series, a class with operators, domain and window: `numpy.polynomial.Laguerre`.
pub type Laguerre = Series<LaguerreBasis>;

/// The Laguerre polynomials L, which are orthogonal with the weight `exp(-x)` for positive x.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaguerreBasis {}

impl Basis for LaguerreBasis {
    const CLASS_NAME: &'static str = "Laguerre";
    const MODULE: &'static str = "laguerre";
    const BASIS_NAME: Option<&'static str> = Some("L");
    const DOMAIN: [f64; 2] = [0.0, 1.0];
    const ROOTS: RootsPlan = RootsPlan { reversed: true, real: true };

    fn line(off: &Operand, scl: &Operand) -> Result<NdArray> {
        if equals(scl, 0)? {
            return array([off.clone()]);
        }
        array([add(off, scl)?, negative(scl)?])
    }

    fn mulx_series(c: &NdArray) -> Result<NdArray> {
        let product = NdArray::zeros(c.size() + 1, c.dtype())?;
        let first = row(c, 0)?;
        set_row(&product, 1, negative(&first)?)?;
        set_row(&product, 0, first)?;
        for i in 1..c.size() as isize {
            let c = row(c, i)?;
            set_row(&product, i + 1, multiply(&negative(&c)?, &(i + 1).into())?)?;
            add_to_row(&product, i, &multiply(&c, &(2 * i + 1).into())?)?;
            subtract_from_row(&product, i - 1, &multiply(&c, &i.into())?)?;
        }
        Ok(product)
    }

    fn mul(c1: impl IntoArray, c2: impl IntoArray) -> Result<NdArray> {
        let step = |c: &NdArray, c0: &NdArray, c1: &NdArray, nd: i64| {
            let next = Self::sub(c, umath::true_divide(umath::multiply(c1, nd - 1)?, nd)?)?;
            let product = Self::sub(umath::multiply(2 * nd - 1, c1)?, Self::mulx(c1)?)?;
            Ok((next, Self::add(c0, umath::true_divide(product, nd)?)?))
        };
        recurrence::mul(c1, c2, step, |c0, c1| Self::add(c0, Self::sub(c1, Self::mulx(c1)?)?))
    }

    fn eval<K: Basis>(x: &Num<K>, c: &[Num<K>]) -> Result<Num<K>> {
        let (c0, c1) = recurrence::eval(c, |c, c0, c1, nd| {
            let next = c.sub(c1.mul(nd - 1)?.div(nd)?)?;
            let factor = Num::from(2 * nd - 1).sub(x)?;
            Ok((next, c0.add(c1.mul(factor)?.div(nd)?)?))
        })?;
        c0.add(c1.mul(Num::from(1).sub(x)?)?)
    }

    fn der_step(c: &NdArray) -> Result<NdArray> {
        let der = like_rows(c, -1)?;
        for j in (2..c.shape()[0] as isize).rev() {
            let c_j = row(c, j)?;
            set_row(&der, j - 1, negative(&c_j)?)?;
            add_to_row(c, j - 1, &c_j)?;
        }
        set_row(&der, 0, negative(&row(c, 1)?)?)?;
        Ok(der)
    }

    fn int_step(c: &NdArray) -> Result<NdArray> {
        let int = like_rows(c, 1)?;
        set_row(&int, 0, row(c, 0)?)?;
        set_row(&int, 1, negative(&row(c, 0)?)?)?;
        for j in 1..c.shape()[0] as isize {
            let c = row(c, j)?;
            add_to_row(&int, j, &c)?;
            set_row(&int, j + 1, negative(&c)?)?;
        }
        Ok(int)
    }

    fn vander_fill(v: &NdArray, x: &NdArray, deg: usize) -> Result<()> {
        v.set_i(1, umath::subtract(1, x)?)?;
        for i in 2..=deg {
            let upper = umath::multiply(v.i(i - 1)?, umath::subtract(2 * i - 1, x)?)?;
            let sum = umath::subtract(upper, umath::multiply(v.i(i - 2)?, i - 1)?)?;
            v.set_i(i, umath::true_divide(sum, i)?)?;
        }
        Ok(())
    }

    fn linear_root(c0: &Operand, c1: &Operand) -> Result<Operand> {
        add(&1.into(), &divide(c0, c1)?)
    }

    fn companion_matrix(c: &NdArray, n: usize) -> Result<NdArray> {
        let mat = NdArray::zeros([n, n], c.dtype())?;
        let beside = NdArray::from_vec((1..n as i64).map(|i| -i).collect::<Vec<i64>>());
        diagonal_from(&mat, 1)?.assign(&beside)?;
        let middle: Vec<f64> = (0..n).map(|i| 2.0 * i as f64 + 1.0).collect();
        diagonal_from(&mat, 0)?.assign(&NdArray::from_vec(middle))?;
        diagonal_from(&mat, n)?.assign(&beside)?;
        let last = mat.i(s![.., -1])?;
        let value = umath::multiply(generic::monic(c)?, n)?;
        ufuncs::ADD.call_into([(&last).into(), value.into()], &last)?;
        Ok(mat)
    }
}

crate::basis_functions! {
    basis: LaguerreBasis;
    series: "a Laguerre series";
    constants: LAGDOMAIN, LAGZERO, LAGONE, LAGX = [1, -1];
    arithmetic: lagline, lagfromroots, lagadd, lagsub, lagmulx, lagmul, lagdiv, lagpow,
        lagpow_with, lagtrim, lagtrim_with;
    values: lagval, lagval_with, lagval2d, lagval3d, lagvalnd, laggrid2d, laggrid3d;
    calculus: lagder, lagder_with, lagint, lagint_with;
    fits: lagvander, lagvander2d, lagvander3d, lagfit, lagfit_with, lagcompanion, lagroots;
}

/// The coefficients of a power series as those of a Laguerre series.
///
/// ```
/// use rustynumpy_polynomial::laguerre::poly2lag;
/// assert_eq!(poly2lag([1.0, -2.0, 0.5])?.to_vec::<f64>()?, [0.0, 0.0, 1.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn poly2lag(pol: impl IntoArray) -> Result<NdArray> {
    recurrence::from_powers::<LaguerreBasis>(pol)
}

/// The coefficients of a Laguerre series as those of a power series.
pub fn lag2poly(c: impl IntoArray) -> Result<NdArray> {
    let c = one_series(c)?;
    if c.size() == 1 {
        return Ok(c);
    }
    let (c0, c1) = recurrence::to_powers(&c, |c, c0, c1, i| {
        let next = polysub(c.clone(), divide(&multiply(c1, &(i - 1).into())?, &i.into())?)?;
        let product = polysub(multiply(&(2 * i - 1).into(), c1)?, polymulx(c1.clone())?)?;
        Ok((next, polyadd(c0.clone(), umath::true_divide(product, i)?)?))
    })?;
    polyadd(c0, polysub(c1.clone(), polymulx(c1)?)?)
}

/// Points and weights of Gauss-Laguerre quadrature: the sum of `w * f(x)` is the integral of
/// `exp(-x) * f(x)` over the positive numbers, exact up to rounding for polynomials up to the
/// degree `2 * deg - 1`.
pub fn laggauss(deg: impl Into<Operand>) -> Result<(NdArray, NdArray)> {
    let (x, w) = recurrence::plain_gauss::<LaguerreBasis>(&deg.into())?;
    let sum = w.sum(None)?;
    Ok((x, umath::true_divide(w, sum)?))
}

/// The weight function `exp(-x)` of the Laguerre polynomials.
pub fn lagweight(x: impl Into<Operand>) -> Result<NdArray> {
    umath::exp(negative(&x.into())?)
}

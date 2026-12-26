//! Legendre series: `numpy/polynomial/legendre.py`.
//!
//! ```
//! use rustynumpy_polynomial::legendre::{Legendre, leg2poly, legval};
//! assert_eq!(leg2poly([0, 0, 1])?.to_vec::<f64>()?, [-0.5, 0.0, 1.5]);
//! assert_eq!(legval(1.0, [1, 2, 3])?.item::<f64>()?, 6.0);
//! assert_eq!(Legendre::new([0, 1])?.call(0.5)?.item::<f64>()?, 0.5);
//! # Ok::<(), rustynumpy_core::Error>(())
//! ```

use rustynumpy_core::create::IntoArray;
use rustynumpy_core::{NdArray, Operand, Result, umath};

use crate::basis::Basis;
use crate::generic::{self, RootsPlan, add_to_row, diagonal_from, row, set_row, subtract_from_row};
use crate::num::Num;
use crate::number::{divide, multiply};
use crate::polynomial::{polyadd, polymulx, polysub};
use crate::polyutils::one_series;
use crate::recurrence::{self, like_rows, subtract_from_last};
use crate::series::Series;

/// Legendre series, a class with operators, domain and window: `numpy.polynomial.Legendre`.
pub type Legendre = Series<LegendreBasis>;

/// The Legendre polynomials P.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LegendreBasis {}

impl Basis for LegendreBasis {
    const CLASS_NAME: &'static str = "Legendre";
    const MODULE: &'static str = "legendre";
    const BASIS_NAME: Option<&'static str> = Some("P");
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
            let (c, s) = (row(c, i)?, (2 * i + 1).into());
            set_row(&product, i + 1, divide(&multiply(&c, &(i + 1).into())?, &s)?)?;
            add_to_row(&product, i - 1, &divide(&multiply(&c, &i.into())?, &s)?)?;
        }
        Ok(product)
    }

    fn mul(c1: impl IntoArray, c2: impl IntoArray) -> Result<NdArray> {
        let step = |c: &NdArray, c0: &NdArray, c1: &NdArray, nd: i64| {
            let next = Self::sub(c, umath::true_divide(umath::multiply(c1, nd - 1)?, nd)?)?;
            let product = umath::multiply(Self::mulx(c1)?, 2 * nd - 1)?;
            Ok((next, Self::add(c0, umath::true_divide(product, nd)?)?))
        };
        recurrence::mul(c1, c2, step, |c0, c1| Self::add(c0, Self::mulx(c1)?))
    }

    fn eval<K: Basis>(x: &Num<K>, c: &[Num<K>]) -> Result<Num<K>> {
        let (c0, c1) = recurrence::eval(c, |c, c0, c1, nd| {
            let nd = nd as f64;
            let next = c.sub(c1.mul((nd - 1.0) / nd)?)?;
            Ok((next, c0.add(c1.mul(x)?.mul((2.0 * nd - 1.0) / nd)?)?))
        })?;
        c0.add(c1.mul(x)?)
    }

    fn der_step(c: &NdArray) -> Result<NdArray> {
        let der = like_rows(c, -1)?;
        let n = der.shape()[0] as isize;
        for j in (3..=n).rev() {
            let c_j = row(c, j)?;
            set_row(&der, j - 1, multiply(&(2 * j - 1).into(), &c_j)?)?;
            add_to_row(c, j - 2, &c_j)?;
        }
        if n > 1 {
            set_row(&der, 1, multiply(&3.into(), &row(c, 2)?)?)?;
        }
        set_row(&der, 0, row(c, 1)?)?;
        Ok(der)
    }

    fn int_step(c: &NdArray) -> Result<NdArray> {
        let int = like_rows(c, 1)?;
        let n = c.shape()[0] as isize;
        set_row(&int, 0, multiply(&row(c, 0)?, &0.into())?)?;
        set_row(&int, 1, row(c, 0)?)?;
        if n > 1 {
            set_row(&int, 2, divide(&row(c, 1)?, &3.into())?)?;
        }
        for j in 2..n {
            let t = divide(&row(c, j)?, &(2 * j + 1).into())?;
            set_row(&int, j + 1, t.clone())?;
            subtract_from_row(&int, j - 1, &t)?;
        }
        Ok(int)
    }

    fn vander_fill(v: &NdArray, x: &NdArray, deg: usize) -> Result<()> {
        v.i(1)?.assign(x)?;
        for i in 2..=deg {
            let upper = umath::multiply(umath::multiply(v.i(i - 1)?, x)?, 2 * i - 1)?;
            let sum = umath::subtract(upper, umath::multiply(v.i(i - 2)?, i - 1)?)?;
            v.set_i(i, umath::true_divide(sum, i)?)?;
        }
        Ok(())
    }

    fn companion_matrix(c: &NdArray, n: usize) -> Result<NdArray> {
        let mat = NdArray::zeros([n, n], c.dtype())?;
        // The scale makes the matrix symmetric if `c` is a single polynomial.
        let scl: Vec<f64> = (0..n).map(|i| 1.0 / ((2 * i + 1) as f64).sqrt()).collect();
        let beside: Vec<f64> = (1..n).map(|i| i as f64 * scl[i - 1] * scl[i]).collect();
        let beside = NdArray::from_vec(beside);
        diagonal_from(&mat, 1)?.assign(&beside)?;
        diagonal_from(&mat, n)?.assign(&beside)?;
        let ratio = NdArray::from_vec(scl.iter().map(|v| v / scl[n - 1]).collect::<Vec<f64>>());
        let last = umath::multiply(generic::monic(c)?, ratio)?;
        subtract_from_last(&mat, umath::multiply(last, n as f64 / (2 * n - 1) as f64)?)?;
        Ok(mat)
    }
}

crate::basis_functions! {
    basis: LegendreBasis;
    series: "a Legendre series";
    constants: LEGDOMAIN, LEGZERO, LEGONE, LEGX = [0, 1];
    arithmetic: legline, legfromroots, legadd, legsub, legmulx, legmul, legdiv, legpow,
        legpow_with, legtrim, legtrim_with;
    values: legval, legval_with, legval2d, legval3d, legvalnd, leggrid2d, leggrid3d;
    calculus: legder, legder_with, legint, legint_with;
    fits: legvander, legvander2d, legvander3d, legfit, legfit_with, legcompanion, legroots;
}

/// The coefficients of a power series as those of a Legendre series.
///
/// ```
/// use rustynumpy_polynomial::legendre::poly2leg;
/// assert_eq!(poly2leg([-0.5, 0.0, 1.5])?.to_vec::<f64>()?, [0.0, 0.0, 1.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn poly2leg(pol: impl IntoArray) -> Result<NdArray> {
    recurrence::from_powers::<LegendreBasis>(pol)
}

/// The coefficients of a Legendre series as those of a power series.
pub fn leg2poly(c: impl IntoArray) -> Result<NdArray> {
    let c = one_series(c)?;
    if c.size() < 3 {
        return Ok(c);
    }
    let (c0, c1) = recurrence::to_powers(&c, |c, c0, c1, i| {
        let next = polysub(c.clone(), divide(&multiply(c1, &(i - 1).into())?, &i.into())?)?;
        let product = umath::multiply(polymulx(c1.clone())?, 2 * i - 1)?;
        Ok((next, polyadd(c0.clone(), umath::true_divide(product, i)?)?))
    })?;
    polyadd(c0, polymulx(c1)?)
}

/// Points and weights of Gauss-Legendre quadrature: the sum of `w * f(x)` is the integral of `f`
/// from -1 to 1, exact up to rounding for polynomials up to the degree `2 * deg - 1`.
///
/// ```
/// use rustynumpy_polynomial::legendre::leggauss;
/// let (x, w) = leggauss(2)?;
/// assert_eq!(x.to_vec::<f64>()?, [-0.5773502691896257, 0.5773502691896257]);
/// assert_eq!(w.to_vec::<f64>()?, [1.0, 1.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn leggauss(deg: impl Into<Operand>) -> Result<(NdArray, NdArray)> {
    let (x, w) = recurrence::plain_gauss::<LegendreBasis>(&deg.into())?;
    recurrence::symmetrized(&x, &w, 2.0)
}

/// The weight function of the Legendre polynomials, which is 1. A number without a dtype has a
/// result without one.
pub fn legweight(x: impl Into<Operand>) -> Result<Operand> {
    crate::number::add(&multiply(&x.into(), &0.0.into())?, &1.0.into())
}

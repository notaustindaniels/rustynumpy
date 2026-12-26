//! A second basis: Chebyshev polynomials, as far as conversions and mixed operands need them.
//!
//! It also shows that a basis can be added outside of the crate.

use rustynumpy_core::create::{IntoArray, concatenate};
use rustynumpy_core::linear::products::convolve;
use rustynumpy_core::{NdArray, Operand, Result, bail, s, umath};
use rustynumpy_polynomial::basis::Basis;
use rustynumpy_polynomial::generic::{self, RootsPlan};
use rustynumpy_polynomial::num::Num;
use rustynumpy_polynomial::polyutils::{as_series, trimseq};

#[derive(Clone, Copy, Debug)]
pub enum OtherBasis {}

/// `_cseries_to_zseries`
fn symmetric(c: &NdArray) -> Result<NdArray> {
    let half = umath::divide(c.i(1..)?, 2)?;
    concatenate(&[half.i(s![..; -1])?, c.i(..1)?, half], 0)
}

impl Basis for OtherBasis {
    const CLASS_NAME: &'static str = "Chebyshev";
    const MODULE: &'static str = "chebyshev";
    const BASIS_NAME: Option<&'static str> = Some("T");
    const DOMAIN: [f64; 2] = [-1.0, 1.0];
    const ROOTS: RootsPlan = RootsPlan { reversed: true, real: false };

    fn line(off: &Operand, scl: &Operand) -> Result<NdArray> {
        generic::line(off, scl)
    }
    fn mul(c1: impl IntoArray, c2: impl IntoArray) -> Result<NdArray> {
        let c = as_series([c1.into_nested(), c2.into_nested()])?;
        let product = convolve(symmetric(&c[0])?, symmetric(&c[1])?)?;
        let c = product.i(product.size() / 2..)?.copy()?;
        let doubled = umath::multiply(c.i(1..)?, 2)?;
        c.i(1..)?.assign(&doubled)?;
        trimseq(c)
    }
    fn eval<K: Basis>(x: &Num<K>, c: &[Num<K>]) -> Result<Num<K>> {
        let zero = Num::from(0);
        let (c0, c1) = match c {
            [c0] => (c0.clone(), zero),
            [c0, c1] => (c0.clone(), c1.clone()),
            [lower @ .., c0, c1] => {
                let x2 = Num::from(2).mul(x)?;
                let (mut c0, mut c1) = (c0.clone(), c1.clone());
                for c in lower.iter().rev() {
                    (c0, c1) = (c.sub(&c1)?, c0.add(&c1.mul(&x2)?)?);
                }
                (c0, c1)
            }
            [] => bail!(Index, "no coefficients"),
        };
        c0.add(&c1.mul(x)?)
    }
    fn mulx_series(_: &NdArray) -> Result<NdArray> {
        bail!(NotImplemented, "not needed")
    }
    fn der_step(_: &NdArray) -> Result<NdArray> {
        bail!(NotImplemented, "not needed")
    }
    fn int_step(_: &NdArray) -> Result<NdArray> {
        bail!(NotImplemented, "not needed")
    }
    fn vander_fill(_: &NdArray, _: &NdArray, _: usize) -> Result<()> {
        bail!(NotImplemented, "not needed")
    }
    fn companion_matrix(_: &NdArray, _: usize) -> Result<NdArray> {
        bail!(NotImplemented, "not needed")
    }
}

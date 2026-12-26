//! Checks of NumPy's tests that need no recorded results.

use rustynumpy_core::linear::products::dot;
use rustynumpy_core::{DType, NdArray, Result, umath};
use rustynumpy_polynomial::basis::Basis;
use rustynumpy_polynomial::generic::DerOpts;
use rustynumpy_polynomial::hermite::{HermiteBasis, hermgauss};
use rustynumpy_polynomial::hermite_e::{HermiteEBasis, hermeder_with, hermegauss};
use rustynumpy_polynomial::laguerre::{LaguerreBasis, laggauss};
use rustynumpy_polynomial::legendre::{LegendreBasis, legder_with, leggauss};

/// With 100 points, quadrature shows that the polynomials up to degree 99 are orthogonal, and the
/// weights add up to the integral of 1.
fn orthogonal<B: Basis>((x, w): (NdArray, NdArray), total: f64) -> Result<()> {
    let v = B::vander(&x, 99)?;
    let products = dot(umath::multiply(v.t(), &w)?, &v)?.to_vec::<f64>()?;
    for i in 0..100 {
        for j in 0..100 {
            // One after the other: the squares of the norms can be too large to multiply.
            let got = products[100 * i + j] / products[101 * i].sqrt() / products[101 * j].sqrt();
            let expected = f64::from(i == j);
            assert!((got - expected).abs() < 1.5e-7, "{} {i} {j}: {got}", B::CLASS_NAME);
        }
    }
    let sum = w.sum(None)?.item::<f64>()?;
    assert!((sum - total).abs() < 1e-14 * total, "{}: {sum}", B::CLASS_NAME);
    Ok(())
}

#[test]
fn quadrature_with_100_points() -> Result<()> {
    let pi = std::f64::consts::PI;
    orthogonal::<LegendreBasis>(leggauss(100)?, 2.0)?;
    orthogonal::<HermiteBasis>(hermgauss(100)?, pi.sqrt())?;
    orthogonal::<HermiteEBasis>(hermegauss(100)?, (2.0 * pi).sqrt())?;
    orthogonal::<LaguerreBasis>(laggauss(100)?, 1.0)
}

/// `hermeder` leaves the axis of the coefficients in front if the derivative is zero.
#[test]
fn zero_derivatives_along_another_axis() -> Result<()> {
    let c = NdArray::zeros([3, 4], DType::F64)?;
    let opts = |m: i32| DerOpts { m: m.into(), axis: 1.into(), ..Default::default() };
    assert_eq!(legder_with(&c, &opts(4))?.shape(), [3, 1]);
    assert_eq!(hermeder_with(&c, &opts(4))?.shape(), [1, 3]);
    assert_eq!(hermeder_with(&c, &opts(3))?.shape(), [3, 1]);
    Ok(())
}

//! Functions of single elements that are no ufuncs.

use crate::args::options::options;
use crate::error::Result;
use crate::{Array, ArrayLike, Kind, pi};
use rustynumpy_core as engine;
use rustynumpy_core::Error;

options! {
    /// Options of [`np::angle`](crate::angle). `deg` can also be given directly.
    Angle from value(deg: bool) {
        /// `deg=`: whether the result is in degrees, not in radians.
        deg: flag;
    }
}

/// `np.angle(z, deg)`: the angle of complex numbers in the plane, counterclockwise from the real
/// axis, from -π to π.
///
/// ```
/// # use rustynumpy as np;
/// let z = np::array([np::complex128::new(1.0, 1.0), np::complex128::new(0.0, -2.0)]);
/// assert!(np::allclose(np::angle(&z, ())?, [np::pi / 4.0, -np::pi / 2.0], ())?);
/// assert!(np::allclose(np::angle(&z, true)?, [45.0, -90.0], ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no numbers.
#[track_caller]
pub fn angle(z: impl ArrayLike, options: impl Into<Angle>) -> Result<Array> {
    let z = z.asarray();
    let angle = match z.dtype().kind() {
        Kind::Complex => crate::arctan2(z.imag()?, z.real()?)?,
        _ => crate::arctan2(0, z)?,
    };
    match options.into().deg {
        true => crate::multiply(angle, 180.0 / pi),
        false => Ok(angle),
    }
}

/// `np.sinc(x)`: `sin(πx) / (πx)`, and 1 for 0.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::sinc([0.0, 0.5])?, [1.0, 2.0 / np::pi]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no numbers.
#[track_caller]
pub fn sinc(x: impl ArrayLike) -> Result<Array> {
    let x = crate::multiply(pi, x.asarray())?;
    // The limit at 0 is the value next to it.
    let tiny = match x.dtype().kind() {
        Kind::Float => crate::finfo(x.dtype())?.eps,
        _ => 1e-20,
    };
    let y = crate::where_(&x, &x, tiny)?;
    crate::divide(crate::sin(&y)?, &y)
}

/// `np.i0(x)`: the modified Bessel function of the first kind, order 0.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::i0(0)?, 1.0);
/// assert!(np::allclose(np::i0([1.0, 10.0])?, [1.26606588, 2815.71662847], ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no real numbers.
#[track_caller]
pub fn i0(x: impl ArrayLike) -> Result<Array> {
    let mut x = x.asarray();
    let kind = x.dtype().kind();
    if kind == Kind::Complex {
        return Err(Error::type_("i0 not supported for complex values"))?;
    }
    if kind != Kind::Float {
        x = x.astype(crate::float64)?.into();
    }
    Ok(bessel(&crate::absolute(x)?)?)
}

/// The function for numbers that are not negative.
fn bessel(x: &Array) -> engine::Result<Array> {
    let is_small = crate::less_equal(x, 8.0)?;
    let mut result = x.zeroed_like()?;
    result.set(&is_small, {
        let x = x.get(&is_small)?;
        crate::exp(&x)? * chebyshev(&(&x / 2.0 - 2), &UP_TO_8)?
    })?;
    let is_large = !is_small;
    result.set(&is_large, {
        let x = x.get(&is_large)?;
        crate::exp(&x)? * chebyshev(&(32.0 / &x - 2.0), &ABOVE_8)? / crate::sqrt(&x)?
    })?;
    Ok(result)
}

/// Sums up a series of Chebyshev polynomials (`_chbevl`).
fn chebyshev(x: &Array, coefficients: &[f64]) -> Result<Array> {
    let mut b2 = x.zeroed_like()?;
    let mut b1 = x.zeroed_like()?;
    let mut b0 = crate::full_like(x, coefficients[0], ())?;
    for &coefficient in &coefficients[1..] {
        b2 = b1;
        b1 = b0;
        b0 = x * &b1 - &b2 + coefficient;
    }
    Ok(0.5 * (b0 - b2))
}

// The coefficients are from the library Cephes.

const UP_TO_8: [f64; 30] = [
    -4.41534164647933937950e-18,
    3.33079451882223809783e-17,
    -2.43127984654795469359e-16,
    1.71539128555513303061e-15,
    -1.16853328779934516808e-14,
    7.67618549860493561688e-14,
    -4.85644678311192946090e-13,
    2.95505266312963983461e-12,
    -1.72682629144155570723e-11,
    9.67580903537323691224e-11,
    -5.18979560163526290666e-10,
    2.65982372468238665035e-9,
    -1.30002500998624804212e-8,
    6.04699502254191894932e-8,
    -2.67079385394061173391e-7,
    1.11738753912010371815e-6,
    -4.41673835845875056359e-6,
    1.64484480707288970893e-5,
    -5.75419501008210370398e-5,
    1.88502885095841655729e-4,
    -5.76375574538582365885e-4,
    1.63947561694133579842e-3,
    -4.32430999505057594430e-3,
    1.05464603945949983183e-2,
    -2.37374148058994688156e-2,
    4.93052842396707084878e-2,
    -9.49010970480476444210e-2,
    1.71620901522208775349e-1,
    -3.04682672343198398683e-1,
    6.76795274409476084995e-1,
];

const ABOVE_8: [f64; 25] = [
    -7.23318048787475395456e-18,
    -4.83050448594418207126e-18,
    4.46562142029675999901e-17,
    3.46122286769746109310e-17,
    -2.82762398051658348494e-16,
    -3.42548561967721913462e-16,
    1.77256013305652638360e-15,
    3.81168066935262242075e-15,
    -9.55484669882830764870e-15,
    -4.15056934728722208663e-14,
    1.54008621752140982691e-14,
    3.85277838274214270114e-13,
    7.18012445138366623367e-13,
    -1.79417853150680611778e-12,
    -1.32158118404477131188e-11,
    -3.14991652796324136454e-11,
    1.18891471078464383424e-11,
    4.94060238822496958910e-10,
    3.39623202570838634515e-9,
    2.26666899049817806459e-8,
    2.04891858946906374183e-7,
    2.89137052083475648297e-6,
    6.88975834691682398426e-5,
    3.36911647825569408990e-3,
    8.04490411014108831608e-1,
];

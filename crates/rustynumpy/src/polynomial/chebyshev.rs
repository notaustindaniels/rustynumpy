//! `np.polynomial.chebyshev`: series of Chebyshev polynomials (`numpy/polynomial/chebyshev.py`).
//!
//! These are cosines: `T_n(cos(t)) = cos(n * t)`. Such a series is the best way to approximate a
//! smooth function on an interval, which [`chebinterpolate`] does.
//!
//! ```
//! # use rustynumpy as np;
//! use np::polynomial::chebyshev::{chebinterpolate, chebval};
//! let c = chebinterpolate(np::exp, 10)?;
//! let x = np::linspace(-1, 1, 100)?;
//! assert!(np::allclose(chebval(&x, &c, ())?, np::exp(&x)?, ())?);
//! # Ok::<(), np::Error>(())
//! ```

use super::algorithms::{
    self, add, add_to, count, count_along, from_power, repeated, spread, sub, symmetric, to_power,
    vander, with_zero,
};
use super::functions::{functions, imports::*};
use super::polyutils::mapdomain;
use super::solving;
use super::{Chebyshev, Domain};
use crate::args::options::unexpected;
use crate::{IntoValue, Value};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// The basis of [`Chebyshev`](super::Chebyshev): the Chebyshev polynomials.
///
/// With `x = (z + 1/z) / 2`, the polynomials are `(z**n + z**-n) / 2`. So a series is a symmetric
/// sum of powers of `z`, positive and negative ones, which is easy to multiply and to divide.
#[derive(Clone, Copy, Debug, Default)]
pub struct ChebyshevBasis;

impl super::Basis for ChebyshevBasis {}

/// The coefficients of the powers of `z`, from the most negative one.
fn powers_of_z(c: &Array) -> engine::Result<Array> {
    let n = c.size();
    let mut powers = crate::zeros(2 * n - 1, c.dtype())?;
    powers.set(n - 1.., c / 2.0)?;
    Ok(&powers + crate::flip(&powers, ())?)
}

fn from_powers_of_z(powers: &ArrayView<'_>) -> engine::Result<Array> {
    let mut c = powers.get(powers.size() / 2..)?.copy()?;
    *c.slice_mut(1..)? *= 2.0;
    Ok(c)
}

impl Rules for ChebyshevBasis {
    const CLASS: &'static str = "Chebyshev";
    const LETTER: Option<&'static str> = Some("T");
    const HAS_REAL_ROOTS: bool = false;

    fn factor<P: Point>(x: P) -> P {
        x * 2.0
    }

    fn next(_: f64, x2: &Array, previous: &Array, before: &Array) -> Array {
        previous * x2 - before
    }

    fn descend<P: Point>(_: f64, x2: &P, c: P, c0: P, c1: P) -> (P, P) {
        (c - c1.clone(), c0 + c1 * x2.clone())
    }

    fn times_x(c: &Array) -> engine::Result<Array> {
        let half = c / 2.0;
        let mut up = half.clone();
        up.set(0, c.get(0)?)?;
        spread(c, &up, &half)
    }

    fn descend_series(
        _: f64,
        c: &Array,
        c0: &Array,
        c1: &Array,
        raised: &Array,
    ) -> engine::Result<(Array, Array)> {
        Ok((sub(c, c1)?, add(c0, &(raised * 2.0))?))
    }

    fn multiply(c1: Array, c2: Array) -> engine::Result<Array> {
        let product = crate::convolve(powers_of_z(&c1)?, powers_of_z(&c2)?, ())?;
        from_powers_of_z(&product)
    }

    fn power(c: &Array, exponent: isize) -> engine::Result<Array> {
        let powers = powers_of_z(c)?;
        let product = repeated(&powers, exponent, |a, b| Ok(crate::convolve(a, b, ())?))?;
        from_powers_of_z(&product)
    }

    /// Divides from both ends at once, since the sums are symmetric.
    fn divide(c1: Array, c2: Array) -> engine::Result<(Array, Array)> {
        let (mut rest, divisor) = (powers_of_z(&c1)?, powers_of_z(&c2)?);
        let len = divisor.size();
        let last = rest.size() - len;
        let scale = divisor.get(0)?;
        let divisor = &divisor / &scale;
        let mut quotient = crate::zeros(last + 1, rest.dtype())?;
        for k in 0..=last / 2 {
            let factor = rest.get(k)?.copy()?;
            let product = -(&factor * &divisor);
            add_to(&mut rest, k..k + len, &product)?;
            quotient.set(k, &factor)?;
            if k < last - k {
                add_to(&mut rest, last - k..last - k + len, &product)?;
                quotient.set(last - k, &factor)?;
            }
        }
        quotient /= scale;
        let rest = rest.get(last / 2 + 1..last / 2 + len - 1)?;
        Ok((from_powers_of_z(&quotient)?, from_powers_of_z(&rest)?))
    }

    fn derivative(mut c: Array) -> engine::Result<Array> {
        for k in (3..c.shape()[0]).rev() {
            let upper = c.get(k)? * k / (k - 2);
            add_to(&mut c, k - 2..k - 1, &upper)?;
        }
        let c = c.get(1..)?;
        let mut factors = count_along(&c, 2.0, 2.0)?;
        factors.slice_mut(0)?.fill(1)?;
        Ok(factors * c)
    }

    fn integral(c: &Array) -> engine::Result<Array> {
        let mut divisors = count_along(c, 2.0, 2.0)?;
        divisors.slice_mut(0)?.fill(1)?;
        let mut integral = with_zero(c, &(c / divisors))?;
        let upper = c.get(2..)?;
        let lower = -(&upper / count_along(&upper, 2.0, 2.0)?);
        add_to(&mut integral, 1..c.shape()[0] - 1, &lower)?;
        Ok(integral)
    }

    fn companion(c: &Array) -> engine::Result<Array> {
        let n = c.size() - 1;
        let mut beside = crate::full(n - 1, 0.5, ())?;
        beside.set(0, FRAC_1_SQRT_2)?;
        let mut matrix = symmetric(&beside, &c.dtype())?;
        let mut scale = crate::full(n, FRAC_1_SQRT_2, ())?;
        scale.set(0, 1)?;
        *matrix.slice_mut((.., -1))? -= c.get(..-1)? / c.get(-1)? * (&scale / scale.get(-1)?) * 0.5;
        Ok(matrix)
    }
}

functions! {
    ChebyshevBasis in "chebyshev", Chebyshev, "a Chebyshev series", "Chebyshev polynomials";
    chebdomain chebzero chebone;
    chebx: [i64; 2] = [0, 1];
    chebline = [1.0, 2.0];
    chebadd chebsub;
    chebmulx = [1.0, 2.5, 1.0, 1.5];
    chebmul = [6.5, 12.0, 12.0, 4.0, 1.5];
    chebdiv chebpow, "it is 16";
    chebval = 26;
    chebval2d chebval3d chebvalnd chebgrid2d chebgrid3d;
    chebvander = [[1, 2, 7], [1, 3, 17]];
    chebvander2d chebvander3d;
    chebder = [2, 12];
    chebint = [0.5, -0.5, 0.5, 0.5];
    chebfromroots = [-0.5, 0.0, 0.5];
    chebcompanion = [[0.0, 0.471], [0.707, -0.333]];
    chebroots chebfit chebfit_full;
    chebtrim;
}

/// `np.polynomial.chebyshev.poly2cheb(pol)`: a sum of powers as a Chebyshev series.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::chebyshev::poly2cheb;
/// assert_eq!(poly2cheb([-1, 0, 2])?, [0, 0, 1]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If it is empty, has more than one dimension, or does not consist of numbers.
#[track_caller]
pub fn poly2cheb(pol: impl ArrayLike) -> Result<Array> {
    Ok(from_power::<ChebyshevBasis>(&pol.asarray())?)
}

/// `np.polynomial.chebyshev.cheb2poly(c)`: a Chebyshev series as a sum of powers.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::chebyshev::cheb2poly;
/// assert_eq!(cheb2poly([0, 0, 1])?, [-1, 0, 2]); // 2 x**2 - 1
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If it is empty, has more than one dimension, or does not consist of numbers.
#[track_caller]
pub fn cheb2poly(c: impl ArrayLike) -> Result<Array> {
    Ok(to_power::<ChebyshevBasis>(&c.asarray())?)
}

/// `np.polynomial.chebyshev.chebinterpolate(func, deg, args)`: the Chebyshev series that has the
/// values of a function at the points [`chebpts1`]`(deg + 1)`.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::chebyshev::chebinterpolate;
/// let c = chebinterpolate(|x| 1 + &x * &x, 4)?;
/// assert!(np::allclose(c, [1.5, 0.0, 0.5, 0.0, 0.0], ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The function gets an array with points between -1 and 1. For other intervals, there is
/// [`Chebyshev::interpolate`](super::Chebyshev::interpolate).
///
/// # Errors
/// If the degree is negative, or the function fails or does not return a value for each point.
#[track_caller]
pub fn chebinterpolate<V: IntoValue>(
    func: impl FnOnce(Array) -> V,
    deg: impl Integer,
) -> Result<Array> {
    let deg = deg.to_isize();
    if deg < 0 {
        return Err(Error::value("expected deg >= 0"))?;
    }
    let order = deg as f64 + 1.0;
    let x = chebpts1(deg + 1)?;
    let mut values = func(x.clone()).into_value()?;
    let polynomials = vander::<ChebyshevBasis>(&x, deg)?;
    let values = values.take_value().into_view();
    let mut c = crate::dot(polynomials.t(), values)?;
    c.update(0, |c| c / order)?;
    c.update(1.., |c| c / (0.5 * order))?;
    Ok(c)
}

/// `np.polynomial.chebyshev.chebgauss(deg)`: points and weights for the integral of a function
/// times [`chebweight`] from -1 to 1 (Gauss-Chebyshev quadrature). It is exact for polynomials up
/// to the degree `2 * deg - 1`.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::chebyshev::chebgauss;
/// let (x, w) = chebgauss(10)?;
/// let integral = (&w * &x * &x).sum(())?; // of x**2 / sqrt(1 - x**2)
/// assert!(np::allclose(integral, np::pi / 2.0, ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the number is not positive.
#[track_caller]
pub fn chebgauss(deg: impl Integer) -> Result<(Array, Array)> {
    let deg = super::algorithms::positive(deg.to_isize())?;
    let angles = PI * count(deg, 1.0, 2.0, &crate::float64)? / (2.0 * deg as f64);
    let weights = crate::full(deg, PI / deg as f64, ())?;
    Ok((crate::cos(angles)?, weights))
}

/// `np.polynomial.chebyshev.chebweight(x)`: the function with which Chebyshev polynomials are
/// orthogonal between -1 and 1: `1 / sqrt(1 - x**2)`.
///
/// # Errors
/// If these are no numbers.
#[track_caller]
pub fn chebweight(x: impl ArrayLike) -> Result<Array> {
    let above = crate::sqrt(crate::add(1.0, &x)?)?;
    let below = crate::sqrt(crate::subtract(1.0, &x)?)?;
    crate::divide(1.0, crate::multiply(above, below)?)
}

/// `np.polynomial.chebyshev.chebpts1(npts)`: the zeros of the Chebyshev polynomial of this degree,
/// from the smallest one.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::chebyshev::chebpts1;
/// assert_eq!(chebpts1(3)?.round(4)?, [-0.866, 0.0, 0.866]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the number is smaller than 1.
#[track_caller]
pub fn chebpts1(npts: impl Integer) -> Result<Array> {
    let n = npts.to_isize();
    if n < 1 {
        return Err(Error::value("npts must be >= 1"))?;
    }
    let steps = count(n as usize, (1 - n) as f64, 2.0, &crate::float64)?;
    crate::sin(0.5 * PI / n as f64 * steps)
}

/// `np.polynomial.chebyshev.chebpts2(npts)`: the places of the minima and maxima of the Chebyshev
/// polynomial of the degree `npts - 1` between -1 and 1.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::chebyshev::chebpts2;
/// assert_eq!(chebpts2(5)?.round(4)?, [-1.0, -0.7071, 0.0, 0.7071, 1.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the number is smaller than 2.
#[track_caller]
pub fn chebpts2(npts: impl Integer) -> Result<Array> {
    if npts.to_isize() < 2 {
        return Err(Error::value("npts must be >= 2"))?;
    }
    crate::cos(crate::linspace(-PI, 0, npts)?)
}

impl Chebyshev {
    /// `Chebyshev.interpolate(func, deg, domain)`: the Chebyshev series that has the values of a
    /// function at `deg + 1` points of the domain, which are close together at its ends. It is
    /// almost the best approximation of a polynomial of this degree.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::polynomial::Chebyshev;
    /// let p = Chebyshev::interpolate(np::sin, 15, [0, 5])?;
    /// let x = np::linspace(0, 5, 100)?;
    /// assert!(np::allclose(p.eval(&x)?, np::sin(&x)?, ())?);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the degree is negative, the domain does not have two elements, or a window or a symbol is
    /// given. Or if the function fails or does not return a value for each point.
    #[track_caller]
    pub fn interpolate<V: IntoValue>(
        func: impl FnOnce(Array) -> V,
        deg: impl Integer,
        domain: impl Into<Domain>,
    ) -> Result<Chebyshev> {
        let options = domain.into();
        for (name, is_given) in [
            ("window", options.window.is_some()),
            ("symbol", options.symbol.is_some()),
        ] {
            if is_given {
                return Err(unexpected("interpolate", name))?;
            }
        }
        let domain = match options.domain {
            Some(domain) => domain,
            None => crate::array(Self::DOMAIN),
        };
        let on_window = |x| match mapdomain(x, Self::WINDOW, &domain) {
            Ok(x) => func(x).into_value(),
            Err(error) => Err(error),
        };
        Self::new(chebinterpolate(on_window, deg)?, domain.clone())
    }
}

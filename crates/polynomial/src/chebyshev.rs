//! Chebyshev series: `numpy/polynomial/chebyshev.py`.
//!
//! ```
//! use rustynumpy_polynomial::chebyshev::{Chebyshev, chebmul, chebval};
//! let c = chebmul([0, 1], [0, 0, 1])?; // T₁ T₂ = (T₁ + T₃) / 2
//! assert_eq!(c.to_vec::<f64>()?, [0.0, 0.5, 0.0, 0.5]);
//! assert_eq!(chebval(0.5, &c)?.item::<f64>()?, -0.25);
//! assert_eq!(Chebyshev::new(&c)?.to_string(), "0.0 + 0.5·T₁(x) + 0.0·T₂(x) + 0.5·T₃(x)");
//! # Ok::<(), rustynumpy_core::Error>(())
//! ```
//!
//! Products and quotients are calculated with *z-series*: with `x = (z + 1/z) / 2`, the
//! polynomial `T_n` is `(z^n + z^-n) / 2`, and a Chebyshev series becomes a symmetric series of
//! powers of z. The functions for them, private in NumPy, are at the end of this module.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};

use rustynumpy_core::create::{IntoArray, arange, asarray, ones, zeros};
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::index::funcs::Sequence;
use rustynumpy_core::linear::products::{convolve, dot};
use rustynumpy_core::manip::linspace;
use rustynumpy_core::object::runtime;
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::{DType, NdArray, Operand, Result, Scalar, TypeNum, bail, s, ufuncs, umath};

use crate::basis::Basis;
use crate::generic::{
    self, Division, RootsPlan, add_to_row, as_int, begin_division, checked_power, diagonal_from,
    monic, row, set_row, subtract_from_row,
};
use crate::num::Num;
use crate::number;
use crate::polynomial::{polyadd, polymulx, polysub};
use crate::polyutils::{mapdomain, one_series, trimseq, two_series};
use crate::series::{Series, SeriesOpts};

/// Chebyshev series, a class with operators, domain and window: `numpy.polynomial.Chebyshev`.
pub type Chebyshev = Series<ChebyshevBasis>;

/// The Chebyshev polynomials of the first kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChebyshevBasis {}

impl Basis for ChebyshevBasis {
    const CLASS_NAME: &'static str = "Chebyshev";
    const MODULE: &'static str = "chebyshev";
    const BASIS_NAME: Option<&'static str> = Some("T");
    const DOMAIN: [f64; 2] = [-1.0, 1.0];
    const ROOTS: RootsPlan = RootsPlan { reversed: true, real: false };

    fn line(off: &Operand, scl: &Operand) -> Result<NdArray> {
        generic::line(off, scl)
    }

    fn mulx_series(c: &NdArray) -> Result<NdArray> {
        let product = NdArray::zeros(c.size() + 1, c.dtype())?;
        set_row(&product, 0, number::multiply(&row(c, 0)?, &0.into())?)?;
        product.i(1..2)?.assign(&c.i(..1)?)?;
        if c.size() > 1 {
            let half = umath::true_divide(c.i(1..)?, 2)?;
            product.i(2..)?.assign(&half)?;
            let lower = product.i(..-2)?;
            ufuncs::ADD.call_into([(&lower).into(), half.into()], &lower)?;
        }
        Ok(product)
    }

    fn mul(c1: impl IntoArray, c2: impl IntoArray) -> Result<NdArray> {
        let (c1, c2) = two_series(c1, c2)?;
        let product = zseries_mul(&cseries_to_zseries(&c1)?, &cseries_to_zseries(&c2)?)?;
        trimseq(zseries_to_cseries(&product)?)
    }

    fn div(c1: impl IntoArray, c2: impl IntoArray) -> Result<(NdArray, NdArray)> {
        let (c1, c2) = match begin_division(c1, c2)? {
            Division::Done(quotient, remainder) => return Ok((quotient, remainder)),
            Division::Open(c1, c2) => (c1, c2),
        };
        let (quotient, remainder) =
            zseries_div(&cseries_to_zseries(&c1)?, &cseries_to_zseries(&c2)?)?;
        let series = |zs: NdArray| trimseq(zseries_to_cseries(&zs)?);
        Ok((series(quotient)?, series(remainder)?))
    }

    fn pow(c: impl IntoArray, pow: impl Into<Operand>, maxpower: Option<i64>) -> Result<NdArray> {
        let c = one_series(c)?;
        let Some(power) = checked_power(&pow.into(), maxpower)? else {
            bail!(Overflow, "Python int too large to convert to C ssize_t");
        };
        if power < 2 {
            return generic::pow(|a, b| Self::mul(a, b), c, power as i64, None);
        }
        let zs = cseries_to_zseries(&c)?;
        let product = (2..=power).try_fold(zs.clone(), |product, _| convolve(&product, &zs))?;
        zseries_to_cseries(&product)
    }

    fn eval<K: Basis>(x: &Num<K>, c: &[Num<K>]) -> Result<Num<K>> {
        let (mut c0, mut c1) = match c {
            [] => bail!(Index, "index -2 is out of bounds for axis 0 with size 0"),
            [c0] => (c0.clone(), Num::from(0)),
            [.., c0, c1] => (c0.clone(), c1.clone()),
        };
        if let [lower @ .., _, _] = c
            && !lower.is_empty()
        {
            // Clenshaw's recursion
            let x2 = Num::from(2).mul(x)?;
            for c in lower.iter().rev() {
                (c0, c1) = (c.sub(&c1)?, c0.add(&c1.mul(&x2)?)?);
            }
        }
        c0.add(&c1.mul(x)?)
    }

    fn der_step(c: &NdArray) -> Result<NdArray> {
        let mut shape = c.shape().to_vec();
        shape[0] -= 1;
        let n = shape[0] as isize;
        let der = NdArray::zeros(shape, c.dtype())?;
        for j in (3..=n).rev() {
            let cj = row(c, j)?;
            set_row(&der, j - 1, number::multiply(&(2 * j).into(), &cj)?)?;
            let part = number::divide(&number::multiply(&j.into(), &cj)?, &(j - 2).into())?;
            add_to_row(c, j - 2, &part)?;
        }
        if n > 1 {
            set_row(&der, 1, number::multiply(&4.into(), &row(c, 2)?)?)?;
        }
        set_row(&der, 0, row(c, 1)?)?;
        Ok(der)
    }

    fn int_step(c: &NdArray) -> Result<NdArray> {
        let mut shape = c.shape().to_vec();
        let n = shape[0] as isize;
        shape[0] += 1;
        let int = NdArray::zeros(shape, c.dtype())?;
        set_row(&int, 0, number::multiply(&row(c, 0)?, &0.into())?)?;
        set_row(&int, 1, row(c, 0)?)?;
        if n > 1 {
            set_row(&int, 2, number::divide(&row(c, 1)?, &4.into())?)?;
        }
        for j in 2..n {
            let cj = row(c, j)?;
            set_row(&int, j + 1, number::divide(&cj, &(2 * (j + 1)).into())?)?;
            subtract_from_row(&int, j - 1, &number::divide(&cj, &(2 * (j - 1)).into())?)?;
        }
        Ok(int)
    }

    fn vander_fill(v: &NdArray, x: &NdArray, deg: usize) -> Result<()> {
        let x2 = umath::multiply(2, x)?;
        v.i(1)?.assign(x)?;
        for i in 2..=deg {
            let vi = v.i(i)?;
            ufuncs::MULTIPLY.call_into([v.i(i - 1)?.into(), (&x2).into()], &vi)?;
            ufuncs::SUBTRACT.call_into([(&vi).into(), v.i(i - 2)?.into()], &vi)?;
        }
        Ok(())
    }

    /// The matrix is scaled so that it is symmetric for a single member of the basis.
    fn companion_matrix(c: &NdArray, n: usize) -> Result<NdArray> {
        let mat = zeros([n, n], c.dtype())?;
        let scl = ones(n, DType::F64)?;
        scl.i(1..)?.set_i(.., FRAC_1_SQRT_2)?;
        let (top, bottom) = (diagonal_from(&mat, 1)?, diagonal_from(&mat, n)?);
        if c.dtype().num() == TypeNum::Object {
            // In an array of objects the root stays a NumPy scalar, and so do results with it.
            top.set_i(0, runtime().from_numpy_scalar(&Scalar::F64(FRAC_1_SQRT_2))?)?;
        } else {
            top.set_i(0, FRAC_1_SQRT_2)?;
        }
        top.set_i(1.., 0.5)?;
        bottom.assign(&top)?;
        let scaled = umath::multiply(monic(c)?, umath::true_divide(&scl, row(&scl, -1)?)?)?;
        let last = mat.i(s![.., -1])?;
        ufuncs::SUBTRACT
            .call_into([(&last).into(), umath::multiply(scaled, 0.5)?.into()], &last)?;
        Ok(mat)
    }
}

crate::basis_functions! {
    basis: ChebyshevBasis;
    series: "a Chebyshev series";
    constants: CHEBDOMAIN, CHEBZERO, CHEBONE, CHEBX = [0, 1];
    arithmetic: chebline, chebfromroots, chebadd, chebsub, chebmulx, chebmul, chebdiv, chebpow,
        chebpow_with, chebtrim, chebtrim_with;
    values: chebval, chebval_with, chebval2d, chebval3d, chebvalnd, chebgrid2d, chebgrid3d;
    calculus: chebder, chebder_with, chebint, chebint_with;
    fits: chebvander, chebvander2d, chebvander3d, chebfit, chebfit_with, chebcompanion, chebroots;
}

// ---- conversion ----

/// `np.asarray(c[i])`: a coefficient as an operand of functions that take series.
fn coefficient(c: &NdArray, i: isize) -> Result<NdArray> {
    let value = row(c, i)?;
    // Python's `bool` is no integer here, and `Operand` has no other place for it.
    match (&value, number::object_bool(&c.i(i)?)?) {
        (_, Some(v)) => Ok(NdArray::from_elem(v)),
        (value, None) => asarray(value.clone()),
    }
}

/// The Chebyshev series that is equal to a power series.
///
/// ```
/// use rustynumpy_polynomial::chebyshev::poly2cheb;
/// let c = poly2cheb([0, 1, 2, 3])?; // x + 2x² + 3x³
/// assert_eq!(c.to_vec::<f64>()?, [1.0, 3.25, 1.0, 0.75]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn poly2cheb(pol: impl IntoArray) -> Result<NdArray> {
    let pol = one_series(pol)?;
    (0..pol.size() as isize)
        .rev()
        .try_fold(asarray(CHEBZERO)?, |res, i| chebadd(chebmulx(res)?, coefficient(&pol, i)?))
}

/// The power series that is equal to a Chebyshev series.
///
/// ```
/// use rustynumpy_polynomial::chebyshev::cheb2poly;
/// let c = cheb2poly([0, 0, 0, 1])?; // T₃ = 4x³ - 3x
/// assert_eq!(c.to_vec::<f64>()?, [0.0, -3.0, 0.0, 4.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn cheb2poly(c: impl IntoArray) -> Result<NdArray> {
    let c = one_series(c)?;
    if c.size() < 3 {
        return Ok(c);
    }
    let (mut c0, mut c1) = (coefficient(&c, -2)?, coefficient(&c, -1)?);
    for i in (0..c.size() as isize - 2).rev() {
        let doubled = umath::multiply(polymulx(&c1)?, 2)?;
        (c0, c1) = (polysub(coefficient(&c, i)?, &c1)?, polyadd(&c0, doubled)?);
    }
    polyadd(c0, polymulx(c1)?)
}

// ---- interpolation and quadrature ----

/// The Chebyshev series of degree `deg` that is equal to `func` at the points
/// [`chebpts1(deg + 1)`](chebpts1): `chebinterpolate(func, deg)`.
///
/// `func` gets a vector of points and returns the values there. If it returns a matrix, every
/// column is a function of its own, and a column of the result. Python's `args`, further arguments
/// of `func`, are what a closure captures.
///
/// ```
/// use rustynumpy_core::umath;
/// use rustynumpy_polynomial::chebyshev::{chebinterpolate, chebval};
/// let c = chebinterpolate(|x| umath::exp(x), 12)?;
/// assert!((chebval(0.3, &c)?.item::<f64>()? - 0.3f64.exp()).abs() < 1e-13);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn chebinterpolate(
    mut func: impl FnMut(&NdArray) -> Result<NdArray>,
    deg: impl Into<Operand>,
) -> Result<NdArray> {
    let deg = deg.into();
    // Larger integers make an array of objects.
    if matches!(&deg, Operand::Weak(WeakScalar::Int(v)) if v.as_i64().is_none() && v.as_u64().is_none())
    {
        bail!(Type, "deg must be an int");
    }
    let deg = asarray(deg)?;
    if deg.ndim() > 0 || !deg.dtype().num().is_integer() {
        bail!(Type, "deg must be an int");
    }
    if truth_value(&deg.lt(0)?)? {
        bail!(Value, "expected deg >= 0");
    }
    let order = Operand::from(umath::add(&deg, 1)?);
    let x = chebpts1(order.clone())?;
    let y = func(&x)?;
    let c = dot(chebvander(&x, &deg)?.t(), y)?;
    let half = number::multiply(&0.5.into(), &order)?;
    if c.ndim() == 1 {
        set_row(&c, 0, number::divide(&row(&c, 0)?, &order)?)?;
    } else {
        let first = c.i(0)?;
        ufuncs::DIVIDE.call_into([(&first).into(), order], &first)?;
    }
    let others = c.i(1..)?;
    ufuncs::DIVIDE.call_into([(&others).into(), half], &others)?;
    Ok(c)
}

/// Options of [`Series::interpolate_with`].
#[derive(Clone, Debug, Default)]
pub struct InterpolateOpts {
    /// The interval on which the series is close to the function, by default `[-1, 1]`.
    pub domain: Option<Sequence>,
    #[doc(hidden)]
    pub __more: (),
}

impl Chebyshev {
    /// A series of degree `deg` that is close to `func` between -1 and 1:
    /// `Chebyshev.interpolate(func, deg)`. See [`chebinterpolate`].
    pub fn interpolate(
        func: impl FnMut(&NdArray) -> Result<NdArray>,
        deg: impl Into<Operand>,
    ) -> Result<Self> {
        Self::interpolate_with(func, deg, &InterpolateOpts::default())
    }

    /// `Chebyshev.interpolate(func, deg, domain)`
    ///
    /// ```
    /// use rustynumpy_core::umath;
    /// use rustynumpy_polynomial::chebyshev::{Chebyshev, InterpolateOpts};
    /// let opts = InterpolateOpts { domain: Some([0, 10].into()), ..Default::default() };
    /// let p = Chebyshev::interpolate_with(|x| umath::sin(x), 30, &opts)?;
    /// assert!((p.call(7.0)?.item::<f64>()? - 7f64.sin()).abs() < 1e-13);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn interpolate_with(
        mut func: impl FnMut(&NdArray) -> Result<NdArray>,
        deg: impl Into<Operand>,
        opts: &InterpolateOpts,
    ) -> Result<Self> {
        let window = Sequence::Array(NdArray::from(ChebyshevBasis::WINDOW));
        let domain =
            opts.domain.clone().unwrap_or_else(|| NdArray::from(ChebyshevBasis::DOMAIN).into());
        let mapped = |x: &NdArray| func(&mapdomain(x, window.clone(), domain.clone())?.to_array()?);
        let coef = chebinterpolate(mapped, deg)?;
        Self::new_with(coef, &SeriesOpts { domain: Some(domain), ..Default::default() })
    }
}

/// Points and weights of the Gauss-Chebyshev quadrature: `chebgauss(deg)`.
///
/// The sum of the weighted values at the points is the integral of `f(x) / sqrt(1 - x²)` from -1
/// to 1, exactly so for polynomials up to degree `2 * deg - 1`.
///
/// ```
/// use rustynumpy_polynomial::chebyshev::chebgauss;
/// let (x, w) = chebgauss(3)?;
/// let integral = (&x * &x * &w).sum(None)?.item::<f64>()?;
/// assert!((integral - std::f64::consts::FRAC_PI_2).abs() < 1e-15);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn chebgauss(deg: impl Into<Operand>) -> Result<(NdArray, NdArray)> {
    let deg = deg.into();
    if as_int(&deg, "deg")? <= 0 {
        bail!(Value, "deg must be a positive integer");
    }
    let deg = Operand::from(number::index(&deg)?);
    let odd = arange(1, number::multiply(&2.into(), &deg)?, 2)?;
    let n = odd.size();
    let scaled = umath::multiply(PI, odd)?;
    let x = umath::cos(umath::true_divide(scaled, number::multiply(&2.0.into(), &deg)?)?)?;
    let w = umath::multiply(ones(n, DType::F64)?, number::divide(&PI.into(), &deg)?)?;
    Ok((x, w))
}

/// The weight function `1 / (sqrt(1 + x) * sqrt(1 - x))` of the Chebyshev polynomials: products
/// of two different ones have the integral 0 from -1 to 1, if they are multiplied with it.
pub fn chebweight(x: impl Into<Operand>) -> Result<NdArray> {
    let x = x.into();
    let one = Operand::from(1.0);
    let left = number::settle(umath::sqrt(number::add(&one, &x)?)?)?;
    let right = number::settle(umath::sqrt(number::subtract(&one, &x)?)?)?;
    number::divide(&one, &number::multiply(&left, &right)?)?.to_array()
}

/// The number of points, which may be a float that is a whole number.
fn number_of_points(npts: Operand, least: i64) -> Result<PyInt> {
    let (n, is_int) = number::to_int(&npts)?;
    if !is_int {
        bail!(Value, "npts must be integer");
    }
    if n.cmp_i64(least).is_lt() {
        bail!(Value, "npts must be >= {least}");
    }
    Ok(n)
}

/// The Chebyshev points of the first kind, which are the roots of the polynomial of degree
/// `npts`: `chebpts1(npts)`.
pub fn chebpts1(npts: impl Into<Operand>) -> Result<NdArray> {
    let n = Operand::from(number_of_points(npts.into(), 1)?);
    let step = number::divide(&FRAC_PI_2.into(), &n)?;
    let start = number::add(&number::negative(&n)?, &1.into())?;
    let numerators = arange(start, number::add(&n, &1.into())?, 2)?;
    umath::sin(umath::multiply(step, numerators)?)
}

/// The Chebyshev points of the second kind, where the polynomial of degree `npts - 1` is 1 or -1:
/// `chebpts2(npts)`.
pub fn chebpts2(npts: impl Into<Operand>) -> Result<NdArray> {
    let Some(n) = number_of_points(npts.into(), 2)?.as_i64() else {
        bail!(Value, "Maximum allowed size exceeded");
    };
    umath::cos(linspace(-PI, 0, n as isize)?)
}

// ---- z-series ----

/// `_cseries_to_zseries`: the z-series of a Chebyshev series, a vector with coefficients from
/// degree `-n` to degree `n`.
pub fn cseries_to_zseries(c: &NdArray) -> Result<NdArray> {
    let n = c.size();
    if n == 0 {
        bail!(Value, "negative dimensions are not allowed");
    }
    let zs = zeros(2 * n - 1, c.dtype())?;
    zs.i(n - 1..)?.assign(&umath::true_divide(c, 2)?)?;
    umath::add(&zs, zs.i(s![..; -1])?)
}

/// `_zseries_to_cseries`: the Chebyshev series of a symmetric z-series.
pub fn zseries_to_cseries(zs: &NdArray) -> Result<NdArray> {
    let n = zs.size().div_ceil(2);
    if n == 0 {
        return zs.copy();
    }
    let c = zs.i(n - 1..)?.copy()?;
    let others = c.i(1..n)?;
    ufuncs::MULTIPLY.call_into([(&others).into(), 2.into()], &others)?;
    Ok(c)
}

/// `_zseries_mul`: the product of two z-series.
pub fn zseries_mul(z1: &NdArray, z2: &NdArray) -> Result<NdArray> {
    convolve(z1, z2)
}

/// `_zseries_div`: quotient and remainder of two z-series, which are symmetric or antisymmetric.
///
/// The symmetry is used: coefficients are eliminated from both ends at the same time.
pub fn zseries_div(z1: &NdArray, z2: &NdArray) -> Result<(NdArray, NdArray)> {
    let (z1, z2) = (z1.copy()?, z2.copy()?);
    let divide_by = |a: &NdArray, b: Operand| ufuncs::DIVIDE.call_into([a.into(), b], a);
    if z2.size() == 1 {
        divide_by(&z1, z2.into())?;
        let zero = umath::multiply(z1.i(..1)?, 0)?;
        return Ok((z1, zero));
    }
    if z1.size() < z2.size() {
        return Ok((umath::multiply(z1.i(..1)?, 0)?, z1));
    }
    let steps = z1.size() - z2.size();
    let scl = row(&z2, 0)?;
    divide_by(&z2, scl.clone())?;
    let quotient = NdArray::zeros(steps + 1, z1.dtype())?;
    let subtract_at = |i: usize, product: &NdArray| {
        let part = z1.i(i..i + z2.size())?;
        ufuncs::SUBTRACT.call_into([(&part).into(), product.into()], &part)
    };
    let (mut i, mut j) = (0, steps);
    while i < j {
        let r = row(&z1, i as isize)?;
        set_row(&quotient, i as isize, r.clone())?;
        set_row(&quotient, j as isize, r.clone())?;
        let product = umath::multiply(r, &z2)?;
        subtract_at(i, &product)?;
        subtract_at(j, &product)?;
        i += 1;
        j -= 1;
    }
    let r = row(&z1, i as isize)?;
    set_row(&quotient, i as isize, r.clone())?;
    subtract_at(i, &umath::multiply(r, &z2)?)?;
    divide_by(&quotient, scl)?;
    let remainder = z1.i(i + 1..i + z2.size() - 1)?.copy()?;
    Ok((quotient, remainder))
}

/// `(-n, ..., n) * 2`
fn doubled_degrees(n: usize) -> Result<NdArray> {
    let n = n as isize;
    umath::multiply(arange(-n, n + 1, 1)?, 2)
}

/// The z-series of `z - 1/z`.
fn differential(dtype: &DType) -> Result<NdArray> {
    asarray([-1i64, 0, 1])?.astype(dtype)
}

/// `_zseries_der`: the derivative with respect to x of a z-series with an odd number of
/// coefficients. Unlike in NumPy, the argument stays as it is.
pub fn zseries_der(zs: &NdArray) -> Result<NdArray> {
    let zs = zs.copy()?;
    let degrees = doubled_degrees(zs.size() / 2)?;
    ufuncs::MULTIPLY.call_into([(&zs).into(), degrees.into()], &zs)?;
    Ok(zseries_div(&zs, &differential(zs.dtype())?)?.0)
}

/// `_zseries_int`: the integral with respect to x of a z-series with an odd number of
/// coefficients. Its constant is 0.
pub fn zseries_int(zs: &NdArray) -> Result<NdArray> {
    let n = 1 + zs.size() / 2;
    let zs = zseries_mul(zs, &differential(zs.dtype())?)?;
    let degrees = doubled_degrees(n)?;
    for (part, by) in [(zs.i(..n)?, degrees.i(..n)?), (zs.i(n + 1..)?, degrees.i(n + 1..)?)] {
        ufuncs::DIVIDE.call_into([(&part).into(), by.into()], &part)?;
    }
    set_row(&zs, n as isize, 0.into())?;
    Ok(zs)
}

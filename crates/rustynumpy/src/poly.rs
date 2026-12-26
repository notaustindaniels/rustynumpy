//! Polynomials with the highest power first (`numpy/lib/_polynomial_impl.py`).

use crate::args::{Integer, IntoInteger, NewAxis, Number, Operand, options::options};
use crate::error::{Result, unwrap};
use crate::linalg::{eigvals, inv, lstsq};
use crate::math::{c64, c128, f16};
use crate::polynomial::FitStatus;
use crate::polynomial::format::between_parentheses;
use crate::polynomial::operands::{Argument, Evaluate, Operative};
use crate::polynomial::solving::{check_points, real_if_possible};
use crate::warnings::{WarningKind, warn};
use crate::{Array, ArrayLike, ArrayView, Element, IsClose, Kind, ufunc};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::format::scalar::format_g;
use std::fmt;
use std::ops::*;

/// `np.polyval(p, x)`: the value of a polynomial at some points.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::polyval([3, 0, 1], 5)?, 76); // 3 * 5**2 + 1
/// assert_eq!(np::polyval([3, 0, 1], [0, 1, 2])?, [1, 4, 13]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The first coefficient is that of the highest power, as in all functions here. Those of
/// [`np::polynomial`](crate::polynomial) begin with the lowest one.
///
/// # Errors
/// If something does not consist of numbers.
#[track_caller]
pub fn polyval(p: impl ArrayLike, x: impl ArrayLike) -> Result<Array> {
    Ok(value(&p.asarray(), &x.asarray())?)
}

fn value(p: &ArrayView<'_>, x: &ArrayView<'_>) -> engine::Result<Array> {
    let mut y = crate::zeros_like(x, ())?;
    for c in p.rows()? {
        y = crate::add(crate::multiply(y, x)?, c)?;
    }
    Ok(y)
}

/// `np.polyadd(a1, a2)`: the sum of two polynomials.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::polyadd([1, 2], [9, 5, 4])?, [9, 6, 6]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If one of them has more than one dimension or does not consist of numbers.
#[track_caller]
pub fn polyadd(a1: impl ArrayLike, a2: impl ArrayLike) -> Result<Array> {
    let (a1, a2) = same_degree(a1.asarray(), a2.asarray())?;
    crate::add(a1, a2)
}

/// `np.polysub(a1, a2)`: the difference of two polynomials.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::polysub([2, 10, -2], [3, 10, -4])?, [-1, 0, 2]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If one of them has more than one dimension or does not consist of numbers.
#[track_caller]
pub fn polysub(a1: impl ArrayLike, a2: impl ArrayLike) -> Result<Array> {
    let (a1, a2) = same_degree(a1.asarray(), a2.asarray())?;
    crate::subtract(a1, a2)
}

/// Fills the shorter list of coefficients up with zeros.
fn same_degree<'a>(
    a1: ArrayView<'a>,
    a2: ArrayView<'a>,
) -> engine::Result<(ArrayView<'a>, ArrayView<'a>)> {
    let (a1, a2) = (crate::atleast_1d(a1), crate::atleast_1d(a2));
    let len = a1.shape()[0].max(a2.shape()[0]);
    let fill = |a: ArrayView<'a>| -> engine::Result<ArrayView<'a>> {
        match len - a.shape()[0] {
            0 => Ok(a),
            missing => {
                let zeros = crate::zeros(missing, a.dtype())?;
                Ok(crate::concatenate((zeros, a), 0)?.into())
            }
        }
    };
    Ok((fill(a1)?, fill(a2)?))
}

/// `np.polymul(a1, a2)`: the product of two polynomials.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::polymul([1, 2, 3], [9, 5, 1])?, [9, 23, 38, 17, 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If one of them has more than one dimension or does not consist of numbers.
#[track_caller]
pub fn polymul(a1: impl ArrayLike, a2: impl ArrayLike) -> Result<Array> {
    Ok(product(&a1.asarray(), &a2.asarray())?)
}

fn product(a1: &ArrayView<'_>, a2: &ArrayView<'_>) -> engine::Result<Array> {
    Ok(crate::convolve(significant(a1)?, significant(a2)?, ())?)
}

/// The coefficients from the first one that is not 0, but at least one.
fn significant(c: &ArrayView<'_>) -> engine::Result<Array> {
    let c = crate::atleast_1d(c);
    if c.ndim() > 1 {
        return Err(Error::value("Polynomial must be 1d only."));
    }
    match crate::flatnonzero(&c)?.to_vec::<usize>()?.first() {
        Some(&first) => Ok(c.get(first..)?.into_owned()),
        None => Ok(crate::zeros(1, c.dtype())?),
    }
}

/// `np.polydiv(u, v)`: the quotient of two polynomials, and what remains.
///
/// ```
/// # use rustynumpy as np;
/// let (quotient, rest) = np::polydiv([3, 5, 2], [2, 1])?;
/// assert_eq!((quotient, rest), (np::array([1.5, 1.75]), np::array([0.25])));
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If one of them has more than one dimension or does not consist of numbers.
#[track_caller]
pub fn polydiv(u: impl ArrayLike, v: impl ArrayLike) -> Result<(Array, Array)> {
    Ok(quotient(&u.asarray(), &v.asarray())?)
}

fn quotient(u: &ArrayView<'_>, v: &ArrayView<'_>) -> engine::Result<(Array, Array)> {
    let u = crate::add(crate::atleast_1d(u), 0.0)?;
    let v = crate::add(crate::atleast_1d(v), 0.0)?;
    let ([rows], [n]) = (u.dims()?, v.dims()?);
    let dtype = crate::add(u.get(0)?, v.get(0)?)?.dtype();
    let places = (rows + 1).saturating_sub(n);
    let scale = 1.0 / v.get(0)?;
    let mut quotient = crate::zeros(places.max(1), &dtype)?;
    let mut rest = u.astype(&dtype)?;
    for k in 0..places {
        let factor = &scale * rest.get(k)?;
        *rest.slice_mut(k..k + n)? -= &factor * &v;
        quotient.set(k, factor)?;
    }
    let precise = IsClose::new().rtol(1e-14);
    let mut start = 0;
    while start + 1 < rows && crate::allclose(rest.get(start)?, 0, precise.clone())? {
        start += 1;
    }
    Ok((quotient, rest.get(start..)?.into_owned()))
}

/// `np.polyder(p, m)`: the derivative of a polynomial, or the one of the order `m`.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::polyder([1, 1, 1, 1], ())?, [3, 2, 1]);
/// assert_eq!(np::polyder([1, 1, 1, 1], 2)?, [6, 2]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If `m` is negative, or `p` does not have one dimension.
#[track_caller]
pub fn polyder(p: impl ArrayLike, m: impl IntoInteger) -> Result<Array> {
    let p = p.asarray();
    Ok(derivative(p.view(), m.into_integer().unwrap_or(1))?)
}

fn derivative(p: ArrayView<'_>, m: isize) -> engine::Result<Array> {
    if m < 0 {
        return Err(Error::value(
            "Order of derivative must be positive (see polyint)",
        ));
    }
    let [mut len] = p.dims()?;
    let mut p = p.into_owned();
    for _ in 0..m.min(len as isize) {
        len -= 1;
        p = crate::multiply(p.get(..len)?, exponents(len))?;
    }
    Ok(p)
}

/// The numbers from `n` to 1.
fn exponents(n: usize) -> Array {
    Array::of_vec((1..=n as i64).rev().collect::<Vec<_>>())
}

options! {
    /// Options of [`np::polyfit`](polyfit) and the similar functions of
    /// [`np::polynomial`](crate::polynomial). `rcond` can also be given directly.
    Polyfit from value(rcond: f64) {
        /// `rcond=`: singular values of the equations that are smaller than this times the largest
        /// one count as 0. By default, this is the precision of the dtype times the number of
        /// points.
        rcond: some(f64);
        /// `w=`: weights for the distances of the points, before these are squared. For errors with
        /// a normal distribution, `1 / sigma` is right.
        w: array;
    }
}

/// `np.polyfit(x, y, deg, rcond, w)`: the polynomial of the degree `deg` that is as close as
/// possible to the values `y` at the points `x`.
///
/// ```
/// # use rustynumpy as np;
/// let x = np::arange(5)?;
/// let line = np::polyfit(&x, [1.0, 2.9, 5.1, 7.0, 9.0], 1, ())?;
/// assert!(np::allclose(line, [2.01, 0.98], ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The sum of the squares of the distances is as small as possible. If `y` has two dimensions, each
/// column is for another polynomial, which are the columns of the result. In Python, other
/// arguments change the result, for which there are functions here:
///
/// | Python | Rust |
/// |---|---|
/// | `full=True` | [`np::polyfit_full`](polyfit_full) |
/// | `cov=True` | [`np::polyfit_cov`](polyfit_cov) |
/// | `cov='unscaled'` | [`np::polyfit_cov_unscaled`](polyfit_cov_unscaled) |
///
/// This is a `RankWarning` if the points do not determine the polynomial. For new programs, NumPy
/// recommends [`Polynomial::fit`](crate::polynomial::Polynomial::fit), which is more precise.
///
/// # Errors
/// If the points do not have one dimension or there are none, the shapes do not fit together, or
/// the degree is negative.
#[track_caller]
pub fn polyfit(
    x: impl ArrayLike,
    y: impl ArrayLike,
    deg: impl Integer,
    options: impl Into<Polyfit>,
) -> Result<Array> {
    let equations = Equations::new(&x.asarray(), &y.asarray(), deg.to_isize(), &options.into())?;
    let (coef, status) = equations.solve()?;
    equations.warn_if_poor(&status);
    Ok(coef)
}

/// `np.polyfit(x, y, deg, rcond, full=True, w=w)`: the result of [`np::polyfit`](polyfit) and
/// details about the calculation.
///
/// ```
/// # use rustynumpy as np;
/// let (line, status) = np::polyfit_full([0, 1, 2], [0, 1, 0], 1, ())?;
/// assert!(np::allclose(line, [0.0, 1.0 / 3.0], ())?);
/// assert!(np::allclose(status.residuals, [2.0 / 3.0], ())?);
/// assert_eq!(status.rank, 2);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// The same as those of [`np::polyfit`](polyfit).
#[track_caller]
pub fn polyfit_full(
    x: impl ArrayLike,
    y: impl ArrayLike,
    deg: impl Integer,
    options: impl Into<Polyfit>,
) -> Result<(Array, FitStatus)> {
    let equations = Equations::new(&x.asarray(), &y.asarray(), deg.to_isize(), &options.into())?;
    Ok(equations.solve()?)
}

/// `np.polyfit(x, y, deg, rcond, w=w, cov=True)`: the result of [`np::polyfit`](polyfit) and the
/// covariance matrix of the coefficients, whose diagonal has their variances.
///
/// ```
/// # use rustynumpy as np;
/// let (line, cov) = np::polyfit_cov([0, 1, 2, 3], [0.0, 1.1, 1.9, 3.0], 1, ())?;
/// let variances = np::diag(&cov, ())?;
/// assert!(np::allclose(line, [0.98, 0.03], ())?);
/// assert!(np::allclose(variances, [0.0018, 0.0063], ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The matrix is scaled as if the errors of the values were not known, except for their ratios. If
/// `y` has two dimensions, there is a matrix `cov[.., .., i]` for each column.
///
/// # Errors
/// The same as those of [`np::polyfit`](polyfit), or if there are not more points than
/// coefficients.
#[track_caller]
pub fn polyfit_cov(
    x: impl ArrayLike,
    y: impl ArrayLike,
    deg: impl Integer,
    options: impl Into<Polyfit>,
) -> Result<(Array, Array)> {
    let equations = Equations::new(&x.asarray(), &y.asarray(), deg.to_isize(), &options.into())?;
    let (coef, status) = equations.solve()?;
    equations.warn_if_poor(&status);
    let cov = equations.covariance()?;
    let [points, unknowns] = equations.matrix.dims()?;
    if points <= unknowns {
        return Err(Error::value(
            "the number of data points must exceed order to scale the covariance matrix",
        ))?;
    }
    Ok((coef, cov * (status.residuals / (points - unknowns))))
}

/// `np.polyfit(x, y, deg, rcond, w=w, cov='unscaled')`: the result of [`np::polyfit`](polyfit) and
/// the covariance matrix of the coefficients, if the weights are the inverses of the errors.
///
/// # Errors
/// The same as those of [`np::polyfit`](polyfit).
#[track_caller]
pub fn polyfit_cov_unscaled(
    x: impl ArrayLike,
    y: impl ArrayLike,
    deg: impl Integer,
    options: impl Into<Polyfit>,
) -> Result<(Array, Array)> {
    let equations = Equations::new(&x.asarray(), &y.asarray(), deg.to_isize(), &options.into())?;
    let (coef, status) = equations.solve()?;
    equations.warn_if_poor(&status);
    Ok((coef, equations.covariance()?))
}

/// The equations `matrix @ (coef * scale) == values` for the coefficients of a polynomial.
struct Equations {
    matrix: Array,
    values: Array,
    scale: Array,
    rcond: f64,
}

impl Equations {
    fn new(
        x: &ArrayView<'_>,
        y: &ArrayView<'_>,
        deg: isize,
        options: &Polyfit,
    ) -> engine::Result<Equations> {
        let x = crate::add(x, 0.0)?;
        let mut values = crate::add(y, 0.0)?;
        if deg < 0 {
            return Err(Error::value("expected deg >= 0"));
        }
        check_points(&x, &values)?;
        let mut matrix = crate::vander(&x, deg + 1)?;
        if let Some(w) = options.weights(
            x.size(),
            "expected a 1-d array for weights",
            "expected w and y to have the same length",
        )? {
            let column = w.get((.., NewAxis))?;
            matrix *= &column;
            values *= if values.ndim() == 2 { &column } else { &w };
        }
        let scale = crate::sqrt((&matrix * &matrix).sum(0)?)?;
        matrix /= &scale;
        Ok(Equations {
            matrix,
            values,
            scale,
            rcond: options.precision(&x)?,
        })
    }

    fn solve(&self) -> engine::Result<(Array, FitStatus)> {
        let solution = lstsq(&self.matrix, &self.values, self.rcond)?;
        let coef = (solution.x.t() / &self.scale).t().into_owned();
        let status = FitStatus {
            residuals: solution.residuals,
            rank: solution.rank,
            singular_values: solution.s,
            rcond: self.rcond,
        };
        Ok((coef, status))
    }

    fn warn_if_poor(&self, status: &FitStatus) {
        if status.rank != self.scale.size() {
            warn(WarningKind::Rank, "Polyfit may be poorly conditioned");
        }
    }

    /// The covariance matrix of the coefficients, before it is scaled. With several columns of
    /// values, there is a new last axis for them.
    fn covariance(&self) -> engine::Result<Array> {
        let inverse = inv(crate::dot(self.matrix.t(), &self.matrix)?)?;
        let cov = inverse / crate::outer(&self.scale, &self.scale)?;
        Ok(match self.values.ndim() {
            1 => cov,
            _ => cov.get((.., .., NewAxis))?.into_owned(),
        })
    }
}

options! {
    /// Options of [`np::polyint`](polyint). The number of integrations can also be given directly.
    Polyint from integer(m) {
        /// `m=`: how many times to integrate.
        m: integer = 1;
        /// `k=`: the constants: that of the first integration, that of the second one, and so on.
        /// A single one is used for all.
        k: array;
    }
}

/// `np.polyint(p, m, k)`: an integral of a polynomial.
///
/// ```
/// # use rustynumpy as np;
/// use np::Polyint;
/// assert_eq!(np::polyint([3, 2, 1], ())?, [1, 1, 1, 0]);
/// assert_eq!(np::polyint([3, 2, 1], Polyint::new().k(5))?, [1, 1, 1, 5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If `m` is negative or larger than the number of constants, or `p` does not have one dimension.
#[track_caller]
pub fn polyint(p: impl ArrayLike, options: impl Into<Polyint>) -> Result<Array> {
    Ok(integral(p.asarray(), options.into())?)
}

fn integral(p: ArrayView<'_>, options: Polyint) -> engine::Result<Array> {
    let Ok(m) = usize::try_from(options.m) else {
        return Err(Error::value(
            "Order of integral must be positive (see polyder)",
        ));
    };
    let mut constants = match &options.k {
        Some(k) => crate::atleast_1d(k),
        None => crate::zeros(m, ())?.into(),
    };
    if constants.shape()[0] == 1 && m > 1 {
        constants = (constants.get(0)? * crate::ones(m, ())?).into();
    }
    if constants.shape()[0] < m {
        return Err(Error::value(
            "k must be a scalar or a rank-1 array of length 1 or >m.",
        ));
    }
    let [mut len] = p.dims()?;
    let mut p = p.into_owned();
    for i in 0..m {
        let raised = crate::divide(&p, exponents(len))?;
        p = crate::concatenate((raised, constants.get(i..i + 1)?), 0)?;
        len += 1;
    }
    Ok(p)
}

/// `np.poly(seq_of_zeros)`: the polynomial with these roots, or the characteristic polynomial of a
/// square matrix.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::poly([1, 2])?, [1, -3, 2]); // (x - 1) (x - 2)
/// assert!(np::allclose(np::poly([[0.0, 1.0], [1.0, 0.0]])?, [1, 0, -1], ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If this is neither a list of numbers nor a square matrix.
#[track_caller]
pub fn poly(seq_of_zeros: impl ArrayLike) -> Result<Array> {
    let zeros = crate::atleast_1d(seq_of_zeros.asarray());
    let zeros = match *zeros.shape() {
        [n, m] if n == m && n > 0 => eigvals(&zeros)?,
        [_] => {
            let letter = zeros.dtype().char().to_string();
            zeros.astype(&crate::mintypecode(&letter, ())?.to_string())?
        }
        _ => {
            return Err(Error::value(
                "input must be 1d or non-empty square 2d array.",
            ))?;
        }
    };
    if zeros.size() == 0 {
        return Ok(crate::array(1.0));
    }
    let mut c = crate::ones(1, zeros.dtype())?;
    for zero in zeros.rows()? {
        let factor = crate::stack([crate::ones((), zeros.dtype())?, -zero], ())?;
        c = crate::convolve(c, factor, ())?;
    }
    if c.dtype().kind() == Kind::Complex {
        // The coefficients are real if there is the conjugate of each root, too.
        let zeros = zeros.astype(crate::complex128)?;
        if crate::sort(&zeros, ())? == crate::sort(crate::conjugate(&zeros)?, ())? {
            c = c.real()?.copy()?;
        }
    }
    Ok(c)
}

/// `np.roots(p)`: the roots of a polynomial.
///
/// ```
/// # use rustynumpy as np;
/// let roots = np::roots([1, -3, 2])?; // x**2 - 3 x + 2
/// assert!(np::allclose(np::sort(roots, ())?, [1, 2], ())?);
/// assert!(np::allclose(np::roots([1, 0, 1])?.imag()?, [1, -1], ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// They are real numbers if none of them is complex.
///
/// # Errors
/// If the coefficients have more than one dimension, or one of them is infinite or not a number.
#[track_caller]
pub fn roots(p: impl ArrayLike) -> Result<Array> {
    let p = crate::atleast_1d(p.asarray());
    if p.ndim() != 1 {
        return Err(Error::value("Input must be a rank-1 array."))?;
    }
    let places = crate::flatnonzero(&p)?.to_vec::<usize>()?;
    let (Some(&first), Some(&last)) = (places.first(), places.last()) else {
        return crate::zeros(0, ());
    };
    let zeros_at_end = p.size() - 1 - last;
    let mut p = p.get(first..=last)?;
    if !matches!(p.dtype().kind(), Kind::Float | Kind::Complex) {
        p = p.astype(crate::float64)?.into();
    }
    let roots = match p.size() - 1 {
        0 => crate::zeros(0, ())?,
        n => {
            let mut companion = crate::zeros((n, n), p.dtype())?;
            companion.view_mut()?.into_diagonal(-1)?.fill(1)?;
            companion.set(0, -p.get(1..)? / p.get(0)?)?;
            real_if_possible(eigvals(&companion)?, &companion)?
        }
    };
    let zeros = crate::zeros(zeros_at_end, roots.dtype())?;
    crate::concatenate((roots, zeros), 0)
}

/// `np.poly1d(c)`: a polynomial, given by its coefficients, with that of the highest power first.
///
/// ```
/// # use rustynumpy as np;
/// let p = np::poly1d([1, 2, 3])?; // x**2 + 2 x + 3
/// assert_eq!(p.eval(0.5)?, 4.25);
/// assert_eq!((&p * &p).coeffs(), [1, 4, 10, 12, 9]);
/// let (quotient, rest) = np::poly1d([1, 0, 1])? / np::poly1d([1, 1])?;
/// assert_eq!(quotient.coeffs(), [1, -1]);
/// assert_eq!(rest.coeffs(), [2]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Zeros at the beginning are left out. For other options than in Python, there are functions:
///
/// | Python | Rust |
/// |---|---|
/// | `np.poly1d(r, True)` | `np::poly1d(np::poly(r)?)?` |
/// | `np.poly1d(c, variable='z')` | `np::poly1d(c)?.with_variable("z")` |
///
/// For new programs, NumPy recommends [`Polynomial`](crate::polynomial::Polynomial), which begins
/// with the lowest power.
///
/// # Errors
/// If the coefficients have more than one dimension.
#[track_caller]
pub fn poly1d(c: impl ArrayLike) -> Result<Poly1d> {
    Ok(Poly1d::from_coefficients(&c.asarray())?)
}

/// A polynomial, which [`np::poly1d`](poly1d) makes.
///
/// `+`, `-` and `*` accept another one, a number, or a list of coefficients. A number divides the
/// coefficients, and another polynomial gives the quotient and what remains.
///
/// `{}` prints it with the exponents in a line above, and `{:?}` like `repr` in Python:
///
/// ```
/// # use rustynumpy as np;
/// let p = np::poly1d([1, 2, 3])?;
/// assert_eq!(p.to_string(), "   2\n1 x + 2 x + 3");
/// assert_eq!(format!("{p:?}"), "poly1d([1, 2, 3])");
/// # Ok::<(), np::Error>(())
/// ```
#[derive(Clone)]
pub struct Poly1d {
    coeffs: Array,
    variable: String,
}

impl Poly1d {
    fn from_coefficients(c: &ArrayView<'_>) -> engine::Result<Poly1d> {
        Ok(Poly1d {
            coeffs: significant(c)?,
            variable: "x".to_owned(),
        })
    }

    /// `np.poly1d(c, variable=name)`: the same polynomial with another name of the variable, which
    /// appears in the text. The results of calculations have the name `x` again.
    pub fn with_variable(self, name: impl Into<String>) -> Poly1d {
        Poly1d {
            variable: name.into(),
            ..self
        }
    }

    /// `p.coeffs`: the coefficients, with that of the highest power first.
    #[doc(alias = "c", alias = "coef", alias = "coefficients")]
    pub fn coeffs(&self) -> ArrayView<'_> {
        self.coeffs.view()
    }

    /// `p.order`: the highest exponent.
    #[doc(alias = "o", alias = "len")]
    pub fn order(&self) -> usize {
        self.coeffs.size() - 1
    }

    /// `p.roots`: the points where the polynomial is 0. See [`np::roots`](roots).
    ///
    /// # Errors
    /// If a coefficient is infinite or not a number.
    #[doc(alias = "r")]
    #[track_caller]
    pub fn roots(&self) -> Result<Array> {
        roots(&self.coeffs)
    }

    /// `p.variable`: the name of the variable in texts.
    pub fn variable(&self) -> &str {
        &self.variable
    }

    /// `p(x)`: the values of the polynomial at some points. If `x` is another `Poly1d`, that one
    /// takes the place of the variable, and the result is a polynomial.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let p = np::poly1d([1, 0, 1])?; // x**2 + 1
    /// assert_eq!(p.eval([1, 2])?, [2, 5]);
    /// assert_eq!(p.eval(np::poly1d([1, 1])?)?.coeffs(), [1, 2, 2]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If these are no numbers.
    #[track_caller]
    pub fn eval<X: Argument<Poly1d>>(&self, x: X) -> Result<X::Values> {
        x.evaluate(self)
    }

    /// `p.deriv(m)`: the derivative, or the one of the order `m`.
    ///
    /// # Errors
    /// If `m` is negative.
    #[track_caller]
    pub fn deriv(&self, m: impl IntoInteger) -> Result<Poly1d> {
        poly1d(polyder(&self.coeffs, m)?)
    }

    /// `p.integ(m, k)`: an integral. The options are those of [`np::polyint`](polyint).
    ///
    /// # Errors
    /// If `m` is negative or larger than the number of constants.
    #[track_caller]
    pub fn integ(&self, options: impl Into<Polyint>) -> Result<Poly1d> {
        poly1d(polyint(&self.coeffs, options)?)
    }

    /// `p[power]`: the coefficient of a power, which is 0 if there is none.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let p = np::poly1d([1, 2, 3])?;
    /// assert_eq!(p.get(0), 3);
    /// assert_eq!(p.get(7), 0);
    /// # Ok::<(), np::Error>(())
    /// ```
    pub fn get(&self, power: impl Integer) -> Array {
        let place = usize::try_from(power.to_isize())
            .ok()
            .and_then(|power| self.order().checked_sub(power));
        let c = match place {
            Some(place) => self.coeffs.get(place).map(ArrayView::into_owned),
            None => crate::zeros((), self.coeffs.dtype()),
        };
        unwrap(c.map_err(Error::from))
    }

    /// `p[power] = c`: replaces the coefficient of a power.
    ///
    /// # Errors
    /// If the exponent is negative, or `c` is no single number.
    #[track_caller]
    pub fn set(&mut self, power: impl Integer, c: impl ArrayLike) -> Result<()> {
        let Ok(power) = usize::try_from(power.to_isize()) else {
            return Err(Error::value("Does not support negative powers."))?;
        };
        if power > self.order() {
            let zeros = crate::zeros(power - self.order(), self.coeffs.dtype())?;
            self.coeffs = crate::concatenate((zeros, &self.coeffs), 0)?;
        }
        self.coeffs.set(self.order() - power, c)
    }

    /// `p ** n`
    ///
    /// # Panics
    /// If the exponent is negative.
    #[track_caller]
    pub fn pow(&self, exponent: impl Integer) -> Poly1d {
        unwrap(self.power(exponent.to_isize()))
    }

    fn power(&self, exponent: isize) -> engine::Result<Poly1d> {
        if exponent < 0 {
            return Err(Error::value("Power to non-negative integers only."));
        }
        let mut result = crate::array([1]);
        for _ in 0..exponent {
            result = product(&self.coeffs, &result)?;
        }
        Poly1d::from_coefficients(&result)
    }

    fn sum(&self, other: Operand<'_>) -> engine::Result<Poly1d> {
        let sum = polyadd(&self.coeffs, significant(&other.into_view())?)?;
        Poly1d::from_coefficients(&sum)
    }

    fn difference(&self, other: Operand<'_>) -> engine::Result<Poly1d> {
        let difference = polysub(&self.coeffs, significant(&other.into_view())?)?;
        Poly1d::from_coefficients(&difference)
    }

    fn difference_from(&self, other: Operand<'_>) -> engine::Result<Poly1d> {
        Poly1d::from_coefficients(&other.into_view())?.difference(self.coeffs.operand())
    }

    fn product(&self, other: Operand<'_>) -> engine::Result<Poly1d> {
        let coeffs = match other {
            // The number adapts to the dtype.
            Operand::Number(_) => ufunc::binary(&ufunc::MULTIPLY, self.coeffs.operand(), other)?,
            other => product(&self.coeffs, &other.into_view())?,
        };
        Poly1d::from_coefficients(&coeffs)
    }

    fn quotient(&self, number: Operand<'_>) -> engine::Result<Poly1d> {
        let coeffs = ufunc::binary(&ufunc::DIVIDE, self.coeffs.operand(), number)?;
        Poly1d::from_coefficients(&coeffs)
    }

    fn divided(&self, other: &Poly1d) -> engine::Result<(Poly1d, Poly1d)> {
        let (quotient, rest) = quotient(&self.coeffs, &other.coeffs)?;
        Ok((
            Poly1d::from_coefficients(&quotient)?,
            Poly1d::from_coefficients(&rest)?,
        ))
    }
}

impl Evaluate for Poly1d {
    fn values(&self, x: Operand<'_>) -> engine::Result<Array> {
        value(&self.coeffs, &x.into_view())
    }
}

/// The polynomial takes the place of the variable.
impl Argument<Poly1d> for Poly1d {
    type Values = Poly1d;

    #[track_caller]
    fn evaluate(&self, polynomial: &Poly1d) -> Result<Poly1d> {
        let mut y = self.product(Operand::Number(Number::Int(0)))?;
        for c in polynomial.coeffs.rows()? {
            y = y.product(self.coeffs.operand())?.sum(c.operand())?;
        }
        Ok(y)
    }
}

impl Argument<Poly1d> for &Poly1d {
    type Values = Poly1d;

    #[track_caller]
    fn evaluate(&self, polynomial: &Poly1d) -> Result<Poly1d> {
        (**self).evaluate(polynomial)
    }
}

impl Operative<Poly1d> for Poly1d {
    fn coefficients(&self, _: &Poly1d) -> engine::Result<Operand<'_>> {
        Ok(self.coeffs.operand())
    }
}

impl Operative<Poly1d> for &Poly1d {
    fn coefficients(&self, _: &Poly1d) -> engine::Result<Operand<'_>> {
        Ok(self.coeffs.operand())
    }
}

/// `p == q`: whether the coefficients are equal.
impl PartialEq for Poly1d {
    fn eq(&self, other: &Poly1d) -> bool {
        self.coeffs == other.coeffs
    }
}

macro_rules! operators {
    ($($Op:ident $op:ident $OpAssign:ident $op_assign:ident $symbol:literal $method:ident;)*) => {$(
        operators!(@polynomial $Op $op $symbol $method: Poly1d, &Poly1d);
        operators!(@number $Op $op $method: i64 f64 f16 c64 c128);

        #[doc = concat!("`p ", $symbol, "= q`")]
        ///
        /// # Panics
        /// If `q` has more than one dimension.
        impl<R: Operative<Poly1d>> $OpAssign<R> for Poly1d {
            #[track_caller]
            fn $op_assign(&mut self, other: R) {
                *self = (&*self).$op(other);
            }
        }
    )*};
    (@polynomial $Op:ident $op:ident $symbol:literal $method:ident: $($t:ty),*) => {$(
        #[doc = concat!("`p ", $symbol, " q`")]
        ///
        /// # Panics
        /// If `q` has more than one dimension.
        impl<R: Operative<Poly1d>> $Op<R> for $t {
            type Output = Poly1d;

            #[track_caller]
            fn $op(self, other: R) -> Poly1d {
                unwrap(other.coefficients(&self).and_then(|other| self.$method(other)))
            }
        }
    )*};
    (@number $Op:ident $op:ident $method:ident: $($t:ty)*) => {$(
        impl $Op<Poly1d> for $t {
            type Output = Poly1d;

            #[track_caller]
            fn $op(self, p: Poly1d) -> Poly1d {
                self.$op(&p)
            }
        }

        impl $Op<&Poly1d> for $t {
            type Output = Poly1d;

            #[track_caller]
            fn $op(self, p: &Poly1d) -> Poly1d {
                unwrap(p.$method(self.operand()))
            }
        }
    )*};
}

operators! {
    Add add AddAssign add_assign "+" sum;
    Mul mul MulAssign mul_assign "*" product;
}

operators!(@polynomial Sub sub "-" difference: Poly1d, &Poly1d);
operators!(@number Sub sub difference_from: i64 f64 f16 c64 c128);

/// `p -= q`
///
/// # Panics
/// If `q` has more than one dimension.
impl<R: Operative<Poly1d>> SubAssign<R> for Poly1d {
    #[track_caller]
    fn sub_assign(&mut self, other: R) {
        *self = &*self - other;
    }
}

macro_rules! division {
    ($($t:ty),*) => {$(
        /// `p / number`: divides the coefficients.
        impl<N: Element + ArrayLike> Div<N> for $t {
            type Output = Poly1d;

            #[track_caller]
            fn div(self, number: N) -> Poly1d {
                unwrap(self.quotient(number.operand()))
            }
        }

        /// `p / q`: the quotient of two polynomials and what remains, as
        /// [`np::polydiv`](polydiv) has them.
        impl Div<&Poly1d> for $t {
            type Output = (Poly1d, Poly1d);

            #[track_caller]
            fn div(self, other: &Poly1d) -> (Poly1d, Poly1d) {
                unwrap(self.divided(other))
            }
        }

        /// `p / q`: the quotient of two polynomials and what remains, as
        /// [`np::polydiv`](polydiv) has them.
        impl Div<Poly1d> for $t {
            type Output = (Poly1d, Poly1d);

            #[track_caller]
            fn div(self, other: Poly1d) -> (Poly1d, Poly1d) {
                self / &other
            }
        }

        /// `-p`
        impl Neg for $t {
            type Output = Poly1d;

            #[track_caller]
            fn neg(self) -> Poly1d {
                unwrap(Poly1d::from_coefficients(&-&self.coeffs))
            }
        }
    )*};
}
division!(Poly1d, &Poly1d);

/// `p /= number`: divides the coefficients.
impl<N: Element + ArrayLike> DivAssign<N> for Poly1d {
    #[track_caller]
    fn div_assign(&mut self, number: N) {
        *self = &*self / number;
    }
}

/// The text like that of `repr` in Python.
impl fmt::Debug for Poly1d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "poly1d({})", between_parentheses(&self.coeffs))
    }
}

/// The text like that of `str` in Python, with the exponents in a line above.
impl fmt::Display for Poly1d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&raise_powers(&unwrap(self.in_one_line())))
    }
}

impl Poly1d {
    /// The polynomial as `3 x**2 - 2 x + 1`.
    fn in_one_line(&self) -> engine::Result<String> {
        let coeffs = significant(&self.coeffs)?.to_vec::<c128>()?;
        let mut text = String::new();
        for (i, c) in coeffs.iter().enumerate() {
            let number = match (format_g(c.re, 4), format_g(c.im, 4)) {
                (re, _) if c.im == 0.0 => re,
                (_, im) if c.re == 0.0 => format!("{im}j"),
                (re, im) => format!("({re} + {im}j)"),
            };
            let term = match coeffs.len() - 1 - i {
                _ if number == "0" => continue,
                0 => number,
                1 => format!("{number} {}", self.variable),
                power => format!("{number} {}**{power}", self.variable),
            };
            text += &match term.strip_prefix('-') {
                _ if text.is_empty() => term,
                Some(term) => format!(" - {term}"),
                None => format!(" + {term}"),
            };
        }
        Ok(match text.is_empty() {
            true => "0".to_owned(),
            false => text,
        })
    }
}

/// Moves the exponents, which are after `**`, to a line above, and begins new lines after 70
/// characters.
fn raise_powers(text: &str) -> String {
    let mut output = " ".to_owned();
    let (mut above, mut line) = (String::new(), String::new());
    let mut rest = text;
    while let Some((part, after)) = rest.split_once("**") {
        let digits = after.find(|c: char| !c.is_ascii_digit());
        let (power, after) = after.split_at(digits.unwrap_or(after.len()));
        rest = after;
        let width = part.chars().count() + power.len() - 1;
        if line.chars().count() + width > 70 {
            output += &format!("{above}\n{line}\n ");
            (above, line) = (String::new(), String::new());
        }
        // The exponent begins after the last character of its base.
        above += &format!("{power:>width$}");
        line += &format!("{part:width$}");
    }
    format!("{output}{above}\n{line}{rest}")
}

//! The six classes for polynomials (`numpy/polynomial/_polybase.py`).

use super::format::{self, between_parentheses};
use super::operands::{Argument, Evaluate, Operative};
use super::polyutils::{getdomain, mapdomain, mapparms, one_dimensional, trimcoef};
use super::rules::Point;
use super::{
    Basis, Domain, Fit, FitStatus, Integ, Linspace, Polyfit, PrintStyle, algorithms, solving,
};
use crate::args::options::unexpected;
use crate::args::{Number, Operand, Single};
use crate::error::{Result, unwrap};
use crate::math::{c64, c128, f16};
use crate::ufunc;
use crate::{Array, ArrayLike, ArrayView, Element, Integer, IntoFloat, IntoInteger};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use std::fmt;
use std::marker::PhantomData;
use std::ops::*;

/// A polynomial: the sum of its coefficients times the polynomials of a basis.
///
/// These are the names of the classes in NumPy:
///
/// | | the basis |
/// |---|---|
/// | [`Polynomial`](super::Polynomial) | `1, x, x**2, ...` |
/// | [`Chebyshev`](super::Chebyshev) | Chebyshev polynomials |
/// | [`Legendre`](super::Legendre) | Legendre polynomials |
/// | [`Laguerre`](super::Laguerre) | Laguerre polynomials |
/// | [`Hermite`](super::Hermite) | Hermite polynomials of the physicists |
/// | [`HermiteE`](super::HermiteE) | Hermite polynomials of the theory of probability |
///
/// ```
/// use rustynumpy as np;
/// use np::polynomial::Polynomial;
///
/// let p = Polynomial::new([-2, 1, 1], ())?; // the lowest power comes first
/// assert_eq!(p.eval([0, 2])?, [-2, 4]);
/// assert_eq!(p.roots()?, [-2, 1]);
/// assert_eq!((&p * &p + 1).coef(), [5, -4, -3, 2, 1]);
/// assert_eq!(p.deriv(())?, Polynomial::new([1, 2], ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Where Python writes `p(x)`, this is [`p.eval(x)`](Self::eval).
///
/// # Domain and window
///
/// Before a polynomial is evaluated, `x` is mapped linearly from the domain to the window. Both are
/// `[-1, 1]`, or `[0, 1]` for `Laguerre`, if there is nothing else given. [`fit`](Self::fit) takes
/// the interval of the data as domain, since the calculations are more precise if the numbers are
/// about 1. The coefficients are those of the mapped `x`, then. This shows the other ones:
///
/// ```
/// # use rustynumpy as np;
/// # use np::polynomial::Polynomial;
/// let x = np::linspace(0, 10, 50)?;
/// let line = Polynomial::fit(&x, 3 + 2 * &x, 1, ())?;
/// assert!(np::allclose(line.coef(), [13, 10], ())?);
/// assert!(np::allclose(line.convert(())?.coef(), [3, 2], ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Operators
///
/// `+`, `-`, `*` and `%` accept a polynomial of the same type, domain, window and symbol, a number,
/// or a list of coefficients. `/` accepts numbers; between polynomials there are
/// [`floor_divide`](Self::floor_divide) (`//` in Python), `%` and [`divmod`](Self::divmod).
///
/// # Printing
///
/// ```
/// # use rustynumpy as np;
/// # use np::polynomial::{Chebyshev, Domain, Polynomial, PrintStyle};
/// let p = Polynomial::new([1, -2, 3], ())?;
/// assert_eq!(p.format(PrintStyle::Unicode), "1.0 - 2.0·x + 3.0·x²");
/// assert_eq!(p.format(PrintStyle::Ascii), "1.0 - 2.0 x + 3.0 x**2");
/// let t = Chebyshev::new([1, 2], Domain::new().domain([0, 1]).symbol("t"))?;
/// assert_eq!(t.format(PrintStyle::Ascii), "1.0 + 2.0 T_1((-1.0 + 2.0t))");
/// # Ok::<(), np::Error>(())
/// ```
///
/// `{}` prints them in the style that [`set_default_printstyle`](super::set_default_printstyle)
/// says, and `{:?}` like `repr` in Python.
#[derive(Clone)]
pub struct Series<B: Basis> {
    coef: Array,
    variable: Variable,
    basis: PhantomData<B>,
}

/// What is between the `x` of a user and the argument of the polynomials of the basis.
#[derive(Clone)]
struct Variable {
    domain: Array,
    window: Array,
    symbol: String,
}

fn interval(given: &Option<Array>, default: [f64; 2], name: &str) -> engine::Result<Array> {
    let Some(given) = given else {
        return Ok(crate::array(default));
    };
    let interval = one_dimensional(given)?;
    match interval.size() {
        2 => Ok(interval),
        _ => Err(Error::value(format!(
            "{name} has wrong number of elements."
        ))),
    }
}

impl Variable {
    fn new<B: Basis>(options: Domain) -> engine::Result<Variable> {
        let symbol = options.symbol.unwrap_or_else(|| "x".to_owned());
        let variable = Variable {
            domain: interval(&options.domain, B::DOMAIN, "Domain")?,
            window: interval(&options.window, B::DOMAIN, "Window")?,
            symbol,
        };
        if !is_identifier(&variable.symbol) {
            return Err(Error::value(
                "Symbol string must be a valid Python identifier",
            ));
        }
        Ok(variable)
    }

    fn check_same(&self, other: &Variable) -> engine::Result<()> {
        if self.domain != other.domain {
            Err(Error::type_("Domains differ"))
        } else if self.window != other.window {
            Err(Error::type_("Windows differ"))
        } else if self.symbol != other.symbol {
            Err(Error::value("Polynomial symbols differ"))
        } else {
            Ok(())
        }
    }
}

/// The interval with all points, which must not be empty.
fn around(x: &ArrayView<'_>) -> engine::Result<Array> {
    let mut domain = getdomain(x)?;
    if domain.get(0)? == domain.get(1)? {
        domain += [-1, 1];
    }
    Ok(domain)
}

/// `str.isidentifier`, except for a few rare characters.
fn is_identifier(symbol: &str) -> bool {
    let mut characters = symbol.chars();
    characters
        .next()
        .is_some_and(|c| c == '_' || c.is_alphabetic())
        && characters.all(|c| c == '_' || c.is_alphanumeric())
}

impl<B: Basis> Series<B> {
    /// `Polynomial.domain`: the domain that a polynomial has if there is none given.
    pub const DOMAIN: [f64; 2] = B::DOMAIN;

    /// `Polynomial.window`: the window that a polynomial has if there is none given.
    pub const WINDOW: [f64; 2] = B::DOMAIN;

    fn from_parts(coef: Array, variable: Variable) -> Self {
        Series {
            coef,
            variable,
            basis: PhantomData,
        }
    }

    /// Other coefficients of the same variable.
    fn with(&self, coef: Array) -> Self {
        Self::from_parts(coef, self.variable.clone())
    }

    /// `Polynomial(coef, domain, window, symbol)`: the polynomial with these coefficients, from the
    /// lowest degree.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::polynomial::{Domain, Polynomial};
    /// let p = Polynomial::new([1, 2, 3], ())?;
    /// let q = Polynomial::new([1, 2, 3], Domain::new().domain([0, 10]).symbol("t"))?;
    /// assert_eq!(p.eval(1)?, q.eval(10)?);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If there are no coefficients, they have more than one dimension or are no numbers. Or if the
    /// domain or the window do not have two elements.
    #[track_caller]
    pub fn new(coef: impl ArrayLike, options: impl Into<Domain>) -> Result<Self> {
        let coef = one_dimensional(&coef.asarray())?;
        Ok(Self::from_parts(coef, Variable::new::<B>(options.into())?))
    }

    /// `Polynomial.identity(domain, window, symbol)`: the polynomial `p(x) = x`.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::polynomial::Laguerre;
    /// assert_eq!(Laguerre::identity(())?.eval(5)?, 5);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the domain or the window do not have two elements.
    #[track_caller]
    pub fn identity(options: impl Into<Domain>) -> Result<Self> {
        let variable = Variable::new::<B>(options.into())?;
        let (off, scl) = mapparms(&variable.window, &variable.domain)?;
        let coef = algorithms::line::<B>(off.into(), scl.into())?;
        Ok(Self::from_parts(one_dimensional(&coef)?, variable))
    }

    /// `Polynomial.basis(deg, domain, window, symbol)`: the polynomial of this degree of the basis.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::polynomial::Chebyshev;
    /// assert_eq!(Chebyshev::basis(2, ())?.coef(), [0, 0, 1]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the degree is negative, or the domain or the window do not have two elements.
    #[track_caller]
    pub fn basis(deg: impl Integer, options: impl Into<Domain>) -> Result<Self> {
        let deg = deg.to_isize();
        if deg < 0 {
            return Err(Error::value("deg must be non-negative integer"))?;
        }
        let mut coef = vec![0.0; deg as usize + 1];
        coef[deg as usize] = 1.0;
        Self::new(coef, options)
    }

    /// `Polynomial.fromroots(roots, domain, window, symbol)`: the polynomial with these roots.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::polynomial::Polynomial;
    /// assert_eq!(Polynomial::fromroots([1, 2], ())?.coef(), [2, -3, 1]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// For `domain=None` in Python, use `np::polynomial::polyutils::getdomain(&roots)?`.
    ///
    /// # Errors
    /// If there are no roots, they have more than one dimension or are no numbers. Or if the domain
    /// or the window do not have two elements.
    #[track_caller]
    pub fn fromroots(roots: impl ArrayLike, options: impl Into<Domain>) -> Result<Self> {
        let roots = one_dimensional(&roots.asarray())?;
        let variable = Variable::new::<B>(options.into())?;
        let (off, scl) = mapparms(&variable.domain, &variable.window)?;
        let degree = roots.size();
        let coef = algorithms::fromroots::<B>(&(off + &scl * roots))? / scl.pow(degree);
        Ok(Self::from_parts(one_dimensional(&coef)?, variable))
    }

    /// `Polynomial.fit(x, y, deg, domain, rcond, w, window, symbol)`: the polynomial of the degree
    /// `deg` that is as close as possible to the values `y` at the points `x`.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::polynomial::{Fit, Polynomial};
    /// let x = np::arange(10)?;
    /// let y = 3 + 2 * &x * &x;
    /// let p = Polynomial::fit(&x, &y, 2, ())?;
    /// assert!(np::allclose(p.eval(&x)?, &y, ())?);
    /// assert!(np::allclose(p.convert(())?.coef(), [3, 0, 2], ())?);
    /// // With the domain and the weights of the points
    /// let options = Fit::new().domain([0, 10]).w(1.0 / (1.0 + &x));
    /// assert_eq!(Polynomial::fit(&x, &y, 2, options)?.domain(), [0, 10]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// The sum of the squares of the distances is as small as possible. `deg` can also be a list of
    /// degrees: all other coefficients are 0, then. If there is no domain given, it is the interval
    /// with all points; for `domain=[]` in Python, use [`DOMAIN`](Self::DOMAIN).
    ///
    /// This is a `RankWarning` if the points do not determine the polynomial. For `full=True` in
    /// Python, there is [`fit_full`](Self::fit_full).
    ///
    /// # Errors
    /// If the points or values do not have one dimension or there are none, their numbers differ,
    /// or a degree is negative. Or if the domain or the window do not have two elements.
    #[track_caller]
    pub fn fit(
        x: impl ArrayLike,
        y: impl ArrayLike,
        deg: impl ArrayLike,
        options: impl Into<Fit>,
    ) -> Result<Self> {
        let (x, y, deg) = (x.asarray(), y.asarray(), deg.asarray());
        let (fit, variable) = Self::fitted(&x, &y, &deg, options.into())?;
        Ok(Self::from_parts(one_dimensional(&fit.coef())?, variable))
    }

    /// `Polynomial.fit(x, y, deg, full=True, ...)`: the result of [`fit`](Self::fit) and details
    /// about the calculation.
    ///
    /// # Errors
    /// The same as those of [`fit`](Self::fit).
    #[track_caller]
    pub fn fit_full(
        x: impl ArrayLike,
        y: impl ArrayLike,
        deg: impl ArrayLike,
        options: impl Into<Fit>,
    ) -> Result<(Self, FitStatus)> {
        let (x, y, deg) = (x.asarray(), y.asarray(), deg.asarray());
        let (fit, variable) = Self::fitted(&x, &y, &deg, options.into())?;
        let (coef, status) = fit.full();
        Ok((Self::from_parts(one_dimensional(&coef)?, variable), status))
    }

    fn fitted(
        x: &ArrayView<'_>,
        y: &ArrayView<'_>,
        deg: &ArrayView<'_>,
        options: Fit,
    ) -> engine::Result<(solving::Fit, Variable)> {
        let domain = match options.domain {
            Some(domain) => domain,
            None => around(x)?,
        };
        let variable = Variable::new::<B>(Domain {
            domain: Some(domain),
            window: options.window,
            symbol: options.symbol,
        })?;
        let x = mapdomain(x, &variable.domain, &variable.window)?;
        let options = Polyfit {
            rcond: options.rcond,
            w: options.w,
        };
        Ok((solving::fit::<B>(&x, y, deg, &options)?, variable))
    }

    /// `Polynomial.cast(series, domain, window)`: the same polynomial in this basis.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::polynomial::{Chebyshev, Polynomial};
    /// let p = Polynomial::cast(&Chebyshev::basis(2, ())?, ())?;
    /// assert_eq!(p.coef(), [-1, 0, 2]); // 2 x**2 - 1
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the domain or the window do not have two elements, or a symbol is given: it stays the
    /// same.
    #[track_caller]
    pub fn cast<K: Basis>(series: &Series<K>, options: impl Into<Domain>) -> Result<Self> {
        let options = options.into().without_symbol("cast")?;
        series.eval(Self::identity(options.symbol(&series.variable.symbol))?)
    }

    /// `p.convert(domain, window)`: the same polynomial with another domain and window. For another
    /// basis, where Python has the argument `kind`, use [`cast`](Self::cast).
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::polynomial::Polynomial;
    /// let p = Polynomial::new([1, 1], [0, 2])?; // 1 + (x - 1)
    /// assert_eq!(p.convert(())?.coef(), [0, 1]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the domain or the window do not have two elements, or a symbol is given: it stays the
    /// same.
    #[track_caller]
    pub fn convert(&self, options: impl Into<Domain>) -> Result<Self> {
        let options = options.into().without_symbol("convert")?;
        self.eval(Self::identity(options.symbol(&self.variable.symbol))?)
    }

    /// `p.coef`: the coefficients, from the lowest degree.
    pub fn coef(&self) -> ArrayView<'_> {
        self.coef.view()
    }

    /// `p.domain`
    pub fn domain(&self) -> ArrayView<'_> {
        self.variable.domain.view()
    }

    /// `p.window`
    pub fn window(&self) -> ArrayView<'_> {
        self.variable.window.view()
    }

    /// `p.symbol`: the name of the variable in texts.
    pub fn symbol(&self) -> &str {
        &self.variable.symbol
    }

    /// `p(x)`: the values of the polynomial.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::polynomial::Polynomial;
    /// let p = Polynomial::new([1, 2, 3], ())?;
    /// assert_eq!(p.eval(2)?, 17);
    /// assert_eq!(p.eval([[0, 1], [2, 3]])?, [[1, 6], [17, 34]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// `x` can also be another polynomial. The result is a polynomial, then:
    ///
    /// ```
    /// # use rustynumpy as np;
    /// # use np::polynomial::Polynomial;
    /// # let p = Polynomial::new([1, 2, 3], ())?;
    /// let square = Polynomial::new([0, 0, 1], ())?;
    /// assert_eq!(p.eval(&square)?.coef(), [1, 0, 2, 0, 3]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If these are no numbers.
    #[track_caller]
    pub fn eval<X: Argument<Self>>(&self, x: X) -> Result<X::Values> {
        x.evaluate(self)
    }

    /// `p.linspace(n, domain)`: `n` points in the domain, and the values of the polynomial there,
    /// to plot it.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::polynomial::Polynomial;
    /// let (x, y) = Polynomial::new([0, 0, 1], ())?.linspace(5)?;
    /// assert_eq!(x, [-1.0, -0.5, 0.0, 0.5, 1.0]);
    /// assert_eq!(y, [1.0, 0.25, 0.0, 0.25, 1.0]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the number is negative, or the domain does not consist of numbers.
    #[track_caller]
    pub fn linspace(&self, options: impl Into<Linspace>) -> Result<(Array, Array)> {
        let options = options.into();
        let domain = options.domain.as_ref().unwrap_or(&self.variable.domain);
        let x = crate::linspace(domain.get(0)?, domain.get(1)?, options.n)?;
        let y = self.eval(&x)?;
        Ok((x, y))
    }

    /// `p.mapparms()`: the numbers `off` and `scl` for which `off + scl * x` maps the domain to the
    /// window.
    pub fn mapparms(&self) -> (Array, Array) {
        unwrap(self.map().map_err(Error::from))
    }

    fn map(&self) -> Result<(Array, Array)> {
        mapparms(self.domain(), self.window())
    }

    /// `p.deriv(m)`: the derivative, or the one of the order `m`.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::polynomial::Polynomial;
    /// let p = Polynomial::new([1, 2, 3], ())?;
    /// assert_eq!(p.deriv(())?.coef(), [2, 6]);
    /// assert_eq!(p.deriv(2)?.coef(), [6]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If `m` is negative.
    #[track_caller]
    pub fn deriv(&self, m: impl IntoInteger) -> Result<Self> {
        let (_, scl) = self.map()?;
        let options = super::Der::new().m(m.into_integer().unwrap_or(1)).scl(scl);
        Ok(self.with(algorithms::der::<B>(&self.coef, &options)?))
    }

    /// `p.integ(m, k, lbnd)`: the integral that is 0 at `lbnd`, or at 0.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::polynomial::{Integ, Polynomial};
    /// let p = Polynomial::new([1, 2, 3], ())?;
    /// assert_eq!(p.integ(())?.coef(), [0, 1, 1, 1]);
    /// assert_eq!(p.integ(Integ::new().k(5))?.coef(), [5, 1, 1, 1]);
    /// assert_eq!(p.integ(Integ::new().lbnd(1))?.eval(1)?, 0);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If `m` is negative or smaller than the number of constants, or `lbnd` is no single number.
    #[track_caller]
    pub fn integ(&self, options: impl Into<Integ>) -> Result<Self> {
        let Integ { m, k, lbnd } = options.into();
        let (off, scl) = self.map()?;
        let lbnd = match lbnd {
            Some(lbnd) => Single::Array(off + &scl * lbnd),
            None => Single::Number(Number::Int(0)),
        };
        let options = super::Int {
            m,
            k,
            lbnd: Some(lbnd),
            scl: Some(Single::Array(1.0 / scl)),
            axis: 0,
        };
        Ok(self.with(algorithms::int::<B>(&self.coef, &options)?))
    }

    /// `p.roots()`: the points where the polynomial is 0. Those that are far away from the domain
    /// are not precise.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::polynomial::Polynomial;
    /// let p = Polynomial::new([-1, 0, 4], ())?; // 4 x**2 - 1
    /// assert!(np::allclose(p.roots()?, [-0.5, 0.5], ())?);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// They are complex numbers if one of them is, and for some of the bases always, as in NumPy.
    ///
    /// # Errors
    /// If a coefficient is infinite or not a number.
    #[track_caller]
    pub fn roots(&self) -> Result<Array> {
        let roots = solving::roots::<B>(&self.coef)?;
        mapdomain(roots, self.window(), self.domain())
    }

    /// `len(p)`: the number of coefficients.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.coef.size()
    }

    /// `p.degree()`: the number of coefficients minus 1, also if the last ones are 0.
    pub fn degree(&self) -> usize {
        self.len() - 1
    }

    /// `p.cutdeg(deg)`: the polynomial without the coefficients of higher degrees.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::polynomial::Polynomial;
    /// assert_eq!(Polynomial::new([1, 2, 3], ())?.cutdeg(1)?.coef(), [1, 2]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the degree is negative.
    #[track_caller]
    pub fn cutdeg(&self, deg: impl Integer) -> Result<Self> {
        self.truncate(deg.to_isize() + 1)
    }

    /// `p.truncate(size)`: the first `size` coefficients. This is a good way to approximate a
    /// polynomial in all bases but the one of powers.
    ///
    /// # Errors
    /// If the number is not positive.
    #[track_caller]
    pub fn truncate(&self, size: impl Integer) -> Result<Self> {
        let size = size.to_isize();
        if size < 1 {
            return Err(Error::value("size must be a positive integer"))?;
        }
        Ok(self.with(self.coef.get(..size)?.into_owned()))
    }

    /// `p.trim(tol)`: the polynomial without the coefficients at the end whose absolute value is
    /// not larger than `tol`, which is 0 if it is `()`.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::polynomial::Polynomial;
    /// let p = Polynomial::new([1.0, 2.0, 1e-9, 0.0], ())?;
    /// assert_eq!(p.trim(())?.degree(), 2);
    /// assert_eq!(p.trim(1e-6)?.degree(), 1);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If `tol` is negative.
    #[track_caller]
    pub fn trim(&self, tol: impl IntoFloat) -> Result<Self> {
        Ok(self.with(trimcoef(&self.coef, tol)?))
    }

    /// `p.has_samecoef(q)`: whether the coefficients are the same. `==` looks at the domain, the
    /// window and the symbol, too.
    pub fn has_samecoef<K: Basis>(&self, other: &Series<K>) -> bool {
        self.coef == other.coef
    }

    /// `p.has_samedomain(q)`
    pub fn has_samedomain<K: Basis>(&self, other: &Series<K>) -> bool {
        self.domain() == other.domain()
    }

    /// `p.has_samewindow(q)`
    pub fn has_samewindow<K: Basis>(&self, other: &Series<K>) -> bool {
        self.window() == other.window()
    }

    /// `p ** n`
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::polynomial::Polynomial;
    /// assert_eq!(Polynomial::new([1, 1], ())?.pow(3).coef(), [1, 3, 3, 1]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Panics
    /// If the exponent is negative or larger than 100.
    #[track_caller]
    pub fn pow(&self, exponent: impl Integer) -> Self {
        let coef = algorithms::pow::<B>(&self.coef, exponent.to_isize(), Some(100));
        self.with(unwrap(coef))
    }

    /// `divmod(p, q)`: `p // q` and `p % q`.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::polynomial::Polynomial;
    /// let p = Polynomial::new([1, 2, 3], ())?;
    /// let (quotient, rest) = p.divmod([1, 1])?;
    /// assert_eq!(quotient.coef(), [-1, 3]);
    /// assert_eq!(rest.coef(), [2]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// A `ZeroDivisionError` if the last coefficient of the divisor is 0. Or if the domain, the
    /// window or the symbol of the polynomials differ.
    #[track_caller]
    pub fn divmod(&self, divisor: impl Operative<Self>) -> Result<(Self, Self)> {
        let (quotient, rest) =
            algorithms::div::<B>(&self.coef, &divisor.coefficients(self)?.into_view())?;
        Ok((self.with(quotient), self.with(rest)))
    }

    /// `p // q`: the quotient of two polynomials without what remains.
    ///
    /// # Panics
    /// If the last coefficient of the divisor is 0. Or if the domain, the window or the symbol of
    /// the polynomials differ.
    #[track_caller]
    pub fn floor_divide(&self, divisor: impl Operative<Self>) -> Self {
        unwrap(self.divmod(divisor).map_err(Error::from)).0
    }

    /// `format(p, 'unicode')` or `format(p, 'ascii')`: the polynomial as text in one of the two
    /// styles.
    pub fn format(&self, style: PrintStyle) -> String {
        let (off, scl) = self.mapparms();
        unwrap(format::series::<B>(
            &self.coef,
            &off,
            &scl,
            self.symbol(),
            style,
        ))
    }

    fn combine(
        &self,
        other: impl Operative<Self>,
        operation: impl FnOnce(&ArrayView<'_>, &ArrayView<'_>) -> engine::Result<Array>,
    ) -> engine::Result<Self> {
        Ok(self.with(operation(
            &self.coef,
            &other.coefficients(self)?.into_view(),
        )?))
    }
}

impl Domain {
    fn without_symbol(self, function: &str) -> engine::Result<Self> {
        match self.symbol {
            Some(_) => Err(unexpected(function, "symbol")),
            None => Ok(self),
        }
    }
}

/// The text like that of `str` in Python, in the style of
/// [`set_default_printstyle`](super::set_default_printstyle).
impl<B: Basis> fmt::Display for Series<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format(format::default_style()))
    }
}

/// The text like that of `repr` in Python.
impl<B: Basis> fmt::Debug for Series<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}({}, domain={}, window={}, symbol='{}')",
            B::CLASS,
            between_parentheses(&self.coef),
            between_parentheses(&self.domain()),
            between_parentheses(&self.window()),
            self.symbol()
        )
    }
}

/// `p == q`: whether the coefficients, domains, windows and symbols are equal.
impl<B: Basis> PartialEq for Series<B> {
    fn eq(&self, other: &Self) -> bool {
        self.variable.check_same(&other.variable).is_ok() && self.has_samecoef(other)
    }
}

impl<B: Basis> Evaluate for Series<B> {
    fn values(&self, x: Operand<'_>) -> engine::Result<Array> {
        let (off, scl) = self.map()?;
        let x = off + ufunc::binary(&ufunc::MULTIPLY, scl.operand(), x)?;
        algorithms::val::<B>(x.operand(), &self.coef, true)
    }
}

/// The polynomial takes the place of the variable.
impl<B: Basis, K: Basis> Argument<Series<B>> for Series<K> {
    type Values = Series<K>;

    #[track_caller]
    fn evaluate(&self, polynomial: &Series<B>) -> Result<Series<K>> {
        let (off, scl) = polynomial.map()?;
        let x = self.combine(&scl, algorithms::mul::<K>)?;
        let x = x.combine(&off, algorithms::add)?;
        let constant = |c| x.with(crate::atleast_1d(c).into_owned());
        let c: Vec<Series<K>> = polynomial.coef.rows()?.map(constant).collect();
        Ok(B::evaluate(x.clone(), &c))
    }
}

impl<B: Basis, K: Basis> Argument<Series<B>> for &Series<K> {
    type Values = Series<K>;

    #[track_caller]
    fn evaluate(&self, polynomial: &Series<B>) -> Result<Series<K>> {
        (**self).evaluate(polynomial)
    }
}

impl<B: Basis> Point for Series<B> {}

impl<B: Basis> Operative<Series<B>> for Series<B> {
    fn coefficients(&self, polynomial: &Series<B>) -> engine::Result<Operand<'_>> {
        polynomial.variable.check_same(&self.variable)?;
        Ok(self.coef.operand())
    }
}

impl<B: Basis> Operative<Series<B>> for &Series<B> {
    fn coefficients(&self, polynomial: &Series<B>) -> engine::Result<Operand<'_>> {
        (**self).coefficients(polynomial)
    }
}

macro_rules! operators {
    ($($Op:ident $op:ident $OpAssign:ident $op_assign:ident $symbol:literal $function:expr;)*) => {$(
        operators!(@polynomial $Op $op $symbol $function; Series<B>, &Series<B>);
        operators!(@number $Op $op $function; i64 f64 f16 c64 c128);

        #[doc = concat!("`p ", $symbol, "= q`")]
        ///
        /// # Panics
        /// If the domain, the window or the symbol of the polynomials differ.
        impl<B: Basis, R: Operative<Series<B>>> $OpAssign<R> for Series<B> {
            #[track_caller]
            fn $op_assign(&mut self, other: R) {
                *self = unwrap(self.combine(other, $function));
            }
        }
    )*};
    (@polynomial $Op:ident $op:ident $symbol:literal $function:expr; $($t:ty),*) => {$(
        #[doc = concat!("`p ", $symbol, " q`")]
        ///
        /// # Panics
        /// If the domain, the window or the symbol of the polynomials differ.
        impl<B: Basis, R: Operative<Series<B>>> $Op<R> for $t {
            type Output = Series<B>;

            #[track_caller]
            fn $op(self, other: R) -> Series<B> {
                unwrap(self.combine(other, $function))
            }
        }
    )*};
    (@number $Op:ident $op:ident $function:expr; $($t:ty)*) => {$(
        impl<B: Basis> $Op<Series<B>> for $t {
            type Output = Series<B>;

            #[track_caller]
            fn $op(self, other: Series<B>) -> Series<B> {
                self.$op(&other)
            }
        }

        impl<B: Basis> $Op<&Series<B>> for $t {
            type Output = Series<B>;

            #[track_caller]
            fn $op(self, other: &Series<B>) -> Series<B> {
                let function = $function;
                other.with(unwrap(function(&self.asarray(), &other.coef)))
            }
        }
    )*};
}

operators! {
    Add add AddAssign add_assign "+" algorithms::add;
    Sub sub SubAssign sub_assign "-" algorithms::sub;
    Mul mul MulAssign mul_assign "*" algorithms::mul::<B>;
    Rem rem RemAssign rem_assign "%" algorithms::rem::<B>;
}

/// `p / number`
///
/// # Panics
/// If the number is 0.
impl<B: Basis, N: Element + ArrayLike> Div<N> for &Series<B> {
    type Output = Series<B>;

    #[track_caller]
    fn div(self, number: N) -> Series<B> {
        self.floor_divide(number)
    }
}

/// `p / number`
///
/// # Panics
/// If the number is 0.
impl<B: Basis, N: Element + ArrayLike> Div<N> for Series<B> {
    type Output = Series<B>;

    #[track_caller]
    fn div(self, number: N) -> Series<B> {
        self.floor_divide(number)
    }
}

/// `p /= number`
///
/// # Panics
/// If the number is 0.
impl<B: Basis, N: Element + ArrayLike> DivAssign<N> for Series<B> {
    #[track_caller]
    fn div_assign(&mut self, number: N) {
        *self = self.floor_divide(number);
    }
}

/// `-p`
impl<B: Basis> Neg for &Series<B> {
    type Output = Series<B>;

    fn neg(self) -> Series<B> {
        self.with(-&self.coef)
    }
}

/// `-p`
impl<B: Basis> Neg for Series<B> {
    type Output = Series<B>;

    fn neg(self) -> Series<B> {
        -&self
    }
}

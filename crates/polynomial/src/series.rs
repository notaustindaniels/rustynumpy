//! What all series classes have in common (`numpy/polynomial/_polybase.py`), except for its
//! operators, which are in [`ops`](crate::ops), and texts, which are in [`text`](crate::text).

use std::fmt;
use std::marker::PhantomData;

use rustynumpy_core::create::IntoArray;
use rustynumpy_core::index::funcs::Sequence;
use rustynumpy_core::manip::linspace;
use rustynumpy_core::{NdArray, Operand, Result, bail, errstate, umath};

pub use crate::basis::Basis;
use crate::generic::{DerOpts, FitOpts, FitStatus, IntOpts, row, set_row};
use crate::identifier::is_identifier;
use crate::num::Num;
use crate::number;
use crate::polyutils::{TrimcoefOpts, getdomain, mapdomain, mapparms, trimcoef_with, untrimmed};
pub use crate::text::{PrintStyle, set_default_printstyle};

/// A series of polynomials of the basis `B`: `Polynomial`, `Chebyshev` and so on.
///
/// Its value at `x` is the sum of all `coef[i]` times the `i`-th polynomial, at the point to which
/// the linear map of `domain` to `window` takes `x`.
///
/// `clone()` returns a series that shares its arrays with this one, as clones of arrays do. The
/// result of [`Series::copy`] and of all other methods is independent.
///
/// ```
/// use rustynumpy_polynomial::polynomial::Polynomial;
/// let p = Polynomial::new([1, 2, 3])?; // 1 + 2x + 3x²
/// let q = (&p * &p + 1).deriv()?;
/// assert_eq!(q.coef.to_vec::<f64>()?, [4.0, 20.0, 36.0, 36.0]);
/// assert_eq!(p.call(2.0)?.item::<f64>()?, 17.0);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub struct Series<B: Basis> {
    /// The coefficients, that of the lowest degree first. A vector of inexact numbers or objects.
    pub coef: NdArray,
    /// The interval that is mapped to `window`: a vector of its two ends.
    pub domain: NdArray,
    /// The interval to which `domain` is mapped.
    pub window: NdArray,
    symbol: String,
    basis: PhantomData<B>,
}

impl<B: Basis> Clone for Series<B> {
    fn clone(&self) -> Self {
        Series {
            coef: self.coef.clone(),
            domain: self.domain.clone(),
            window: self.window.clone(),
            symbol: self.symbol.clone(),
            basis: PhantomData,
        }
    }
}

impl<B: Basis> fmt::Debug for Series<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct(B::CLASS_NAME)
            .field("coef", &self.coef)
            .field("domain", &self.domain)
            .field("window", &self.window)
            .field("symbol", &self.symbol)
            .finish()
    }
}

/// Options that all constructors of series have.
#[derive(Clone, Debug)]
pub struct SeriesOpts {
    /// The interval that is mapped to `window`; by default that of the basis.
    pub domain: Option<Sequence>,
    /// By default that of the basis.
    pub window: Option<Sequence>,
    /// The name of the variable in texts: a Python identifier.
    pub symbol: String,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for SeriesOpts {
    fn default() -> Self {
        SeriesOpts { domain: None, window: None, symbol: "x".to_owned(), __more: () }
    }
}

/// Options of [`Series::convert_with`] and [`Series::cast_with`].
#[derive(Clone, Debug, Default)]
pub struct ConvertOpts {
    /// By default that of the new basis.
    pub domain: Option<Sequence>,
    /// By default that of the new basis.
    pub window: Option<Sequence>,
    #[doc(hidden)]
    pub __more: (),
}

/// Options of [`Series::integ_with`].
#[derive(Clone, Debug)]
pub struct IntegOpts {
    /// How many times to integrate.
    pub m: Operand,
    /// The values of the integrals at `lbnd`: at most `m` of them, the others are zero.
    pub k: Vec<Operand>,
    /// The lower limit of the integral, a point of the domain. By default it is the zero of the
    /// window.
    pub lbnd: Option<Operand>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for IntegOpts {
    fn default() -> Self {
        IntegOpts { m: 1.into(), k: Vec::new(), lbnd: None, __more: () }
    }
}

/// Options of [`Series::linspace_with`].
#[derive(Clone, Debug)]
pub struct SeriesLinspaceOpts {
    /// Number of points.
    pub n: isize,
    /// The interval of the points; by default the domain of the series.
    pub domain: Option<Sequence>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for SeriesLinspaceOpts {
    fn default() -> Self {
        SeriesLinspaceOpts { n: 100, domain: None, __more: () }
    }
}

/// Options of [`Series::fit_with`].
#[derive(Clone, Debug)]
pub struct SeriesFitOpts {
    /// Domain of the result. `None` is the smallest one that contains all points, and an empty
    /// list that of the basis.
    pub domain: Option<Sequence>,
    /// See [`FitOpts::rcond`].
    pub rcond: Option<Operand>,
    /// Also return how the fit went.
    pub full: bool,
    /// Weights: the residuals at the points are multiplied with them.
    pub w: Option<NdArray>,
    /// By default that of the basis.
    pub window: Option<Sequence>,
    /// The name of the variable in texts.
    pub symbol: String,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for SeriesFitOpts {
    fn default() -> Self {
        SeriesFitOpts {
            domain: None,
            rcond: None,
            full: false,
            w: None,
            window: None,
            symbol: "x".to_owned(),
            __more: (),
        }
    }
}

/// Result of [`Series::fit_with`].
#[derive(Clone, Debug)]
pub struct SeriesFit<B: Basis> {
    /// The fitted series.
    pub series: Series<B>,
    /// Only if [`SeriesFitOpts::full`] is set.
    pub status: Option<FitStatus>,
}

/// Options of [`Series::fromroots_with`].
#[derive(Clone, Debug)]
pub struct FromrootsOpts {
    /// Domain of the result. `None` is the smallest one that contains all roots, and an empty
    /// list, the default, that of the basis.
    pub domain: Option<Sequence>,
    /// By default that of the basis.
    pub window: Option<Sequence>,
    /// The name of the variable in texts.
    pub symbol: String,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for FromrootsOpts {
    fn default() -> Self {
        FromrootsOpts {
            domain: Some(Sequence::List(Vec::new())),
            window: None,
            symbol: "x".to_owned(),
            __more: (),
        }
    }
}

/// `np.array(interval)`
fn interval_array(interval: &Sequence) -> Result<NdArray> {
    match interval {
        Sequence::Array(a) => untrimmed(a),
        Sequence::List(items) => untrimmed(items),
    }
}

/// `domain if domain is not None else cls.domain`
fn or_default(interval: &Option<Sequence>, default: [f64; 2]) -> Sequence {
    interval.clone().unwrap_or_else(|| Sequence::Array(NdArray::from(default)))
}

/// A list without items, which stands for the domain of the basis.
fn is_empty_list(interval: &Sequence) -> bool {
    matches!(interval, Sequence::List(items) if items.is_empty())
}

/// Making series.
impl<B: Basis> Series<B> {
    /// The series with the given coefficients, that of the lowest degree first, and with the
    /// domain and the window of the basis: `Polynomial(coef)`.
    pub fn new(coef: impl IntoArray) -> Result<Self> {
        Self::new_with(coef, &SeriesOpts::default())
    }

    /// `Polynomial(coef, domain, window, symbol)`
    pub fn new_with(coef: impl IntoArray, opts: &SeriesOpts) -> Result<Self> {
        let coef = untrimmed(coef)?;
        let interval = |given: &Option<Sequence>, default: [f64; 2], name: &str| match given {
            None => Ok(NdArray::from(default)),
            Some(given) => {
                let given = interval_array(given)?;
                if given.size() != 2 {
                    bail!(Value, "{name} has wrong number of elements.");
                }
                Ok(given)
            }
        };
        let domain = interval(&opts.domain, B::DOMAIN, "Domain")?;
        let window = interval(&opts.window, B::WINDOW, "Window")?;
        Self::from_parts(coef, domain, window, opts.symbol.clone())
    }

    /// The series with these attributes. Only the symbol is still to be checked.
    pub(crate) fn from_parts(
        coef: NdArray,
        domain: NdArray,
        window: NdArray,
        symbol: String,
    ) -> Result<Self> {
        if !is_identifier(&symbol) {
            bail!(Value, "Symbol string must be a valid Python identifier");
        }
        Ok(Series { coef, domain, window, symbol, basis: PhantomData })
    }

    /// The series `p` with `p(x) == x`: `Polynomial.identity()`.
    pub fn identity() -> Result<Self> {
        Self::identity_with(&SeriesOpts::default())
    }

    /// `Polynomial.identity(domain, window, symbol)`
    pub fn identity_with(opts: &SeriesOpts) -> Result<Self> {
        let domain = or_default(&opts.domain, B::DOMAIN);
        let window = or_default(&opts.window, B::WINDOW);
        let (off, scl) = mapparms(window.clone(), domain.clone())?;
        let coef = B::line(&off, &scl)?;
        let opts = SeriesOpts { domain: Some(domain), window: Some(window), ..opts.clone() };
        Self::new_with(coef, &opts)
    }

    /// The polynomial of the basis with degree `deg`: `Polynomial.basis(deg)`.
    pub fn basis(deg: impl Into<Operand>) -> Result<Self> {
        Self::basis_with(deg, &SeriesOpts::default())
    }

    /// `Polynomial.basis(deg, domain, window, symbol)`
    pub fn basis_with(deg: impl Into<Operand>, opts: &SeriesOpts) -> Result<Self> {
        let (deg, is_int) = number::to_int(&deg.into())?;
        if !is_int || deg.is_negative() {
            bail!(Value, "deg must be non-negative integer");
        }
        let Some(deg) = deg.as_i64() else {
            bail!(Overflow, "cannot fit 'int' into an index-sized integer");
        };
        let coef = NdArray::zeros(deg as usize + 1, rustynumpy_core::DType::F64)?;
        set_row(&coef, -1, 1.into())?;
        Self::new_with(coef, opts)
    }

    /// The series of highest degree one that has these roots: `Polynomial.fromroots(roots)`.
    ///
    /// ```
    /// use rustynumpy_polynomial::polynomial::Polynomial;
    /// let p = Polynomial::fromroots([1.0, 2.0])?; // (x - 1) (x - 2)
    /// assert_eq!(p.coef.to_vec::<f64>()?, [2.0, -3.0, 1.0]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn fromroots(roots: impl IntoArray) -> Result<Self> {
        Self::fromroots_with(roots, &FromrootsOpts::default())
    }

    /// `Polynomial.fromroots(roots, domain, window, symbol)`
    pub fn fromroots_with(roots: impl IntoArray, opts: &FromrootsOpts) -> Result<Self> {
        let roots = untrimmed(roots)?;
        let domain = match &opts.domain {
            None => Sequence::Array(getdomain(&roots)?),
            Some(empty) if is_empty_list(empty) => Sequence::Array(NdArray::from(B::DOMAIN)),
            Some(domain) => domain.clone(),
        };
        let window = or_default(&opts.window, B::WINDOW);
        let (off, scl) = mapparms(domain.clone(), window.clone())?;
        let mapped = umath::add(&off, umath::multiply(&scl, &roots)?)?;
        let factor = number::power(&scl, roots.size())?;
        let coef = umath::true_divide(B::fromroots(&mapped)?, factor)?;
        let symbol = opts.symbol.clone();
        Self::new_with(
            coef,
            &SeriesOpts { domain: Some(domain), window: Some(window), symbol, __more: () },
        )
    }

    /// The series that fits the points `x, y` best, in the sense of least squares:
    /// `Polynomial.fit(x, y, deg)`.
    ///
    /// `deg` is the highest degree, or a list of the degrees of all terms. The domain of the
    /// result is the smallest one that contains all points, which keeps the problem well
    /// conditioned; use [`Series::convert`] to get coefficients for the domain of the basis.
    ///
    /// ```
    /// use rustynumpy_core::create::array;
    /// use rustynumpy_polynomial::polynomial::Polynomial;
    /// let p = Polynomial::fit([0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 5.0, 7.0], 1)?;
    /// assert!((p.call(10.0)?.item::<f64>()? - 21.0).abs() < 1e-12);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn fit(x: impl IntoArray, y: impl IntoArray, deg: impl IntoArray) -> Result<Self> {
        Ok(Self::fit_with(x, y, deg, &SeriesFitOpts::default())?.series)
    }

    /// `Polynomial.fit(x, y, deg, domain, rcond, full, w, window, symbol)`
    pub fn fit_with(
        x: impl IntoArray,
        y: impl IntoArray,
        deg: impl IntoArray,
        opts: &SeriesFitOpts,
    ) -> Result<SeriesFit<B>> {
        let x = rustynumpy_core::create::asarray(x)?;
        let domain = match &opts.domain {
            None => {
                let domain = getdomain(&x)?;
                let (left, right) = (row(&domain, 0)?, row(&domain, 1)?);
                if number::is_true(&umath::equal(&left, &right)?.into())? {
                    set_row(&domain, 0, number::subtract(&left, &1.into())?)?;
                    set_row(&domain, 1, number::add(&right, &1.into())?)?;
                }
                Sequence::Array(domain)
            }
            Some(empty) if is_empty_list(empty) => Sequence::Array(NdArray::from(B::DOMAIN)),
            Some(domain) => domain.clone(),
        };
        let window = or_default(&opts.window, B::WINDOW);
        let mapped = mapdomain(x, domain.clone(), window.clone())?;
        let fit =
            FitOpts { rcond: opts.rcond.clone(), full: opts.full, w: opts.w.clone(), __more: () };
        let result = B::fit(mapped, y, deg, &fit)?;
        let symbol = opts.symbol.clone();
        let series = Self::new_with(
            result.coef,
            &SeriesOpts { domain: Some(domain), window: Some(window), symbol, __more: () },
        )?;
        Ok(SeriesFit { series, status: result.status })
    }

    /// The series of any basis, converted to this one: `Polynomial.cast(series)`.
    pub fn cast<K: Basis>(series: &Series<K>) -> Result<Self> {
        series.convert()
    }

    /// `Polynomial.cast(series, domain, window)`
    pub fn cast_with<K: Basis>(series: &Series<K>, opts: &ConvertOpts) -> Result<Self> {
        series.convert_with(opts)
    }
}

/// Attributes and values.
impl<B: Basis> Series<B> {
    /// The name of the variable in texts.
    pub fn symbol(&self) -> &str {
        &self.symbol
    }

    /// Number of coefficients: `len(p)`. It is at least one.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.coef.size()
    }

    /// The number of coefficients minus one, even if the last ones are zero: `p.degree()`.
    pub fn degree(&self) -> usize {
        self.len() - 1
    }

    /// The coefficients one by one, as arrays without axes: `iter(p)`.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Result<NdArray>> + '_ {
        (0..self.len()).map(|i| self.coef.i(i)?.copy())
    }

    /// `off` and `scl` such that `off + scl * x` maps the domain to the window: `p.mapparms()`.
    pub fn mapparms(&self) -> Result<(Operand, Operand)> {
        mapparms(&self.domain, &self.window)
    }

    /// The value of the series at a point, or at all points of an array: `p(x)`.
    pub fn call(&self, x: impl Into<Operand>) -> Result<NdArray> {
        B::val_array(&mapdomain(x, &self.domain, &self.window)?, &self.coef, true)
    }

    /// The composition of two series: `p(q)`, a series of the basis of `q`.
    ///
    /// ```
    /// use rustynumpy_polynomial::polynomial::Polynomial;
    /// let p = Polynomial::new([0, 0, 1])?; // x²
    /// let q = Polynomial::new([1, 1])?; // 1 + x
    /// assert_eq!(p.compose(&q)?.coef.to_vec::<f64>()?, [1.0, 2.0, 1.0]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn compose<K: Basis>(&self, q: &Series<K>) -> Result<Series<K>> {
        // NumPy multiplies `q` with a ufunc for objects. It sees Python's numbers, and reports the
        // errors of floating point numbers that products of series leave behind.
        let plain = |v: Operand| -> Result<Num<K>> {
            Ok(Num::Value(match &v {
                Operand::Array(a) if a.ndim() == 0 => match number::weak(&a.to_scalar()?) {
                    Some(v) => v.into(),
                    None => v,
                },
                _ => v,
            }))
        };
        let (off, scl) = self.mapparms()?;
        let scl = plain(scl)?;
        let x = errstate::checked("multiply", || scl.mul(q.clone()))?;
        let x = Num::Value(off).add(&x)?;
        // A `bool` stays an object, because Python can multiply it with numbers but not with series.
        let rows = (0..self.len() as isize).map(|i| {
            let c = self.coef.i(i)?;
            Ok(Num::Value(match number::object_bool(&c)? {
                Some(_) => c.into(),
                None => row(&self.coef, i)?,
            }))
        });
        match B::eval(&x, &rows.collect::<Result<Vec<_>>>()?)? {
            Num::Series(p) => Ok(*p),
            Num::Value(_) => unreachable!("every recursion multiplies its first value with x"),
        }
    }

    /// Points in equal distances from one end of the domain to the other, and the values there:
    /// `p.linspace()`. There are 100 of them.
    pub fn linspace(&self) -> Result<(NdArray, NdArray)> {
        self.linspace_with(&SeriesLinspaceOpts::default())
    }

    /// `p.linspace(n, domain)`
    pub fn linspace_with(&self, opts: &SeriesLinspaceOpts) -> Result<(NdArray, NdArray)> {
        let domain = opts.domain.clone().unwrap_or_else(|| (&self.domain).into());
        let (start, stop) = crate::polyutils::ends(domain, false)?;
        let x = linspace(start, stop, opts.n)?;
        let y = self.call(&x)?;
        Ok((x, y))
    }

    /// The roots, sorted: `p.roots()`. They are the less accurate the further they are from the
    /// domain.
    pub fn roots(&self) -> Result<NdArray> {
        mapdomain(B::roots(&self.coef)?, &self.window, &self.domain)?.to_array()
    }
}

/// Changed series.
impl<B: Basis> Series<B> {
    /// A series with arrays of its own: `p.copy()`.
    pub fn copy(&self) -> Result<Self> {
        self.with_coef(&self.coef)
    }

    /// The terms up to degree `deg`: `p.cutdeg(deg)`.
    pub fn cutdeg(&self, deg: impl Into<Operand>) -> Result<Self> {
        self.truncate(number::add(&deg.into(), &1.into())?)
    }

    /// The series without zeros at the end: `p.trim()`.
    pub fn trim(&self) -> Result<Self> {
        self.trim_with(&TrimcoefOpts::default())
    }

    /// `p.trim(tol)`: removes the coefficients at the end up to that absolute value.
    pub fn trim_with(&self, opts: &TrimcoefOpts) -> Result<Self> {
        self.with_coef(trimcoef_with(&self.coef, opts)?)
    }

    /// The first `size` terms: `p.truncate(size)`.
    pub fn truncate(&self, size: impl Into<Operand>) -> Result<Self> {
        let (size, is_int) = number::to_int(&size.into())?;
        if !is_int || size.cmp_i64(1).is_lt() {
            bail!(Value, "size must be a positive integer");
        }
        match size.as_i64() {
            Some(size) if (size as usize) < self.len() => self.with_coef(self.coef.i(..size)?),
            _ => self.copy(),
        }
    }

    /// The same function in another basis, with the domain and window of that one:
    /// `p.convert(kind=Polynomial)`. Without another basis, this changes the domain and the window
    /// to the default ones.
    ///
    /// ```
    /// use rustynumpy_polynomial::polynomial::{Polynomial, PolynomialBasis};
    /// use rustynumpy_polynomial::series::SeriesOpts;
    /// let opts = SeriesOpts { domain: Some([0, 4].into()), ..Default::default() };
    /// let p = Polynomial::new_with([1.0, 2.0], &opts)?; // 1 + 2 (x/2 - 1)
    /// let q = p.convert::<PolynomialBasis>()?;
    /// assert_eq!(q.coef.to_vec::<f64>()?, [-1.0, 1.0]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn convert<K: Basis>(&self) -> Result<Series<K>> {
        self.convert_with(&ConvertOpts::default())
    }

    /// `p.convert(domain, kind, window)`, where the type parameter is the kind.
    pub fn convert_with<K: Basis>(&self, opts: &ConvertOpts) -> Result<Series<K>> {
        self.compose(&Series::identity_with(&SeriesOpts {
            domain: opts.domain.clone(),
            window: opts.window.clone(),
            symbol: self.symbol.clone(),
            __more: (),
        })?)
    }

    /// The integral that is zero at the zero of the window: `p.integ()`.
    pub fn integ(&self) -> Result<Self> {
        self.integ_with(&IntegOpts::default())
    }

    /// `p.integ(m, k, lbnd)`
    pub fn integ_with(&self, opts: &IntegOpts) -> Result<Self> {
        let (off, scl) = self.mapparms()?;
        let lbnd = match &opts.lbnd {
            None => 0.into(),
            Some(lbnd) => number::add(&off, &number::multiply(&scl, lbnd)?)?,
        };
        let int = IntOpts {
            m: opts.m.clone(),
            k: opts.k.clone(),
            lbnd,
            scl: number::divide(&1.0.into(), &scl)?,
            ..Default::default()
        };
        self.with_coef(B::int(&self.coef, &int)?)
    }

    /// The derivative: `p.deriv()`.
    pub fn deriv(&self) -> Result<Self> {
        self.deriv_with(1)
    }

    /// The `m`-th derivative: `p.deriv(m)`.
    pub fn deriv_with(&self, m: impl Into<Operand>) -> Result<Self> {
        let (_, scl) = self.mapparms()?;
        let der = DerOpts { m: m.into(), scl, ..Default::default() };
        self.with_coef(B::der(&self.coef, &der)?)
    }
}

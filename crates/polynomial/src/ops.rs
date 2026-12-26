//! The operators of series (`__add__`, `__divmod__` and so on of `numpy/polynomial/_polybase.py`).
//!
//! Every operator has a method that returns errors, and Rust's operators, which panic on them:
//! `p + 1`, `2.0 * &p`, `&p - &q`, `&p / 2`, `&p % &q`, `-&p`. The other operand is a series of the
//! same kind, or anything that makes an array of coefficients. There is no Rust operator for
//! `//`, `**` and `divmod`.
//!
//! Python's operators may decline (`NotImplemented`), and then Python asks the other operand. The
//! methods [`Series::try_binary`] and [`Series::try_divmod`] tell that apart from errors.

use std::any::TypeId;
use std::ops;

use rustynumpy_core::create::{IntoArray, asarray};
use rustynumpy_core::{
    Error, ErrorKind, NdArray, Operand, Result, TypeNum, bail, c128, err, umath,
};

use crate::basis::Basis;
use crate::number;
use crate::polyutils::untrimmed;
use crate::series::Series;

/// The operators that use a function of the basis with one result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
}

/// The operand next to a series: another series, or coefficients.
///
/// Whatever is no array of numbers makes the operator fail like in Python, not the conversion.
#[derive(Debug)]
pub struct Other {
    coef: Result<NdArray>,
    kind: Kind,
}

#[derive(Debug)]
enum Kind {
    /// Name of the Python type.
    Coefficients(String),
    Series(Box<Attributes>),
}

/// What a series needs to have in common with another one.
#[derive(Debug)]
struct Attributes {
    basis: TypeId,
    name: &'static str,
    domain: NdArray,
    window: NdArray,
    symbol: String,
}

impl<T: IntoArray> From<T> for Other {
    fn from(v: T) -> Other {
        let weak = v.as_weak();
        let coef = asarray(v);
        let name = match (&weak, &coef) {
            (Some(v), _) => number::type_name(v).to_owned(),
            (None, Ok(a)) if a.ndim() == 0 => scalar_type(a),
            _ => "numpy.ndarray".to_owned(),
        };
        Other { coef, kind: Kind::Coefficients(name) }
    }
}
impl<K: Basis> From<&Series<K>> for Other {
    fn from(p: &Series<K>) -> Other {
        Other {
            coef: Ok(p.coef.clone()),
            kind: Kind::Series(Box::new(Attributes {
                basis: TypeId::of::<K>(),
                name: K::CLASS_NAME,
                domain: p.domain.clone(),
                window: p.window.clone(),
                symbol: p.symbol().to_owned(),
            })),
        }
    }
}
impl<K: Basis> From<Series<K>> for Other {
    fn from(p: Series<K>) -> Other {
        (&p).into()
    }
}

/// Name of the scalar type, as error messages of Python show it.
fn scalar_type(a: &NdArray) -> String {
    match a.dtype().num() {
        TypeNum::Unicode => "numpy.str_".to_owned(),
        TypeNum::String => "numpy.bytes_".to_owned(),
        _ => format!("numpy.{}", a.dtype().name()),
    }
}

impl Other {
    /// A number next to a series. Python's `bool` in an array of objects has no type in common with
    /// coefficients, but [`Operand`] has no other place for it.
    pub(crate) fn of_value(v: &Operand) -> Result<Other> {
        if let Operand::Array(a) = v
            && let Some(v) = number::object_bool(a)?
        {
            let kind = Kind::Coefficients("bool".to_owned());
            return Ok(Other { coef: Ok(NdArray::from_elem(v)), kind });
        }
        Ok(v.clone().into())
    }

    fn type_name(&self) -> &str {
        match &self.kind {
            Kind::Coefficients(name) => name,
            Kind::Series(series) => series.name,
        }
    }
}

/// What an operator made of its operands: a value, or the reason why it declines.
type Attempt<T> = std::result::Result<T, Error>;

impl<B: Basis> Series<B> {
    /// `_get_coefficients`: fails if `other` is a series of another kind.
    fn check(&self, other: &Other) -> Result<()> {
        let Kind::Series(series) = &other.kind else {
            return Ok(());
        };
        if series.basis != TypeId::of::<B>() {
            bail!(Type, "Polynomial types differ");
        } else if !all_equal(&self.domain, &series.domain)? {
            bail!(Type, "Domains differ");
        } else if !all_equal(&self.window, &series.window)? {
            bail!(Type, "Windows differ");
        } else if self.symbol() != series.symbol {
            bail!(Value, "Polynomial symbols differ");
        }
        Ok(())
    }

    fn attempt(&self, op: BinaryOp, other: &Other, reflected: bool) -> Result<Attempt<Self>> {
        self.check(other)?;
        let calculate = || {
            let coef = other.coef.as_ref().map_err(copy_error)?;
            let (a, b) = if reflected { (coef, &self.coef) } else { (&self.coef, coef) };
            match op {
                BinaryOp::Add => B::add(a, b),
                BinaryOp::Sub => B::sub(a, b),
                BinaryOp::Mul => B::mul(a, b),
            }
        };
        Ok(match calculate() {
            Ok(coef) => Ok(self.with_coef(coef)?),
            Err(e) => Err(e),
        })
    }

    fn attempt_divmod(&self, other: &Other, reflected: bool) -> Result<Attempt<(Self, Self)>> {
        self.check(other)?;
        let calculate = || {
            let coef = other.coef.as_ref().map_err(copy_error)?;
            if reflected { B::div(coef, &self.coef) } else { B::div(&self.coef, coef) }
        };
        match calculate() {
            Ok((quo, rem)) => Ok(Ok((self.with_coef(quo)?, self.with_coef(rem)?))),
            Err(e) if e.kind() == ErrorKind::ZeroDivision => Err(e),
            Err(e) => Ok(Err(e)),
        }
    }

    /// `self + other`, `self - other`, `self * other`, or with the operands exchanged if
    /// `reflected`. `None` stands for Python's `NotImplemented`: the coefficients of `other` are of
    /// no use. A series of another basis, domain, window or symbol is an error.
    pub fn try_binary(
        &self,
        op: BinaryOp,
        other: impl Into<Other>,
        reflected: bool,
    ) -> Result<Option<Self>> {
        Ok(self.attempt(op, &other.into(), reflected)?.ok())
    }

    /// `divmod(self, other)`, or `divmod(other, self)` if `reflected`. `None` stands for Python's
    /// `NotImplemented`, as in [`Series::try_binary`].
    pub fn try_divmod(
        &self,
        other: impl Into<Other>,
        reflected: bool,
    ) -> Result<Option<(Self, Self)>> {
        Ok(self.attempt_divmod(&other.into(), reflected)?.ok())
    }

    /// What Python raises if both operands decline.
    fn unsupported(&self, op: &str, other: &Other, reflected: bool, cause: Error) -> Error {
        let (mut a, mut b) = (B::CLASS_NAME, other.type_name());
        // Python asks NumPy's arrays and scalars next, except those that are Python texts as well.
        if !reflected && b.starts_with("numpy.") && !matches!(b, "numpy.str_" | "numpy.bytes_") {
            return err!(Type, "operand '{a}' does not support ufuncs (__array_ufunc__=None)")
                .with_cause(cause);
        }
        if reflected && op == "+" && b == "numpy.ndarray" {
            return err!(
                Type,
                "Concatenation operation is not implemented for NumPy arrays, use \
                 np.concatenate() instead. Please do not rely on this error; it may not be given \
                 on all Python implementations."
            )
            .with_cause(cause);
        }
        if reflected {
            (a, b) = (b, a);
        }
        err!(Type, "unsupported operand type(s) for {op}: '{a}' and '{b}'").with_cause(cause)
    }

    pub(crate) fn binary(
        &self,
        op: BinaryOp,
        other: impl Into<Other>,
        reflected: bool,
    ) -> Result<Self> {
        let other = other.into();
        let symbol = match op {
            BinaryOp::Add => "+",
            BinaryOp::Sub => "-",
            BinaryOp::Mul => "*",
        };
        self.attempt(op, &other, reflected)?
            .map_err(|cause| self.unsupported(symbol, &other, reflected, cause))
    }

    fn division(&self, op: &str, other: Other, reflected: bool) -> Result<(Self, Self)> {
        self.attempt_divmod(&other, reflected)?
            .map_err(|cause| self.unsupported(op, &other, reflected, cause))
    }

    /// `self + other`
    pub fn add(&self, other: impl Into<Other>) -> Result<Self> {
        self.binary(BinaryOp::Add, other, false)
    }
    /// `self - other`
    pub fn sub(&self, other: impl Into<Other>) -> Result<Self> {
        self.binary(BinaryOp::Sub, other, false)
    }
    /// `self * other`
    pub fn mul(&self, other: impl Into<Other>) -> Result<Self> {
        self.binary(BinaryOp::Mul, other, false)
    }
    /// `other + self`
    pub fn radd(&self, other: impl Into<Other>) -> Result<Self> {
        self.binary(BinaryOp::Add, other, true)
    }
    /// `other - self`
    pub fn rsub(&self, other: impl Into<Other>) -> Result<Self> {
        self.binary(BinaryOp::Sub, other, true)
    }
    /// `other * self`
    pub fn rmul(&self, other: impl Into<Other>) -> Result<Self> {
        self.binary(BinaryOp::Mul, other, true)
    }

    /// `self / other`, for a number: series only divide with [`Series::floordiv`].
    ///
    /// An array without axes is taken for a NumPy scalar, so Python's arrays without axes and
    /// `bool` are for the caller to reject.
    pub fn truediv(&self, other: impl Into<Operand>) -> Result<Self> {
        let other = other.into();
        if let Operand::Array(a) = &other {
            let num = a.dtype().num();
            let class = if a.ndim() > 0 {
                Some("numpy.ndarray".to_owned())
            } else if num != TypeNum::Bool && num.is_number()
                || matches!(num, TypeNum::TimeDelta | TypeNum::Object)
            {
                None
            } else {
                Some(scalar_type(a))
            };
            if let Some(class) = class {
                bail!(
                    Type,
                    "unsupported types for true division: '<class 'numpy.polynomial.{}.{}'>', \
                     '<class '{class}'>'",
                    B::MODULE,
                    B::CLASS_NAME
                );
            }
        }
        self.floordiv(other)
    }

    /// `self // other`: the quotient of a division with remainder.
    pub fn floordiv(&self, other: impl Into<Other>) -> Result<Self> {
        Ok(self.division("//", other.into(), false)?.0)
    }
    /// `self % other`: the remainder of a division.
    pub fn mod_(&self, other: impl Into<Other>) -> Result<Self> {
        Ok(self.division("%", other.into(), false)?.1)
    }
    /// `divmod(self, other)`: quotient and remainder.
    pub fn divmod(&self, other: impl Into<Other>) -> Result<(Self, Self)> {
        self.division("divmod()", other.into(), false)
    }
    /// `other // self`
    pub fn rfloordiv(&self, other: impl Into<Other>) -> Result<Self> {
        Ok(self.division("//", other.into(), true)?.0)
    }
    /// `other % self`
    pub fn rmod(&self, other: impl Into<Other>) -> Result<Self> {
        Ok(self.division("%", other.into(), true)?.1)
    }
    /// `divmod(other, self)`
    pub fn rdivmod(&self, other: impl Into<Other>) -> Result<(Self, Self)> {
        self.division("divmod()", other.into(), true)
    }

    /// `self ** other`: a power that is an integer from 0 to 100.
    pub fn pow(&self, other: impl Into<Operand>) -> Result<Self> {
        self.with_coef(B::pow(&self.coef, other, Some(B::MAXPOWER))?)
    }
    /// `-self`
    pub fn negative(&self) -> Result<Self> {
        self.with_coef(umath::negative(&self.coef)?)
    }
}

/// Errors cannot be cloned, and this one is only a reason to decline.
fn copy_error(e: &Error) -> Error {
    Error::new(e.kind(), e.message())
}

/// `np.all(a == b)` for domains and windows
fn all_equal(a: &NdArray, b: &NdArray) -> Result<bool> {
    number::is_true(&a.eq(b)?.all(None)?.into())
}

/// Python's `==` for two series of the same basis. What cannot be compared is not equal.
impl<B: Basis> PartialEq for Series<B> {
    fn eq(&self, other: &Series<B>) -> bool {
        let equal = || -> Result<bool> {
            Ok(all_equal(&self.domain, &other.domain)?
                && all_equal(&self.window, &other.window)?
                && self.coef.shape() == other.coef.shape()
                && all_equal(&self.coef, &other.coef)?
                && self.symbol() == other.symbol())
        };
        equal().unwrap_or(false)
    }
}

impl<B: Basis> Series<B> {
    /// Are the numbers of coefficients and all coefficients equal?
    pub fn has_samecoef(&self, other: &Self) -> Result<bool> {
        Ok(self.len() == other.len() && all_equal(&self.coef, &other.coef)?)
    }
    /// Are the domains equal?
    pub fn has_samedomain<K: Basis>(&self, other: &Series<K>) -> Result<bool> {
        all_equal(&self.domain, &other.domain)
    }
    /// Are the windows equal?
    pub fn has_samewindow<K: Basis>(&self, other: &Series<K>) -> Result<bool> {
        all_equal(&self.window, &other.window)
    }
    /// Do both series have the same basis?
    pub fn has_sametype<K: Basis>(&self, _other: &Series<K>) -> bool {
        TypeId::of::<K>() == TypeId::of::<B>()
    }

    /// The series with other coefficients.
    pub(crate) fn with_coef(&self, coef: impl IntoArray) -> Result<Self> {
        Series::from_parts(
            untrimmed(coef)?,
            self.domain.copy()?,
            self.window.copy()?,
            self.symbol().to_owned(),
        )
    }
}

/// Rust's operators have no other way to report an error.
fn expect<T>(result: Result<T>) -> T {
    result.unwrap_or_else(|e| panic!("{e:?}"))
}

macro_rules! operators {
    ($($trait:ident :: $method:ident => $own:ident($other:ident);)*) => {$(
        /// Panics on errors. The method of the same name returns them.
        impl<B: Basis, T: Into<$other>> ops::$trait<T> for &Series<B> {
            type Output = Series<B>;
            fn $method(self, other: T) -> Series<B> { expect(self.$own(other)) }
        }
        /// Panics on errors. The method of the same name returns them.
        impl<B: Basis, T: Into<$other>> ops::$trait<T> for Series<B> {
            type Output = Series<B>;
            fn $method(self, other: T) -> Series<B> { expect((&self).$own(other)) }
        }
    )*};
}
operators! {
    Add::add => add(Other);
    Sub::sub => sub(Other);
    Mul::mul => mul(Other);
    Div::div => truediv(Operand);
    Rem::rem => mod_(Other);
}

macro_rules! reflected {
    ($([$($generics:tt)*] $t:ty),* $(,)?) => {$(
        reflected!(@ [$($generics)*] $t, Add::add => radd);
        reflected!(@ [$($generics)*] $t, Sub::sub => rsub);
        reflected!(@ [$($generics)*] $t, Mul::mul => rmul);
        reflected!(@ [$($generics)*] $t, Rem::rem => rmod);
    )*};
    (@ [$($generics:tt)*] $t:ty, $trait:ident :: $method:ident => $own:ident) => {
        /// Panics on errors. The method of the series returns them.
        impl<B: Basis, $($generics)*> ops::$trait<&Series<B>> for $t {
            type Output = Series<B>;
            fn $method(self, p: &Series<B>) -> Series<B> { expect(p.$own(self)) }
        }
        /// Panics on errors. The method of the series returns them.
        impl<B: Basis, $($generics)*> ops::$trait<Series<B>> for $t {
            type Output = Series<B>;
            fn $method(self, p: Series<B>) -> Series<B> { expect(p.$own(self)) }
        }
    };
}
reflected! {
    [] i32, [] i64, [] isize, [] usize, [] f32, [] f64, [] c128, [] NdArray, [] &NdArray,
    [T: IntoArray] Vec<T>, [T: IntoArray, const N: usize] [T; N],
}

impl<B: Basis> ops::Neg for &Series<B> {
    type Output = Series<B>;
    fn neg(self) -> Series<B> {
        expect(self.negative())
    }
}
impl<B: Basis> ops::Neg for Series<B> {
    type Output = Series<B>;
    fn neg(self) -> Series<B> {
        expect(self.negative())
    }
}

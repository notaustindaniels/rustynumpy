use std::ops::{Add, Div, Mul, Neg, Sub};

use rustynumpy_core::array::atleast_1d;
use rustynumpy_core::create::{
    ArrayOpts, IntoArray, Nested, array_with, asarray, concatenate, zeros,
};
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::manip::{TrimZeros, TrimZerosOpts, trim_zeros_with};
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{DType, NdArray, Operand, Result, Scalar, TypeNum, bail, c64, c128, umath};

use super::{
    PolyderOpts, PolyintOpts, element, poly, polyadd, polyder_with, polydiv, polyint_with, polymul, polysub,
    polyval, roots, steps,
};

/// A polynomial in one variable: `np.poly1d`.
///
/// It has the operators `+`, `-`, `*` and `/`. The other operand can be a polynomial, a sequence
/// of coefficients or a number (an array without axes counts as one). `p / q` for polynomials
/// gives quotient and remainder. The operators panic with NumPy's message where Python raises an
/// error; methods like [`try_add`](Self::try_add) return it.
///
/// Like in NumPy, the polynomial uses the memory of an array that it is made from, and clones
/// share their coefficients, which [`set`](Self::set) can change.
///
/// ```
/// use rustynumpy_lib::poly::poly1d;
/// let p = poly1d([1i64, 2, 3])?;
/// assert_eq!(p.to_string(), "   2\n1 x + 2 x + 3");
/// assert_eq!(p.call(5)?.item::<i64>()?, 38);
/// assert_eq!(format!("{:?}", &p * &p), "poly1d([ 1,  4, 10, 12,  9])");
/// let (q, r) = &p / &poly1d([1, 1])?;
/// assert_eq!((q.to_string(), r.to_string()), (" \n1 x + 1".into(), " \n2".into()));
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
#[derive(Clone)]
pub struct Poly1d {
    pub(super) coeffs: NdArray,
    variable: String,
}

/// Options of [`poly1d_with`].
#[derive(Clone, Debug, Default)]
pub struct Poly1dOpts {
    /// Is the first argument the sequence of roots, not of coefficients?
    pub r: bool,
    /// Name of the variable in the text form, `"x"` by default.
    pub variable: Option<String>,
    #[doc(hidden)]
    pub __more: (),
}

/// The polynomial with the given coefficients, highest power first: `np.poly1d(c)`.
///
/// Another polynomial counts as its coefficients; clone it to keep its variable, too.
pub fn poly1d(c: impl IntoArray) -> Result<Poly1d> {
    poly1d_with(c, &Poly1dOpts::default())
}

/// `np.poly1d(c_or_r, r, variable)`
///
/// ```
/// use rustynumpy_lib::poly::{Poly1dOpts, poly1d_with};
/// let opts = Poly1dOpts { r: true, variable: Some("z".into()), ..Default::default() };
/// assert_eq!(poly1d_with([1.0, 2.0], &opts)?.to_string(), "   2\n1 z - 3 z + 2");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn poly1d_with(c_or_r: impl IntoArray, opts: &Poly1dOpts) -> Result<Poly1d> {
    let c = if opts.r { poly(c_or_r)? } else { asarray(c_or_r)? };
    let c = atleast_1d(&c);
    if c.ndim() > 1 {
        bail!(Value, "Polynomial must be 1d only.");
    }
    let front = TrimZerosOpts { trim: TrimZeros::Front, ..Default::default() };
    let mut coeffs = trim_zeros_with(&c, &front)?;
    if coeffs.size() == 0 {
        let dtype = Some(coeffs.dtype().clone());
        coeffs = array_with([0], &ArrayOpts { dtype, ..Default::default() })?;
    }
    let variable = opts.variable.clone().unwrap_or_else(|| "x".to_owned());
    Ok(Poly1d { coeffs, variable })
}

/// The coefficients, for functions that take a sequence of them.
impl IntoArray for Poly1d {
    fn into_nested(self) -> Nested {
        self.coeffs.into_nested()
    }
}
impl IntoArray for &Poly1d {
    fn into_nested(self) -> Nested {
        (&self.coeffs).into_nested()
    }
}

/// The other operand of an operator.
enum Other {
    Number(Operand),
    Poly(Poly1d),
}

impl Other {
    fn new(other: impl IntoArray) -> Result<Other> {
        if let Some(number) = other.as_weak() {
            return Ok(Other::Number(number.into()));
        }
        let other = asarray(other)?;
        if other.ndim() == 0 {
            return Ok(Other::Number(other.into()));
        }
        Poly1d::new(other).map(Other::Poly)
    }
}

impl Poly1d {
    /// The polynomial with the given coefficients, highest power first: see [`poly1d`].
    pub fn new(c: impl IntoArray) -> Result<Poly1d> {
        poly1d(c)
    }

    /// The same polynomial in another variable: `np.poly1d(p, variable=variable)`.
    pub fn with_variable(&self, variable: &str) -> Poly1d {
        Poly1d { coeffs: self.coeffs.clone(), variable: variable.to_owned() }
    }

    /// The coefficients, highest power first. The first one is not zero, unless the polynomial
    /// is, or was made so by [`set`](Self::set).
    pub fn coeffs(&self) -> &NdArray {
        &self.coeffs
    }
    /// The same as [`coeffs`](Self::coeffs).
    pub fn c(&self) -> &NdArray {
        &self.coeffs
    }
    /// The same as [`coeffs`](Self::coeffs).
    pub fn coef(&self) -> &NdArray {
        &self.coeffs
    }
    /// The same as [`coeffs`](Self::coeffs).
    pub fn coefficients(&self) -> &NdArray {
        &self.coeffs
    }

    /// Name of the variable in the text form.
    pub fn variable(&self) -> &str {
        &self.variable
    }

    /// The highest power, which is also `len(p)`.
    pub fn order(&self) -> usize {
        self.coeffs.size() - 1
    }
    /// The same as [`order`](Self::order).
    pub fn o(&self) -> usize {
        self.order()
    }

    /// The numbers where the polynomial is zero, see [`roots`].
    pub fn roots(&self) -> Result<NdArray> {
        roots(&self.coeffs)
    }
    /// The same as [`roots`](Self::roots).
    pub fn r(&self) -> Result<NdArray> {
        self.roots()
    }

    /// Coefficient of `x**power`: `p[power]`. It is zero for powers beyond the order and for
    /// negative ones.
    pub fn get(&self, power: isize) -> Result<NdArray> {
        let order = self.order() as isize;
        if (0..=order).contains(&power) {
            return self.coeffs.i(order - power);
        }
        zero(self.coeffs.dtype())
    }

    /// Change the coefficient of `x**power`: `p[power] = value`.
    ///
    /// The coefficients are changed in place, unless the order becomes higher.
    pub fn set(&mut self, power: isize, value: impl IntoArray) -> Result<()> {
        if power < 0 {
            bail!(Value, "Does not support negative powers.");
        }
        let order = self.order() as isize;
        if power > order {
            let front = zeros((power - order) as usize, self.coeffs.dtype())?;
            self.coeffs = concatenate(&[&front, &self.coeffs], 0)?;
        }
        self.coeffs.set_i((order - power).max(0), value)
    }

    /// The coefficients one by one as arrays without axes, highest power first: `iter(p)`.
    pub fn iter(&self) -> impl Iterator<Item = Result<NdArray>> + '_ {
        (0..self.coeffs.size()).map(|i| self.coeffs.i(i as isize))
    }

    /// Value of the polynomial at each element of `x`: `p(x)`, see [`polyval`].
    pub fn call(&self, x: impl Into<Operand>) -> Result<NdArray> {
        polyval(&self.coeffs, x)
    }

    /// The polynomial that has another one in place of the variable: `p(q)`.
    ///
    /// ```
    /// use rustynumpy_lib::poly::poly1d;
    /// // (x + 1)**2
    /// let p = poly1d([1, 0, 0])?.compose(&poly1d([1, 1])?)?;
    /// assert_eq!(p.coeffs().to_vec::<i64>()?, [1, 2, 1]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn compose(&self, x: &Poly1d) -> Result<Poly1d> {
        compose(&self.coeffs, x)
    }

    /// Antiderivative with constant term 0, see [`polyint`](super::polyint).
    pub fn integ(&self) -> Result<Poly1d> {
        self.integ_with(&PolyintOpts::default())
    }

    /// `p.integ(m, k)`
    pub fn integ_with(&self, opts: &PolyintOpts) -> Result<Poly1d> {
        let k = opts.k.clone().unwrap_or_else(|| 0.into());
        Poly1d::new(polyint_with(&self.coeffs, &PolyintOpts { k: Some(k), ..opts.clone() })?)
    }

    /// Derivative, see [`polyder`](super::polyder).
    pub fn deriv(&self) -> Result<Poly1d> {
        self.deriv_with(&PolyderOpts::default())
    }

    /// `p.deriv(m)`
    pub fn deriv_with(&self, opts: &PolyderOpts) -> Result<Poly1d> {
        Poly1d::new(polyder_with(&self.coeffs, opts)?)
    }

    /// `p ** n`, for whole numbers `n` from 0 on.
    ///
    /// The product starts with an integer 1, so that the result has at least the precision of
    /// `int64` and the coefficients combined.
    pub fn pow(&self, n: impl Into<Operand>) -> Result<Poly1d> {
        let n = exponent(&n.into())?;
        let mut out = asarray([1i64])?;
        for _ in 0..n.as_u64().unwrap_or(u64::MAX) {
            out = polymul(&self.coeffs, out)?;
        }
        Poly1d::new(out)
    }

    /// `self + other`
    pub fn try_add(&self, other: impl IntoArray) -> Result<Poly1d> {
        Poly1d::new(polyadd(&self.coeffs, Poly1d::new(other)?)?)
    }

    /// `self - other`
    pub fn try_sub(&self, other: impl IntoArray) -> Result<Poly1d> {
        Poly1d::new(polysub(&self.coeffs, Poly1d::new(other)?)?)
    }

    /// `other - self`
    pub fn try_rsub(&self, other: impl IntoArray) -> Result<Poly1d> {
        Poly1d::new(polysub(Poly1d::new(other)?, &self.coeffs)?)
    }

    /// `self * other`
    pub fn try_mul(&self, other: impl IntoArray) -> Result<Poly1d> {
        Poly1d::new(match Other::new(other)? {
            Other::Number(v) => umath::multiply(&self.coeffs, v)?,
            Other::Poly(p) => polymul(&self.coeffs, p)?,
        })
    }

    /// `other * self`
    pub fn try_rmul(&self, other: impl IntoArray) -> Result<Poly1d> {
        Poly1d::new(match Other::new(other)? {
            Other::Number(v) => umath::multiply(v, &self.coeffs)?,
            Other::Poly(p) => polymul(&self.coeffs, p)?,
        })
    }

    /// `self / other` for a number: all coefficients are divided by it.
    pub fn try_div(&self, other: impl Into<Operand>) -> Result<Poly1d> {
        Poly1d::new(umath::divide(&self.coeffs, scalar(other.into())?)?)
    }

    /// `other / self` for a number, which is divided by each coefficient.
    pub fn try_rdiv(&self, other: impl Into<Operand>) -> Result<Poly1d> {
        Poly1d::new(umath::divide(scalar(other.into())?, &self.coeffs)?)
    }

    /// `self / other` for a polynomial or its coefficients: quotient and remainder, see
    /// [`polydiv`]. Zeros in front of the coefficients of `other` are left out. (NumPy divides by
    /// them if they were set later, which gives infinities and NaNs.)
    pub fn try_divmod(&self, other: impl IntoArray) -> Result<(Poly1d, Poly1d)> {
        let (q, r) = polydiv(&self.coeffs, Poly1d::new(other)?)?;
        Ok((Poly1d::new(q)?, Poly1d::new(r)?))
    }

    /// `other / self` for a polynomial or its coefficients.
    pub fn try_rdivmod(&self, other: impl IntoArray) -> Result<(Poly1d, Poly1d)> {
        Poly1d::new(other)?.try_divmod(self)
    }

    /// `-self`
    pub fn try_neg(&self) -> Result<Poly1d> {
        Poly1d::new(umath::negative(&self.coeffs)?)
    }

    /// `self == other`: do they have the same coefficients? The variable does not matter.
    pub fn equals(&self, other: &Poly1d) -> Result<bool> {
        Ok(self.coeffs.shape() == other.coeffs.shape()
            && truth_value(&self.coeffs.eq(&other.coeffs)?.all(None)?)?)
    }
}

/// `np.polyval(p, x)` for a polynomial `x`, that is `p(x)` for coefficients `p`.
fn compose(p: &NdArray, x: &Poly1d) -> Result<Poly1d> {
    let mut y: Option<Poly1d> = None;
    for i in 0..steps(p)? {
        // The order of the factors decides about roundings.
        let product = match &y {
            None => x.try_rmul(0)?,
            Some(y) => y.try_mul(x)?,
        };
        y = Some(product.try_add(element(p, i)?.to_array()?)?);
    }
    y.map_or_else(|| Poly1d::new([0]), Ok)
}

/// `dtype.type(0)`
fn zero(dtype: &DType) -> Result<NdArray> {
    let num = dtype.num();
    Ok(match num {
        TypeNum::String => NdArray::from_scalar(&Scalar::Bytes(Vec::new())),
        TypeNum::Unicode => NdArray::from_scalar(&Scalar::Str(vec!['0' as u32])),
        TypeNum::Void => NdArray::zeros((), DType::void(1))?,
        TypeNum::DateTime => {
            bail!(Value, "Converting an integer to a NumPy datetime requires a specified unit")
        }
        TypeNum::TimeDelta => {
            warn(
                Category::Deprecation,
                "The 'generic' unit for NumPy timedelta is deprecated, and will raise an error in \
                 the future. This includes implicit conversion of bare integers (e.g. `+ 1`). \
                 Please use a specific unit instead.",
            )?;
            NdArray::zeros((), "m8")?
        }
        _ if num.is_number() || num.is_bool() => NdArray::zeros((), DType::builtin(num))?,
        _ => asarray(0)?.astype(dtype)?,
    })
}

/// The operand of a division, which has to be a single number.
fn scalar(v: Operand) -> Result<Operand> {
    if !v.shape().is_empty() {
        bail!(Type, "a number is needed here; use try_divmod to divide by a polynomial");
    }
    Ok(v)
}

/// The number of factors of `p ** n`.
fn exponent(n: &Operand) -> Result<PyInt> {
    if !n.shape().is_empty() {
        bail!(Value, "Power to non-negative integers only.");
    }
    let (float, name) = match n {
        Operand::Weak(WeakScalar::Int(v)) => {
            if v.is_negative() {
                bail!(Value, "Power to non-negative integers only.");
            }
            return Ok(v.clone());
        }
        Operand::Weak(WeakScalar::Float(v)) => (*v, "float".to_owned()),
        Operand::Weak(WeakScalar::Complex(_)) => bail!(
            Type,
            "int() argument must be a string, a bytes-like object or a real number, not 'complex'"
        ),
        Operand::Array(a) => {
            let num = a.dtype().num();
            if num.is_integer() || num.is_bool() {
                let v: PyInt = match num.is_unsigned() {
                    true => a.astype(DType::U64)?.item::<u64>()?.into(),
                    false => a.astype(DType::I64)?.item::<i64>()?.into(),
                };
                return exponent(&v.into());
            }
            let name = format!("numpy.{}", a.dtype().scalar_name());
            if num.is_complex() {
                // Only the real part takes part in `int(n)`, which has to be equal to `n`.
                let v: c128 = a.astype(DType::C128)?.item()?;
                if v.im != 0.0 {
                    bail!(Value, "Power to non-negative integers only.");
                }
                (v.re, name)
            } else if num.is_float() {
                (a.astype(DType::F64)?.item()?, name)
            } else {
                bail!(Value, "Power to non-negative integers only.");
            }
        }
    };
    if float.is_nan() {
        bail!(Value, "cannot convert float NaN to integer");
    }
    if float.is_infinite() {
        bail!(Overflow, "cannot convert float infinity to integer");
    }
    if float.trunc() != float || float < 0.0 {
        bail!(Value, "Power to non-negative integers only.");
    }
    bail!(Type, "'{name}' object cannot be interpreted as an integer")
}

/// Panics if the coefficients cannot be compared; see [`Poly1d::equals`].
impl PartialEq for Poly1d {
    #[track_caller]
    fn eq(&self, other: &Poly1d) -> bool {
        must(self.equals(other))
    }
}

#[track_caller]
fn must<T>(result: Result<T>) -> T {
    match result {
        Ok(v) => v,
        Err(e) => panic!("{e}"),
    }
}

macro_rules! operators {
    ($($Op:ident $op:ident $method:ident $reflected:ident;)*) => {$(
        impl<R: IntoArray> $Op<R> for &Poly1d {
            type Output = Poly1d;
            #[track_caller]
            fn $op(self, rhs: R) -> Poly1d {
                must(self.$method(rhs))
            }
        }
        impl<R: IntoArray> $Op<R> for Poly1d {
            type Output = Poly1d;
            #[track_caller]
            fn $op(self, rhs: R) -> Poly1d {
                must(self.$method(rhs))
            }
        }
        operators!(@left $Op $op $reflected bool i64 f64 c64 c128);
    )*};
    (@left $Op:ident $op:ident $reflected:ident $($t:ty)*) => {$(
        impl $Op<&Poly1d> for $t {
            type Output = Poly1d;
            #[track_caller]
            fn $op(self, rhs: &Poly1d) -> Poly1d {
                must(rhs.$reflected(self))
            }
        }
        impl $Op<Poly1d> for $t {
            type Output = Poly1d;
            #[track_caller]
            fn $op(self, rhs: Poly1d) -> Poly1d {
                must(rhs.$reflected(self))
            }
        }
    )*};
}
operators! {
    Add add try_add try_add;
    Sub sub try_sub try_rsub;
    Mul mul try_mul try_rmul;
}
operators!(@left Div div try_rdiv bool i64 f64 c64 c128);

macro_rules! divide {
    ($($t:ty)*) => {$(
        impl<R: Into<Operand>> Div<R> for $t {
            type Output = Poly1d;
            #[track_caller]
            fn div(self, rhs: R) -> Poly1d {
                must(self.try_div(rhs))
            }
        }
        impl Div<&Poly1d> for $t {
            type Output = (Poly1d, Poly1d);
            #[track_caller]
            fn div(self, rhs: &Poly1d) -> (Poly1d, Poly1d) {
                must(self.try_divmod(rhs))
            }
        }
        impl Div<Poly1d> for $t {
            type Output = (Poly1d, Poly1d);
            #[track_caller]
            fn div(self, rhs: Poly1d) -> (Poly1d, Poly1d) {
                must(self.try_divmod(rhs))
            }
        }
        impl Neg for $t {
            type Output = Poly1d;
            #[track_caller]
            fn neg(self) -> Poly1d {
                must(self.try_neg())
            }
        }
    )*};
}
divide!(Poly1d & Poly1d);

//! Polynomials given by their coefficients, highest power first (`lib/_polynomial_impl.py`).
//!
//! The functions take and return arrays of coefficients. [`Poly1d`] is a polynomial with
//! operators, a variable and a text form.

mod class;
mod fit;
pub(crate) mod text;

pub use class::{Poly1d, Poly1dOpts, poly1d, poly1d_with};
pub use fit::{PolyfitCov, PolyfitOpts, PolyfitResult, polyfit, polyfit_with};

use rustynumpy_core::array::atleast_1d;
use rustynumpy_core::create::{
    IntoArray, Nested, arange, asarray, concatenate, ones, zeros, zeros_like,
};
use rustynumpy_core::dtype::info::mintypecode;
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::linear::products::convolve;
use rustynumpy_core::manip::{diag, hstack};
use rustynumpy_core::object::runtime;
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::reductions::{IscloseOpts, allclose_with};
use rustynumpy_core::sorting::sort;
use rustynumpy_core::{DType, NdArray, Operand, Result, TypeNum, bail, err, s, ufuncs, umath};
use rustynumpy_linalg::spectral::{eigvals, to_real_if_imag_zero};

use crate::number::{self, python_number};

/// `len(a)`
fn length(a: &NdArray) -> Result<usize> {
    a.shape().first().copied().ok_or_else(|| err!(Type, "len() of unsized object"))
}

/// The argument of a function that looks for arrays inside of it, so that it has to be iterable.
fn iterable(a: impl IntoArray) -> Result<NdArray> {
    let a = a.into_nested();
    let is_text = match &a {
        Nested::Values(v) | Nested::Scalars(v) => {
            matches!(v.dtype().num(), TypeNum::String | TypeNum::Unicode)
        }
        _ => false,
    };
    let a = asarray(a)?;
    if a.ndim() == 0 && !is_text {
        bail!(Type, "dispatcher for __array_function__ did not return an iterable");
    }
    Ok(atleast_1d(&a))
}

/// Coefficients of the polynomial with the given roots: `np.poly(seq_of_zeros)`.
///
/// The leading coefficient is 1. For a square matrix the roots are its eigenvalues, so that the
/// result is its characteristic polynomial. The coefficients are real if the complex roots come
/// in conjugate pairs. Without roots the result is the number 1.
///
/// ```
/// use rustynumpy_lib::poly::poly;
/// // (x - 1) (x - 2) = x**2 - 3 x + 2
/// assert_eq!(poly([1.0, 2.0])?.to_vec::<f64>()?, [1.0, -3.0, 2.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn poly(seq_of_zeros: impl IntoArray) -> Result<NdArray> {
    let zeros = iterable(seq_of_zeros)?;
    let zeros = match *zeros.shape() {
        [m, n] if m == n && m != 0 => eigvals(&zeros)?,
        [_] if zeros.dtype().num() == TypeNum::Object => zeros,
        [_] => {
            let code = mintypecode(&[&zeros.dtype().char().to_string()])?;
            zeros.astype(code.as_str())?
        }
        _ => bail!(Value, "input must be 1d or non-empty square 2d array."),
    };
    if zeros.size() == 0 {
        return Ok(NdArray::from_elem(1.0));
    }

    let dtype = zeros.dtype();
    let mut a = ones(1, dtype)?;
    for i in 0..zeros.size() {
        let factor = ones(2, dtype)?;
        factor.set_i(1, number::neg(zeros.i(i as isize)?)?)?;
        a = convolve(&a, &factor)?;
    }
    if a.dtype().num().is_complex() {
        let roots = zeros.astype(DType::C128)?;
        let conjugate = sort(&umath::conjugate(&roots)?, -1)?;
        if truth_value(&sort(&roots, -1)?.eq(&conjugate)?.all(None)?)? {
            a = a.real()?.copy()?;
        }
    }
    Ok(a)
}

/// The numbers where a polynomial is zero: `np.roots(p)`.
///
/// They are the eigenvalues of the companion matrix, in no particular order, and complex unless
/// the coefficients are real and all roots too. Zeros at the end of `p` give roots of exactly 0.
///
/// ```
/// use rustynumpy_lib::poly::roots;
/// let r = roots([1.0, -3.0, 2.0])?.to_vec::<f64>()?;
/// assert!((r[0] - 2.0).abs() < 1e-14 && (r[1] - 1.0).abs() < 1e-14);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn roots(p: impl IntoArray) -> Result<NdArray> {
    let p = iterable(p)?;
    if p.ndim() != 1 {
        bail!(Value, "Input must be a rank-1 array.");
    }
    let nonzero = p.nonzero()?[0].to_vec::<i64>()?;
    let (Some(&first), Some(&last)) = (nonzero.first(), nonzero.last()) else {
        return zeros(0, DType::F64);
    };
    let trailing_zeros = p.size() - last as usize - 1;

    let mut p = p.i(s![first as isize..last as isize + 1])?;
    if !p.dtype().num().is_float() && !p.dtype().num().is_complex() {
        p = p.astype(DType::F64)?;
    }
    let n = p.size();
    let roots = if n > 1 {
        let companion = diag(&ones(n - 2, p.dtype())?, -1)?;
        companion.set_i(s![0, ..], umath::divide(umath::negative(p.i(s![1..])?)?, p.i(0)?)?)?;
        to_real_if_imag_zero(&eigvals(&companion)?, companion.dtype())?
    } else {
        zeros(0, DType::F64)?
    };
    let zeros = zeros(trailing_zeros, roots.dtype())?;
    hstack(&[roots, zeros])
}

/// Options of [`polyint_with`] and [`Poly1d::integ_with`].
#[derive(Clone, Debug)]
pub struct PolyintOpts {
    /// How many times to integrate.
    pub m: isize,
    /// Constants of integration, that of the first integration first: a number, or at least as
    /// many as there are integrations. A single one serves for all. Zero by default.
    pub k: Option<Operand>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for PolyintOpts {
    fn default() -> Self {
        PolyintOpts { m: 1, k: None, __more: () }
    }
}

/// An antiderivative of a polynomial, whose constant term is 0: `np.polyint(p)`.
///
/// ```
/// use rustynumpy_lib::poly::polyint;
/// assert_eq!(polyint([6.0, 2.0, 1.0])?.to_vec::<f64>()?, [2.0, 1.0, 1.0, 0.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn polyint(p: impl IntoArray) -> Result<NdArray> {
    polyint_with(p, &PolyintOpts::default())
}

/// `np.polyint(p, m, k)`
pub fn polyint_with(p: impl IntoArray, opts: &PolyintOpts) -> Result<NdArray> {
    let Ok(m) = usize::try_from(opts.m) else {
        bail!(Value, "Order of integral must be positive (see polyder)");
    };
    let mut k = match &opts.k {
        None => zeros(m, DType::F64)?,
        Some(k) => atleast_1d(&k.to_array()?),
    };
    let mut p = asarray(p)?;
    for m in (0..=m).rev() {
        if length(&k)? == 1 && m > 1 {
            k = umath::multiply(element(&k, 0)?, ones(m, DType::F64)?)?;
        }
        if length(&k)? < m {
            bail!(Value, "k must be a scalar or a rank-1 array of length 1 or >m.");
        }
        if m > 0 {
            let powers = arange(length(&p)?, 0, -1)?;
            let mut constant = k.i(s![..1])?;
            if k.ndim() == 1 {
                constant = atleast_1d(&element(&k, 0)?.to_array()?);
            }
            p = concatenate(&[umath::divide(&p, powers)?, constant], 0)?;
            k = k.i(s![1..])?;
        }
    }
    Ok(p)
}

/// Options of [`polyder_with`] and [`Poly1d::deriv_with`].
#[derive(Clone, Debug)]
pub struct PolyderOpts {
    /// How many times to differentiate.
    pub m: isize,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for PolyderOpts {
    fn default() -> Self {
        PolyderOpts { m: 1, __more: () }
    }
}

/// The derivative of a polynomial: `np.polyder(p)`. That of a constant has no coefficients.
///
/// ```
/// use rustynumpy_lib::poly::polyder;
/// assert_eq!(polyder([1, 1, 1, 1])?.to_vec::<i64>()?, [3, 2, 1]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn polyder(p: impl IntoArray) -> Result<NdArray> {
    polyder_with(p, &PolyderOpts::default())
}

/// `np.polyder(p, m)`
pub fn polyder_with(p: impl IntoArray, opts: &PolyderOpts) -> Result<NdArray> {
    if opts.m < 0 {
        bail!(Value, "Order of derivative must be positive (see polyint)");
    }
    let mut p = asarray(p)?;
    for m in (0..=opts.m).rev() {
        // As in NumPy one more derivative than asked for is taken, which matters for errors.
        let n = length(&p)? as isize - 1;
        let derivative = umath::multiply(p.i(s![..-1])?, arange(n, 0, -1)?)?;
        let is_last = derivative.shape() == p.shape() && derivative.dtype() == p.dtype();
        if m == 0 || is_last {
            break;
        }
        p = derivative;
    }
    Ok(p)
}

/// The value of a polynomial at each element of `x`: `np.polyval(p, x)`. To insert a polynomial
/// for `x`, use [`Poly1d::compose`].
///
/// ```
/// use rustynumpy_lib::poly::polyval;
/// // 3 * 5**2 + 0 * 5 + 1
/// assert_eq!(polyval([3, 0, 1], 5)?.item::<i64>()?, 76);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn polyval(p: impl IntoArray, x: impl Into<Operand>) -> Result<NdArray> {
    let p = asarray(p)?;
    let x = x.into().to_array()?;
    let mut y = zeros_like(&x)?;
    for i in 0..steps(&p)? {
        y = number::add(umath::multiply(&y, &x)?, element(&p, i)?)?.to_array()?;
    }
    Ok(y)
}

/// `a[i]`. Texts have a dtype of their own then, and numbers in arrays of objects are Python's.
fn element(a: &NdArray, i: isize) -> Result<Operand> {
    let element = a.i(i)?;
    match element.dtype().num() {
        TypeNum::String | TypeNum::Unicode if element.ndim() == 0 => {
            Ok(NdArray::from_scalar(&element.to_scalar()?).into())
        }
        TypeNum::Object if element.ndim() == 0 => python_number(element),
        _ => Ok(element.into()),
    }
}

/// `w.dtype`, which only NumPy's own numbers and arrays have.
fn dtype_of(w: Operand) -> Result<DType> {
    let class = match &w {
        Operand::Weak(WeakScalar::Int(_)) => "int".to_owned(),
        Operand::Weak(WeakScalar::Float(_)) => "float".to_owned(),
        Operand::Weak(WeakScalar::Complex(_)) => "complex".to_owned(),
        Operand::Array(a) => match (a.ndim(), a.dtype().num()) {
            (0, TypeNum::Object) => runtime().type_name(&a.get(&[])?),
            _ => return Ok(a.dtype().clone()),
        },
    };
    bail!(Attribute, "'{class}' object has no attribute 'dtype'")
}

/// Length of the first axis, which a loop runs over.
fn steps(a: &NdArray) -> Result<isize> {
    match a.shape().first() {
        Some(&n) => Ok(n as isize),
        None => bail!(Type, "iteration over a 0-d array"),
    }
}

/// `a1` and `a2` with zeros in front of the shorter one.
fn aligned(a1: impl IntoArray, a2: impl IntoArray) -> Result<[NdArray; 2]> {
    let (a1, a2) = (atleast_1d(&asarray(a1)?), atleast_1d(&asarray(a2)?));
    let (m, n) = (a1.shape()[0], a2.shape()[0]);
    let extend = |a: NdArray, by: usize| concatenate(&[zeros(by, a.dtype())?, a], 0);
    Ok(match m.cmp(&n) {
        std::cmp::Ordering::Equal => [a1, a2],
        std::cmp::Ordering::Less => [extend(a1, n - m)?, a2],
        std::cmp::Ordering::Greater => [a1, extend(a2, m - n)?],
    })
}

/// Sum of two polynomials: `np.polyadd(a1, a2)`.
///
/// ```
/// use rustynumpy_lib::poly::polyadd;
/// assert_eq!(polyadd([1, 2], [9, 5, 4])?.to_vec::<i64>()?, [9, 6, 6]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn polyadd(a1: impl IntoArray, a2: impl IntoArray) -> Result<NdArray> {
    let [a1, a2] = aligned(a1, a2)?;
    umath::add(a1, a2)
}

/// Difference of two polynomials: `np.polysub(a1, a2)`.
pub fn polysub(a1: impl IntoArray, a2: impl IntoArray) -> Result<NdArray> {
    let [a1, a2] = aligned(a1, a2)?;
    umath::subtract(a1, a2)
}

/// Product of two polynomials: `np.polymul(a1, a2)`. Zeros in front of the coefficients are
/// left out.
///
/// ```
/// use rustynumpy_lib::poly::polymul;
/// assert_eq!(polymul([1, 2, 3], [9, 5, 1])?.to_vec::<i64>()?, [9, 23, 38, 17, 3]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn polymul(a1: impl IntoArray, a2: impl IntoArray) -> Result<NdArray> {
    let (a1, a2) = (Poly1d::new(a1)?, Poly1d::new(a2)?);
    convolve(a1.coeffs(), a2.coeffs())
}

/// Quotient and remainder of two polynomials: `np.polydiv(u, v)`.
///
/// ```
/// use rustynumpy_lib::poly::polydiv;
/// let (q, r) = polydiv([3.0, 5.0, 2.0], [2.0, 1.0])?;
/// assert_eq!(q.to_vec::<f64>()?, [1.5, 1.75]);
/// assert_eq!(r.to_vec::<f64>()?, [0.25]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn polydiv(u: impl IntoArray, v: impl IntoArray) -> Result<(NdArray, NdArray)> {
    let (u, v) = (asarray(u)?, asarray(v)?);
    let u = umath::add(atleast_1d(&u), 0.0)?;
    let v = umath::add(atleast_1d(&v), 0.0)?;
    let first = element(&v, 0)?;
    let dtype = dtype_of(number::add(element(&u, 0)?, first.clone())?)?;
    let (m, n) = (u.shape()[0] as isize - 1, v.shape()[0] as isize - 1);
    let scale = number::div(1.0, first)?;
    let q = zeros((m - n + 1).max(1) as usize, &dtype)?;
    let mut r = u.astype(&dtype)?;
    for k in 0..(m - n + 1) {
        let d = number::mul(&scale, r.i(k)?)?;
        q.set_i(k, d.clone())?;
        let window = r.i(s![k..k + n + 1])?;
        ufuncs::SUBTRACT.call_into([(&window).into(), umath::multiply(&d, &v)?.into()], &window)?;
    }
    let opts = IscloseOpts { rtol: 1e-14.into(), ..Default::default() };
    while allclose_with(r.i(0)?, 0, &opts)? && r.shape()[r.ndim() - 1] > 1 {
        r = r.i(s![1..])?;
    }
    Ok((q, r))
}

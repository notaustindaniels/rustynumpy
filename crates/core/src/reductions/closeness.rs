//! `isclose`, `allclose`, `array_equal` and `array_equiv` (`_core/numeric.py`).

use rustynumpy_math::fpe::FpFlags;

use crate::args::Order;
use crate::array::{AstypeOpts, NdArray, broadcast};
use crate::create::{IntoArray, asarray};
use crate::dtype::{DType, ResultArg, TypeNum, result_type};
use crate::dtype_ops::truth_value;
use crate::element::{Complex, c128};
use crate::error::Result;
use crate::errstate::{self, ErrMode};
use crate::object::CmpOp;
use crate::operand::{Operand, WeakScalar};
use crate::printing::array_format;
use crate::ufunc::UFunc;
use crate::umath::ufuncs;
use crate::warnings::{self, Category};
use crate::{bail, pytext};

/// Keyword arguments of [`isclose_with`] and [`allclose_with`].
#[derive(Clone, Debug)]
pub struct IscloseOpts {
    /// Tolerance relative to the absolute value of the second operand.
    pub rtol: Operand,
    /// Absolute tolerance.
    pub atol: Operand,
    /// Is NaN close to NaN?
    pub equal_nan: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for IscloseOpts {
    fn default() -> Self {
        IscloseOpts { rtol: 1e-5.into(), atol: 1e-8.into(), equal_nan: false, __more: () }
    }
}

/// Keyword arguments of [`array_equal_with`].
#[derive(Clone, Debug, Default)]
pub struct ArrayEqualOpts {
    /// Is NaN equal to NaN? Then dtypes without a test for NaN are an error.
    pub equal_nan: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Is `|a - b| <= 1e-8 + 1e-5 * |b|`, elementwise? Infinities are close to themselves only.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_core::reductions::isclose;
///
/// let a = NdArray::from_vec(vec![1.0, 2.0]);
/// assert_eq!(isclose(&a, 1.0 + 1e-9)?.to_vec::<bool>()?, [true, false]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn isclose(a: impl Into<Operand>, b: impl Into<Operand>) -> Result<NdArray> {
    isclose_with(a, b, &IscloseOpts::default())
}

/// [`isclose`] with keyword arguments.
pub fn isclose_with(
    a: impl Into<Operand>,
    b: impl Into<Operand>,
    opts: &IscloseOpts,
) -> Result<NdArray> {
    close(a.into(), b.into(), opts)
}

/// Are all elements close to each other? See [`isclose`].
pub fn allclose(a: impl Into<Operand>, b: impl Into<Operand>) -> Result<bool> {
    allclose_with(a, b, &IscloseOpts::default())
}

/// [`allclose`] with keyword arguments.
pub fn allclose_with(
    a: impl Into<Operand>,
    b: impl Into<Operand>,
    opts: &IscloseOpts,
) -> Result<bool> {
    truth_value(&close(a.into(), b.into(), opts)?.all(None)?)
}

fn close(x: Operand, y: Operand, opts: &IscloseOpts) -> Result<NdArray> {
    let IscloseOpts { rtol, atol, equal_nan, __more: () } = opts;
    // The absolute value of the smallest integer would be negative.
    let y = match y {
        Operand::Array(y) if y.dtype().num() != TypeNum::TimeDelta => {
            let dtype = result_type([ResultArg::from(&y), ResultArg::from(1.0)])?;
            let opts = AstypeOpts { copy: false, order: Order::K, ..<_>::default() };
            y.astype_with(dtype, &opts)?.into()
        }
        Operand::Weak(WeakScalar::Int(y)) => y.to_f64()?.into(),
        y => y,
    };
    if !(all_finite(atol)? && all_finite(rtol)?) {
        invalid_tolerance(atol, rtol)?;
    }
    errstate::ignoring(FpFlags::INVALID, || {
        let distance = absolute(&binary(&ufuncs::SUBTRACT, &x, &y)?)?;
        let tolerance = binary(&ufuncs::MULTIPLY, rtol, &absolute(&y)?)?;
        let tolerance = binary(&ufuncs::ADD, atol, &tolerance)?;
        let near = ufuncs::LESS_EQUAL.call([distance, tolerance])?;
        let finite = ufuncs::ISFINITE.call([y.clone()])?;
        let near = ufuncs::BITWISE_AND.call([near.into(), finite.into()])?;
        // References, so that the result does not take the memory and layout of an operand.
        let near = ufuncs::BITWISE_OR.call([(&near).into(), (&equal(&x, &y)?).into()])?;
        if !equal_nan {
            return Ok(near);
        }
        let (x, y) = (ufuncs::ISNAN.call([x])?, ufuncs::ISNAN.call([y])?);
        let both = ufuncs::BITWISE_AND.call([x.into(), y.into()])?;
        if near.ndim() == 0 {
            return ufuncs::BITWISE_OR.call([near.into(), both.into()]);
        }
        ufuncs::BITWISE_OR.call_into([(&near).into(), both.into()], &near)?;
        Ok(near)
    })
}

fn all_finite(v: &Operand) -> Result<bool> {
    match v {
        Operand::Weak(WeakScalar::Float(v)) => Ok(v.is_finite()),
        v => truth_value(&ufuncs::ISFINITE.call([v.clone()])?.all(None)?),
    }
}

fn invalid_tolerance(atol: &Operand, rtol: &Operand) -> Result<()> {
    let mode = errstate::current()?.invalid;
    if !matches!(mode, ErrMode::Warn | ErrMode::Raise | ErrMode::Print) {
        return Ok(());
    }
    let (atol, rtol) = (text(atol)?, text(rtol)?);
    let message = format!("One of rtol or atol is not valid, atol: {atol}, rtol: {rtol}");
    match mode {
        ErrMode::Warn => warnings::warn(Category::Runtime, &message),
        ErrMode::Raise => bail!(FloatingPoint, "{message}"),
        _ => {
            use std::io::Write;
            // A closed standard output is no reason to fail.
            let _ = writeln!(std::io::stdout(), "{message}");
            Ok(())
        }
    }
}

/// `format(v)`
fn text(v: &Operand) -> Result<String> {
    Ok(match v {
        Operand::Weak(WeakScalar::Int(v)) => v.to_string(),
        Operand::Weak(WeakScalar::Float(v)) => pytext::repr_f64(*v),
        Operand::Weak(WeakScalar::Complex(v)) => pytext::repr_complex(v.re, v.im),
        Operand::Array(a) => array_format(a, "")?,
    })
}

/// An operator on two operands, at least one of which is not a Python integer. Two Python
/// numbers follow the rules of Python, which has no floating point errors here.
fn binary(ufunc: &UFunc, a: &Operand, b: &Operand) -> Result<Operand> {
    let (Operand::Weak(x), Operand::Weak(y)) = (a, b) else {
        // A Python number with a NumPy scalar is arithmetic on scalars. (Whatever is
        // computed from arrays without dimensions is a scalar.)
        let is_scalar = |v: &Operand| matches!(v, Operand::Array(v) if v.ndim() == 0 && v.dtype().num().is_number());
        let (mut out, flags) = ufunc.call_status(&[a.clone(), b.clone()], &<_>::default())?;
        if !flags.is_empty() {
            match matches!(a, Operand::Weak(_)) && is_scalar(b) && ufunc.name() != "subtract" {
                true => errstate::report(&format!("scalar {}", ufunc.name()), flags)?,
                false => errstate::report(ufunc.name(), flags)?,
            }
        }
        return Ok(out.pop().expect("a ufunc returns all outputs").into());
    };
    if let (Some(x), Some(y)) = (real(x)?, real(y)?) {
        return Ok(match ufunc.name() {
            "subtract" => x - y,
            "multiply" => x * y,
            _ => x + y,
        }
        .into());
    }
    let (x, y) = (complex(x)?, complex(y)?);
    Ok(match ufunc.name() {
        "subtract" => x - y,
        "multiply" => Complex::new(x.re * y.re - x.im * y.im, x.re * y.im + x.im * y.re),
        _ => x + y,
    }
    .into())
}

fn real(v: &WeakScalar) -> Result<Option<f64>> {
    match v {
        WeakScalar::Int(v) => v.to_f64().map(Some),
        WeakScalar::Float(v) => Ok(Some(*v)),
        WeakScalar::Complex(_) => Ok(None),
    }
}

fn complex(v: &WeakScalar) -> Result<c128> {
    match v {
        WeakScalar::Complex(v) => Ok(*v),
        v => Ok(Complex::new(real(v)?.unwrap_or_default(), 0.0)),
    }
}

/// `abs(v)`
fn absolute(v: &Operand) -> Result<Operand> {
    match v {
        Operand::Weak(WeakScalar::Complex(v)) => {
            let abs = v.re.hypot(v.im);
            if abs.is_infinite() && v.re.is_finite() && v.im.is_finite() {
                bail!(Overflow, "absolute value too large");
            }
            Ok(abs.into())
        }
        Operand::Weak(v) => Ok(real(v)?.unwrap_or_default().abs().into()),
        // The absolute value of a complex scalar has no errors.
        Operand::Array(a) if a.ndim() == 0 && a.dtype().num().is_complex() => {
            let (mut out, _) =
                ufuncs::ABSOLUTE.call_status(std::slice::from_ref(v), &<_>::default())?;
            Ok(out.pop().expect("a ufunc returns all outputs").into())
        }
        Operand::Array(_) => Ok(ufuncs::ABSOLUTE.call([v.clone()])?.into()),
    }
}

/// `x == y`
fn equal(x: &Operand, y: &Operand) -> Result<NdArray> {
    match (x, y) {
        (Operand::Array(x), y) => x.rich_compare(y, CmpOp::Eq),
        (x, Operand::Array(y)) => y.rich_compare(x, CmpOp::Eq),
        _ => ufuncs::EQUAL.call([x.clone(), y.clone()]),
    }
}

/// Do two arrays have the same shape and equal elements? `false` if one of them cannot be
/// made an array.
pub fn array_equal(a1: impl IntoArray, a2: impl IntoArray) -> Result<bool> {
    array_equal_with(a1, a2, &ArrayEqualOpts::default())
}

/// [`array_equal`] with keyword arguments.
pub fn array_equal_with(
    a1: impl IntoArray,
    a2: impl IntoArray,
    opts: &ArrayEqualOpts,
) -> Result<bool> {
    let ArrayEqualOpts { equal_nan, __more: () } = opts;
    let (Ok(a1), Ok(a2)) = (asarray(a1), asarray(a2)) else { return Ok(false) };
    if a1.shape() != a2.shape() {
        return Ok(false);
    }
    if !equal_nan {
        return all_equal(&a1, &a2);
    }
    if is_same(&a1, &a2) {
        return Ok(true);
    }
    if cannot_hold_nan(a1.dtype()) && cannot_hold_nan(a2.dtype()) {
        return all_equal(&a1, &a2);
    }
    let all = |a: &NdArray| truth_value(&a.all(None)?);
    let nan1 = ufuncs::ISNAN.call([(&a1).into()])?;
    if all(&nan1)? {
        return all(&ufuncs::ISNAN.call([a2.into()])?);
    }
    let equal = a1.eq(&a2)?;
    let nan2 = ufuncs::ISNAN.call([a2.into()])?;
    let both = ufuncs::BITWISE_AND.call([nan1.into(), nan2.into()])?;
    all(&ufuncs::BITWISE_OR.call([equal.into(), both.into()])?)
}

/// Are two arrays equal after broadcasting them to a common shape? `false` if there is none.
pub fn array_equiv(a1: impl IntoArray, a2: impl IntoArray) -> Result<bool> {
    let (Ok(a1), Ok(a2)) = (asarray(a1), asarray(a2)) else { return Ok(false) };
    if broadcast(&[a1.shape(), a2.shape()]).is_err() {
        return Ok(false);
    }
    all_equal(&a1, &a2)
}

fn all_equal(a: &NdArray, b: &NdArray) -> Result<bool> {
    truth_value(&a.eq(b)?.all(None)?)
}

/// Python's `is`: handles to the same elements stand for the same array.
fn is_same(a: &NdArray, b: &NdArray) -> bool {
    a.data_ptr() == b.data_ptr()
        && a.storage().ptr_eq(b.storage())
        && a.strides() == b.strides()
        && a.dtype().is_same(b.dtype())
}

/// NumPy asks unsigned integers for NaNs nevertheless, which makes no difference.
fn cannot_hold_nan(dtype: &DType) -> bool {
    dtype.num().is_bool() || dtype.num().is_integer()
}

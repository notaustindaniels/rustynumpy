//! The functions of all bases, made of their [`Rules`] (`numpy/polynomial/polyutils.py`, and what
//! NumPy has in the file of each basis).

use super::polynomial::PowerBasis;
use super::polyutils::{one_dimensional, one_series, trimmed, two_series};
use super::rules::Rules;
use super::{Der, Int};
use crate::args::{Number, Operand, Single};
use crate::ufunc::{ADD, MULTIPLY};
use crate::{Array, ArrayLike, ArrayView, DType, Kind, calls};
use rustynumpy_core::dims::normalize_axis;
use rustynumpy_core::{Error, Result};

/// The numbers `start`, `start + step`, ... as coefficients of this dtype.
pub fn count(len: usize, start: f64, step: f64, dtype: &DType) -> Result<Array> {
    let numbers = (0..len).map(|i| start + step * i as f64);
    Array::of_vec(numbers.collect::<Vec<_>>()).cast_to(dtype.engine())
}

/// The same numbers, one for each coefficient of `c`, which may have several axes.
pub fn count_along(c: &ArrayView<'_>, start: f64, step: f64) -> Result<Array> {
    let mut shape = vec![1; c.ndim()];
    shape[0] = -1;
    let numbers = count(c.shape()[0], start, step, &c.dtype())?;
    Ok(numbers.reshape(shape)?.into_owned())
}

/// `c[index] += values`
pub fn add_to(c: &mut Array, range: std::ops::Range<usize>, values: &ArrayView<'_>) -> Result<()> {
    *c.slice_mut(range)? += values;
    Ok(())
}

/// `[c[0] * 0, *values]`: NaN and infinity do not disappear.
pub fn with_zero(c: &ArrayView<'_>, values: &Array) -> Result<Array> {
    Ok(crate::concatenate((c.get(..1)? * 0.0, values), 0)?)
}

/// `x` times a series, if this turns the polynomial Pₖ into `up[k] Pₖ₊₁ + down[k] Pₖ₋₁`.
pub fn spread(c: &Array, up: &Array, down: &Array) -> Result<Array> {
    let mut product = with_zero(c, up)?;
    add_to(&mut product, 0..c.size() - 1, &down.get(1..)?)?;
    Ok(product)
}

pub fn line<B: Rules>(off: ArrayView<'_>, scl: ArrayView<'_>) -> Result<Array> {
    match scl.truth()? {
        true => B::line(off, scl),
        false => Ok(crate::stack([off], ())?),
    }
}

/// `c1 + c2`, which is the same for all bases.
pub fn add(c1: &ArrayView<'_>, c2: &ArrayView<'_>) -> Result<Array> {
    let (c1, c2) = two_series(c1, c2)?;
    sum(c1, c2)
}

fn sum(c1: Array, c2: Array) -> Result<Array> {
    let (mut long, short) = match c1.size() > c2.size() {
        true => (c1, c2),
        false => (c2, c1),
    };
    add_to(&mut long, 0..short.size(), &short)?;
    Ok(trimmed(long.into())?.into_owned())
}

/// `c1 - c2`, which is the same for all bases.
pub fn sub(c1: &ArrayView<'_>, c2: &ArrayView<'_>) -> Result<Array> {
    let (c1, c2) = two_series(c1, c2)?;
    sum(c1, -c2)
}

pub fn mulx<B: Rules>(c: &ArrayView<'_>) -> Result<Array> {
    let c = one_series(c)?;
    match c.size() == 1 && !c.truth()? {
        true => Ok(c),
        false => B::times_x(&c),
    }
}

pub fn mul<B: Rules>(c1: &ArrayView<'_>, c2: &ArrayView<'_>) -> Result<Array> {
    let (c1, c2) = two_series(c1, c2)?;
    Ok(trimmed(B::multiply(c1, c2)?.into())?.into_owned())
}

pub fn div<B: Rules>(c1: &ArrayView<'_>, c2: &ArrayView<'_>) -> Result<(Array, Array)> {
    let (c1, c2) = two_series(c1, c2)?;
    if !c2.get(-1)?.truth()? {
        return Err(Error::zero_division("division by zero"));
    }
    let zero = c1.get(..1)? * 0;
    if c1.size() < c2.size() {
        return Ok((zero, c1));
    }
    if c2.size() == 1 {
        return Ok((c1 / c2, zero));
    }
    let (quotient, rest) = B::divide(c1, c2)?;
    Ok((quotient, trimmed(rest.into())?.into_owned()))
}

/// What remains after the division of two series.
pub fn rem<B: Rules>(c1: &ArrayView<'_>, c2: &ArrayView<'_>) -> Result<Array> {
    Ok(div::<B>(c1, c2)?.1)
}

pub fn pow<B: Rules>(c: &ArrayView<'_>, exponent: isize, maxpower: Option<isize>) -> Result<Array> {
    let c = one_series(c)?;
    if exponent < 0 {
        return Err(Error::value("Power must be a non-negative integer."));
    }
    if maxpower.is_some_and(|maxpower| exponent > maxpower) {
        return Err(Error::value("Power is too large"));
    }
    match exponent {
        0 => Ok(crate::ones(1, c.dtype())?),
        1 => Ok(c),
        _ => B::power(&c, exponent),
    }
}

/// `c` multiplied by itself, `exponent - 1` times.
pub fn repeated(
    c: &Array,
    exponent: isize,
    multiply: impl Fn(&ArrayView<'_>, &ArrayView<'_>) -> Result<Array>,
) -> Result<Array> {
    let mut product = multiply(c, c)?;
    for _ in 2..exponent {
        product = multiply(&product, c)?;
    }
    Ok(product)
}

/// Coefficients with one axis or more, as floats or complex numbers.
fn coefficients(c: ArrayView<'_>) -> Result<ArrayView<'_>> {
    let c = crate::atleast_1d(c);
    Ok(match is_integer(&c) {
        true => c.astype(crate::float64)?.into(),
        false => c,
    })
}

fn is_integer(a: &ArrayView<'_>) -> bool {
    let kind = a.dtype().kind();
    kind.is_integer() || kind == Kind::Bool
}

fn is_number(a: &ArrayView<'_>) -> bool {
    is_integer(a) || a.dtype().kind().is_inexact()
}

/// The points at which to evaluate, so that the operators of [`Point`](super::rules::Point) work
/// with them: a number adapts to the coefficients, and integers become floats.
fn points(x: Operand<'_>, c: &ArrayView<'_>) -> Result<Array> {
    let operands = [Operand::View(c.view()), x];
    let dtype = calls::result_type(&operands)?;
    let [_, x] = operands;
    let is_number = matches!(x, Operand::Number(_));
    let x = x.into_view();
    Ok(match is_number || is_integer(&x) {
        true => x.astype(dtype)?,
        false => x.into_owned(),
    })
}

/// The values of a series. With `tensor`, each column of `c` is evaluated at all points, otherwise
/// the columns are broadcast against the points.
pub fn val<B: Rules>(x: Operand<'_>, c: &ArrayView<'_>, tensor: bool) -> Result<Array> {
    let mut c = coefficients(c.view())?;
    let x = points(x, &c)?;
    if tensor {
        let mut shape = c.shape().to_vec();
        shape.resize(c.ndim() + x.ndim(), 1);
        c = c.reshape(shape)?;
    }
    let last = c.get(-1)?;
    let is_possible = is_number(&last) && is_number(&x);
    if !is_possible || calls::broadcast_shape(&[&last, &x]).is_err() {
        // This fails, and says why.
        return Ok(crate::add(last, crate::multiply(&x, 0)?)?);
    }
    let c: Vec<Array> = c.rows()?.map(ArrayView::into_owned).collect();
    Ok(B::evaluate(x, &c))
}

/// The values of a series in several variables, whose coefficients have an axis for each one.
pub fn valnd<B: Rules>(points: Vec<Operand<'_>>, c: &ArrayView<'_>) -> Result<Array> {
    let shape = |x: &Operand<'_>| match x {
        Operand::Number(_) => Vec::new(),
        Operand::Borrowed(x) => x.shape().to_vec(),
        Operand::Owned(x) | Operand::View(x) => x.shape().to_vec(),
    };
    if points
        .windows(2)
        .any(|pair| shape(&pair[0]) != shape(&pair[1]))
    {
        return Err(Error::value(match points.len() {
            3 => "x, y, z are incompatible",
            2 => "x, y are incompatible",
            _ => "ordinates are incompatible",
        }));
    }
    let mut points = points.into_iter();
    let Some(first) = points.next() else {
        return Err(Error::value("there must be at least one variable"));
    };
    let values = val::<B>(first, c, true)?;
    points.try_fold(values, |values, x| val::<B>(x, &values, false))
}

/// The same for all combinations of the points.
pub fn gridnd<B: Rules, const N: usize>(
    points: [Operand<'_>; N],
    c: &ArrayView<'_>,
) -> Result<Array> {
    let mut points = points.into_iter();
    points.try_fold(c.to_owned(), |c, x| val::<B>(x, &c, true))
}

/// The values of the first `degree + 1` polynomials of the basis, along a new last axis.
pub fn vander<B: Rules>(x: &ArrayView<'_>, degree: isize) -> Result<Array> {
    if degree < 0 {
        return Err(Error::value("deg must be non-negative"));
    }
    let x = crate::add(crate::atleast_1d(x), 0.0)?;
    let mut values = vec![&x * 0.0 + 1.0];
    if degree > 0 {
        values.push(B::first(x.clone()));
    }
    let factor = B::factor(x);
    for n in 2..=degree as usize {
        values.push(B::next(n as f64, &factor, &values[n - 1], &values[n - 2]));
    }
    Ok(crate::moveaxis(crate::stack(&values, 0)?, 0, -1)?.into_owned())
}

/// The products of the polynomials in several variables, along a new last axis.
pub fn vandernd<B: Rules, const N: usize>(
    points: [ArrayView<'_>; N],
    degrees: &[isize],
) -> Result<Array> {
    if degrees.len() != N {
        return Err(Error::value(format!(
            "Expected {N} dimensions of degrees, got {}",
            degrees.len()
        )));
    }
    // To the same shape and dtype.
    let points = crate::stack(&points, 0)?;
    let mut product: Option<Array> = None;
    for (i, (x, &degree)) in points.rows()?.zip(degrees).enumerate() {
        let values = vander::<B>(&x, degree)?;
        let (shape, count) = values.shape().split_at(values.ndim() - 1);
        let mut shape = shape.to_vec();
        shape.extend([1; N]);
        shape[values.ndim() - 1 + i] = count[0];
        let values = values.reshape(shape)?.into_owned();
        product = Some(match product {
            Some(product) => crate::multiply(product, values)?,
            None => values,
        });
    }
    let product = product.expect("there is at least one variable");
    let mut shape = product.shape()[..product.ndim() - N].to_vec();
    shape.push(product.shape()[product.ndim() - N..].iter().product());
    Ok(product.reshape(shape)?.into_owned())
}

/// Calls a function with the coefficients, after the axis of the degrees was moved to the front,
/// and moves it back in the result.
fn along(c: &ArrayView<'_>, axis: isize, f: impl FnOnce(Array) -> Result<Array>) -> Result<Array> {
    let c = coefficients(c.clone())?;
    let axis = normalize_axis(axis, c.ndim())?;
    let result = f(crate::moveaxis(c, axis, 0)?.into_owned())?;
    Ok(crate::moveaxis(result, 0, axis)?.into_owned())
}

fn scale(c: &mut Array, scl: &Option<Single>) -> Result<()> {
    if let Some(scl) = scl {
        MULTIPLY.update(c, scl, ())?;
    }
    Ok(())
}

pub fn der<B: Rules>(c: &ArrayView<'_>, options: &Der) -> Result<Array> {
    if options.m < 0 {
        return Err(Error::value("The order of derivation must be non-negative"));
    }
    let m = options.m as usize;
    along(c, options.axis, |mut c| {
        if m > 0 && m >= c.shape()[0] {
            return Ok(crate::multiply(c.get(..1)?, 0)?);
        }
        for _ in 0..m {
            scale(&mut c, &options.scl)?;
            c = B::derivative(c)?;
        }
        Ok(c)
    })
}

pub fn int<B: Rules>(c: &ArrayView<'_>, options: &Int) -> Result<Array> {
    if options.m < 0 {
        return Err(Error::value(
            "The order of integration must be non-negative",
        ));
    }
    let m = options.m as usize;
    let mut constants = Vec::new();
    if let Some(k) = &options.k {
        constants.extend(crate::atleast_1d(k).rows()?.map(ArrayView::into_owned));
    }
    if constants.len() > m {
        return Err(Error::value("Too many integration constants"));
    }
    constants.resize(m, Array::of_number(0.0));
    for (number, name) in [(&options.lbnd, "lbnd"), (&options.scl, "scl")] {
        if matches!(number, Some(Single::Array(array)) if array.ndim() > 0) {
            return Err(Error::value(format!("{name} must be a scalar.")));
        }
    }
    let lbnd = match &options.lbnd {
        Some(lbnd) => lbnd,
        None => &Single::Number(Number::Int(0)),
    };
    along(c, options.axis, |mut c| {
        for constant in constants {
            scale(&mut c, &options.scl)?;
            if c.shape()[0] == 1 && !c.any(())?.truth()? {
                ADD.update(&mut c, constant, ())?;
                continue;
            }
            c = B::integral(&c)?;
            let start = crate::subtract(constant, val::<B>(lbnd.operand(), &c, true)?)?;
            ADD.update(&mut c.slice_mut(0)?, start, ())?;
        }
        Ok(c)
    })
}

/// The series with these roots.
pub fn fromroots<B: Rules>(roots: &ArrayView<'_>) -> Result<Array> {
    if roots.size() == 0 {
        return Ok(crate::ones(1, ())?);
    }
    let roots = crate::sort(one_dimensional(roots)?, ())?;
    let one = Array::of_number(1i64);
    let mut factors = Vec::with_capacity(roots.size());
    for root in roots.rows()? {
        factors.push(line::<B>((-root).into(), one.view())?);
    }
    while factors.len() > 1 {
        let half = factors.len() / 2;
        let mut products = Vec::with_capacity(half);
        for (a, b) in factors[..half].iter().zip(&factors[half..]) {
            products.push(mul::<B>(a, b)?);
        }
        if factors.len() % 2 == 1 {
            products[0] = mul::<B>(&products[0], &factors[2 * half])?;
        }
        factors = products;
    }
    Ok(factors.remove(0))
}

/// The number of points of a quadrature.
pub fn positive(degree: isize) -> Result<usize> {
    match degree {
        1.. => Ok(degree as usize),
        _ => Err(Error::value("deg must be a positive integer")),
    }
}

/// The matrix whose eigenvalues are the roots of a series.
pub fn companion<B: Rules>(c: &ArrayView<'_>) -> Result<Array> {
    let c = one_series(c)?;
    match c.size() {
        1 => Err(Error::value(
            "Series must have maximum degree of at least 1.",
        )),
        2 => Ok(single_root::<B>(&c)?.reshape((1, 1))?.into_owned()),
        _ => B::companion(&c),
    }
}

pub fn single_root<B: Rules>(c: &Array) -> Result<Array> {
    Ok(B::single_root(c.get(..1)?, c.get(1..)?))
}

/// A matrix with these numbers next to the diagonal, on both sides.
pub fn symmetric(beside: &ArrayView<'_>, dtype: &DType) -> Result<Array> {
    let n = beside.size() + 1;
    let mut matrix = crate::zeros((n, n), dtype)?;
    for k in [1, -1] {
        matrix.view_mut()?.into_diagonal(k)?.assign(beside)?;
    }
    Ok(matrix)
}

/// A series in another basis as a sum of powers.
pub fn to_power<B: Rules>(c: &ArrayView<'_>) -> Result<Array> {
    let c = one_series(c)?;
    match c.size() {
        1 => Ok(c),
        n => B::combine(n, |k| Ok(c.get(k)?.into_owned()), mulx::<PowerBasis>),
    }
}

/// A sum of powers as a series in another basis.
pub fn from_power<B: Rules>(powers: &ArrayView<'_>) -> Result<Array> {
    let powers = one_series(powers)?;
    let mut c = crate::zeros(1, ())?;
    for power in powers.rows()?.rev() {
        let raised = mulx::<B>(&c)?;
        c = add(&raised, &power)?;
    }
    Ok(c)
}

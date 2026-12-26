//! What the modules `legendre`, `hermite`, `hermite_e` and `laguerre` of `numpy/polynomial` have in
//! common: the frames around their three-term recurrences, conversions from and to power series, and
//! the steps of Gauss quadrature.

use rustynumpy_core::create::IntoArray;
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::{DType, NdArray, Operand, Result, bail, err, s, ufuncs, umath};
use rustynumpy_linalg::spectral::eigvalsh;

use crate::basis::Basis;
use crate::generic::{as_int, row};
use crate::num::Num;
use crate::number;
use crate::polyutils::{one_series, two_series};

// ---- Clenshaw's scheme ----

/// Clenshaw's scheme for a product of series: one factor is evaluated at the "point" x, which
/// multiplies the other factor.
///
/// `step(p, c0, c1, nd)` returns the next pair `c0, c1`, where `p` is the product of the longer
/// series with the coefficient of degree `nd - 2` of the shorter one; `last(c0, c1)` is the result.
pub fn mul(
    c1: impl IntoArray,
    c2: impl IntoArray,
    step: impl Fn(&NdArray, &NdArray, &NdArray, i64) -> Result<(NdArray, NdArray)>,
    last: impl Fn(&NdArray, &NdArray) -> Result<NdArray>,
) -> Result<NdArray> {
    let (c1, c2) = two_series(c1, c2)?;
    let (c, xs) = if c1.size() > c2.size() { (c2, c1) } else { (c1, c2) };
    let n = c.size() as isize;
    let part = |i: isize| umath::multiply(row(&c, i)?, &xs);
    if n == 1 {
        return last(&part(0)?, &NdArray::from_elem(0i64));
    }
    let (mut c0, mut c1) = (part(n - 2)?, part(n - 1)?);
    for nd in (2..n).rev() {
        (c0, c1) = step(&part(nd - 2)?, &c0, &c1, nd as i64)?;
    }
    last(&c0, &c1)
}

/// Clenshaw's scheme for values: the last pair `c0, c1`, from which the value follows.
///
/// `step(c, c0, c1, nd)` returns the next pair, where `c` is the coefficient of degree `nd - 2`.
pub fn eval<K: Basis>(
    c: &[Num<K>],
    step: impl Fn(&Num<K>, &Num<K>, &Num<K>, i64) -> Result<(Num<K>, Num<K>)>,
) -> Result<(Num<K>, Num<K>)> {
    Ok(match c {
        [] => bail!(Index, "index -2 is out of bounds for axis 0 with size 0"),
        [c0] => (c0.clone(), 0.into()),
        [lower @ .., c0, c1] => {
            let (mut c0, mut c1) = (c0.clone(), c1.clone());
            for (i, c) in lower.iter().enumerate().rev() {
                (c0, c1) = step(c, &c0, &c1, i as i64 + 2)?;
            }
            (c0, c1)
        }
    })
}

// ---- conversions ----

/// `poly2*`: the series of the basis `B` that is equal to a power series.
pub fn from_powers<B: Basis>(pol: impl IntoArray) -> Result<NdArray> {
    let pol = one_series(pol)?;
    let mut series = NdArray::from_elem(0i64);
    for i in (0..pol.size() as isize).rev() {
        series = B::add(B::mulx(series)?, row(&pol, i)?)?;
    }
    Ok(series)
}

/// `*2poly` for the coefficients `c`, at least two: like [`mul`], with power series as values.
/// The first pair `c0, c1` consists of numbers.
pub fn to_powers(
    c: &NdArray,
    step: impl Fn(&Operand, &Operand, &Operand, i64) -> Result<(NdArray, NdArray)>,
) -> Result<(Operand, Operand)> {
    let n = c.size() as isize;
    let (mut c0, mut c1) = (row(c, n - 2)?, row(c, n - 1)?);
    for i in (2..n).rev() {
        let (a, b) = step(&row(c, i - 2)?, &c0, &c1, i as i64)?;
        (c0, c1) = (a.into(), b.into());
    }
    Ok((c0, c1))
}

// ---- Gauss quadrature ----

/// The number of points that was asked for, and the series of the polynomial of that degree, whose
/// roots are the points.
pub fn gauss_series(deg: &Operand) -> Result<(usize, NdArray)> {
    let n = as_int(deg, "deg")?;
    if n <= 0 {
        bail!(Value, "deg must be a positive integer");
    }
    if number::index(deg)?.as_i64().is_none() {
        bail!(Overflow, "cannot fit 'int' into an index-sized integer");
    }
    // NumPy makes a list of this length, which fails without a message.
    let n = n as usize;
    let mut c = Vec::<f64>::new();
    c.try_reserve_exact(n + 1).map_err(|_| err!(Memory, ""))?;
    c.resize(n, 0.0);
    c.push(1.0);
    Ok((n, NdArray::from_vec(c)))
}

/// First approximation of the points: the eigenvalues of the symmetric companion matrix of `c`.
/// Newton's method then improves them with `p / dp`, the polynomial and its derivative.
pub fn gauss_points(
    companion: &NdArray,
    newton: impl Fn(&NdArray) -> Result<(NdArray, NdArray)>,
) -> Result<(NdArray, NdArray)> {
    let x = eigvalsh(companion)?;
    let (p, dp) = newton(&x)?;
    Ok((umath::subtract(&x, umath::true_divide(p, &dp)?)?, dp))
}

/// The array divided by its largest absolute value, which avoids overflow in the products that
/// follow.
pub fn normalized(a: &NdArray) -> Result<NdArray> {
    umath::true_divide(a, umath::absolute(a)?.max(None)?)
}

/// Make points and weights symmetric about zero, and scale the weights to the sum `total`.
pub fn symmetrized(x: &NdArray, w: &NdArray, total: f64) -> Result<(NdArray, NdArray)> {
    let reversed = |a: &NdArray| a.i(s![..; -1]);
    let w = umath::true_divide(umath::add(w, reversed(w)?)?, 2)?;
    let x = umath::true_divide(umath::subtract(x, reversed(x)?)?, 2)?;
    let scale = number::divide(&NdArray::from_elem(total).into(), &w.sum(None)?.into())?;
    Ok((x, umath::multiply(w, scale)?))
}

/// `_normed_hermite_n(x, n)`: the Hermite polynomial of degree `n`, divided by the square root of
/// the integral of its square. The integral of the weight is `total`, and `factor` is 2 for the
/// physicists' polynomials and 1 for the probabilists'.
fn normed_hermite(x: &NdArray, n: usize, total: f64, factor: f64) -> Result<NdArray> {
    let start = 1.0 / total.sqrt();
    if n == 0 {
        let c = NdArray::zeros(x.shape(), DType::F64)?;
        c.fill(start)?;
        return Ok(c);
    }
    let x = Operand::from(x);
    let (mut c0, mut c1) = (Operand::from(0.0), Operand::from(NdArray::from_elem(start)));
    let mut nd = n as f64;
    for _ in 0..n - 1 {
        let next = number::multiply(&number::negative(&c1)?, &((nd - 1.0) / nd).sqrt().into())?;
        let product = number::multiply(&number::multiply(&c1, &x)?, &(factor / nd).sqrt().into())?;
        c1 = number::add(&c0, &product)?;
        c0 = next;
        nd -= 1.0;
    }
    let product = number::multiply(&number::multiply(&c1, &x)?, &factor.sqrt().into())?;
    number::add(&c0, &product)?.to_array()
}

/// `hermgauss` and `hermegauss`, for the integral `total` of the weight and the `factor` in the
/// exponent: points and weights that are exact for polynomials up to the degree `2 * deg - 1`.
pub fn hermite_gauss<B: Basis>(
    deg: &Operand,
    total: f64,
    factor: f64,
) -> Result<(NdArray, NdArray)> {
    let (n, c) = gauss_series(deg)?;
    let below = |x: &NdArray| normed_hermite(x, n - 1, total, factor);
    let (x, _) = gauss_points(&B::companion(c)?, |x| {
        let p = normed_hermite(x, n, total, factor)?;
        Ok((p, umath::multiply(below(x)?, (factor * n as f64).sqrt())?))
    })?;
    let fm = normalized(&below(&x)?)?;
    let w = umath::true_divide(1, umath::multiply(&fm, &fm)?)?;
    symmetrized(&x, &w, total)
}

/// `leggauss` and `laggauss` up to the weights, which still have to be scaled.
pub fn plain_gauss<B: Basis>(deg: &Operand) -> Result<(NdArray, NdArray)> {
    let (_, c) = gauss_series(deg)?;
    let derivative = B::der(&c, &Default::default())?;
    let val = |x: &NdArray, c: &NdArray| B::val_array(&x.into(), c, true);
    let (x, df) = gauss_points(&B::companion(&c)?, |x| Ok((val(x, &c)?, val(x, &derivative)?)))?;
    let fm = normalized(&val(&x, &c.i(1..)?)?)?;
    let w = umath::true_divide(1, umath::multiply(fm, normalized(&df)?)?)?;
    Ok((x, w))
}

/// `x ** 2`
pub fn square(x: &Operand) -> Result<Operand> {
    match x {
        Operand::Weak(WeakScalar::Int(_)) => number::multiply(x, x),
        Operand::Array(a) if a.ndim() > 0 => Ok(a.pow(2)?.into()),
        _ => number::power(x, 2),
    }
}

/// Subtract `value` from the last column of a companion matrix.
pub fn subtract_from_last(mat: &NdArray, value: NdArray) -> Result<()> {
    let last = mat.i(s![.., -1])?;
    ufuncs::SUBTRACT.call_into([(&last).into(), value.into()], &last)
}

/// A new array for the coefficients of a derivative (`change` is -1) or an integral (1) of `c`.
pub fn like_rows(c: &NdArray, change: isize) -> Result<NdArray> {
    let mut shape = c.shape().to_vec();
    shape[0] = shape[0].saturating_add_signed(change);
    NdArray::zeros(shape, c.dtype())
}

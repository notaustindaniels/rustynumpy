//! The algorithms that all bases share: the private functions of
//! `numpy/polynomial/polyutils.py` (`_vander_nd`, `_fromroots`, `_valnd`, `_gridnd`, `_div`,
//! `_add`, `_sub`, `_fit`, `_pow`, `_as_int`), and what the functions `*der`, `*int`, `*vander` and
//! `*roots` of the modules have in common.
//!
//! As in NumPy they take the functions of a basis as arguments, so that they also work for bases
//! that are not a [`Basis`](crate::series::Basis).

use rustynumpy_core::array::{expand_dims, moveaxis};
use rustynumpy_core::create::{ArrayOpts, IntoArray, array, array_with, asarray, ones, zeros};
use rustynumpy_core::dtype::info::finfo;
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::index::funcs::Sequence;
use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{
    DType, Error, ErrorKind, NdArray, Operand, Result, args, bail, err, s, ufuncs, umath,
};
use rustynumpy_linalg::spectral::{LstsqOpts, eigvals, lstsq_with, to_real_if_imag_zero};

use crate::number::{self, settle};
use crate::polyutils::{one_series, trimseq, two_series, untrimmed};

// ---- access to parts of coefficient arrays ----

/// `c[i]`: a view of an array with more than one axis. A single element is a copy, like NumPy's
/// scalars.
pub fn row(c: &NdArray, i: isize) -> Result<Operand> {
    let row = c.i(i)?;
    if row.ndim() == 0 { settle(row.copy()?) } else { Ok(row.into()) }
}

/// `c[i] = value`
pub fn set_row(c: &NdArray, i: isize, value: Operand) -> Result<()> {
    c.set_i(i, value)
}

/// `c[i] += value`
pub fn add_to_row(c: &NdArray, i: isize, value: &Operand) -> Result<()> {
    change_row(c, i, value, false)
}

/// `c[i] -= value`
pub fn subtract_from_row(c: &NdArray, i: isize, value: &Operand) -> Result<()> {
    change_row(c, i, value, true)
}

fn change_row(c: &NdArray, i: isize, value: &Operand, subtract: bool) -> Result<()> {
    if c.ndim() > 1 {
        let ufunc = if subtract { &ufuncs::SUBTRACT } else { &ufuncs::ADD };
        let row = c.i(i)?;
        return ufunc.call_into([(&row).into(), value.clone()], &row);
    }
    let old = row(c, i)?;
    let new = if subtract { number::subtract(&old, value) } else { number::add(&old, value) };
    set_row(c, i, new?)
}

/// `np.array(c, ndmin=1)`, with integers and `bool` converted to `float64`. The result is a new
/// array if `copy` is set.
pub fn inexact(c: impl IntoArray, copy: bool) -> Result<NdArray> {
    let copy = copy.then_some(true);
    let c = array_with(c, &ArrayOpts { copy, ndmin: 1, ..Default::default() })?;
    let num = c.dtype().num();
    if num.is_integer() || num.is_bool() { c.astype(DType::F64) } else { Ok(c) }
}

/// `_as_int`: the value of an integer. `desc` names it in the error if it is none.
///
/// The largest or smallest `isize` stands for all integers beyond.
pub fn as_int(x: &Operand, desc: &str) -> Result<isize> {
    let v = number::index(x).map_err(|cause| match number::text(x) {
        Ok(text) => err!(Type, "{desc} must be an integer, received {text}").with_cause(cause),
        Err(e) => e,
    })?;
    let limit = if v.is_negative() { isize::MIN } else { isize::MAX };
    Ok(v.as_i64().map_or(limit, |v| v as isize))
}

/// The axis argument of the derivative and the integral, after all other checks.
fn as_axis(x: &Operand, ndim: usize) -> Result<isize> {
    if number::index(x)?.as_i64().is_none() {
        bail!(Overflow, "Python int too large to convert to C long");
    }
    let axis = as_int(x, "the axis")?;
    Ok(args::normalize_axis_index(axis, ndim, None)? as isize)
}

// ---- arithmetic ----

/// `_add`: the sum of two series.
pub fn add(c1: impl IntoArray, c2: impl IntoArray) -> Result<NdArray> {
    let (c1, c2) = two_series(c1, c2)?;
    let (long, short) = if c1.size() > c2.size() { (c1, c2) } else { (c2, c1) };
    let part = long.i(..short.size())?;
    ufuncs::ADD.call_into([(&part).into(), short.into()], &part)?;
    trimseq(long)
}

/// `_sub`: the difference of two series.
pub fn sub(c1: impl IntoArray, c2: impl IntoArray) -> Result<NdArray> {
    let (c1, c2) = two_series(c1, c2)?;
    if c1.size() > c2.size() {
        let part = c1.i(..c2.size())?;
        ufuncs::SUBTRACT.call_into([(&part).into(), c2.into()], &part)?;
        return trimseq(c1);
    }
    let c2 = umath::negative(c2)?;
    let part = c2.i(..c1.size())?;
    ufuncs::ADD.call_into([(&part).into(), c1.into()], &part)?;
    trimseq(c2)
}

/// The checks and the easy cases that all divisions start with.
pub enum Division {
    /// The quotient and the remainder.
    Done(NdArray, NdArray),
    /// Dividend and divisor, as new arrays. The divisor has at least two coefficients and is not
    /// longer than the dividend.
    Open(NdArray, NdArray),
}

/// The beginning of `_div`: a division by zero is an error, and one by a constant or by a longer
/// series needs no knowledge of the basis.
pub fn begin_division(c1: impl IntoArray, c2: impl IntoArray) -> Result<Division> {
    let (c1, c2) = two_series(c1, c2)?;
    let last = row(&c2, -1)?;
    if number::equals(&last, 0)? {
        return Err(Error::new(ErrorKind::ZeroDivision, ""));
    }
    Ok(if c1.size() < c2.size() {
        Division::Done(umath::multiply(c1.i(..1)?, 0)?, c1)
    } else if c2.size() == 1 {
        Division::Done(umath::true_divide(&c1, last)?, umath::multiply(c1.i(..1)?, 0)?)
    } else {
        Division::Open(c1, c2)
    })
}

/// `_div`: quotient and remainder of two series, with the product `mul` of the basis.
pub fn div(
    mul: impl Fn(&NdArray, &NdArray) -> Result<NdArray>,
    c1: impl IntoArray,
    c2: impl IntoArray,
) -> Result<(NdArray, NdArray)> {
    let (c1, c2) = match begin_division(c1, c2)? {
        Division::Done(quotient, remainder) => return Ok((quotient, remainder)),
        Division::Open(c1, c2) => (c1, c2),
    };
    let steps = c1.size() - c2.size();
    let quotient = NdArray::zeros(steps + 1, c1.dtype())?;
    let mut rest = c1;
    for i in (0..=steps).rev() {
        let mut basis = vec![0i64; i + 1];
        basis[i] = 1;
        let p = mul(&NdArray::from_vec(basis), &c2)?;
        let q = number::divide(&row(&rest, -1)?, &row(&p, -1)?)?;
        rest = umath::subtract(rest.i(..-1)?, umath::multiply(&q, p.i(..-1)?)?)?;
        set_row(&quotient, i as isize, q)?;
    }
    Ok((quotient, trimseq(rest)?))
}

/// `_pow`: the series raised to a power by multiplying it with `mul` again and again. A power
/// above `maxpower` is an error.
pub fn pow(
    mul: impl Fn(&NdArray, &NdArray) -> Result<NdArray>,
    c: impl IntoArray,
    power: impl Into<Operand>,
    maxpower: Option<i64>,
) -> Result<NdArray> {
    let c = one_series(c)?;
    let Some(power) = checked_power(&power.into(), maxpower)? else {
        bail!(Overflow, "Python int too large to convert to C ssize_t");
    };
    match power {
        0 => array_with([1], &ArrayOpts { dtype: Some(c.dtype().clone()), ..Default::default() }),
        1 => Ok(c),
        _ => (2..=power).try_fold(c.clone(), |product, _| mul(&product, &c)),
    }
}

/// The exponent of a series, or `None` if it is larger than anything that can be calculated.
pub fn checked_power(power: &Operand, maxpower: Option<i64>) -> Result<Option<u64>> {
    let (int, is_int) = number::to_int(power)?;
    if !is_int || int.is_negative() {
        bail!(Value, "Power must be a non-negative integer.");
    }
    if maxpower.is_some_and(|max| int.cmp_i64(max).is_gt()) {
        bail!(Value, "Power is too large");
    }
    Ok(int.as_u64())
}

/// `_fromroots`: the product of all `line(-root, 1)`.
pub fn fromroots(
    line: impl Fn(&Operand, &Operand) -> Result<NdArray>,
    mul: impl Fn(&NdArray, &NdArray) -> Result<NdArray>,
    roots: impl IntoArray,
) -> Result<NdArray> {
    let roots = asarray(roots)?;
    match roots.shape().first() {
        None => bail!(Type, "len() of unsized object"),
        Some(0) => return ones(1, DType::F64),
        Some(_) => {}
    }
    let roots = untrimmed(roots)?;
    roots.sort(-1)?;
    let factor = |i| line(&number::negative(&row(&roots, i as isize)?)?, &1.into());
    let mut p = (0..roots.size()).map(factor).collect::<Result<Vec<_>>>()?;
    // The factors are multiplied in pairs, so that rounding errors stay small.
    while p.len() > 1 {
        let half = p.len() / 2;
        let mut products =
            (0..half).map(|i| mul(&p[i], &p[i + half])).collect::<Result<Vec<_>>>()?;
        if p.len() % 2 == 1 {
            products[0] = mul(&products[0], &p[p.len() - 1])?;
        }
        p = products;
    }
    Ok(p.remove(0))
}

// ---- derivatives and integrals ----

/// Options of the derivatives, for example [`polyder_with`](crate::polynomial::polyder_with).
#[derive(Clone, Debug)]
pub struct DerOpts {
    /// How many times to take the derivative.
    pub m: Operand,
    /// A factor for the result of each step: the derivative of a linear change of variable.
    pub scl: Operand,
    /// The axis of the coefficients.
    pub axis: Operand,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for DerOpts {
    fn default() -> Self {
        DerOpts { m: 1.into(), scl: 1.into(), axis: 0.into(), __more: () }
    }
}

/// The frame of all derivatives. `step` returns the derivative along the first axis of an array of
/// at least two coefficients, which it may overwrite.
pub fn der(
    step: impl Fn(&NdArray) -> Result<NdArray>,
    c: impl IntoArray,
    opts: &DerOpts,
) -> Result<NdArray> {
    let c = inexact(c, true)?;
    let count = as_int(&opts.m, "the order of derivation")?;
    as_int(&opts.axis, "the axis")?;
    if count < 0 {
        bail!(Value, "The order of derivation must be non-negative");
    }
    let axis = as_axis(&opts.axis, c.ndim())?;
    if count == 0 {
        return Ok(c);
    }
    let mut c = moveaxis(&c, axis, 0)?;
    if count as usize >= c.shape()[0] {
        c = umath::multiply(c.i(..1)?, 0)?;
    } else {
        for _ in 0..count {
            ufuncs::MULTIPLY.call_into([(&c).into(), opts.scl.clone()], &c)?;
            c = step(&c)?;
        }
    }
    moveaxis(&c, 0, axis)
}

/// Options of the integrals, for example [`polyint_with`](crate::polynomial::polyint_with).
#[derive(Clone, Debug)]
pub struct IntOpts {
    /// How many times to integrate.
    pub m: Operand,
    /// The values of the integrals at `lbnd`: at most `m` of them, the others are zero. Python
    /// also takes a single number for a list of one.
    pub k: Vec<Operand>,
    /// The lower limit of the integral.
    pub lbnd: Operand,
    /// A factor for the result of each step, before the constant is added.
    pub scl: Operand,
    /// The axis of the coefficients.
    pub axis: Operand,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for IntOpts {
    fn default() -> Self {
        IntOpts {
            m: 1.into(),
            k: Vec::new(),
            lbnd: 0.into(),
            scl: 1.into(),
            axis: 0.into(),
            __more: (),
        }
    }
}

/// The frame of all integrals. `step` returns an integral along the first axis of an array of
/// coefficients, with one coefficient more; the constant is added here. `val` evaluates a series.
pub fn int(
    step: impl Fn(&NdArray) -> Result<NdArray>,
    val: impl Fn(&Operand, &NdArray) -> Result<Operand>,
    c: impl IntoArray,
    opts: &IntOpts,
) -> Result<NdArray> {
    let c = inexact(c, true)?;
    let count = as_int(&opts.m, "the order of integration")?;
    as_int(&opts.axis, "the axis")?;
    if count < 0 {
        bail!(Value, "The order of integration must be non-negative");
    }
    if opts.k.len() > count as usize {
        bail!(Value, "Too many integration constants");
    }
    if !opts.lbnd.shape().is_empty() {
        bail!(Value, "lbnd must be a scalar.");
    }
    if !opts.scl.shape().is_empty() {
        bail!(Value, "scl must be a scalar.");
    }
    let axis = as_axis(&opts.axis, c.ndim())?;
    if count == 0 {
        return Ok(c);
    }
    let mut c = moveaxis(&c, axis, 0)?;
    for i in 0..count as usize {
        let k = opts.k.get(i).cloned().unwrap_or(0.into());
        ufuncs::MULTIPLY.call_into([(&c).into(), opts.scl.clone()], &c)?;
        if c.shape()[0] == 1 && truth_value(&c.i(0)?.eq(0)?.all(None)?)? {
            add_to_row(&c, 0, &k)?;
        } else {
            let integral = step(&c)?;
            let constant = number::subtract(&k, &val(&opts.lbnd, &integral)?)?;
            add_to_row(&integral, 0, &constant)?;
            c = integral;
        }
    }
    moveaxis(&c, 0, axis)
}

// ---- several variables ----

/// `_valnd`: values of a series in `args.len()` variables at points, whose coordinates are arrays
/// of the same shape. `val(x, c, tensor)` evaluates a series in one variable.
pub fn valnd(
    val: impl Fn(&Operand, &NdArray, bool) -> Result<NdArray>,
    c: impl IntoArray,
    args: impl IntoIterator<Item = impl Into<Operand>>,
) -> Result<NdArray> {
    let args = args.into_iter().map(|x| x.into().to_array()).collect::<Result<Vec<NdArray>>>()?;
    let Some(first) = args.first() else {
        bail!(Index, "list index out of range");
    };
    if args.iter().any(|a| a.shape() != first.shape()) {
        match args.len() {
            3 => bail!(Value, "x, y, z are incompatible"),
            2 => bail!(Value, "x, y are incompatible"),
            _ => bail!(Value, "ordinates are incompatible"),
        }
    }
    let mut c = asarray(c)?;
    for (i, x) in args.iter().enumerate() {
        c = val(&x.into(), &c, i == 0)?;
    }
    Ok(c)
}

/// `_gridnd`: values of a series in `args.len()` variables at all points of a grid.
pub fn gridnd(
    val: impl Fn(&Operand, &NdArray) -> Result<NdArray>,
    c: impl IntoArray,
    args: impl IntoIterator<Item = impl Into<Operand>>,
) -> Result<NdArray> {
    args.into_iter().try_fold(asarray(c)?, |c, x| val(&x.into(), &c))
}

/// The frame of the pseudo-Vandermonde matrices: column `i` of the last axis is the `i`-th
/// polynomial of the basis at the points `x`.
///
/// `fill(v, x, deg)` writes the rows `v[1]` to `v[deg]`, where `deg > 0`; `v[0]` holds ones.
pub fn vander(
    fill: impl Fn(&NdArray, &NdArray, usize) -> Result<()>,
    x: impl IntoArray,
    deg: impl Into<Operand>,
) -> Result<NdArray> {
    let deg = as_int(&deg.into(), "deg")?;
    if deg < 0 {
        bail!(Value, "deg must be non-negative");
    }
    let deg = deg as usize;
    let x = array_with(x, &ArrayOpts { copy: None, ndmin: 1, ..Default::default() })?;
    let x = umath::add(x, 0.0)?;
    let mut shape = vec![deg + 1];
    shape.extend_from_slice(x.shape());
    let v = NdArray::zeros(shape, x.dtype())?;
    v.set_i(0, umath::add(umath::multiply(&x, 0)?, 1)?)?;
    if deg > 0 {
        fill(&v, &x, deg)?;
    }
    moveaxis(&v, 0, -1)
}

/// The pseudo-Vandermonde matrix of a basis, given points and degree.
pub type VanderFn<'a> = &'a dyn Fn(&NdArray, &Operand) -> Result<NdArray>;

/// `_vander_nd`: products of the polynomials of one basis per variable. The result has one more
/// axis per variable than the coordinates of the points.
pub fn vander_nd(
    vanders: &[VanderFn<'_>],
    points: &[Operand],
    degrees: impl Into<Sequence>,
) -> Result<NdArray> {
    let n = vanders.len();
    let Some(degrees) = degrees.into().items() else {
        bail!(Type, "len() of unsized object");
    };
    if n != points.len() {
        bail!(Value, "Expected {n} dimensions of sample points, got {}", points.len());
    }
    if n != degrees.len() {
        bail!(Value, "Expected {n} dimensions of degrees, got {}", degrees.len());
    }
    if n == 0 {
        bail!(Value, "Unable to guess a dtype or shape when no points are given");
    }
    let points = umath::add(asarray(points)?, 0.0)?;
    let mut product: Option<NdArray> = None;
    for (i, vander) in vanders.iter().enumerate() {
        let mut v = vander(&points.i(i)?, &degrees[i])?;
        // The degree along the last axis moves to the `i`-th of `n` new ones.
        for _ in 0..i {
            v = expand_dims(&v, -2)?;
        }
        for _ in i + 1..n {
            v = expand_dims(&v, -1)?;
        }
        product = Some(match product {
            Some(p) => umath::multiply(p, v)?,
            None => v,
        });
    }
    Ok(product.expect("there is at least one variable"))
}

/// `_vander_nd_flat`: like [`vander_nd`], but with a single axis for all combinations of degrees.
pub fn vander_nd_flat(
    vanders: &[VanderFn<'_>],
    points: &[Operand],
    degrees: impl Into<Sequence>,
) -> Result<NdArray> {
    let v = vander_nd(vanders, points, degrees)?;
    let mut shape: Vec<isize> =
        v.shape()[..v.ndim() - vanders.len()].iter().map(|&n| n as isize).collect();
    shape.push(-1);
    v.reshape(shape)
}

// ---- fits and roots ----

/// Options of the fits, for example [`polyfit_with`](crate::polynomial::polyfit_with).
#[derive(Clone, Debug, Default)]
pub struct FitOpts {
    /// Singular values up to `rcond` times the largest one count as zero. The default is the
    /// number of points times the spacing of the floats at 1.
    pub rcond: Option<Operand>,
    /// Also return how the fit went.
    pub full: bool,
    /// Weights: the residuals at the points are multiplied with them.
    pub w: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// Result of a fit with options.
#[derive(Clone, Debug)]
pub struct FitResult {
    /// The coefficients, one column for each column of `y`.
    pub coef: NdArray,
    /// Only if [`FitOpts::full`] is set.
    pub status: Option<FitStatus>,
}

/// How a fit went, see [`lstsq`](rustynumpy_linalg::spectral::lstsq).
#[derive(Clone, Debug)]
pub struct FitStatus {
    /// Sums of the squared residuals, or an empty array if the rank is not full.
    pub residuals: NdArray,
    /// Rank of the scaled matrix.
    pub rank: NdArray,
    /// Its singular values.
    pub s: NdArray,
    /// The limit for them that was used.
    pub rcond: Operand,
}

/// `_fit`: coefficients that minimise the sum of the squared residuals at the points `x`.
pub fn fit(
    vander: impl Fn(&NdArray, &Operand) -> Result<NdArray>,
    x: impl IntoArray,
    y: impl IntoArray,
    deg: impl IntoArray,
    opts: &FitOpts,
) -> Result<FitResult> {
    let x = umath::add(asarray(x)?, 0.0)?;
    let y = umath::add(asarray(y)?, 0.0)?;
    let deg = asarray(deg)?;

    if deg.ndim() > 1 || !deg.dtype().num().is_integer() || deg.size() == 0 {
        bail!(Type, "deg must be an int or non-empty 1-D array of int");
    }
    if truth_value(&deg.min(None)?.lt(0)?)? {
        bail!(Value, "expected deg >= 0");
    }
    if x.ndim() != 1 {
        bail!(Type, "expected 1D vector for x");
    }
    if x.size() == 0 {
        bail!(Type, "expected non-empty vector for x");
    }
    if y.ndim() < 1 || y.ndim() > 2 {
        bail!(Type, "expected 1D or 2D array for y");
    }
    if x.shape()[0] != y.shape()[0] {
        bail!(Type, "expected x and y to have same length");
    }

    // The degrees of the terms to fit, if they are not all up to the highest one.
    let terms = if deg.ndim() == 0 {
        None
    } else {
        let sorted = deg.copy()?;
        sorted.sort(-1)?;
        Some(sorted)
    };
    let highest = match &terms {
        Some(terms) => terms.i(-1)?,
        None => deg,
    };
    let mut van = vander(&x, &(&highest).into())?;
    if let Some(terms) = &terms {
        van = van.i(s![.., terms])?;
    }
    let order = van.shape()[1];

    let (mut lhs, mut rhs) = (van.t(), y.t());
    if let Some(w) = &opts.w {
        let w = umath::add(w, 0.0)?;
        if w.ndim() != 1 {
            bail!(Type, "expected 1D vector for w");
        }
        if w.shape()[0] != x.shape()[0] {
            bail!(Type, "expected x and w to have same length");
        }
        lhs = umath::multiply(lhs, &w)?;
        rhs = umath::multiply(rhs, &w)?;
    }

    let rcond = match &opts.rcond {
        Some(rcond) => rcond.clone(),
        None => {
            let info = finfo(x.dtype())?;
            let eps = NdArray::from_elem(info.eps).astype(&info.dtype)?;
            number::multiply(&x.size().into(), &eps.into())?
        }
    };

    // Scale the columns of the matrix to length one, which makes it better conditioned.
    let squares = if lhs.dtype().num().is_complex() {
        umath::add(umath::square(lhs.real()?)?, umath::square(lhs.imag()?)?)?
    } else {
        umath::square(&lhs)?
    };
    let scl = umath::sqrt(squares.sum(1)?)?;
    scl.set_i(&scl.eq(0)?, 1)?;

    let lstsq = LstsqOpts { rcond: Some(rcond.clone()), ..Default::default() };
    let (c, residuals, rank, s) =
        lstsq_with(&umath::true_divide(lhs.t(), &scl)?, &rhs.t(), &lstsq)?;
    let mut c = umath::true_divide(c.t(), &scl)?.t();

    if let Some(terms) = &terms {
        // The coefficients of the terms that were not fitted are zero.
        let mut shape = c.shape().to_vec();
        shape[0] = highest.astype(DType::I64)?.item::<i64>()? as usize + 1;
        let all = zeros(shape, c.dtype())?;
        all.set_i(terms, c)?;
        c = all;
    }

    if !opts.full {
        if rank.astype(DType::I64)?.item::<i64>()? != order as i64 {
            warn(Category::Rank, "The fit may be poorly conditioned")?;
        }
        return Ok(FitResult { coef: c, status: None });
    }
    Ok(FitResult { coef: c, status: Some(FitStatus { residuals, rank, s, rcond }) })
}

/// `mat.reshape(-1)[start::n + 1]`: a diagonal of a square matrix, as a view.
pub fn diagonal_from(mat: &NdArray, start: usize) -> Result<NdArray> {
    let step = mat.shape()[0] + 1;
    mat.reshape(-1)?.i(s![start as isize..; step])
}

/// How the roots of a series follow from its companion matrix.
#[derive(Clone, Copy, Debug)]
pub struct RootsPlan {
    /// Reverse rows and columns of the matrix, which makes the roots more accurate.
    pub reversed: bool,
    /// Return real roots of a real matrix as real numbers. Otherwise they are complex.
    pub real: bool,
}

/// The sorted eigenvalues of a companion matrix, for series of degree two or more.
pub fn companion_roots(companion: &NdArray, plan: RootsPlan) -> Result<NdArray> {
    let m = if plan.reversed { companion.i(s![..; -1, ..; -1])? } else { companion.clone() };
    let roots = eigvals(&m)?;
    roots.sort(-1)?;
    if plan.real { to_real_if_imag_zero(&roots, m.dtype()) } else { Ok(roots) }
}

/// The frame of the roots: `linear(c0, c1)` is the root of a series of degree one, and `companion`
/// the matrix whose eigenvalues are the roots of a longer one.
pub fn roots(
    linear: impl Fn(&Operand, &Operand) -> Result<Operand>,
    companion: impl Fn(&NdArray) -> Result<NdArray>,
    plan: RootsPlan,
    c: impl IntoArray,
) -> Result<NdArray> {
    let c = one_series(c)?;
    match c.size() {
        0 | 1 => NdArray::zeros(0, c.dtype()),
        2 => array([linear(&row(&c, 0)?, &row(&c, 1)?)?]),
        _ => companion_roots(&companion(&c)?, plan),
    }
}

/// The frame of the companion matrices: that of a series of degree one holds its root, and
/// `build(c, n)` returns the `n` times `n` matrix of a longer series.
pub fn companion(
    linear: impl Fn(&Operand, &Operand) -> Result<Operand>,
    build: impl Fn(&NdArray, usize) -> Result<NdArray>,
    c: impl IntoArray,
) -> Result<NdArray> {
    let c = one_series(c)?;
    match c.size() {
        0 | 1 => bail!(Value, "Series must have maximum degree of at least 1."),
        2 => array([[linear(&row(&c, 0)?, &row(&c, 1)?)?]]),
        n => build(&c, n - 1),
    }
}

/// The vector of coefficients `c[0], ..., c[n - 1]` divided by `c[n]`.
pub fn monic(c: &NdArray) -> Result<NdArray> {
    umath::true_divide(c.i(..-1)?, row(c, -1)?)
}

/// `np.array([off, scl])`, or `np.array([off])` if `scl` is zero: how a line looks in a basis
/// that begins with 1 and x.
pub fn line(off: &Operand, scl: &Operand) -> Result<NdArray> {
    if number::equals(scl, 0)? { array([off.clone()]) } else { array([off.clone(), scl.clone()]) }
}

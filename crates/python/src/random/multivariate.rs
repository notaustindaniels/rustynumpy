//! Distributions whose results are vectors, for `Generator` and `RandomState`.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::pyclass::CompareOp;
use pyo3::types::{PyDict, PyList, PyTuple};
use rustynumpy_core::args::{Casting, Dims, fmt_tuple};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::create::ArrayOpts;
use rustynumpy_core::dtype::DType;
use rustynumpy_core::warnings::Category;
use rustynumpy_random::dist::{self, Binomial, kahan_sum};

use super::arrays::{any, index, is_integer, is_other_float, is_scalar, numpy, rows, with_last};
use super::common::{Constraint, broadcast_shapes, new_output};
use super::convert::{self, Walk, elements, int64};
use super::shuffling::Kind;
use super::source::{Bits, Source};
use crate::runtime::imports::Import;
use crate::runtime::{Object, OrRaise, warnings};
use crate::{array, coerce};

/// `PyArray_FROMANY(object, NPY_DOUBLE, min, 1, …)`
fn vector(object: &Object<'_>, min: usize) -> PyResult<NdArray> {
    let too_small = || Err(PyValueError::new_err("object of too small depth for desired array"));
    let array = match convert::existing(object, &DType::F64)? {
        Some(array) => convert::cast(&array, &DType::F64, Casting::Safe)?,
        None => {
            let options = ArrayOpts { dtype: Some(DType::F64), ndmax: 1, ..Default::default() };
            coerce::to_array_with(object, &options).or_else(|error| {
                // The dimensions are counted before the elements are converted.
                match coerce::to_array(object, None) {
                    Ok(array) if array.ndim() < min => too_small(),
                    _ => Err(error),
                }
            })?
        }
    };
    if array.ndim() < min {
        return too_small();
    }
    if array.ndim() > 1 {
        return Err(PyValueError::new_err("object too deep for desired array"));
    }
    Ok(array)
}

// ---------------------------------------------------------------------------------------------
// multinomial

/// Draws of `Generator` or `RandomState` for one row.
type Row = fn(&mut Bits, i64, &mut [i64], &[f64], &mut Binomial);

/// The error for probabilities whose sum is above 1.
fn sum_error(pvals: &Object<'_>, slice: &str) -> PyResult<PyErr> {
    // 1.0001 works for float16 and float32.
    let rounded =
        is_other_float(pvals) && pvals.call_method0(intern!(pvals.py(), "sum"))?.lt(1.0001)?;
    Ok(PyValueError::new_err(match rounded {
        true => format!(
            "sum(pvals{slice}.astype(np.float64)) > 1.0. The pvals array is cast to 64-bit \
             floating point prior to checking the sum. Precision changes when casting may cause \
             problems even if the sum of the original pvals is valid."
        ),
        false => format!("sum(pvals{slice}) > 1.0"),
    }))
}

fn draw_rows<'py>(
    source: &Source,
    py: Python<'py>,
    n: i64,
    pvals: &[f64],
    size: Option<&Object<'py>>,
    cache: &mut Binomial,
    row: Row,
) -> PyResult<Object<'py>> {
    let shape = convert::shape(rows(py, size, pvals.len())?.as_any())?;
    let (result, target) = new_output::<i64>(py, &shape)?;
    Constraint::NonNegative.check(n as f64, "n")?;
    // SAFETY: a new array.
    let out = unsafe { target.slice() };
    source.draw(py, |bits| {
        if !pvals.is_empty() {
            out.chunks_exact_mut(pvals.len()).for_each(|out| row(bits, n, out, pvals, cache));
        }
    })?;
    Ok(result)
}

/// `RandomState.multinomial`
pub fn legacy_multinomial<'py>(
    source: &Source,
    n: &Object<'py>,
    pvals: &Object<'py>,
    size: Option<&Object<'py>>,
    cache: &mut Binomial,
) -> PyResult<Object<'py>> {
    let n = int64(n)?;
    let array = vector(pvals, 0)?;
    if array.ndim() == 0 {
        return Err(PyTypeError::new_err("pvals must be a 1-d sequence"));
    }
    Constraint::Bounded01.check_all(|| elements(&array), "pvals")?;
    let p: Vec<f64> = elements(&array).collect();
    if p.split_last().is_some_and(|(_, others)| kahan_sum(others) > 1.0 + 1e-12) {
        return Err(sum_error(pvals, "[:-1]")?);
    }
    draw_rows(source, pvals.py(), n, &p, size, cache, dist::legacy::multinomial)
}

/// `Generator.multinomial`
pub fn multinomial<'py>(
    source: &Source,
    n: &Object<'py>,
    pvals: &Object<'py>,
    size: Option<&Object<'py>>,
    cache: &mut Binomial,
) -> PyResult<Object<'py>> {
    let py = n.py();
    let counts = convert::to_array(n, &DType::I64, Casting::Safe)?;
    let array = convert::to_array(pvals, &DType::F64, Casting::Safe)?;
    let Some((&d, outer)) = array.shape().split_last().filter(|(d, _)| **d > 0) else {
        return Err(PyValueError::new_err(
            "pvals must have at least 1 dimension and the last dimension of pvals must be greater \
             than 0.",
        ));
    };
    Constraint::Bounded01.check_all(|| elements(&array), "pvals")?;
    let p: Vec<f64> = elements(&array).collect();
    if p.chunks_exact(d).any(|p| kahan_sum(&p[..d - 1]) > 1.0 + 1e-12) {
        return Err(sum_error(pvals, if outer.is_empty() { "[:-1]" } else { "[...,:-1]" })?);
    }
    if counts.ndim() == 0 && outer.is_empty() {
        return draw_rows(source, py, int64(n)?, &p, size, cache, dist::multinomial);
    }

    Constraint::NonNegative.check_all(|| elements::<i64>(&counts).map(|n| n as f64), "n")?;
    // Where the probabilities of each row start.
    let starts = (0..p.len() as i64).step_by(d).collect();
    let starts = NdArray::from_shape_vec(outer, starts).or_raise()?;
    let shape = match size {
        None => broadcast_shapes(&[counts.shape(), outer])?,
        Some(size) => {
            let wanted = convert::shape(size)?;
            let count = wanted.iter().try_fold(1usize, |all, &n| all.checked_mul(n));
            if count.is_none_or(|count| count > isize::MAX as usize) {
                // `np.empty` fails before the arrays are broadcast.
                NdArray::zeros(&wanted[..], DType::I8).or_raise()?;
            }
            let shape = broadcast_shapes(&[counts.shape(), outer, &wanted])?;
            // An axis of length 1 in `size` must not have been increased.
            let size = match index(size) {
                Ok(size) => PyTuple::new(py, [size])?,
                Err(_) => PyTuple::new(py, size.try_iter()?.collect::<PyResult<Vec<_>>>()?)?,
            };
            if size.ne(PyTuple::new(py, &shape[..])?)? {
                return Err(PyValueError::new_err(format!(
                    "Output size {} is not compatible with broadcast dimensions of inputs {}.",
                    size.str()?.to_string_lossy(),
                    fmt_tuple(&shape)
                )));
            }
            shape
        }
    };
    let mut all: Dims = shape.clone();
    all.push(d);
    let (result, target) = new_output::<i64>(py, &all)?;
    // SAFETY: a new array.
    let out = unsafe { target.slice() };
    let mut walk = Walk::new(&shape, [&counts, &starts]);
    source.draw(py, |bits| {
        for out in out.chunks_exact_mut(d) {
            let Some([n, start]) = walk.next() else { break };
            // SAFETY: elements of aligned arrays of `int64`.
            let (n, start) = unsafe { (n.cast::<i64>().read(), start.cast::<i64>().read()) };
            dist::multinomial(bits, n, out, &p[start as usize..][..d], cache);
        }
    })?;
    Ok(result)
}

// ---------------------------------------------------------------------------------------------
// multivariate_hypergeometric

/// `Generator.multivariate_hypergeometric`
pub fn multivariate_hypergeometric<'py>(
    source: &Source,
    colors: &Object<'py>,
    nsample: &Object<'py>,
    size: Option<&Object<'py>>,
    method: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = colors.py();
    let value_error = |message: String| Err(PyValueError::new_err(message));
    let is = |name: &str| method.map_or(Ok(name == "marginals"), |method| method.eq(name));
    let count = is("count")?;
    if !count && !is("marginals")? {
        return value_error("method must be \"count\" or \"marginals\".".into());
    }
    if let Err(error) = index(nsample) {
        return match error.is_instance_of::<PyTypeError>(py) {
            true => value_error("nsample must be an integer".into()),
            false => Err(error),
        };
    }
    if nsample.lt(0)? {
        return value_error("nsample must be nonnegative.".into());
    }
    if nsample.gt(i64::MAX)? {
        return value_error(format!("nsample must not exceed {}", i64::MAX));
    }
    let nsample = int64(nsample)?;
    let Some(colors) = colors_array(py, colors)? else {
        return value_error(format!(
            "colors must be a one-dimensional sequence of nonnegative integers not exceeding {}.",
            i64::MAX
        ));
    };
    let Some(total) = colors.iter().try_fold(0i64, |sum, &n| sum.checked_add(n)) else {
        return value_error(format!(
            "sum(colors) must not exceed the maximum value of a 64 bit signed integer ({})",
            i64::MAX
        ));
    };
    if !count && total >= 1_000_000_000 {
        let message = "When method is \"marginals\", sum(colors) must be less than 1000000000.";
        return value_error(message.into());
    }
    let max = i64::MAX / size_of::<usize>() as i64;
    if count && total > max {
        let message = format!("When method is 'count', sum(colors) must not exceed {max}");
        return value_error(message);
    }
    if nsample > total {
        return value_error("nsample > sum(colors)".into());
    }
    let shape = match size {
        None => PyTuple::new(py, [colors.len()])?,
        Some(size) if is_scalar(size) => (size, colors.len()).into_pyobject(py)?,
        Some(size) => with_last(size, colors.len())?,
    };
    let (result, target) = new_output::<i64>(py, &convert::shape(shape.as_any())?)?;
    if colors.is_empty() {
        return Ok(result);
    }
    // SAFETY: a new array.
    let out = unsafe { target.slice() };
    source
        .draw(py, |bits| match count {
            true => dist::multivariate_hypergeometric_count(bits, &colors, nsample, out),
            false => dist::multivariate_hypergeometric_marginals(bits, &colors, nsample, out),
        })?
        .or_raise()?;
    Ok(result)
}

/// The numbers of items of each color, or `None` if they are invalid.
fn colors_array(py: Python<'_>, colors: &Object<'_>) -> PyResult<Option<Vec<i64>>> {
    let array = match coerce::to_array(colors, None) {
        Ok(array) => array,
        Err(error) if error.is_instance_of::<PyValueError>(py) => return Ok(None),
        Err(error) => return Err(error),
    };
    let num = array.dtype().num();
    if array.ndim() != 1 || (array.size() > 0 && !num.is_integer()) {
        return Ok(None);
    }
    if array.size() == 0 {
        return Ok(Some(Vec::new()));
    }
    if any(py, "less", &array, &NdArray::from_elem(0i64))?
        || any(py, "greater", &array, &NdArray::from_elem(i64::MAX))?
    {
        return Ok(None);
    }
    let array = convert::cast(&array, &DType::I64, Casting::Unsafe)?;
    Ok(Some(elements(&array).collect()))
}

// ---------------------------------------------------------------------------------------------
// dirichlet

/// The array of `dirichlet` with its parameters.
fn dirichlet_output<'py>(
    alpha: &Object<'py>,
    size: Option<&Object<'py>>,
    invalid: fn(f64) -> bool,
    message: &'static str,
) -> PyResult<(Vec<f64>, Object<'py>, super::common::Target<f64>)> {
    let py = alpha.py();
    let k = alpha.len()?;
    let array = vector(alpha, 1)?;
    let alpha: Vec<f64> = elements(&array).collect();
    if alpha.iter().any(|&alpha| invalid(alpha)) {
        return Err(PyValueError::new_err(message));
    }
    if alpha.len() != k {
        // Only possible for objects whose length is not that of their array.
        return Err(PyValueError::new_err(format!(
            "alpha has the length {k}, but {} elements",
            alpha.len()
        )));
    }
    let shape = convert::shape(rows(py, size, k)?.as_any())?;
    let (result, target) = new_output::<f64>(py, &shape)?;
    Ok((alpha, result, target))
}

/// Gamma variates for each parameter, divided by their sum.
fn normalized_gammas(out: &mut [f64], alpha: &[f64], mut gamma: impl FnMut(f64) -> f64) {
    for row in out.chunks_exact_mut(alpha.len()) {
        let mut sum = 0.0;
        for (value, &alpha) in row.iter_mut().zip(alpha) {
            *value = gamma(alpha);
            sum += *value;
        }
        let inverse = 1.0 / sum;
        row.iter_mut().for_each(|value| *value *= inverse);
    }
}

/// `RandomState.dirichlet`
pub fn legacy_dirichlet<'py>(
    source: &Source,
    alpha: &Object<'py>,
    size: Option<&Object<'py>>,
    mut standard_gamma: impl FnMut(&mut Bits, f64) -> f64,
) -> PyResult<Object<'py>> {
    let (alpha, result, target) =
        dirichlet_output(alpha, size, |alpha| alpha <= 0.0, "alpha <= 0")?;
    // SAFETY: a new array.
    let out = unsafe { target.slice() };
    source.draw(result.py(), |bits| {
        if !alpha.is_empty() {
            normalized_gammas(out, &alpha, |alpha| standard_gamma(bits, alpha));
        }
    })?;
    Ok(result)
}

/// `Generator.dirichlet`
pub fn dirichlet<'py>(
    source: &Source,
    alpha: &Object<'py>,
    size: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let (alpha, result, target) = dirichlet_output(alpha, size, |alpha| alpha < 0.0, "alpha < 0")?;
    let k = alpha.len();
    if k == 0 {
        return Ok(result);
    }
    // SAFETY: a new array.
    let out = unsafe { target.slice() };
    // If all parameters are small, all gamma variates of a row can be 0, and their quotients NaN.
    // Breaking a stick with beta variates does not divide. For limits below 0.1 the probability of
    // such a row is less than 1.8e-31.
    if !alpha.iter().all(|&alpha| alpha < 0.1) {
        source.draw(result.py(), |bits| {
            normalized_gammas(out, &alpha, |alpha| dist::standard_gamma(bits, alpha));
        })?;
        return Ok(result);
    }
    let mut sum = 0.0;
    let mut sums = vec![0.0; k];
    for (total, alpha) in sums.iter_mut().zip(&alpha).rev() {
        sum += alpha;
        *total = sum;
    }
    if sum > 0.0 {
        source.draw(result.py(), |bits| {
            for row in out.chunks_exact_mut(k) {
                let mut left = 1.0;
                for j in 0..k - 1 {
                    let part = dist::beta(bits, alpha[j], sums[j + 1]);
                    row[j] = left * part;
                    left *= 1.0 - part;
                    if sums[j + 1] == 0.0 {
                        // The part was everything that was left.
                        break;
                    }
                }
                row[k - 1] = left;
            }
        })?;
    }
    Ok(result)
}

// ---------------------------------------------------------------------------------------------
// multivariate_normal

static SVD: Import = Import::new("numpy.linalg", "svd");
static EIGH: Import = Import::new("numpy.linalg", "eigh");
static CHOLESKY: Import = Import::new("numpy.linalg", "cholesky");

/// How `multivariate_normal` finds a matrix A with `A.T @ A == cov`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Method {
    Svd,
    Eigh,
    Cholesky,
}

/// The arguments of `multivariate_normal`; `None` stands for the default.
pub struct Normal<'a, 'py> {
    pub mean: &'a Object<'py>,
    pub cov: &'a Object<'py>,
    pub size: Option<&'a Object<'py>>,
    pub check_valid: Option<&'a Object<'py>>,
    pub tol: Option<&'a Object<'py>>,
    pub method: Option<&'a Object<'py>>,
}

impl<'py> Normal<'_, 'py> {
    /// `slf.multivariate_normal(…)`. The numbers come from `slf.standard_normal`.
    pub fn draw(&self, slf: &Object<'py>, kind: Kind) -> PyResult<Object<'py>> {
        let py = slf.py();
        let call =
            |name: &str, args: &[&Object<'py>]| numpy(py, name)?.call1(PyTuple::new(py, args)?);
        let value_error = |message: &'static str| Err(PyValueError::new_err(message));

        let method = match self.method {
            None => Method::Svd,
            Some(method) => {
                if method.eq("svd")? {
                    Method::Svd
                } else if method.eq("eigh")? {
                    Method::Eigh
                } else if method.eq("cholesky")? {
                    Method::Cholesky
                } else {
                    return value_error("method must be one of {'eigh', 'svd', 'cholesky'}");
                }
            }
        };
        let mean = coerce::to_array(self.mean, None)?;
        let cov = coerce::to_array(self.cov, None)?;
        let is_complex = |array: &NdArray| array.dtype().num().is_complex();
        if kind == Kind::Generator && (is_complex(&mean) || is_complex(&cov)) {
            return Err(PyTypeError::new_err("mean and cov must not be complex"));
        }
        let shape = match self.size {
            None => PyList::empty(py),
            Some(size) if is_integer(size)? => PyList::new(py, [size])?,
            Some(size) if !size.get_type().hasattr(intern!(py, "__getitem__"))? => {
                let class = size.get_type().name()?;
                return Err(PyTypeError::new_err(format!("'{class}' object is unsliceable")));
            }
            Some(size) => {
                let all = size.get_item(pyo3::types::PySlice::full(py))?;
                PyList::new(py, all.try_iter()?.collect::<PyResult<Vec<_>>>()?)?
            }
        };
        if mean.ndim() != 1 {
            return value_error("mean must be 1 dimensional");
        }
        if cov.ndim() != 2 || cov.shape()[0] != cov.shape()[1] {
            return value_error("cov must be 2 dimensional and square");
        }
        if mean.shape()[0] != cov.shape()[0] {
            return value_error("mean and cov must have same length");
        }
        shape.append(mean.shape()[0])?;
        let x = slf
            .call_method1(intern!(py, "standard_normal"), (&shape,))?
            .call_method1(intern!(py, "reshape"), (-1, mean.shape()[0]))?;

        // Also for other types, so that `tol` means something.
        let cov = array::new(py, cov.astype(DType::F64).or_raise()?)?;
        let mean = array::new(py, mean)?;
        let transposed = |array: &Object<'py>| array.getattr(intern!(py, "T"));
        // `u` and `s` with `cov == u * s @ vh`, or the factor of Cholesky's decomposition.
        let (u, s, vh) = match method {
            Method::Svd => {
                let (u, s, vh) = SVD.get(py)?.call1((&cov,))?.extract()?;
                (u, s, Some(vh))
            }
            Method::Eigh => {
                let (s, u) = EIGH.get(py)?.call1((&cov,))?.extract()?;
                (u, s, None)
            }
            Method::Cholesky => (CHOLESKY.get(py)?.call1((&cov,))?, py.None().into_bound(py), None),
        };
        let is = |name: &str| self.check_valid.map_or(Ok(name == "warn"), |given| given.eq(name));
        // An invalid `cov` has no decomposition of Cholesky.
        if method != Method::Cholesky && !is("ignore")? {
            if !is("warn")? && !is("raise")? {
                return value_error("check_valid must equal 'warn', 'raise', or 'ignore'");
            }
            let default = || Ok(1e-8f64.into_pyobject(py)?.into_any());
            let tol = self.tol.map_or_else(default, |tol| PyResult::Ok(tol.clone()))?;
            let valid = match &vh {
                Some(vh) => {
                    let product = call("dot", &[&transposed(vh)?.mul(&s)?, vh])?;
                    let kwargs = PyDict::new(py);
                    kwargs.set_item("rtol", &tol)?;
                    kwargs.set_item("atol", &tol)?;
                    numpy(py, "allclose")?.call((product, &cov), Some(&kwargs))?.is_truthy()?
                }
                None => {
                    !call("any", &[&s.rich_compare(tol.neg()?, CompareOp::Lt)?])?.is_truthy()?
                }
            };
            if !valid {
                let message = "covariance is not symmetric positive-semidefinite.";
                if !is("warn")? {
                    return value_error(message);
                }
                warnings::warn(py, Category::Runtime, message)?;
            }
        }
        let made = match (method, kind) {
            (Method::Svd, Kind::RandomState) => {
                let Some(vh) = vh else { unreachable!("svd returns it") };
                let column = (pyo3::types::PySlice::full(py), py.None());
                let factor = call("sqrt", &[&s])?.get_item(column)?.mul(vh)?;
                let made = call("dot", &[&x, &factor])?;
                call("add", &[&made, &mean, &made])?;
                made
            }
            _ => {
                let factor = match method {
                    Method::Cholesky => u,
                    // `s` can be slightly negative if nobody checks it.
                    Method::Eigh => u.mul(call("sqrt", &[&call("absolute", &[&s])?])?)?,
                    Method::Svd => u.mul(call("sqrt", &[&s])?)?,
                };
                mean.add(x.matmul(transposed(&factor)?)?)?
            }
        };
        made.call_method1(intern!(py, "reshape"), (shape.to_tuple(),))
    }
}

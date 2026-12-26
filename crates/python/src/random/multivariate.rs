//! Distributions whose results are vectors, for `Generator` and `RandomState`.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyList;
use rustynumpy_core::args::Casting;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::DType;
use rustynumpy_random::common::{
    self as shared, CheckValid, MultivariateNormalMethod, SizeArg, sample_size,
};
use rustynumpy_random::dist::Binomial;

use super::arrays::{index, is_integer, is_other_float};
use super::common::{Draws, IndexSize, ScalarSize, finish, given, saturate, size_arg, value_error};
use super::convert::{self, double, int64};
use super::shuffling::Kind;
use super::source::{Bits, Source};
use crate::coerce::{Need, Request};
use crate::runtime::{Object, OrCore, OrRaise};
use crate::{array, coerce};

type Made<'py> = PyResult<Object<'py>>;

/// `PyArray_FROMANY(object, NPY_DOUBLE, min, 1, …)`
fn vector(object: &Object<'_>, min: usize) -> PyResult<NdArray> {
    let too_small = || Err(PyValueError::new_err("object of too small depth for desired array"));
    let array = match convert::existing(object, &DType::F64)? {
        Some(array) => convert::cast(&array, &DType::F64, Casting::Safe)?,
        None => {
            let request = Request::of(Some(&DType::F64));
            let need = Need { c_contiguous: true, ..Need::default() };
            let made = coerce::check_from_any(object, &request, min, 1, need)?;
            array::this(&made).handle()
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

/// Was the sum of probabilities right before they became `float64`? 1.0001 works for `float16` and
/// `float32`.
fn was_rounded(pvals: &Object<'_>) -> PyResult<bool> {
    Ok(is_other_float(pvals) && pvals.call_method0(intern!(pvals.py(), "sum"))?.lt(1.0001)?)
}

/// `RandomState.multinomial`
pub fn legacy_multinomial<'py>(
    source: &Source,
    n: &Object<'py>,
    pvals: &Object<'py>,
    size: Option<&Object<'py>>,
    cache: &mut Binomial,
) -> Made<'py> {
    let draws = Draws { source, py: n.py() };
    let n = int64(n)?;
    let array = vector(pvals, 0)?;
    let rounded = || was_rounded(pvals).or_core();
    let made = shared::legacy_multinomial(&draws, n, &array, rounded, size_arg(size), cache);
    finish(pvals.py(), made, None)
}

/// `Generator.multinomial`
pub fn multinomial<'py>(
    source: &Source,
    n: &Object<'py>,
    pvals: &Object<'py>,
    size: Option<&Object<'py>>,
    cache: &mut Binomial,
) -> Made<'py> {
    let size = size.map(IndexSize);
    let size = size.as_ref().map(|size| size as &dyn SizeArg);
    let draws = Draws { source, py: n.py() };
    let rounded = || was_rounded(pvals).or_core();
    let made = shared::multinomial(&draws, given(n), given(pvals), rounded, size, cache);
    finish(n.py(), made, None)
}

/// `Generator.multivariate_hypergeometric`
pub fn multivariate_hypergeometric<'py>(
    source: &Source,
    colors: &Object<'py>,
    nsample: &Object<'py>,
    size: Option<&Object<'py>>,
    method: Option<&Object<'py>>,
) -> Made<'py> {
    let py = colors.py();
    let is = |name: &str| method.map_or(Ok(name == "marginals"), |method| method.eq(name));
    let count = is("count")?;
    if !count && !is("marginals")? {
        return value_error("method must be \"count\" or \"marginals\".");
    }
    let nsample = match index(nsample) {
        Ok(nsample) => sample_size(saturate(&nsample)?).or_raise()?,
        Err(error) if error.is_instance_of::<PyTypeError>(py) => {
            return value_error("nsample must be an integer");
        }
        Err(error) => return Err(error),
    };
    let colors = match coerce::to_array(colors, None) {
        Ok(colors) => Some(colors),
        Err(error) if error.is_instance_of::<PyValueError>(py) => None,
        Err(error) => return Err(error),
    };
    let size = size.map(ScalarSize);
    let size = size.as_ref().map(|size| size as &dyn SizeArg);
    let draws = Draws { source, py };
    let made = shared::multivariate_hypergeometric(&draws, colors.as_ref(), nsample, size, count);
    finish(py, made, None)
}

/// The argument `alpha` of `dirichlet`.
fn alphas(alpha: &Object<'_>) -> PyResult<NdArray> {
    let k = alpha.len()?;
    let array = vector(alpha, 1)?;
    if array.size() != k {
        // Only possible for objects whose length is not that of their array.
        return value_error(format!("alpha has the length {k}, but {} elements", array.size()));
    }
    Ok(array)
}

/// `RandomState.dirichlet`
pub fn legacy_dirichlet<'py>(
    source: &Source,
    alpha: &Object<'py>,
    size: Option<&Object<'py>>,
    standard_gamma: impl FnMut(&mut Bits, f64) -> f64,
) -> Made<'py> {
    let draws = Draws { source, py: alpha.py() };
    let made = shared::legacy_dirichlet(&draws, &alphas(alpha)?, size_arg(size), standard_gamma);
    finish(alpha.py(), made, None)
}

/// `Generator.dirichlet`
pub fn dirichlet<'py>(
    source: &Source,
    alpha: &Object<'py>,
    size: Option<&Object<'py>>,
) -> Made<'py> {
    let draws = Draws { source, py: alpha.py() };
    finish(alpha.py(), shared::dirichlet(&draws, &alphas(alpha)?, size_arg(size)), None)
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
    /// `slf.multivariate_normal()`. The numbers come from `slf.standard_normal`.
    pub fn draw(&self, slf: &Object<'py>, kind: Kind) -> Made<'py> {
        let py = slf.py();
        let method = match self.method {
            None => MultivariateNormalMethod::Svd,
            Some(method) if method.eq("svd")? => MultivariateNormalMethod::Svd,
            Some(method) if method.eq("eigh")? => MultivariateNormalMethod::Eigh,
            Some(method) if method.eq("cholesky")? => MultivariateNormalMethod::Cholesky,
            Some(_) => return value_error("method must be one of {'eigh', 'svd', 'cholesky'}"),
        };
        let mean = coerce::to_array(self.mean, None)?;
        let cov = coerce::to_array(self.cov, None)?;
        let legacy = kind == Kind::RandomState;
        let normal = shared::Normal { mean: &mean, cov: &cov, method, legacy };
        normal.check_types().or_raise()?;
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
        normal.check_shapes().or_raise()?;
        shape.append(mean.size())?;
        let x = slf
            .call_method1(intern!(py, "standard_normal"), (&shape,))?
            .call_method1(intern!(py, "reshape"), (-1, mean.size()))?;
        let x = coerce::to_array(&x, None)?;
        let made = normal.transform(&x, || self.validity().or_core()).or_raise()?;
        array::new(py, made)?.call_method1(intern!(py, "reshape"), (shape.to_tuple(),))
    }

    /// The arguments `check_valid` and `tol`.
    fn validity(&self) -> PyResult<(CheckValid, f64)> {
        let is = |name: &str| self.check_valid.map_or(Ok(name == "warn"), |given| given.eq(name));
        let check = if is("ignore")? {
            return Ok((CheckValid::Ignore, 0.0));
        } else if is("warn")? {
            CheckValid::Warn
        } else if is("raise")? {
            CheckValid::Raise
        } else {
            return value_error("check_valid must equal 'warn', 'raise', or 'ignore'");
        };
        Ok((check, self.tol.map_or(Ok(1e-8), double)?))
    }
}

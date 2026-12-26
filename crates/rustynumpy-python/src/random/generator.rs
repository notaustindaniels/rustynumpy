//! `Generator` and `default_rng`: `_generator.pyx`.

use super::draw::{Param, all, distribution, draw, fill, given, to_arrays};
use super::integers::{Method, integers};
use super::sampling::{
    self, Choice, Multivariate, check_covariance, is_decomposition_of, prepare_multivariate_normal,
    shape_with,
};
use super::state::{self, Cached, Plain, State, session, state};
use super::{
    OrRaiseRandom, any_of, bitgens, c_integer, class_attributes, class_doc, docs, document,
    document_attributes, dtype_of, elements, finish_functions, legacy, np,
};
use crate::array::assign::copy_array;
use crate::array::ctors::{as_array_of, ensure_array, new_copy};
use crate::descr::construct;
use crate::prelude::*;
use crate::support::convert::{bool_arg, normalize_axis, python_int_arg, shape_arg};
use crate::support::{Instance, StaticType};
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::types::{PyFloat, PyInt};
use rustynumpy_core::random_kernels::constraints::{
    Constraint, POISSON_LAM_MAX, check_hypergeometric, check_multinomial_pvals,
    check_negative_binomial, check_negative_binomial_lam,
};
use rustynumpy_core::random_kernels::distributions::*;
use rustynumpy_core::random_kernels::sampling::shuffle_raw;
use rustynumpy_core::random_kernels::{
    CBitGen, MvhgMethod, check_multivariate_hypergeometric, random_hypergeometric,
    random_multivariate_hypergeometric_count, random_multivariate_hypergeometric_marginals,
};
use rustynumpy_core::raw::StridedLoop;

pub static GENERATOR: StaticType = StaticType::new();

fn init_generator<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<()> {
    let ([bit_generator], []) = args.parse_cython("__init__", ["bit_generator"], [])?;
    state(slf).attach(
        bit_generator,
        "Invalid bit generator. The bit generator must be instantiated.",
    )
}

fn getstate<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.parse_cython("__getstate__", [], [])?;
    Ok(slf.py().None().into_bound(slf.py()))
}

fn setstate<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([bit_gen], []) = args.parse_cython("__setstate__", ["bit_gen"], [])?;
    let py = slf.py();
    if bit_gen.is_instance_of::<PyDict>() {
        state(slf).bit_generator(py).setattr("state", bit_gen)?;
    }
    Ok(py.None().into_bound(py))
}

fn reduce<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.parse_cython("__reduce__", [], [])?;
    let py = slf.py();
    let ctor = imported!(py, ".random._pickle", "__generator_ctor")?;
    let args = PyTuple::new(py, [state(slf).bit_generator(py)])?;
    Ok(PyTuple::new(
        py,
        [ctor.clone(), args.into_any(), py.None().into_bound(py)],
    )?
    .into_any())
}

fn spawn<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([n_children], []) = args.parse_cython("spawn", ["n_children"], [])?;
    let n_children: i32 = c_integer(n_children, "int")?;
    if n_children < 0 {
        return Err(PyValueError::new_err("n_children must be non-negative"));
    }
    let py = slf.py();
    let class = slf.get_type();
    let children = PyList::empty(py);
    for child in state(slf)
        .bit_generator(py)
        .call_method1("spawn", (n_children,))?
        .try_iter()?
    {
        children.append(class.call1((child?,))?)?;
    }
    Ok(children.into_any())
}

/// `np.dtype(dtype)`, by default `np.float64`.
fn float_dtype(dtype: Option<&Obj<'_>>) -> PyResult<DType> {
    match dtype {
        None => Ok(dtype_of::<f64>()),
        Some(dtype) => Ok(construct::from_object(dtype, false)?.dtype().clone()),
    }
}

pub fn unsupported_dtype(py: Python<'_>, dtype: &DType, method: &str) -> PyErr {
    match PyDescr::from_dtype(py, dtype).repr() {
        Ok(dtype) => PyTypeError::new_err(format!("Unsupported dtype {dtype} for {method}")),
        Err(err) => err,
    }
}

/// Methods that fill arrays of `float64` or `float32`.
macro_rules! filling {
    ($name:ident, $double:path, $float:path) => {
        fn $name<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
            let name = stringify!($name);
            let ([], [size, dtype, out]) = args.parse_cython(name, [], ["size", "dtype", "out"])?;
            fill_as(slf, name, size, dtype, out, $double, $float)
        }
    };
}

fn fill_as<'py>(
    slf: &Obj<'py>,
    name: &str,
    size: Option<&Obj<'py>>,
    dtype: Option<&Obj<'py>>,
    out: Option<&Obj<'py>>,
    double: fn(&mut CBitGen, &mut [f64]),
    float: fn(&mut CBitGen, &mut [f32]),
) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let dtype = float_dtype(dtype)?;
    let source = Plain(state(slf));
    if dtype == dtype_of::<f64>() {
        fill(py, &source, size, out, double)
    } else if dtype == dtype_of::<f32>() {
        fill(py, &source, size, out, float)
    } else {
        Err(unsupported_dtype(py, &dtype, name))
    }
}

filling!(
    random,
    random_standard_uniform_fill,
    random_standard_uniform_fill_f
);
filling!(
    standard_normal,
    random_standard_normal_fill,
    random_standard_normal_fill_f
);

fn standard_exponential<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let name = "standard_exponential";
    let ([], [size, dtype, method, out]) =
        args.parse_cython(name, [], ["size", "dtype", "method", "out"])?;
    let is_ziggurat = method.map_or(Ok(true), |method| method.eq("zig"))?;
    let (double, float): (fn(&mut CBitGen, &mut [f64]), fn(&mut CBitGen, &mut [f32])) =
        if is_ziggurat {
            (
                random_standard_exponential_fill,
                random_standard_exponential_fill_f,
            )
        } else {
            (
                random_standard_exponential_inv_fill,
                random_standard_exponential_inv_fill_f,
            )
        };
    fill_as(slf, name, size, dtype, out, double, float)
}

distribution!(beta(a: Positive, b: Positive); Plain => |rng| random_beta(rng, a, b));
distribution!(exponential(scale = 1.0: NonNegative); Plain => |rng| random_exponential(rng, scale));
distribution!(normal(loc = 0.0: None, scale = 1.0: NonNegative); Plain => |rng| random_normal(rng, loc, scale));
distribution!(gamma(shape: NonNegative, scale = 1.0: NonNegative); Plain => |rng| random_gamma(rng, shape, scale));
distribution!(f(dfnum: Positive, dfden: Positive); Plain => |rng| random_f(rng, dfnum, dfden));
distribution!(noncentral_f(dfnum: Positive, dfden: Positive, nonc: NonNegative);
    Plain => |rng| random_noncentral_f(rng, dfnum, dfden, nonc));
distribution!(chisquare(df: Positive); Plain => |rng| random_chisquare(rng, df));
distribution!(noncentral_chisquare(df: Positive, nonc: NonNegative);
    Plain => |rng| random_noncentral_chisquare(rng, df, nonc));
distribution!(standard_cauchy(); Plain => |rng| random_standard_cauchy(rng));
distribution!(standard_t(df: Positive); Plain => |rng| random_standard_t(rng, df));
distribution!(vonmises(mu: None, kappa: NonNegative); Plain => |rng| random_vonmises(rng, mu, kappa));
distribution!(pareto(a: Positive); Plain => |rng| random_pareto(rng, a));
distribution!(weibull(a: NonNegative); Plain => |rng| random_weibull(rng, a));
distribution!(power(a: Positive); Plain => |rng| random_power(rng, a));
distribution!(laplace(loc = 0.0: None, scale = 1.0: NonNegative); Plain => |rng| random_laplace(rng, loc, scale));
distribution!(gumbel(loc = 0.0: None, scale = 1.0: NonNegative); Plain => |rng| random_gumbel(rng, loc, scale));
distribution!(logistic(loc = 0.0: None, scale = 1.0: NonNegative); Plain => |rng| random_logistic(rng, loc, scale));
distribution!(lognormal(mean = 0.0: None, sigma = 1.0: NonNegative); Plain => |rng| random_lognormal(rng, mean, sigma));
distribution!(rayleigh(scale = 1.0: NonNegative); Plain => |rng| random_rayleigh(rng, scale));
distribution!(wald(mean: Positive, scale: Positive); Plain => |rng| random_wald(rng, mean, scale));
distribution!(poisson(lam = 1.0: Poisson); Plain => |rng| random_poisson(rng, lam));
distribution!(zipf(a: Gt1); Plain => |rng| random_zipf(rng, a));
distribution!(geometric(p: BoundedGt01); Plain => |rng| random_geometric(rng, p));
distribution!(logseries(p: BoundedLt01); Plain => |rng| random_logseries(rng, p));

fn standard_gamma<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let name = "standard_gamma";
    let ([shape], [size, dtype, out]) =
        args.parse_cython(name, ["shape"], ["size", "dtype", "out"])?;
    let dtype = float_dtype(dtype)?;
    let source = Plain(state(slf));
    if dtype == dtype_of::<f64>() {
        let shape = Param::new(shape, "shape", Constraint::NonNegative);
        draw(py, &source, size, out, [shape], |rng, [shape]| {
            random_standard_gamma(rng, shape.f())
        })
    } else if dtype == dtype_of::<f32>() {
        let shape = Param::float(shape, "shape", Constraint::NonNegative);
        draw(py, &source, size, out, [shape], |rng, [shape]| {
            random_standard_gamma_f(rng, shape.f() as f32)
        })
    } else {
        Err(unsupported_dtype(py, &dtype, name))
    }
}

fn random_integers<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([low], [high, size, dtype, endpoint]) =
        args.parse_cython("integers", ["low"], ["high", "size", "dtype", "endpoint"])?;
    let zero = PyInt::new(py, 0).into_any();
    let (low, high) = match given(high) {
        Some(high) => (low, high),
        None => (&zero, low),
    };
    let method = Method {
        use_masked: false,
        closed: bool_arg(endpoint, false)?,
    };
    let descr = match dtype {
        Some(dtype) => construct::from_object(dtype, false)?.dtype().clone(),
        None => dtype_of::<i64>(),
    };
    let source = Plain(state(slf));
    match integers(&source, &descr, low, high, size, method)? {
        Some(result) => as_python_type(result, size, dtype),
        None if !descr.is_native() => Err(PyValueError::new_err(
            "Providing a dtype with a non-native byteorder is not supported. If you require \
             platform-independent byteorder, call byteswap when required.",
        )),
        None => Err(unsupported_dtype(py, &descr, "integers")),
    }
}

/// Turns a single number into an `int` or `bool` if the caller asked for one of
/// these types.
pub fn as_python_type<'py>(
    result: Obj<'py>,
    size: Option<&Obj<'py>>,
    dtype: Option<&Obj<'py>>,
) -> PyResult<Obj<'py>> {
    let py = result.py();
    match dtype {
        Some(dtype)
            if given(size).is_none()
                && !result.is_instance_of::<PyArray>()
                && (dtype.is(py.get_type::<PyInt>()) || dtype.is(py.get_type::<PyBool>())) =>
        {
            dtype.call1((result,))
        }
        _ => Ok(result),
    }
}

fn choice<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([a], [size, replace, p, axis, shuffle]) =
        args.parse_cython("choice", ["a"], ["size", "replace", "p", "axis", "shuffle"])?;
    let args = Choice {
        a,
        size,
        replace,
        p,
        axis,
        shuffle,
    };
    sampling::choice(slf, args, false)
}

fn uniform<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    sampling::uniform(slf, args, false)
}

fn dirichlet<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    sampling::dirichlet(slf, args, false)
}

fn shuffle<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([x], [axis]) = args.parse_cython("shuffle", ["x"], ["axis"])?;
    sampling::shuffle(slf, x, axis, false)?;
    Ok(slf.py().None().into_bound(slf.py()))
}

fn permutation<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([x], [axis]) = args.parse_cython("permutation", ["x"], ["axis"])?;
    sampling::permutation(slf, x, axis, false)
}

fn binomial<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([n, p], [size]) = args.parse_cython("binomial", ["n", "p"], ["size"])?;
    let params = [
        Param::new(p, "p", Constraint::Bounded01),
        Param::int64(n, "n", Constraint::NonNegative),
    ];
    let source = Cached(state(slf));
    draw(
        args.py(),
        &source,
        size,
        None,
        params,
        |(rng, cache), [p, n]| random_binomial(rng, p.f(), n.i(), cache),
    )
}

fn negative_binomial<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([n, p], [size]) = args.parse_cython("negative_binomial", ["n", "p"], ["size"])?;
    let params = [
        Param::new(p, "p", Constraint::BoundedGt01),
        Param::new(n, "n", Constraint::PositiveNotNan),
    ];
    let source = Plain(state(slf));
    let sample = |params: [Param<'_, 'py>; 2]| {
        draw(py, &source, size, None, params, |rng, [n, p]| {
            random_negative_binomial(rng, n.f(), p.f())
        })
    };
    let any = Constraint::None;
    let Some([p, n]) = to_arrays(py, &params)? else {
        let [p, n] = &params;
        let (p, n) = (p.double()?, n.double()?);
        check_negative_binomial(n, p).or_raise()?;
        return sample([Param::known(n, "n", any), Param::known(p, "p", any)]);
    };
    params[1].check_array(&n)?;
    params[0].check_array(&p)?;
    let number = |value: f64| PyFloat::new(py, value).into_any();
    let root = np(py)?.call_method1("sqrt", (&n,))?;
    let lam = number(1.0)
        .sub(&p)?
        .div(&p)?
        .mul(n.add(number(10.0).mul(root)?)?)?;
    if any_of("greater", &lam, &number(POISSON_LAM_MAX))? {
        check_negative_binomial_lam([(f64::INFINITY, 0.5)]).or_raise()?;
    }
    sample([Param::new(&n, "n", any), Param::new(&p, "p", any)])
}

fn hypergeometric<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([ngood, nbad, nsample], [size]) =
        args.parse_cython("hypergeometric", ["ngood", "nbad", "nsample"], ["size"])?;
    let params = [
        Param::int64(ngood, "ngood", Constraint::NonNegative),
        Param::int64(nbad, "nbad", Constraint::NonNegative),
        Param::int64(nsample, "nsample", Constraint::NonNegative),
    ];
    if let Some([good, bad, sample]) = to_arrays(py, &params)? {
        const MAX: i64 = 1000000000;
        if !all(&good, |good| good.i() < MAX) || !all(&bad, |bad| bad.i() < MAX) {
            check_hypergeometric([(MAX, MAX, 0)]).or_raise()?;
        }
        let total = np(py)?.call_method1("add", (good, bad))?;
        if any_of("less", &total, &sample)? {
            check_hypergeometric([(0, 0, 1)]).or_raise()?;
        }
    } else {
        let [good, bad, sample] = &params;
        let params = (good.integer()?, bad.integer()?, sample.integer()?);
        check_hypergeometric([params]).or_raise()?;
    }
    let source = Plain(state(slf));
    draw(
        py,
        &source,
        size,
        None,
        params,
        |rng, [good, bad, sample]| random_hypergeometric(rng, good.i(), bad.i(), sample.i()),
    )
}

fn multivariate_normal<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([mean, cov], [size, check_valid, tol, method]) = args.parse_cython(
        "multivariate_normal",
        ["mean", "cov"],
        ["size", "check_valid", "tol", "$method"],
    )?;
    let is = |name: &str| method.map_or(Ok(name == "svd"), |method| method.eq(name));
    let (eigh, svd) = (is("eigh")?, is("svd")?);
    if !eigh && !svd && !is("cholesky")? {
        return Err(PyValueError::new_err(
            "method must be one of {'eigh', 'svd', 'cholesky'}",
        ));
    }
    let np = np(py)?;
    let mean = np.call_method1("array", (mean,))?;
    let cov = np.call_method1("array", (cov,))?;
    for array in [&mean, &cov] {
        if array.cast::<PyArray>()?.dtype().num().is_complex() {
            return Err(PyTypeError::new_err("mean and cov must not be complex"));
        }
    }
    let Multivariate {
        mean,
        cov,
        shape,
        x,
    } = prepare_multivariate_normal(slf, mean, cov, size)?;
    let sqrt = |s: &Obj<'py>| np.call_method1("sqrt", (s,));
    let factor = if svd {
        let (u, s, vh): (Obj<'py>, Obj<'py>, Obj<'py>) =
            imported!(py, ".linalg", "svd")?.call1((&cov,))?.extract()?;
        check_covariance(py, check_valid, || is_decomposition_of(&cov, &s, &vh, tol))?;
        u.mul(sqrt(&s)?)?
    } else if eigh {
        let (s, u): (Obj<'py>, Obj<'py>) = imported!(py, ".linalg", "eigh")?
            .call1((&cov,))?
            .extract()?;
        check_covariance(py, check_valid, || {
            let limit = match tol {
                Some(tol) => tol.neg()?,
                None => PyFloat::new(py, -1e-8).into_any(),
            };
            Ok(!any_of("less", &s, &limit)?)
        })?;
        u.mul(sqrt(&s.abs()?)?)?
    } else {
        imported!(py, ".linalg", "cholesky")?.call1((&cov,))?
    };
    let x = mean.add(x.matmul(factor.getattr("T")?)?)?;
    x.call_method1("reshape", (shape,))
}

/// Whether the elements of `pvals` were converted from less precise numbers and
/// their sum is not to blame.
pub fn lost_precision(pvals: &Obj<'_>) -> PyResult<bool> {
    let Ok(array) = pvals.cast::<PyArray>() else {
        return Ok(false);
    };
    Ok(array.dtype().num().is_float()
        && *array.dtype() != dtype_of::<f64>()
        && array.call_method0("sum")?.lt(1.0001)?)
}

/// Checks the argument `pvals` of `multinomial`, whose elements are `values`.
pub fn check_pvals(pvals: &Obj<'_>, values: &[f64], d: usize, is_vector: bool) -> PyResult<()> {
    let check = |lost| check_multinomial_pvals(values, d, is_vector, lost);
    match check(false) {
        Err(_) if lost_precision(pvals)? => check(true).or_raise(),
        result => result.or_raise(),
    }
}

fn multinomial<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([n, pvals], [size]) = args.parse_cython("multinomial", ["n", "pvals"], ["size"])?;
    let flags = ArrayFlags::ALIGNED | ArrayFlags::C_CONTIGUOUS;
    let trials = as_array_of(n, &dtype_of::<i64>(), flags)?;
    let parr = as_array_of(pvals, &dtype_of::<f64>(), flags)?;
    let ndim = parr.ndim();
    let d = parr.dims().last().map_or(0, |&d| d as usize);
    if d == 0 {
        return Err(PyValueError::new_err(
            "pvals must have at least 1 dimension and the last dimension of pvals must be \
             greater than 0.",
        ));
    }
    // SAFETY: a contiguous and aligned array of `double`.
    let values = unsafe { elements::<f64>(&parr) };
    check_pvals(pvals, values, d, ndim == 1)?;
    let n = Param::int64(n, "n", Constraint::NonNegative);
    let source = Cached(state(slf));
    let zeros = |shape: &[isize]| -> PyResult<(Arr<'py>, *mut i64)> {
        let result = PyArray::zeros(py, shape, &dtype_of::<i64>(), Order::C)?;
        let data = result.data().cast();
        Ok((result, data))
    };

    if trials.ndim() == 0 && ndim == 1 {
        let (result, data) = zeros(&shape_with(size, d as isize)?)?;
        let n = n.integer()?;
        Constraint::NonNegative.check("n", n as f64).or_raise()?;
        // SAFETY: a new contiguous array that nobody else has.
        let counts = unsafe { std::slice::from_raw_parts_mut(data, result.size()) };
        session(py, &source, true, |(rng, cache)| {
            for counts in counts.chunks_exact_mut(d) {
                random_multinomial(rng, n, counts, values, cache);
            }
        })?;
        return Ok(result.into_any());
    }

    n.check_array(&trials)?;
    let trials = trials.raw().detached();
    // The first element of each row.
    let rows = parr.raw().detached();
    let rows = RawArray::new(
        rows.data,
        &rows.shape[..ndim - 1],
        &rows.strides[..ndim - 1],
        rows.dtype.clone(),
        true,
    );
    let shape = match given(size) {
        None => rustynumpy_core::index::broadcast(&[&trials, &rows]).or_raise()?,
        Some(size) => {
            let size = shape_arg(size)?;
            let result = PyArray::empty(py, &size, &dtype_of::<i8>(), Order::C)?;
            let result = result.raw();
            let shape = rustynumpy_core::index::broadcast(&[&trials, &rows, &result]).or_raise()?;
            if shape != size {
                return Err(super::draw::incompatible_size(py, &size, &shape)?);
            }
            shape
        }
    };
    let mut full_shape = shape.clone();
    full_shape.push(d as isize);
    let (result, mut counts) = zeros(&full_shape)?;
    let trial_strides = trials.broadcast_strides(&shape).or_raise()?;
    let row_strides = rows.broadcast_strides(&shape).or_raise()?;
    let ops = [
        (trials.data, &trial_strides[..]),
        (rows.data, &row_strides[..]),
    ];
    let plan = StridedLoop::new_c_order(&shape, ops);
    session(py, &source, true, |(rng, cache)| {
        let done = plan.for_each(|[mut n, mut row], strides, len| {
            for _ in 0..len {
                // SAFETY: an aligned number of trials, a row of the contiguous
                // probabilities and the next row of the new array.
                unsafe {
                    let pvals = std::slice::from_raw_parts(row.cast::<f64>(), d);
                    let target = std::slice::from_raw_parts_mut(counts, d);
                    random_multinomial(rng, n.cast::<i64>().read(), target, pvals, cache);
                    counts = counts.add(d);
                }
                n = n.wrapping_offset(strides[0]);
                row = row.wrapping_offset(strides[1]);
            }
            Ok(())
        });
        done.expect("the loop does not fail");
    })?;
    Ok(result.into_any())
}

fn multivariate_hypergeometric<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([colors, nsample], [size, method]) = args.parse_cython(
        "multivariate_hypergeometric",
        ["colors", "nsample"],
        ["size", "method"],
    )?;
    let is = |name: &str| method.map_or(Ok(name == "marginals"), |method| method.eq(name));
    let method = if is("count")? {
        MvhgMethod::Count
    } else if is("marginals")? {
        MvhgMethod::Marginals
    } else {
        return Err(PyValueError::new_err(
            r#"method must be "count" or "marginals"."#,
        ));
    };
    // SAFETY: a plain C API call on a live object.
    let index = unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyNumber_Index(nsample.as_ptr())) };
    if let Err(err) = index {
        return Err(if err.is_instance_of::<PyTypeError>(py) {
            PyValueError::new_err("nsample must be an integer")
        } else {
            err
        });
    }
    if nsample.lt(0)? {
        return Err(PyValueError::new_err("nsample must be nonnegative."));
    }
    if nsample.gt(i64::MAX)? {
        return Err(PyValueError::new_err(format!(
            "nsample must not exceed {}",
            i64::MAX
        )));
    }
    let nsample: i64 = c_integer(nsample, "int64_t")?;

    let np = np(py)?;
    let valid_colors = || -> PyResult<Option<Obj<'py>>> {
        let colors = np
            .call_method1("asarray", (colors,))?
            .cast_into::<PyArray>()?;
        if colors.ndim() != 1 {
            return Ok(None);
        }
        if colors.size() > 0 {
            let kind = np.getattr("integer")?;
            let is_integer = np.call_method1("issubdtype", (colors.descr(), kind))?;
            if !is_integer.is_truthy()? {
                return Ok(None);
            }
        }
        let is_invalid = colors
            .rich_compare(0, CompareOp::Lt)?
            .bitor(colors.rich_compare(i64::MAX, CompareOp::Gt)?)?;
        let is_invalid = np.call_method1("any", (is_invalid,))?.is_truthy()?;
        Ok((!is_invalid).then(|| colors.into_any()))
    };
    let colors = match valid_colors() {
        Ok(Some(colors)) => colors,
        Err(err) if !err.is_instance_of::<PyValueError>(py) => return Err(err),
        _ => {
            return Err(PyValueError::new_err(format!(
                "colors must be a one-dimensional sequence of nonnegative integers not \
                 exceeding {}.",
                i64::MAX
            )));
        }
    };
    let flags = ArrayFlags::CARRAY | ArrayFlags::FORCECAST;
    let colors = as_array_of(&colors, &dtype_of::<i64>(), flags)?;
    // SAFETY: a contiguous and aligned array of this type.
    let colors = unsafe { elements::<i64>(&colors) };
    check_multivariate_hypergeometric(colors, nsample, method).or_raise()?;

    let mut shape = match given(size) {
        None => Dims::new(),
        Some(size) if np.call_method1("isscalar", (size,))?.is_truthy()? => {
            shape_arg(PyTuple::new(py, [size])?.as_any())?
        }
        Some(size) => shape_arg(&py.get_type::<PyTuple>().call1((size,))?)?,
    };
    shape.push(colors.len() as isize);
    let result = PyArray::zeros(py, &shape, &dtype_of::<i64>(), Order::C)?;
    if colors.is_empty() {
        return Ok(result.into_any());
    }
    // SAFETY: a new contiguous array that nobody else has.
    let variates =
        unsafe { std::slice::from_raw_parts_mut(result.data().cast::<i64>(), result.size()) };
    session(py, &Plain(state(slf)), true, |rng| match method {
        MvhgMethod::Count => {
            random_multivariate_hypergeometric_count(rng, colors, nsample, variates)
        }
        MvhgMethod::Marginals => {
            random_multivariate_hypergeometric_marginals(rng, colors, nsample, variates);
            Ok(())
        }
    })?
    .or_raise()?;
    Ok(result.into_any())
}

fn permuted<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([x], [axis, out]) = args.parse_cython("permuted", ["x"], ["$axis", "$out"])?;
    let np = np(py)?;
    let x = ensure_array(x)?;
    let out = match given(out) {
        None => new_copy(&x, Order::Keep)?,
        Some(out) => {
            let Some(out) = out.cast::<PyArray>().ok().filter(|out| out.is_base_class()) else {
                return Err(PyTypeError::new_err("out must be a numpy array"));
            };
            out.require_writeable("out")?;
            if out.dims() != x.dims() {
                return Err(PyValueError::new_err("out must have the same shape as x"));
            }
            let kwargs = PyDict::new(py);
            kwargs.set_item("casting", "safe")?;
            np.call_method("copyto", (out, &x), Some(&kwargs))?;
            out.clone()
        }
    };
    let Some(axis) = given(axis) else {
        let shuffle = |array: Obj<'py>| slf.call_method1("shuffle", (array,));
        let contiguous = [ArrayFlags::C_CONTIGUOUS, ArrayFlags::F_CONTIGUOUS];
        if out.ndim() <= 1 {
            shuffle(out.clone().into_any())?;
        } else if contiguous.iter().any(|&flag| out.flags().contains(flag)) {
            shuffle(out.call_method1("ravel", ("A",))?)?;
        } else {
            let copy = new_copy(&out, Order::C)?;
            shuffle(copy.call_method1("ravel", ("K",))?)?;
            copy_array(&out, &copy)?;
        }
        return Ok(out.into_any());
    };

    let axis = normalize_axis(python_int_arg(axis)? as isize, out.ndim())?;
    let raw = out.raw().detached();
    let (mut shape, mut strides) = (raw.shape.clone(), raw.strides.clone());
    let (len, step) = (shape.remove(axis) as usize, strides.remove(axis));
    let itemsize = raw.dtype.itemsize();
    let lanes = StridedLoop::new_c_order(&shape, [(raw.data, &strides[..])]);
    session(py, &Plain(state(slf)), !raw.dtype.has_refs(), |rng| {
        let done = lanes.for_each(|[lane], [stride], n| {
            for i in 0..n as isize {
                // SAFETY: a lane of the writable array.
                unsafe {
                    let lane = lane.wrapping_offset(i * stride);
                    shuffle_raw(rng, len, itemsize, step, lane);
                }
            }
            Ok(())
        });
        done.expect("the loop does not fail");
    })?;
    Ok(out.into_any())
}

/// Whether an object is a bit generator.
fn is_bit_generator(obj: &Obj<'_>) -> PyResult<bool> {
    Ok(match obj.getattr_opt(intern!(obj.py(), "capsule"))? {
        Some(capsule) => bitgens::is_capsule(&capsule),
        None => false,
    })
}

/// `default_rng(seed=None)`
fn default_rng<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([], [seed]) = args.parse_cython("default_rng", [], ["seed"])?;
    let class = GENERATOR.bind(py);
    if let Some(seed) = seed {
        if is_bit_generator(seed)? {
            return class.call1((seed,));
        }
        if seed.is_instance(&class)? {
            return Ok(seed.clone());
        }
        if seed.is_instance(&legacy::RANDOM_STATE.bind(py))? {
            return class.call1((state(seed).bit_generator(py),));
        }
    }
    let seed = seed.cloned().unwrap_or_else(|| py.None().into_bound(py));
    class.call1((bitgens::PCG64.bind(py).call1((seed,))?,))
}

pub fn init(py: Python<'_>) -> PyResult<()> {
    let attributes = class_attributes(py)?;
    // SAFETY: runs once; the slots match the layout.
    unsafe {
        GENERATOR.ready(
            py,
            qualified!(".random._generator.Generator"),
            size_of::<Instance<State>>(),
            |t| {
                Instance::<State>::collect(t);
                t.tp_flags |= ffi::Py_TPFLAGS_BASETYPE;
                t.tp_doc = class_doc(docs::GENERATOR);
                t.tp_dict = attributes.into_ptr();
                t.tp_new = Some(slot!(new state::new));
                t.tp_init = Some(slot!(init PyAny, init_generator));
                t.tp_repr = Some(slot!(unary PyAny, state::repr));
                t.tp_str = Some(slot!(unary PyAny, state::str));
                let methods = methods!(PyAny {
                    "__getstate__" => getstate,
                    "__setstate__" => setstate,
                    "__reduce__" => reduce,
                    "spawn" => spawn,
                    "random" => random,
                    "beta" => beta,
                    "exponential" => exponential,
                    "standard_exponential" => standard_exponential,
                    "integers" => random_integers,
                    "bytes" => sampling::bytes,
                    "choice" => choice,
                    "uniform" => uniform,
                    "standard_normal" => standard_normal,
                    "normal" => normal,
                    "standard_gamma" => standard_gamma,
                    "gamma" => gamma,
                    "f" => f,
                    "noncentral_f" => noncentral_f,
                    "chisquare" => chisquare,
                    "noncentral_chisquare" => noncentral_chisquare,
                    "standard_cauchy" => standard_cauchy,
                    "standard_t" => standard_t,
                    "vonmises" => vonmises,
                    "pareto" => pareto,
                    "weibull" => weibull,
                    "power" => power,
                    "laplace" => laplace,
                    "gumbel" => gumbel,
                    "logistic" => logistic,
                    "lognormal" => lognormal,
                    "rayleigh" => rayleigh,
                    "wald" => wald,
                    "triangular" => sampling::triangular,
                    "binomial" => binomial,
                    "negative_binomial" => negative_binomial,
                    "poisson" => poisson,
                    "zipf" => zipf,
                    "geometric" => geometric,
                    "hypergeometric" => hypergeometric,
                    "logseries" => logseries,
                    "multivariate_normal" => multivariate_normal,
                    "multinomial" => multinomial,
                    "multivariate_hypergeometric" => multivariate_hypergeometric,
                    "dirichlet" => dirichlet,
                    "permuted" => permuted,
                    "shuffle" => shuffle,
                    "permutation" => permutation,
                });
                t.tp_methods = document(methods, docs::GENERATOR);
                let attributes = getset!(PyAny {
                    "_bit_generator" => state::get_bit_generator, set state::set_bit_generator;
                    "bit_generator" => state::get_bit_generator;
                });
                t.tp_getset = document_attributes(attributes, docs::GENERATOR);
            },
        )
    }
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, full_name!(".random._generator"))?;
    for name in ["operator", "warnings"] {
        m.setattr(name, py.import(name)?)?;
    }
    m.setattr(
        "Sequence",
        imported_from!(py, "collections.abc", "Sequence")?,
    )?;
    m.setattr("np", np(py)?)?;
    m.setattr(
        "normalize_axis_index",
        imported!(py, ".lib.array_utils", "normalize_axis_index")?,
    )?;
    m.setattr("PCG64", bitgens::PCG64.bind(py))?;
    m.setattr("Generator", GENERATOR.bind(py))?;
    functions!(&m => { "default_rng" => default_rng })?;
    finish_functions(&m, docs::GENERATOR_MODULE, &["default_rng"])?;
    Ok(m)
}

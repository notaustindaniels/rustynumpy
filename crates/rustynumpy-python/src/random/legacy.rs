//! `RandomState` and the functions that use its global instance: `mtrand.pyx`.

use super::draw::{Param, distribution, draw, fill, given, to_arrays};
use super::generator::{as_python_type, check_pvals, unsupported_dtype};
use super::integers::{Method, integers};
use super::sampling::{
    self, Choice, Multivariate, check_covariance, is_decomposition_of, prepare_multivariate_normal,
    shape_with,
};
use super::state::{self, Cached, Paired, Plain, State, session, state};
use super::{
    OrRaiseRandom, any_of, bitgens, c_integer, class_attributes, class_doc, docs, document,
    document_attributes, dtype_of, elements, finish_functions, native, np, set_module, with_lock,
};
use crate::array::ctors::{Wanted, from_any};
use crate::descr::construct;
use crate::prelude::*;
use crate::support::{Instance, StaticType, deprecated, runtime_warning};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::types::{PyInt, PySlice};
use rustynumpy_core::dtype::ByteOrderChange;
use rustynumpy_core::random_kernels::CBitGen;
use rustynumpy_core::random_kernels::constraints::{Constraint, check_legacy_hypergeometric_total};
use rustynumpy_core::random_kernels::distributions::{
    random_gumbel, random_laplace, random_logistic, random_positive_int,
    random_standard_uniform_fill,
};
use rustynumpy_core::random_kernels::legacy::*;

pub static RANDOM_STATE: StaticType = StaticType::new();

fn new_mt19937(py: Python<'_>) -> PyResult<Obj<'_>> {
    bitgens::MT19937.bind(py).call0()
}

fn init_random_state<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<()> {
    let py = slf.py();
    let ([], [seed]) = args.parse_cython("__init__", [], ["seed"])?;
    let bit_generator = match given(seed) {
        None => new_mt19937(py)?,
        Some(seed) if seed.hasattr(intern!(py, "capsule"))? => seed.clone(),
        Some(seed) => {
            let bit_generator = new_mt19937(py)?;
            bitgens::reseed(&bit_generator, Some(seed))?;
            bit_generator
        }
    };
    initialize(slf, &bit_generator)
}

fn initialize<'py>(slf: &Obj<'py>, bit_generator: &Obj<'py>) -> PyResult<()> {
    state(slf).attach(
        bit_generator,
        "Invalid bit generator. The bit generator must be instantized.",
    )?;
    reset_gauss(slf)
}

fn reset_gauss(slf: &Obj<'_>) -> PyResult<()> {
    let state = state(slf);
    with_lock(&state.lock(slf.py()), || {
        state.set_gauss(0, 0.0);
        Ok(())
    })
}

fn is_mt19937(bit_generator: &Obj<'_>) -> PyResult<bool> {
    bit_generator.is_instance(&bitgens::MT19937.bind(bit_generator.py()))
}

fn seed<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([], [seed]) = args.parse_cython("seed", [], ["seed"])?;
    let bit_generator = state(slf).bit_generator(py);
    if !is_mt19937(&bit_generator)? {
        return Err(PyTypeError::new_err(
            "can only re-seed a MT19937 BitGenerator",
        ));
    }
    with_lock(&state(slf).lock(py), || {
        bitgens::reseed(&bit_generator, seed)?;
        reset_gauss(slf)
    })?;
    Ok(py.None().into_bound(py))
}

/// `self.get_state(legacy=False)`
fn new_style_state<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let kwargs = PyDict::new(slf.py());
    kwargs.set_item("legacy", false)?;
    slf.call_method("get_state", (), Some(&kwargs))
}

fn getstate<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.parse_cython("__getstate__", [], [])?;
    new_style_state(slf)
}

fn setstate<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([state], []) = args.parse_cython("__setstate__", ["state"], [])?;
    slf.call_method1("set_state", (state,))?;
    Ok(slf.py().None().into_bound(slf.py()))
}

fn reduce<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.parse_cython("__reduce__", [], [])?;
    let py = slf.py();
    let ctor = imported!(py, ".random._pickle", "__randomstate_ctor")?;
    let args = PyTuple::new(py, [state(slf).bit_generator(py)])?;
    Ok(PyTuple::new(py, [ctor.clone(), args.into_any(), new_style_state(slf)?])?.into_any())
}

fn get_state<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([], [legacy]) = args.parse_cython("get_state", [], ["legacy"])?;
    let state = state(slf);
    let bit_generator = state.bit_generator(py);
    let st = with_lock(&state.lock(py), || {
        let st = bit_generator.getattr(intern!(py, "state"))?;
        let (has_gauss, gauss) = state.gauss();
        st.set_item("has_gauss", has_gauss)?;
        st.set_item("gauss", gauss)?;
        Ok(st)
    })?;
    let mut legacy = legacy.map_or(Ok(true), |legacy| legacy.is_truthy())?;
    let name = st.get_item("bit_generator")?;
    if legacy && name.ne("MT19937")? {
        runtime_warning(
            py,
            "get_state and legacy can only be used with the MT19937 BitGenerator. To silence this \
             warning, set `legacy` to False.",
        )?;
        legacy = false;
    }
    if !legacy {
        return Ok(st);
    }
    if !is_mt19937(&bit_generator)? {
        return Err(PyValueError::new_err(
            "legacy can only be True when the underlying bitgenerator is an instance of MT19937.",
        ));
    }
    let inner = st.get_item("state")?;
    let values = [
        name,
        inner.get_item("key")?,
        inner.get_item("pos")?,
        st.get_item("has_gauss")?,
        st.get_item("gauss")?,
    ];
    Ok(PyTuple::new(py, values)?.into_any())
}

fn set_state<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([value], []) = args.parse_cython("set_state", ["state"], [])?;
    let st = if value.is_instance_of::<PyDict>() {
        if !value.contains("bit_generator")? || !value.contains("state")? {
            return Err(PyValueError::new_err("state dictionary is not valid."));
        }
        value.clone()
    } else {
        if !value.is_instance_of::<PyTuple>() && !value.is_instance_of::<PyList>() {
            return Err(PyTypeError::new_err("state must be a dict or a tuple."));
        }
        let name = value.get_item(0)?;
        if name.ne("MT19937")? {
            return Err(PyValueError::new_err(
                "set_state can only be used with legacy MT19937 state instances.",
            ));
        }
        let inner = PyDict::new(py);
        inner.set_item("key", value.get_item(1)?)?;
        inner.set_item("pos", value.get_item(2)?)?;
        let st = PyDict::new(py);
        st.set_item("bit_generator", name)?;
        st.set_item("state", inner)?;
        if value.len()? > 3 {
            st.set_item("has_gauss", value.get_item(3)?)?;
            st.set_item("gauss", value.get_item(4)?)?;
        }
        st.into_any()
    };
    let gauss: f64 = st.call_method1("get", ("gauss", 0.0))?.extract()?;
    let has_gauss: i32 = c_integer(&st.call_method1("get", ("has_gauss", 0))?, "int")?;
    let state = state(slf);
    with_lock(&state.lock(py), || {
        state.set_gauss(has_gauss, gauss);
        state.bit_generator(py).setattr(intern!(py, "state"), st)
    })?;
    Ok(py.None().into_bound(py))
}

fn random_sample<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([], [size]) = args.parse_cython("random_sample", [], ["size"])?;
    let uniform = random_standard_uniform_fill::<CBitGen>;
    fill(slf.py(), &Plain(state(slf)), size, None, uniform)
}

/// `getattr(self, name)(size=size)`
fn call_with_size<'py>(slf: &Obj<'py>, name: &str, size: &Obj<'py>) -> PyResult<Obj<'py>> {
    let kwargs = PyDict::new(slf.py());
    kwargs.set_item(intern!(slf.py(), "size"), size)?;
    slf.call_method(name, (), Some(&kwargs))
}

fn random<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([], [size]) = args.parse_cython("random", [], ["size"])?;
    let none = slf.py().None().into_bound(slf.py());
    call_with_size(slf, "random_sample", size.unwrap_or(&none))
}

/// Methods whose positional arguments are the shape of the result.
fn with_shape<'py>(
    slf: &Obj<'py>,
    args: &Args<'_, 'py>,
    name: &str,
    method: &str,
) -> PyResult<Obj<'py>> {
    if let Some((keyword, _)) = args.keywords().next() {
        return Err(PyTypeError::new_err(format!(
            "{name}() got an unexpected keyword argument '{}'",
            keyword.str()?
        )));
    }
    if args.is_empty() {
        slf.call_method0(method)
    } else {
        call_with_size(slf, method, args.positional_tuple()?.as_any())
    }
}

fn rand<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    with_shape(slf, args, "rand", "random_sample")
}

fn randn<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    with_shape(slf, args, "randn", "standard_normal")
}

fn randint<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([low], [high, size, dtype]) =
        args.parse_cython("randint", ["low"], ["high", "size", "dtype"])?;
    let zero = PyInt::new(py, 0).into_any();
    let (low, high) = match given(high) {
        Some(high) => (low, high),
        None => (&zero, low),
    };
    let int = py.get_type::<PyInt>().into_any();
    let dtype = dtype.unwrap_or(&int);
    let mut descr = if dtype.is(&int) {
        dtype_of::<i64>()
    } else {
        construct::from_object(dtype, false)?.dtype().clone()
    };
    if !descr.is_native() {
        deprecated(
            py,
            "Providing a dtype with a non-native byteorder is not supported. If you require \
             platform-independent byteorder, call byteswap when required.\nIn future version, \
             providing byteorder will raise a ValueError",
        )?;
        descr = descr.new_byteorder(ByteOrderChange::Swap);
    }
    let method = Method {
        use_masked: true,
        closed: false,
    };
    match integers(&Plain(state(slf)), &descr, low, high, size, method)? {
        Some(result) => as_python_type(result, size, Some(dtype)),
        None => Err(unsupported_dtype(py, &descr, "randint")),
    }
}

fn random_integers<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([low], [high, size]) = args.parse_cython("random_integers", ["low"], ["high", "size"])?;
    let one = PyInt::new(py, 1).into_any();
    let (low, high) = match given(high) {
        Some(high) => (low, high),
        None => (&one, low),
    };
    let message = format!(
        "This function is deprecated. Please call randint({}, {} + 1) instead",
        low.str()?,
        high.str()?
    );
    deprecated(py, &message)?;
    let end = py.get_type::<PyInt>().call1((high,))?.add(1)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("size", size)?;
    kwargs.set_item("dtype", "l")?;
    slf.call_method("randint", (low, end), Some(&kwargs))
}

fn choice<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([a], [size, replace, p]) = args.parse_cython("choice", ["a"], ["size", "replace", "p"])?;
    let args = Choice {
        a,
        size,
        replace,
        p,
        axis: None,
        shuffle: None,
    };
    sampling::choice(slf, args, true)
}

fn uniform<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    sampling::uniform(slf, args, true)
}

fn dirichlet<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    sampling::dirichlet(slf, args, true)
}

fn shuffle<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([x], []) = args.parse_cython("shuffle", ["x"], [])?;
    sampling::shuffle(slf, x, None, true)?;
    Ok(slf.py().None().into_bound(slf.py()))
}

fn permutation<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([x], []) = args.parse_cython("permutation", ["x"], [])?;
    sampling::permutation(slf, x, None, true)
}

distribution!(tomaxint(); Plain => |rng| random_positive_int(rng));
distribution!(beta(a: Positive, b: Positive); Paired => |rng| legacy_beta(rng, a, b));
distribution!(exponential(scale = 1.0: NonNegative); Paired => |rng| legacy_exponential(rng, scale));
distribution!(standard_exponential(); Paired => |rng| legacy_standard_exponential(rng));
distribution!(standard_normal(); Paired => |rng| legacy_gauss(rng));
distribution!(normal(loc = 0.0: None, scale = 1.0: NonNegative); Paired => |rng| legacy_normal(rng, loc, scale));
distribution!(standard_gamma(shape: NonNegative); Paired => |rng| legacy_standard_gamma(rng, shape));
distribution!(gamma(shape: NonNegative, scale = 1.0: NonNegative); Paired => |rng| legacy_gamma(rng, shape, scale));
distribution!(f(dfnum: Positive, dfden: Positive); Paired => |rng| legacy_f(rng, dfnum, dfden));
distribution!(noncentral_f(dfnum: Positive, dfden: Positive, nonc: NonNegative);
    Paired => |rng| legacy_noncentral_f(rng, dfnum, dfden, nonc));
distribution!(chisquare(df: Positive); Paired => |rng| legacy_chisquare(rng, df));
distribution!(noncentral_chisquare(df: Positive, nonc: NonNegative);
    Paired => |rng| legacy_noncentral_chisquare(rng, df, nonc));
distribution!(standard_cauchy(); Paired => |rng| legacy_standard_cauchy(rng));
distribution!(standard_t(df: Positive); Paired => |rng| legacy_standard_t(rng, df));
distribution!(vonmises(mu: None, kappa: NonNegative); Plain => |rng| legacy_vonmises(rng, mu, kappa));
distribution!(pareto(a: Positive); Paired => |rng| legacy_pareto(rng, a));
distribution!(weibull(a: NonNegative); Paired => |rng| legacy_weibull(rng, a));
distribution!(power(a: Positive); Paired => |rng| legacy_power(rng, a));
distribution!(laplace(loc = 0.0: None, scale = 1.0: NonNegative); Plain => |rng| random_laplace(rng, loc, scale));
distribution!(gumbel(loc = 0.0: None, scale = 1.0: NonNegative); Plain => |rng| random_gumbel(rng, loc, scale));
distribution!(logistic(loc = 0.0: None, scale = 1.0: NonNegative); Plain => |rng| random_logistic(rng, loc, scale));
distribution!(lognormal(mean = 0.0: None, sigma = 1.0: NonNegative); Paired => |rng| legacy_lognormal(rng, mean, sigma));
distribution!(rayleigh(scale = 1.0: NonNegative); Plain => |rng| legacy_rayleigh(rng, scale));
distribution!(wald(mean: Positive, scale: Positive); Paired => |rng| legacy_wald(rng, mean, scale));
distribution!(negative_binomial(n: Positive, p: Bounded01); Paired => |rng| legacy_negative_binomial(rng, n, p));
distribution!(poisson(lam = 1.0: LegacyPoisson); Plain => |rng| legacy_random_poisson(rng, lam));
distribution!(zipf(a: Gt1); Plain => |rng| legacy_random_zipf(rng, a));
distribution!(geometric(p: BoundedGt01); Plain => |rng| legacy_random_geometric(rng, p));
distribution!(logseries(p: BoundedLt01); Plain => |rng| legacy_logseries(rng, p));

fn binomial<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([n, p], [size]) = args.parse_cython("binomial", ["n", "p"], ["size"])?;
    let params = [
        Param::new(p, "p", Constraint::Bounded01),
        Param::int64(n, "n", Constraint::LegacyNonNegativeInboundsLong),
    ];
    let source = Cached(state(slf));
    draw(
        args.py(),
        &source,
        size,
        None,
        params,
        |(rng, cache), [p, n]| legacy_random_binomial(rng, p.f(), n.i(), cache),
    )
}

fn hypergeometric<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([ngood, nbad, nsample], [size]) =
        args.parse_cython("hypergeometric", ["ngood", "nbad", "nsample"], ["size"])?;
    let params = [
        Param::int64(ngood, "ngood", Constraint::LegacyNonNegativeInboundsLong),
        Param::int64(nbad, "nbad", Constraint::NonNegative),
        Param::int64(nsample, "nsample", Constraint::Gte1),
    ];
    if let Some([good, bad, sample]) = to_arrays(py, &params)? {
        let total = np(py)?.call_method1("add", (good, bad))?;
        if any_of("less", &total, &sample)? {
            check_legacy_hypergeometric_total([(0, 0, 1)]).or_raise()?;
        }
    } else {
        let [good, bad, sample] = &params;
        let params = (good.integer()?, bad.integer()?, sample.integer()?);
        check_legacy_hypergeometric_total([params]).or_raise()?;
    }
    let source = Plain(state(slf));
    draw(
        py,
        &source,
        size,
        None,
        params,
        |rng, [good, bad, sample]| legacy_random_hypergeometric(rng, good.i(), bad.i(), sample.i()),
    )
}

fn multivariate_normal<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([mean, cov], [size, check_valid, tol]) = args.parse_cython(
        "multivariate_normal",
        ["mean", "cov"],
        ["size", "check_valid", "tol"],
    )?;
    let np = np(py)?;
    let mean = np.call_method1("array", (mean,))?;
    let cov = np.call_method1("array", (cov,))?;
    let Multivariate {
        mean,
        cov,
        shape,
        x,
    } = prepare_multivariate_normal(slf, mean, cov, size)?;
    let (_, s, vh): (Obj<'py>, Obj<'py>, Obj<'py>) =
        imported!(py, ".linalg", "svd")?.call1((&cov,))?.extract()?;
    check_covariance(py, check_valid, || is_decomposition_of(&cov, &s, &vh, tol))?;
    let column = (PySlice::full(py), py.None());
    let factor = np.call_method1("sqrt", (s,))?.get_item(column)?.mul(vh)?;
    let x = np.call_method1("dot", (x, factor))?;
    // SAFETY: a plain C API call on live objects.
    let x = unsafe {
        Bound::from_owned_ptr_or_err(py, ffi::PyNumber_InPlaceAdd(x.as_ptr(), mean.as_ptr()))?
    };
    x.call_method1("reshape", (shape,))
}

fn multinomial<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([n, pvals], [size]) = args.parse_cython("multinomial", ["n", "pvals"], ["size"])?;
    let n: i64 = c_integer(n, "long")?;
    let wanted = Wanted::from(&dtype_of::<f64>());
    let flags = ArrayFlags::ALIGNED | ArrayFlags::C_CONTIGUOUS;
    let (parr, _) = from_any(pvals, &wanted, 0, 1, flags.into())?;
    if parr.ndim() == 0 {
        return Err(PyTypeError::new_err("pvals must be a 1-d sequence"));
    }
    let d = parr.size();
    // SAFETY: a contiguous and aligned array of `double`.
    let values = unsafe { elements::<f64>(&parr) };
    check_pvals(pvals, values, d, true)?;
    let shape = shape_with(size, d as isize)?;
    let result = PyArray::zeros(py, &shape, &dtype_of::<i64>(), Order::C)?;
    Constraint::NonNegative.check("n", n as f64).or_raise()?;
    if result.size() != 0 {
        // SAFETY: a new contiguous array of this type that nobody else has.
        let counts =
            unsafe { std::slice::from_raw_parts_mut(result.data().cast::<i64>(), result.size()) };
        session(py, &Cached(state(slf)), true, |(rng, cache)| {
            for counts in counts.chunks_exact_mut(d) {
                legacy_random_multinomial(rng, n, counts, values, cache);
            }
        })?;
    }
    Ok(result.into_any())
}

/// The global instance, `_rand`.
fn global(py: Python<'_>) -> PyResult<Obj<'_>> {
    native(py, "mtrand")?.getattr("_rand")
}

fn global_seed<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([], [seed]) = args.parse_cython("seed", [], ["seed"])?;
    let none = py.None().into_bound(py);
    let seed = seed.unwrap_or(&none);
    let rand = global(py)?;
    let bit_generator = rand.getattr("_bit_generator")?;
    if is_mt19937(&bit_generator)? {
        return rand.call_method1("seed", (seed,));
    }
    let state = bit_generator.get_type().call1((seed,))?.getattr("state")?;
    rand.call_method1("set_state", (state,))?;
    Ok(none)
}

fn global_bit_generator<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none("get_bit_generator")?;
    global(py)?.getattr("_bit_generator")
}

fn set_global_bit_generator<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([bitgen], []) = args.parse_cython("set_bit_generator", ["bitgen"], [])?;
    let rand = global(py)?;
    if !rand.is_instance(&RANDOM_STATE.bind(py))? {
        return Err(PyTypeError::new_err(format!(
            "Cannot convert {} to {}",
            rand.get_type().name()?,
            full_name!(".random.mtrand.RandomState")
        )));
    }
    initialize(&rand, bitgen)?;
    Ok(py.None().into_bound(py))
}

fn sample<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let kwargs = args.keyword_dict()?;
    global(py)?.call_method("random_sample", args.positional_tuple()?, kwargs.as_ref())
}

pub fn init(py: Python<'_>) -> PyResult<()> {
    let attributes = class_attributes(py)?;
    // SAFETY: runs once; the slots match the layout.
    unsafe {
        RANDOM_STATE.ready(
            py,
            qualified!(".random.mtrand.RandomState"),
            size_of::<Instance<State>>(),
            |t| {
                Instance::<State>::collect(t);
                t.tp_flags |= ffi::Py_TPFLAGS_BASETYPE;
                t.tp_doc = class_doc(docs::RANDOM_STATE);
                t.tp_dict = attributes.into_ptr();
                t.tp_new = Some(slot!(new state::new));
                t.tp_init = Some(slot!(init PyAny, init_random_state));
                t.tp_repr = Some(slot!(unary PyAny, state::repr));
                t.tp_str = Some(slot!(unary PyAny, state::str));
                let methods = methods!(PyAny {
                    "__getstate__" => getstate,
                    "__setstate__" => setstate,
                    "__reduce__" => reduce,
                    "seed" => seed,
                    "get_state" => get_state,
                    "set_state" => set_state,
                    "random_sample" => random_sample,
                    "random" => random,
                    "beta" => beta,
                    "exponential" => exponential,
                    "standard_exponential" => standard_exponential,
                    "tomaxint" => tomaxint,
                    "randint" => randint,
                    "bytes" => sampling::bytes,
                    "choice" => choice,
                    "uniform" => uniform,
                    "rand" => rand,
                    "randn" => randn,
                    "random_integers" => random_integers,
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
                    "dirichlet" => dirichlet,
                    "shuffle" => shuffle,
                    "permutation" => permutation,
                });
                t.tp_methods = document(methods, docs::RANDOM_STATE);
                let attributes = getset!(PyAny {
                    "_bit_generator" => state::get_bit_generator, set state::set_bit_generator;
                });
                t.tp_getset = document_attributes(attributes, docs::RANDOM_STATE);
            },
        )
    }
}

/// The functions of the module. All but those with an entry in `functions!`
/// are methods of the global instance.
const FUNCTIONS: [&str; 52] = [
    "beta",
    "binomial",
    "bytes",
    "chisquare",
    "choice",
    "dirichlet",
    "exponential",
    "f",
    "gamma",
    "geometric",
    "get_bit_generator",
    "get_state",
    "gumbel",
    "hypergeometric",
    "laplace",
    "logistic",
    "lognormal",
    "logseries",
    "multinomial",
    "multivariate_normal",
    "negative_binomial",
    "noncentral_chisquare",
    "noncentral_f",
    "normal",
    "pareto",
    "permutation",
    "poisson",
    "power",
    "rand",
    "randint",
    "randn",
    "random",
    "random_integers",
    "random_sample",
    "ranf",
    "rayleigh",
    "sample",
    "seed",
    "set_bit_generator",
    "set_state",
    "shuffle",
    "standard_cauchy",
    "standard_exponential",
    "standard_gamma",
    "standard_normal",
    "standard_t",
    "triangular",
    "uniform",
    "vonmises",
    "wald",
    "weibull",
    "zipf",
];

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, full_name!(".random.mtrand"))?;
    for name in ["operator", "warnings"] {
        m.setattr(name, py.import(name)?)?;
    }
    m.setattr(
        "Sequence",
        imported_from!(py, "collections.abc", "Sequence")?,
    )?;
    m.setattr("np", np(py)?)?;
    m.setattr("_MT19937", bitgens::MT19937.bind(py))?;
    m.setattr("RandomState", RANDOM_STATE.bind(py))?;
    let rand = RANDOM_STATE.bind(py).call0()?;
    m.setattr("_rand", &rand)?;
    functions!(&m => {
        "seed" => global_seed,
        "get_bit_generator" => global_bit_generator,
        "set_bit_generator" => set_global_bit_generator,
        "sample" => sample,
        "ranf" => sample,
    })?;
    let public = [
        "seed",
        "get_bit_generator",
        "set_bit_generator",
        "sample",
        "ranf",
    ];
    finish_functions(&m, docs::MTRAND_MODULE, &public)?;
    let exports = PyList::new(py, ["RandomState"])?;
    for name in FUNCTIONS {
        if let Some(method) = RANDOM_STATE.bind(py).getattr_opt(name)? {
            set_module(&method)?;
        }
        if !m.hasattr(name)? {
            m.setattr(name, rand.getattr(name)?)?;
        }
        exports.append(name)?;
    }
    m.setattr("__all__", exports)?;
    Ok(m)
}

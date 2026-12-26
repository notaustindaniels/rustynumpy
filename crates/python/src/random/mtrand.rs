//! `RandomState` and the functions that belong to its global instance (`random/mtrand.pyx`).

use std::cell::Cell;
use std::ffi::c_int;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyInt, PyList, PySlice, PyString, PyTuple};
use rustynumpy_core::Result as CoreResult;
use rustynumpy_core::dtype::DType;
use rustynumpy_core::warnings::Category;
use rustynumpy_random::common::{
    self as shared, ChoiceMessages, Constraint as C, Drawn, Number, POISSON_LAM_MAX, Param, Range,
    distributions, draws, fills, unsupported,
};
use rustynumpy_random::dist::legacy::{self, SavedGauss};
use rustynumpy_random::dist::{self, Binomial};

use super::arrays::{product, product_is_zero};
use super::common::{Arguments, Draws, finish, given, optional, saturate, size_arg, value_error};
use super::convert::{double, formatted, int};
use super::cyfunction::{Call, Function, Parameters, Scope};
use super::docs;
use super::engines::MT19937;
use super::generator::{as_python, bytes, limits};
use super::multivariate::{self, Normal};
use super::shuffling::{self, Kind};
use super::source::{Bits, Source, with_lock};
use crate::runtime::imports::Import;
use crate::runtime::types::{Visit, data, new_instance};
use crate::runtime::{
    Args, Object, OrRaise, Payload, Property, StaticType, TypeBuilder, slot, warnings,
};
use crate::{array, dtype};

const FILE: &str = "numpy/random/mtrand.pyx";

/// An instance of `RandomState`.
pub struct RandomState {
    source: Source,
    /// Whether `gauss` is the next normal variate, as the integer that `get_state` shows.
    has_gauss: Cell<c_int>,
    gauss: Cell<f64>,
    /// What the last draw from a binomial distribution calculated. It is away during a draw.
    binomial: Cell<Option<Box<Binomial>>>,
}

// SAFETY: the type is made with `instances_of`.
unsafe impl Payload for RandomState {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &RANDOM_STATE;
    const GC: bool = true;

    fn traverse(&self, visit: &mut Visit) {
        self.source.traverse(visit);
    }
    fn clear(&self) {
        self.source.clear();
    }
}

/// `numpy.random.mtrand.RandomState`
pub static RANDOM_STATE: StaticType = StaticType::new(|py| {
    // Methods that are functions of `numpy.random` too say that they come from there.
    static PUBLIC: Scope = Scope { module: "numpy.random", ..SCOPE };
    static PARAMETERS: Parameters = Parameters::new("seed=None");
    let properties = [Property::new(
        c"_bit_generator",
        |slf| Ok(this(slf).source.bit_generator.or_none(slf.py())),
        |slf, value| {
            this(slf).source.bit_generator.set(slf.py(), value.cloned());
            Ok(())
        },
    )];
    let builder = TypeBuilder::new(c"numpy.random.mtrand.RandomState")
        .instances_of::<RandomState>()
        .subclassable()
        .doc(docs::MTRAND.text("RandomState"))
        .slots(&[
            slot::tp_new(|class, _, _| {
                let empty = RandomState {
                    source: Source::empty(),
                    has_gauss: Cell::new(0),
                    gauss: Cell::new(0.0),
                    binomial: Cell::new(None),
                };
                new_instance(class.py(), Some(class), empty)
            }),
            slot::tp_init(|slf, args, kwargs| {
                PARAMETERS.init(args, kwargs, |call| this(slf).init(call))
            }),
            slot::tp_repr(|slf| {
                let shown = format!("{} at 0x{:X}", slf.str()?, slf.as_ptr() as usize);
                Ok(PyString::new(slf.py(), &shown).into_any())
            }),
            slot::tp_str(|slf| {
                let bit_generator = this(slf).source.bit_generator.or_none(slf.py());
                let (class, kind) = (slf.get_type().name()?, bit_generator.get_type().name()?);
                Ok(PyString::new(slf.py(), &format!("{class}({kind})")).into_any())
            }),
        ])
        .properties(&properties)
        .attribute("_poisson_lam_max", POISSON_LAM_MAX.into_pyobject(py)?.into_any());
    let builder = SCOPE.methods(builder, py, &OWN_METHODS)?;
    PUBLIC.methods(builder, py, &METHODS)?.build(py)
});

static SCOPE: Scope = Scope {
    class: Some("RandomState"),
    owner: Some(&RANDOM_STATE),
    module: "numpy.random.mtrand",
    file: FILE,
    docs: &docs::MTRAND,
};

fn this<'a>(slf: &'a Object<'_>) -> &'a RandomState {
    match data(slf) {
        Some(this) => this,
        None => unreachable!("the type of `self` is checked"),
    }
}

static CONSTRUCTOR: Import = Import::new("numpy.random._pickle", "__randomstate_ctor");

impl RandomState {
    fn init<'py>(&self, call: &Call<'_, 'py>) -> PyResult<()> {
        let py = call.py();
        let bit_generator = match call.given(0) {
            Some(seed) if seed.hasattr(intern!(py, "capsule"))? => seed.clone(),
            Some(seed) => {
                let made = MT19937.get(py)?.call0()?;
                made.call_method1(intern!(py, "_legacy_seeding"), (seed,))?;
                made
            }
            None => MT19937.get(py)?.call0()?,
        };
        self.attach(&bit_generator)
    }

    /// `_initialize_bit_generator`
    fn attach(&self, bit_generator: &Object<'_>) -> PyResult<()> {
        let invalid = "Invalid bit generator. The bit generator must be instantized.";
        self.source.attach(bit_generator, invalid)?;
        with_lock(&self.source.lock(bit_generator.py()), || {
            self.reset_gauss();
            Ok(())
        })
    }

    fn reset_gauss(&self) {
        self.has_gauss.set(0);
        self.gauss.set(0.0);
    }

    fn bit_generator<'py>(&self, py: Python<'py>) -> Object<'py> {
        self.source.bit_generator.or_none(py)
    }

    /// Run `body`, a single draw, with the normal variate that is left over from the last pair.
    /// Python code between two draws can use the generator itself.
    fn with_gauss<R>(&self, body: impl FnOnce(&mut SavedGauss) -> R) -> R {
        let before = SavedGauss { has_gauss: self.has_gauss.get() != 0, gauss: self.gauss.get() };
        let mut saved = before;
        let result = body(&mut saved);
        self.gauss.set(saved.gauss);
        if saved.has_gauss != before.has_gauss {
            self.has_gauss.set(saved.has_gauss.into());
        }
        result
    }

    /// Run `body` with what is remembered for the binomial distribution.
    fn with_binomial<R>(&self, body: impl FnOnce(&mut Binomial) -> R) -> R {
        let mut cache = self.binomial.take().unwrap_or_default();
        let result = body(&mut cache);
        self.binomial.set(Some(cache));
        result
    }

    /// `get_state(legacy)`
    fn state<'py>(&self, py: Python<'py>, legacy: bool) -> Made<'py> {
        let state = with_lock(&self.source.lock(py), || {
            let state = self.bit_generator(py).getattr(intern!(py, "state"))?;
            state.set_item(intern!(py, "has_gauss"), self.has_gauss.get())?;
            state.set_item(intern!(py, "gauss"), self.gauss.get())?;
            Ok(state)
        })?;
        if !legacy {
            return Ok(state);
        }
        let name = state.get_item("bit_generator")?;
        if name.ne("MT19937")? {
            warnings::warn(
                py,
                Category::Runtime,
                "get_state and legacy can only be used with the MT19937 BitGenerator. To silence \
                 this warning, set `legacy` to False.",
            )?;
            return Ok(state);
        }
        if !MT19937.is_instance(&self.bit_generator(py)) {
            return Err(PyValueError::new_err(
                "legacy can only be True when the underlying bitgenerator is an instance of \
                 MT19937.",
            ));
        }
        let inner = state.get_item("state")?;
        let items = [
            name,
            inner.get_item("key")?,
            inner.get_item("pos")?,
            state.get_item("has_gauss")?,
            state.get_item("gauss")?,
        ];
        Ok(PyTuple::new(py, items)?.into_any())
    }

    fn set_state<'py>(&self, given: &Object<'py>) -> PyResult<()> {
        let py = given.py();
        let state = if let Ok(state) = given.cast::<PyDict>() {
            if !state.contains("bit_generator")? || !state.contains("state")? {
                return Err(PyValueError::new_err("state dictionary is not valid."));
            }
            state.clone()
        } else {
            if !given.is_instance_of::<PyTuple>() && !given.is_instance_of::<PyList>() {
                return Err(PyTypeError::new_err("state must be a dict or a tuple."));
            }
            let name = given.get_item(0)?;
            if name.ne("MT19937")? {
                return Err(PyValueError::new_err(
                    "set_state can only be used with legacy MT19937 state instances.",
                ));
            }
            let inner = PyDict::new(py);
            inner.set_item("key", given.get_item(1)?)?;
            inner.set_item("pos", given.get_item(2)?)?;
            let state = PyDict::new(py);
            state.set_item("bit_generator", name)?;
            state.set_item("state", inner)?;
            if given.len()? > 3 {
                state.set_item("has_gauss", given.get_item(3)?)?;
                state.set_item("gauss", given.get_item(4)?)?;
            }
            state
        };
        let gauss = state.get_item("gauss")?.map_or(Ok(0.0), |gauss| double(&gauss))?;
        let has_gauss = state.get_item("has_gauss")?.map_or(Ok(0), |has_gauss| int(&has_gauss))?;
        with_lock(&self.source.lock(py), || {
            self.gauss.set(gauss);
            self.has_gauss.set(has_gauss);
            self.bit_generator(py).setattr(intern!(py, "state"), state)
        })
    }
}

type Made<'py> = PyResult<Object<'py>>;

/// One or more `float64` variates with `N` parameters.
fn floats<'py, const N: usize>(
    slf: &Object<'py>,
    params: [Param<'_>; N],
    size: Option<&Object<'py>>,
    draw: impl FnMut(&mut Bits, [Number; N]) -> f64,
) -> Made<'py> {
    let stream = Draws { source: &this(slf).source, py: slf.py() };
    finish(slf.py(), draws(&stream, params, size_arg(size), None, draw), None)
}

/// The same for distributions that use normal variates.
fn gauss_floats<'py, const N: usize>(
    slf: &Object<'py>,
    params: [Param<'_>; N],
    size: Option<&Object<'py>>,
    mut draw: impl FnMut(&mut Bits, &mut SavedGauss, [Number; N]) -> f64,
) -> Made<'py> {
    let this = this(slf);
    floats(slf, params, size, |bits, numbers| this.with_gauss(|saved| draw(bits, saved, numbers)))
}

/// One or more `int64` variates. In C they are cast to `long`, the same type here.
fn ints<'py, const N: usize>(
    slf: &Object<'py>,
    params: [Param<'_>; N],
    size: Option<&Object<'py>>,
    draw: impl FnMut(&mut Bits, [Number; N]) -> i64,
) -> Made<'py> {
    let stream = Draws { source: &this(slf).source, py: slf.py() };
    finish(slf.py(), draws(&stream, params, size_arg(size), None, draw), None)
}

/// Variates from a function of the random crate.
fn variates<'py>(
    slf: &Object<'py>,
    call: &Call<'_, 'py>,
    draw: impl FnOnce(&Draws<'_, 'py>, Arguments<'_, '_, 'py>) -> CoreResult<Drawn>,
) -> Made<'py> {
    let draws = Draws { source: &this(slf).source, py: call.py() };
    finish(call.py(), draw(&draws, Arguments(call)), None)
}

fn none(py: Python<'_>) -> Object<'_> {
    py.None().into_bound(py)
}

/// `slf.name(size=args)` if there are arguments, else `slf.name()`.
fn with_size<'py>(slf: &Object<'py>, call: &Call<'_, 'py>, name: &str) -> Made<'py> {
    let py = call.py();
    if call.positional.is_empty() {
        return slf.call_method0(name);
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item(intern!(py, "size"), PyTuple::new(py, call.positional)?)?;
    slf.call_method(name, (), Some(&kwargs))
}

/// The methods that are no functions of `numpy.random`.
#[rustfmt::skip]
static OWN_METHODS: [Function; 4] = [
    Function::new("__getstate__", "", |slf, call| {
        get_state(slf, call.py())
    }),
    Function::new("__setstate__", "state", |slf, call| {
        slf.call_method1(intern!(call.py(), "set_state"), (call.required(0),))?;
        Ok(none(call.py()))
    }),
    Function::new("__reduce__", "", |slf, call| {
        let py = call.py();
        let arguments = (this(slf).bit_generator(py),);
        // The state has more than that of the bit generator.
        let made = (CONSTRUCTOR.get(py)?, arguments, get_state(slf, py)?).into_pyobject(py)?;
        Ok(made.into_any())
    }),
    Function::new("tomaxint", "size=None", |slf, call| {
        ints(slf, [], call.given(0), |bits, []| dist::positive_i64(bits))
    }),
];

/// `slf.get_state(legacy=False)`
fn get_state<'py>(slf: &Object<'py>, py: Python<'py>) -> Made<'py> {
    let kwargs = PyDict::new(py);
    kwargs.set_item(intern!(py, "legacy"), false)?;
    slf.call_method(intern!(py, "get_state"), (), Some(&kwargs))
}

#[rustfmt::skip]
static METHODS: [Function; 48] = [
    Function::new("seed", "seed=None", |slf, call| {
        let (py, this) = (call.py(), this(slf));
        let bit_generator = this.bit_generator(py);
        if !MT19937.is_instance(&bit_generator) {
            return Err(PyTypeError::new_err("can only re-seed a MT19937 BitGenerator"));
        }
        with_lock(&this.source.lock(py), || {
            let seed = call.get(0).cloned().unwrap_or_else(|| none(py));
            bit_generator.call_method1(intern!(py, "_legacy_seeding"), (seed,))?;
            this.reset_gauss();
            Ok(none(py))
        })
    }),
    Function::new("get_state", "legacy=True", |slf, call| {
        this(slf).state(call.py(), call.truth(0, true)?)
    }),
    Function::new("set_state", "state", |slf, call| {
        this(slf).set_state(call.required(0))?;
        Ok(none(call.py()))
    }),
    Function::new("random_sample", "size=None", |slf, call| {
        variates(slf, call, |draws, args| shared::fill(draws, args.size(0), None, fills::Uniform))
    }),
    Function::new("random", "size=None", |slf, call| {
        let kwargs = PyDict::new(call.py());
        kwargs.set_item(intern!(call.py(), "size"), call.given(0))?;
        slf.call_method(intern!(call.py(), "random_sample"), (), Some(&kwargs))
    }),
    Function::new("standard_exponential", "size=None", |slf, call| {
        floats(slf, [], call.given(0), |bits, []| legacy::standard_exponential(bits))
    }),
    Function::new("randint", "low, high=None, size=None, dtype=int", randint),
    Function::new("bytes", "length", |slf, call| bytes(slf, call, "randint")),
    Function::new("choice", "a, size=None, replace=True, p=None", choice),
    Function::new("uniform", "low=0.0, high=1.0, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            shared::uniform(draws, [args.optional(0), args.optional(1)], args.size(2), false)
        })
    }),
    Function::new("rand", "*args", |slf, call| with_size(slf, call, "random_sample")),
    Function::new("randn", "*args", |slf, call| with_size(slf, call, "standard_normal")),
    Function::new("random_integers", "low, high=None, size=None", random_integers),
    Function::new("standard_normal", "size=None", |slf, call| {
        gauss_floats(slf, [], call.given(0), |bits, saved, []| legacy::gauss(bits, saved))
    }),
    Function::new("standard_gamma", "shape, size=None", |slf, call| {
        let params = [Param::new(given(call.required(0)), "shape", C::NonNegative)];
        gauss_floats(slf, params, call.given(1), |bits, saved, [shape]| {
            legacy::standard_gamma(bits, saved, shape.f())
        })
    }),
    Function::new("triangular", "left, mode, right, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            shared::triangular(draws, [0, 1, 2].map(|i| args.required(i)), args.size(3))
        })
    }),
    Function::new("binomial", "n, p, size=None", |slf, call| {
        let params = [
            Param::new(given(call.required(1)), "p", C::Bounded01),
            Param::new(given(call.required(0)), "n", C::NonNegativeLong).integer(),
        ];
        this(slf).with_binomial(|cache| {
            ints(slf, params, call.given(2), |bits, [p, n]| {
                legacy::binomial(bits, p.f(), n.i(), cache)
            })
        })
    }),
    Function::new("negative_binomial", "n, p, size=None", |slf, call| {
        let params = [
            Param::new(given(call.required(0)), "n", C::Positive),
            Param::new(given(call.required(1)), "p", C::Bounded01),
        ];
        let this = this(slf);
        ints(slf, params, call.given(2), |bits, [n, p]| {
            this.with_gauss(|saved| legacy::negative_binomial(bits, saved, n.f(), p.f()))
        })
    }),
    Function::new("hypergeometric", "ngood, nbad, nsample, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            shared::hypergeometric(
                draws,
                [0, 1, 2].map(|i| args.required(i)),
                args.size(3),
                None,
                [C::NonNegativeLong, C::NonNegative, C::Gte1],
                legacy::hypergeometric,
            )
        })
    }),
    Function::new(
        "multivariate_normal",
        "mean, cov, size=None, check_valid='warn', tol=1e-08",
        |slf, call| {
            let arguments = Normal {
                mean: call.required(0),
                cov: call.required(1),
                size: call.given(2),
                check_valid: call.get(3),
                tol: call.get(4),
                method: None,
            };
            arguments.draw(slf, Kind::RandomState)
        },
    ),
    Function::new("multinomial", "n, pvals, size=None", |slf, call| {
        let this = this(slf);
        let (n, pvals, size) = (call.required(0), call.required(1), call.given(2));
        this.with_binomial(|cache| {
            multivariate::legacy_multinomial(&this.source, n, pvals, size, cache)
        })
    }),
    Function::new("dirichlet", "alpha, size=None", |slf, call| {
        let this = this(slf);
        let (alpha, size) = (call.required(0), call.given(1));
        multivariate::legacy_dirichlet(&this.source, alpha, size, |bits, alpha| {
            this.with_gauss(|saved| legacy::standard_gamma(bits, saved, alpha))
        })
    }),
    Function::new("shuffle", "x", |slf, call| {
        shuffling::shuffle(&this(slf).source, Kind::RandomState, call.required(0), None)?;
        Ok(none(call.py()))
    }),
    Function::new("permutation", "x", |slf, call| {
        shuffling::permutation(slf, Kind::RandomState, call.required(0), None)
    }),
    Function::new("beta", "a, b, size=None", |slf, call| {
        let params = [
            Param::new(given(call.required(0)), "a", C::Positive),
            Param::new(given(call.required(1)), "b", C::Positive),
        ];
        gauss_floats(slf, params, call.given(2), |bits, saved, [a, b]| legacy::beta(bits, saved, a.f(), b.f()))
    }),
    Function::new("exponential", "scale=1.0, size=None", |slf, call| {
        let params = [Param::or(optional(call.get(0)), 1.0, "scale", C::NonNegative)];
        floats(slf, params, call.given(1), |bits, [scale]| legacy::exponential(bits, scale.f()))
    }),
    Function::new("normal", "loc=0.0, scale=1.0, size=None", |slf, call| {
        let params = [
            Param::or(optional(call.get(0)), 0.0, "", C::None),
            Param::or(optional(call.get(1)), 1.0, "scale", C::NonNegative),
        ];
        gauss_floats(slf, params, call.given(2), |bits, saved, [loc, scale]| {
            legacy::normal(bits, saved, loc.f(), scale.f())
        })
    }),
    Function::new("gamma", "shape, scale=1.0, size=None", |slf, call| {
        let params = [
            Param::new(given(call.required(0)), "shape", C::NonNegative),
            Param::or(optional(call.get(1)), 1.0, "scale", C::NonNegative),
        ];
        gauss_floats(slf, params, call.given(2), |bits, saved, [shape, scale]| {
            legacy::gamma(bits, saved, shape.f(), scale.f())
        })
    }),
    Function::new("f", "dfnum, dfden, size=None", |slf, call| {
        let params = [
            Param::new(given(call.required(0)), "dfnum", C::Positive),
            Param::new(given(call.required(1)), "dfden", C::Positive),
        ];
        gauss_floats(slf, params, call.given(2), |bits, saved, [num, den]| legacy::f(bits, saved, num.f(), den.f()))
    }),
    Function::new("noncentral_f", "dfnum, dfden, nonc, size=None", |slf, call| {
        let params = [
            Param::new(given(call.required(0)), "dfnum", C::Positive),
            Param::new(given(call.required(1)), "dfden", C::Positive),
            Param::new(given(call.required(2)), "nonc", C::NonNegative),
        ];
        gauss_floats(slf, params, call.given(3), |bits, saved, [num, den, nonc]| {
            legacy::noncentral_f(bits, saved, num.f(), den.f(), nonc.f())
        })
    }),
    Function::new("chisquare", "df, size=None", |slf, call| {
        let params = [Param::new(given(call.required(0)), "df", C::Positive)];
        gauss_floats(slf, params, call.given(1), |bits, saved, [df]| legacy::chisquare(bits, saved, df.f()))
    }),
    Function::new("noncentral_chisquare", "df, nonc, size=None", |slf, call| {
        let params = [
            Param::new(given(call.required(0)), "df", C::Positive),
            Param::new(given(call.required(1)), "nonc", C::NonNegative),
        ];
        gauss_floats(slf, params, call.given(2), |bits, saved, [df, nonc]| {
            legacy::noncentral_chisquare(bits, saved, df.f(), nonc.f())
        })
    }),
    Function::new("standard_cauchy", "size=None", |slf, call| {
        gauss_floats(slf, [], call.given(0), |bits, saved, []| legacy::standard_cauchy(bits, saved))
    }),
    Function::new("standard_t", "df, size=None", |slf, call| {
        let params = [Param::new(given(call.required(0)), "df", C::Positive)];
        gauss_floats(slf, params, call.given(1), |bits, saved, [df]| legacy::standard_t(bits, saved, df.f()))
    }),
    Function::new("vonmises", "mu, kappa, size=None", |slf, call| {
        let params = [
            Param::new(given(call.required(0)), "mu", C::None),
            Param::new(given(call.required(1)), "kappa", C::NonNegative),
        ];
        floats(slf, params, call.given(2), |bits, [mu, kappa]| {
            legacy::vonmises(bits, mu.f(), kappa.f())
        })
    }),
    Function::new("pareto", "a, size=None", |slf, call| {
        let params = [Param::new(given(call.required(0)), "a", C::Positive)];
        floats(slf, params, call.given(1), |bits, [a]| legacy::pareto(bits, a.f()))
    }),
    Function::new("weibull", "a, size=None", |slf, call| {
        let params = [Param::new(given(call.required(0)), "a", C::NonNegative)];
        floats(slf, params, call.given(1), |bits, [a]| legacy::weibull(bits, a.f()))
    }),
    Function::new("power", "a, size=None", |slf, call| {
        let params = [Param::new(given(call.required(0)), "a", C::Positive)];
        floats(slf, params, call.given(1), |bits, [a]| legacy::power(bits, a.f()))
    }),
    Function::new("laplace", "loc=0.0, scale=1.0, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::laplace(draws, args.optional(0), args.optional(1), args.size(2))
        })
    }),
    Function::new("gumbel", "loc=0.0, scale=1.0, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::gumbel(draws, args.optional(0), args.optional(1), args.size(2))
        })
    }),
    Function::new("logistic", "loc=0.0, scale=1.0, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::logistic(draws, args.optional(0), args.optional(1), args.size(2))
        })
    }),
    Function::new("lognormal", "mean=0.0, sigma=1.0, size=None", |slf, call| {
        let params = [
            Param::or(optional(call.get(0)), 0.0, "mean", C::None),
            Param::or(optional(call.get(1)), 1.0, "sigma", C::NonNegative),
        ];
        gauss_floats(slf, params, call.given(2), |bits, saved, [mean, sigma]| {
            legacy::lognormal(bits, saved, mean.f(), sigma.f())
        })
    }),
    Function::new("rayleigh", "scale=1.0, size=None", |slf, call| {
        let params = [Param::or(optional(call.get(0)), 1.0, "scale", C::NonNegative)];
        floats(slf, params, call.given(1), |bits, [scale]| legacy::rayleigh(bits, scale.f()))
    }),
    Function::new("wald", "mean, scale, size=None", |slf, call| {
        let params = [
            Param::new(given(call.required(0)), "mean", C::Positive),
            Param::new(given(call.required(1)), "scale", C::Positive),
        ];
        gauss_floats(slf, params, call.given(2), |bits, saved, [mean, scale]| {
            legacy::wald(bits, saved, mean.f(), scale.f())
        })
    }),
    Function::new("poisson", "lam=1.0, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::poisson(draws, args.optional(0), args.size(1))
        })
    }),
    Function::new("zipf", "a, size=None", |slf, call| {
        let params = [Param::new(given(call.required(0)), "a", C::Gt1)];
        ints(slf, params, call.given(1), |bits, [a]| legacy::zipf(bits, a.f()))
    }),
    Function::new("geometric", "p, size=None", |slf, call| {
        let params = [Param::new(given(call.required(0)), "p", C::BoundedGt01)];
        ints(slf, params, call.given(1), |bits, [p]| legacy::geometric(bits, p.f()))
    }),
    Function::new("logseries", "p, size=None", |slf, call| {
        let params = [Param::new(given(call.required(0)), "p", C::BoundedLt01)];
        ints(slf, params, call.given(1), |bits, [p]| legacy::logseries(bits, p.f()))
    }),
];

fn randint<'a, 'py>(slf: &'a Object<'py>, call: &Call<'a, 'py>) -> Made<'py> {
    let py = call.py();
    let zero = PyInt::new(py, 0).into_any();
    let (low, high) = limits(call, &zero);
    let int = py.get_type::<PyInt>();
    let mut dtype = match call.get(3) {
        Some(given) if !given.is(&int) => dtype::from_object(given)?,
        _ => DType::I64,
    };
    if !dtype.is_native() {
        warnings::warn(
            py,
            Category::Deprecation,
            "Providing a dtype with a non-native byteorder is not supported. If you require \
             platform-independent byteorder, call byteswap when required.\nIn future version, \
             providing byteorder will raise a ValueError",
        )?;
        dtype = dtype.newbyteorder("S").or_raise()?;
    }
    let (low, high, size) = (given(low), given(high), size_arg(call.given(2)));
    let range = Range { low, high, size, masked: true, closed: false };
    match range.draw(&Draws { source: &this(slf).source, py }, &dtype).or_raise()? {
        Some(drawn) => {
            let dtype = call.get(3).unwrap_or(int.as_any());
            as_python(finish(py, Ok(drawn), None)?, call.given(2), Some(dtype))
        }
        None => Err(unsupported(&dtype, "randint")).or_raise(),
    }
}

fn random_integers<'a, 'py>(slf: &'a Object<'py>, call: &Call<'a, 'py>) -> Made<'py> {
    let py = call.py();
    let one = PyInt::new(py, 1).into_any();
    let low = call.required(0);
    let (low, high, text) = match call.given(1) {
        None => (&one, low, format!("1, {}", formatted(low)?)),
        Some(high) => (low, high, format!("{}, {}", formatted(low)?, formatted(high)?)),
    };
    let message = format!("This function is deprecated. Please call randint({text} + 1) instead");
    warnings::warn(py, Category::Deprecation, &message)?;
    let high = py.get_type::<PyInt>().call1((high,))?.add(1)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item(intern!(py, "size"), call.given(2))?;
    kwargs.set_item(intern!(py, "dtype"), "l")?;
    slf.call_method(intern!(py, "randint"), (low, high), Some(&kwargs))
}

const MESSAGES: ChoiceMessages = ChoiceMessages {
    dimensions: "'p' must be 1-dimensional",
    size: "'a' and 'p' must have same size",
    nan: "probabilities contain NaN",
    negative: "probabilities are not non-negative",
    sum: "probabilities do not sum to 1",
};

fn choice<'a, 'py>(slf: &'a Object<'py>, call: &Call<'a, 'py>) -> Made<'py> {
    let py = call.py();
    let size = call.given(1);
    let error = value_error;
    // `np.prod(size) != 0`
    let wanted = || size.map_or(Ok(true), |size| product_is_zero(size).map(|zero| !zero));

    let (a, number) = shuffling::population(call.required(0)).map_err(|cause| {
        if !cause.is_instance_of::<PyTypeError>(py) {
            return cause;
        }
        let error = PyValueError::new_err("a must be 1-dimensional or an integer");
        error.set_context(py, Some(cause));
        error
    })?;
    let population = match number {
        Some(number) => {
            if number.le(0)? && wanted()? {
                return error("a must be greater than 0 unless no samples are taken");
            }
            number
        }
        None if a.ndim() != 1 => return error("a must be 1-dimensional"),
        None => {
            if a.size() == 0 && wanted()? {
                return error("'a' cannot be empty unless no samples are taken");
            }
            a.size().into_pyobject(py)?.into_any()
        }
    };
    let n = saturate(&population)?;
    let p = call.given(3).map(|p| shuffling::probabilities(p, n, &MESSAGES)).transpose()?;

    let shape = size.map_or_else(|| PyTuple::empty(py).into_any(), Clone::clone);
    let count = size.map_or(Ok(1), product)?;
    let index = if call.truth(2, true)? {
        match &p {
            Some(p) => {
                let uniform = slf.call_method1(intern!(py, "random_sample"), (&shape,))?;
                array::new(py, shuffling::indices(p, &uniform)?)?
            }
            None => {
                let kwargs = PyDict::new(py);
                kwargs.set_item(intern!(py, "size"), &shape)?;
                slf.call_method(intern!(py, "randint"), (0, &population), Some(&kwargs))?
            }
        }
    } else {
        if count as i128 > n {
            return error("Cannot take a larger sample than population when 'replace=False'");
        }
        if count < 0 {
            return error("Negative dimensions are not allowed");
        }
        match p {
            Some(p) => {
                let uniform = |n: usize| slf.call_method1(intern!(py, "rand"), (n,));
                let found = shuffling::different_indices(p, count as usize, size, uniform)?;
                array::new(py, found)?
            }
            None => slf
                .call_method1(intern!(py, "permutation"), (&population,))?
                .get_item(PySlice::new(py, 0, count as isize, 1))?
                .call_method1(intern!(py, "reshape"), (&shape,))?,
        }
    };
    let index = match array::extract(&index) {
        // Most single numbers have become an array.
        Some(_) if size.is_none() => index.call_method1(intern!(py, "item"), (0,))?,
        _ => index,
    };
    if a.ndim() == 0 {
        return Ok(index);
    }
    if size.is_some() && array::extract(&index).is_some_and(|index| index.ndim() == 0) {
        return shuffling::single(py, a, &index);
    }
    array::new(py, a)?.get_item(index)
}

// ---------------------------------------------------------------------------------------------
// the module

/// `_rand`, the generator behind the functions of `numpy.random`.
pub fn global(py: Python<'_>) -> Made<'_> {
    static GLOBAL: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let made =
        GLOBAL.get_or_try_init(py, || PyResult::Ok(RANDOM_STATE.get(py)?.call0()?.unbind()))?;
    Ok(made.bind(py).clone())
}

/// A method of the global generator as a function of the module.
pub fn method<'py>(py: Python<'py>, name: &str) -> Made<'py> {
    global(py)?.getattr(name)
}

/// The functions that are no methods.
pub static FUNCTIONS: [Function; 5] = [
    Function::new("seed", "seed=None", |_, call| {
        let py = call.py();
        let random = global(py)?;
        let bit_generator = this(&random).bit_generator(py);
        let seed = call.get(0).cloned().unwrap_or_else(|| none(py));
        if MT19937.is_instance(&bit_generator) {
            return random.call_method1(intern!(py, "seed"), (seed,));
        }
        let state = bit_generator.get_type().call1((seed,))?.getattr(intern!(py, "state"))?;
        random.call_method1(intern!(py, "set_state"), (state,))?;
        Ok(none(py))
    }),
    Function::new("get_bit_generator", "", |_, call| {
        Ok(this(&global(call.py())?).bit_generator(call.py()))
    }),
    Function::new("set_bit_generator", "bitgen", |_, call| {
        this(&global(call.py())?).attach(call.required(0))?;
        Ok(none(call.py()))
    }),
    Function::new("sample", "*args, **kwargs", random_sample),
    Function::new("ranf", "*args, **kwargs", random_sample),
];

/// One of [`FUNCTIONS`].
pub fn function<const INDEX: usize>(py: Python<'_>) -> Made<'_> {
    static MODULE: Scope =
        Scope { class: None, owner: None, module: "numpy.random", file: FILE, docs: &docs::MTRAND };
    MODULE.object(py, &FUNCTIONS[INDEX])
}

/// `_rand.random_sample(*args, **kwargs)`
fn random_sample<'a, 'py>(_: &'a Object<'py>, call: &Call<'a, 'py>) -> Made<'py> {
    let py = call.py();
    let kwargs = PyDict::new(py);
    for (name, value) in call.keywords.iter().flat_map(Args::keywords) {
        kwargs.set_item(name, value)?;
    }
    let args = PyTuple::new(py, call.positional)?;
    global(py)?.call_method(intern!(py, "random_sample"), args, Some(&kwargs))
}

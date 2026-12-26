//! `Generator` and `default_rng` (`random/_generator.pyx`).

use std::cell::Cell;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyInt, PyList, PyString, PyTuple};
use rustynumpy_core::Result as CoreResult;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::DType;
use rustynumpy_random::common::{
    self as shared, ChoiceMessages, Drawn, Float, POISSON_LAM_MAX, Range, Stream, distributions,
    float_type, unsupported,
};
use rustynumpy_random::dist::Binomial;

use super::arrays::{product, product_is_zero};
use super::common::{Arguments, Draws, finish, given, out_array, saturate, size_arg, value_error};
use super::convert::{self, int, int64};
use super::cyfunction::{Call, Function, Parameters, Scope};
use super::docs;
use super::engines::PCG64;
use super::multivariate::{self, Normal};
use super::shuffling::{self, Kind};
use super::source::{CAPSULE_NAME, Source};
use crate::array;
use crate::dtype;
use crate::runtime::imports::Import;
use crate::runtime::types::{Visit, data, new_instance};
use crate::runtime::{
    Args, Method, Object, OrRaise, Payload, Property, StaticType, TypeBuilder, slot,
};

const FILE: &str = "numpy/random/_generator.pyx";
const MODULE: &str = "numpy.random._generator";

/// An instance of `Generator`.
pub struct Generator {
    source: Source,
    /// What the last draw from a binomial distribution calculated. It is away during a draw.
    binomial: Cell<Option<Box<Binomial>>>,
}

// SAFETY: the type is made with `instances_of`.
unsafe impl Payload for Generator {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &GENERATOR;
    const GC: bool = true;

    fn traverse(&self, visit: &mut Visit) {
        self.source.traverse(visit);
    }
    fn clear(&self) {
        self.source.clear();
    }
}

/// `numpy.random._generator.Generator`
pub static GENERATOR: StaticType = StaticType::new(|py| {
    static SCOPE: Scope = Scope {
        class: Some("Generator"),
        owner: Some(&GENERATOR),
        module: MODULE,
        file: FILE,
        docs: &docs::GENERATOR,
    };
    static PARAMETERS: Parameters = Parameters::new("bit_generator");
    let properties = [
        Property::read_only(c"bit_generator", |slf| {
            Ok(this(slf).source.bit_generator.or_none(slf.py()))
        })
        .doc(docs::GENERATOR.text("Generator.bit_generator")),
        Property::new(
            c"_bit_generator",
            |slf| Ok(this(slf).source.bit_generator.or_none(slf.py())),
            |slf, value| {
                this(slf).source.bit_generator.set(slf.py(), value.cloned());
                Ok(())
            },
        ),
    ];
    let builder = TypeBuilder::new(c"numpy.random._generator.Generator")
        .instances_of::<Generator>()
        .subclassable()
        .doc(docs::GENERATOR.text("Generator"))
        .slots(&[
            slot::tp_new(|class, _, _| {
                let empty = Generator { source: Source::empty(), binomial: Cell::new(None) };
                new_instance(class.py(), Some(class), empty)
            }),
            slot::tp_init(|slf, args, kwargs| {
                PARAMETERS.init(args, kwargs, |call| {
                    let invalid = "Invalid bit generator. The bit generator must be instantiated.";
                    this(slf).source.attach(call.required(0), invalid)
                })
            }),
            slot::tp_repr(|slf| {
                let shown = format!("{} at 0x{:X}", slf.str()?, slf.as_ptr() as usize);
                Ok(PyString::new(slf.py(), &shown).into_any())
            }),
            slot::tp_str(|slf| {
                let bit_generator = slf.getattr(intern!(slf.py(), "bit_generator"))?;
                let (class, kind) = (slf.get_type().name()?, bit_generator.get_type().name()?);
                Ok(PyString::new(slf.py(), &format!("{class}({kind})")).into_any())
            }),
        ])
        .properties(&properties)
        .attribute("_poisson_lam_max", POISSON_LAM_MAX.into_pyobject(py)?.into_any());
    SCOPE.methods(builder, py, &METHODS)?.build(py)
});

fn this<'a>(slf: &'a Object<'_>) -> &'a Generator {
    match data(slf) {
        Some(this) => this,
        None => unreachable!("the type of `self` is checked"),
    }
}

static GENERATOR_CONSTRUCTOR: Import = Import::new("numpy.random._pickle", "__generator_ctor");

impl Generator {
    /// Run `body` with what is remembered for the binomial distribution.
    fn with_binomial<R>(&self, body: impl FnOnce(&mut Binomial) -> R) -> R {
        let mut cache = self.binomial.take().unwrap_or_default();
        let result = body(&mut cache);
        self.binomial.set(Some(cache));
        result
    }
}

type Made<'py> = PyResult<Object<'py>>;

/// Variates from a function of the random crate.
fn variates<'py>(
    slf: &Object<'py>,
    call: &Call<'_, 'py>,
    draw: impl FnOnce(&Draws<'_, 'py>, Arguments<'_, '_, 'py>) -> CoreResult<Drawn>,
) -> Made<'py> {
    let draws = Draws { source: &this(slf).source, py: call.py() };
    finish(call.py(), draw(&draws, Arguments(call)), None)
}

/// The argument `dtype` of methods that can draw `float32`.
fn float(given: Option<&Object<'_>>, method: &str) -> PyResult<Float> {
    match given {
        None => Ok(Float::Double),
        Some(given) => float_type(&dtype::from_object(given)?, method).or_raise(),
    }
}

/// The arguments `size` and `out` of methods that fill arrays.
fn fill<'py>(
    slf: &Object<'py>,
    [size, out]: [Option<&Object<'py>>; 2],
    (float, c_order): (Float, bool),
    draw: impl FnOnce(
        &Draws<'_, 'py>,
        Option<&dyn shared::SizeArg>,
        Option<&NdArray>,
    ) -> CoreResult<Drawn>,
) -> Made<'py> {
    let wanted = match float {
        Float::Single => DType::F32,
        Float::Double => DType::F64,
    };
    let draws = Draws { source: &this(slf).source, py: slf.py() };
    let array = out_array(out, &wanted, c_order)?;
    finish(slf.py(), draw(&draws, size_arg(size), array.as_ref()), out)
}

#[rustfmt::skip]
static METHODS: [Function; 47] = [
    Function::new("__getstate__", "", |_, call| Ok(call.py().None().into_bound(call.py()))),
    Function::new("__setstate__", "bit_gen", |slf, call| {
        let py = call.py();
        let state = call.required(0);
        if state.is_instance_of::<PyDict>() {
            // Before 2.0 only the state of the bit generator was saved.
            slf.getattr(intern!(py, "bit_generator"))?.setattr(intern!(py, "state"), state)?;
        }
        Ok(py.None().into_bound(py))
    }),
    Function::new("__reduce__", "", |slf, call| {
        let py = call.py();
        let arguments = (this(slf).source.bit_generator.or_none(py),);
        let made = (GENERATOR_CONSTRUCTOR.get(py)?, arguments, py.None()).into_pyobject(py)?;
        Ok(made.into_any())
    }),
    Function::new("spawn", "n_children", |slf, call| {
        let py = call.py();
        let n_children = int(call.required(0))?;
        if n_children < 0 {
            return Err(PyValueError::new_err("n_children must be non-negative"));
        }
        let bit_generator = this(slf).source.bit_generator.or_none(py);
        let made = PyList::empty(py);
        let children = bit_generator.call_method1(intern!(py, "spawn"), (n_children,))?;
        for child in children.try_iter()? {
            made.append(slf.get_type().call1((child?,))?)?;
        }
        Ok(made.into_any())
    }),
    Function::new("random", "size=None, dtype=np.float64, out=None", |slf, call| {
        let float = float(call.get(1), "random")?;
        fill(slf, [call.given(0), call.given(2)], (float, false), |draws, size, out| {
            distributions::random(draws, size, float, out)
        })
    }),
    Function::new("beta", "a, b, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::beta(draws, args.required(0), args.required(1), args.size(2))
        })
    }),
    Function::new("exponential", "scale=1.0, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::exponential(draws, args.optional(0), args.size(1))
        })
    }),
    Function::new(
        "standard_exponential",
        "size=None, dtype=np.float64, method='zig', out=None",
        |slf, call| {
            let float = float(call.get(1), "standard_exponential")?;
            let inversion = call.get(2).map_or(Ok(false), |method| method.ne("zig"))?;
            fill(slf, [call.given(0), call.given(3)], (float, false), |draws, size, out| {
                distributions::standard_exponential(draws, size, float, inversion, out)
            })
        },
    ),
    Function::new(
        "integers",
        "low, high=None, size=None, dtype=np.int64, endpoint=False",
        integers,
    ),
    Function::new("bytes", "length", |slf, call| bytes(slf, call, "integers")),
    Function::new(
        "choice",
        "a, size=None, replace=True, p=None, axis=0, shuffle=True",
        choice,
    ),
    Function::new("uniform", "low=0.0, high=1.0, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            shared::uniform(draws, [args.optional(0), args.optional(1)], args.size(2), true)
        })
    }),
    Function::new("standard_normal", "size=None, dtype=np.float64, out=None", |slf, call| {
        let float = float(call.get(1), "standard_normal")?;
        fill(slf, [call.given(0), call.given(2)], (float, false), |draws, size, out| {
            distributions::standard_normal(draws, size, float, out)
        })
    }),
    Function::new("normal", "loc=0.0, scale=1.0, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::normal(draws, args.optional(0), args.optional(1), args.size(2))
        })
    }),
    Function::new(
        "standard_gamma",
        "shape, size=None, dtype=np.float64, out=None",
        |slf, call| {
            let float = float(call.get(2), "standard_gamma")?;
            fill(slf, [call.given(1), call.given(3)], (float, true), |draws, size, out| {
                distributions::standard_gamma(draws, given(call.required(0)), size, float, out)
            })
        },
    ),
    Function::new("gamma", "shape, scale=1.0, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::gamma(draws, args.required(0), args.optional(1), args.size(2))
        })
    }),
    Function::new("f", "dfnum, dfden, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::f(draws, args.required(0), args.required(1), args.size(2))
        })
    }),
    Function::new("noncentral_f", "dfnum, dfden, nonc, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::noncentral_f(draws, args.required(0), args.required(1), args.required(2), args.size(3))
        })
    }),
    Function::new("chisquare", "df, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::chisquare(draws, args.required(0), args.size(1))
        })
    }),
    Function::new("noncentral_chisquare", "df, nonc, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::noncentral_chisquare(draws, args.required(0), args.required(1), args.size(2))
        })
    }),
    Function::new("standard_cauchy", "size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::standard_cauchy(draws, args.size(0))
        })
    }),
    Function::new("standard_t", "df, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::standard_t(draws, args.required(0), args.size(1))
        })
    }),
    Function::new("vonmises", "mu, kappa, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::vonmises(draws, args.required(0), args.required(1), args.size(2))
        })
    }),
    Function::new("pareto", "a, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::pareto(draws, args.required(0), args.size(1))
        })
    }),
    Function::new("weibull", "a, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::weibull(draws, args.required(0), args.size(1))
        })
    }),
    Function::new("power", "a, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::power(draws, args.required(0), args.size(1))
        })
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
        variates(slf, call, |draws, args| {
            distributions::lognormal(draws, args.optional(0), args.optional(1), args.size(2))
        })
    }),
    Function::new("rayleigh", "scale=1.0, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::rayleigh(draws, args.optional(0), args.size(1))
        })
    }),
    Function::new("wald", "mean, scale, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::wald(draws, args.required(0), args.required(1), args.size(2))
        })
    }),
    Function::new("triangular", "left, mode, right, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            shared::triangular(draws, [0, 1, 2].map(|i| args.required(i)), args.size(3))
        })
    }),
    Function::new("binomial", "n, p, size=None", |slf, call| {
        this(slf).with_binomial(|cache| {
            variates(slf, call, |draws, args| {
                let (n, p) = (args.required(0), args.required(1));
                distributions::binomial(draws, n, p, args.size(2), cache)
            })
        })
    }),
    Function::new("negative_binomial", "n, p, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            shared::negative_binomial(draws, [args.required(0), args.required(1)], args.size(2))
        })
    }),
    Function::new("poisson", "lam=1.0, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::poisson(draws, args.optional(0), args.size(1))
        })
    }),
    Function::new("zipf", "a, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::zipf(draws, args.required(0), args.size(1))
        })
    }),
    Function::new("geometric", "p, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::geometric(draws, args.required(0), args.size(1))
        })
    }),
    Function::new("hypergeometric", "ngood, nbad, nsample, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            let params = [0, 1, 2].map(|i| args.required(i));
            distributions::hypergeometric(draws, params, args.size(3))
        })
    }),
    Function::new("logseries", "p, size=None", |slf, call| {
        variates(slf, call, |draws, args| {
            distributions::logseries(draws, args.required(0), args.size(1))
        })
    }),
    Function::new(
        "multivariate_normal",
        "mean, cov, size=None, check_valid='warn', tol=1e-08, *, method='svd'",
        |slf, call| {
            let arguments = Normal {
                mean: call.required(0),
                cov: call.required(1),
                size: call.given(2),
                check_valid: call.get(3),
                tol: call.get(4),
                method: call.get(5),
            };
            arguments.draw(slf, Kind::Generator)
        },
    ),
    Function::new("multinomial", "n, pvals, size=None", |slf, call| {
        let this = this(slf);
        let (n, pvals, size) = (call.required(0), call.required(1), call.given(2));
        this.with_binomial(|cache| {
            multivariate::multinomial(&this.source, n, pvals, size, cache)
        })
    }),
    Function::new(
        "multivariate_hypergeometric",
        "colors, nsample, size=None, method='marginals'",
        |slf, call| {
            let (colors, nsample) = (call.required(0), call.required(1));
            multivariate::multivariate_hypergeometric(
                &this(slf).source, colors, nsample, call.given(2), call.get(3),
            )
        },
    ),
    Function::new("dirichlet", "alpha, size=None", |slf, call| {
        multivariate::dirichlet(&this(slf).source, call.required(0), call.given(1))
    }),
    Function::new("permuted", "x, *, axis=None, out=None", |slf, call| {
        let x = call.required(0);
        shuffling::permuted(slf, &this(slf).source, x, call.given(1), call.given(2))
    }),
    Function::new("shuffle", "x, axis=0", |slf, call| {
        shuffling::shuffle(&this(slf).source, Kind::Generator, call.required(0), call.get(1))?;
        Ok(call.py().None().into_bound(call.py()))
    }),
    Function::new("permutation", "x, axis=0", |slf, call| {
        shuffling::permutation(slf, Kind::Generator, call.required(0), call.get(1))
    }),
];

/// The arguments `low` and `high`: a single one is `high`.
pub(super) fn limits<'a, 'py>(
    call: &Call<'a, 'py>,
    zero: &'a Object<'py>,
) -> (&'a Object<'py>, &'a Object<'py>) {
    match call.given(1) {
        Some(high) => (call.required(0), high),
        None => (zero, call.required(0)),
    }
}

/// Results for `dtype=int` and `dtype=bool` are objects of these types if they are numbers.
pub(super) fn as_python<'py>(
    result: Object<'py>,
    size: Option<&Object<'py>>,
    given: Option<&Object<'py>>,
) -> Made<'py> {
    let py = result.py();
    let builtin =
        given.filter(|given| given.is(py.get_type::<PyInt>()) || given.is(py.get_type::<PyBool>()));
    match builtin {
        Some(class) if size.is_none() => {
            let number = array::extract(&result).is_none_or(|array| array.ndim() == 0);
            if number { class.call1((result,)) } else { Ok(result) }
        }
        _ => Ok(result),
    }
}

fn integers<'a, 'py>(slf: &'a Object<'py>, call: &Call<'a, 'py>) -> Made<'py> {
    let py = call.py();
    let zero = PyInt::new(py, 0).into_any();
    let (low, high) = limits(call, &zero);
    let dtype = call.get(3).map_or(Ok(DType::I64), dtype::from_object)?;
    let closed = call.truth(4, false)?;
    let (low, high, size) = (given(low), given(high), size_arg(call.given(2)));
    let range = Range { low, high, size, masked: false, closed };
    match range.draw(&Draws { source: &this(slf).source, py }, &dtype).or_raise()? {
        Some(drawn) => as_python(finish(py, Ok(drawn), None)?, call.given(2), call.get(3)),
        None if !dtype.is_native() => value_error(
            "Providing a dtype with a non-native byteorder is not supported. If you require \
             platform-independent byteorder, call byteswap when required.",
        ),
        None => Err(unsupported(&dtype, "integers")).or_raise(),
    }
}

/// `bytes(length)`, from the method that draws integers.
pub(super) fn bytes<'py>(slf: &Object<'py>, call: &Call<'_, 'py>, integers: &str) -> Made<'py> {
    let py = call.py();
    let length = int64(call.required(0))?;
    // Division as in C: for 0 bytes one number is drawn too.
    let words = length.wrapping_sub(1) / 4 + 1;
    let kwargs = PyDict::new(py);
    kwargs.set_item(intern!(py, "size"), words)?;
    kwargs.set_item(intern!(py, "dtype"), dtype::object(py, &DType::U32)?)?;
    let drawn = slf.call_method(integers, (0, 1i64 << 32), Some(&kwargs))?;
    let drawn = convert::to_array(&drawn, &DType::U32, rustynumpy_core::args::Casting::Unsafe)?;
    let mut bytes = shared::space(drawn.size() * 4).or_raise()?;
    convert::elements::<u32>(&drawn).for_each(|word| bytes.extend_from_slice(&word.to_le_bytes()));
    // `[:length]`, which counts from the end if it is negative.
    let end = match usize::try_from(length) {
        Ok(length) => length.min(bytes.len()),
        Err(_) => bytes.len().saturating_sub(length.unsigned_abs() as usize),
    };
    Ok(PyBytes::new(py, &bytes[..end]).into_any())
}

const MESSAGES: ChoiceMessages = ChoiceMessages {
    dimensions: "p must be 1-dimensional",
    size: "a and p must have same size",
    nan: "Probabilities contain NaN",
    negative: "Probabilities are not non-negative",
    sum: "Probabilities do not sum to 1. See Notes section of docstring for more information.",
};

fn choice<'a, 'py>(slf: &'a Object<'py>, call: &Call<'a, 'py>) -> Made<'py> {
    let (py, source) = (call.py(), &this(slf).source);
    let size = call.given(1);
    let shuffle = call.truth(5, true)?;
    let error = value_error;
    // `np.prod(size) != 0`
    let wanted = || size.map_or(Ok(true), |size| product_is_zero(size).map(|zero| !zero));

    let given = call.required(0);
    let (a, number) = shuffling::population(given).map_err(|cause| {
        if !cause.is_instance_of::<PyTypeError>(py) {
            return cause;
        }
        let class = given.get_type();
        let shown = class.repr().map_or_else(|_| String::new(), |shown| shown.to_string());
        let error =
            PyValueError::new_err(format!("a must be a sequence or an integer, not {shown}"));
        error.set_cause(py, Some(cause));
        error
    })?;
    let population = match number {
        Some(number) => {
            if number.le(0)? && wanted()? {
                return error("a must be a positive integer unless no samples are taken");
            }
            number
        }
        None => {
            let shape = PyTuple::new(py, a.shape())?;
            let zero = PyInt::new(py, 0).into_any();
            let number = shape.as_any().get_item(call.get(4).unwrap_or(&zero))?;
            if number.eq(0)? && wanted()? {
                return error("a cannot be empty unless no samples are taken");
            }
            number
        }
    };
    let n = saturate(&population)?;
    let p = call.given(3).map(|p| shuffling::probabilities(p, n, &MESSAGES)).transpose()?;

    let shape = size.map_or_else(|| PyTuple::empty(py).into_any(), Clone::clone);
    let count = size.map_or(Ok(1), product)?;
    let index = if call.truth(2, true)? {
        match &p {
            Some(p) => {
                let uniform = slf.call_method1(intern!(py, "random"), (&shape,))?;
                array::new(py, shuffling::indices(p, &uniform)?)?
            }
            None => {
                let kwargs = PyDict::new(py);
                kwargs.set_item(intern!(py, "size"), &shape)?;
                slf.call_method(intern!(py, "integers"), (0, &population), Some(&kwargs))?
            }
        }
    } else {
        if count as i128 > n {
            return error("Cannot take a larger sample than population when replace is False");
        }
        if count < 0 {
            return error("negative dimensions are not allowed");
        }
        match p {
            Some(p) => {
                let uniform = |n: usize| slf.call_method1(intern!(py, "random"), ((n,),));
                let found = shuffling::different_indices(p, count as usize, size, uniform)?;
                array::new(py, found)?
            }
            None => {
                let population = int64(&population)?;
                let drawn = Draws { source, py }.locked(|bits| {
                    let (population, count) = (population as usize, count as usize);
                    shared::different_integers(bits, population, count, shuffle)
                });
                array::new(py, NdArray::from_vec(drawn.or_raise()?))?
                    .call_method1(intern!(py, "reshape"), (&shape,))?
            }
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
    if size.is_some_and(|_| array::extract(&index).is_some_and(|index| index.ndim() == 0))
        && a.ndim() == 1
    {
        return shuffling::single(py, a, &index);
    }
    let kwargs = PyDict::new(py);
    if let Some(axis) = call.get(4) {
        kwargs.set_item(intern!(py, "axis"), axis)?;
    } else {
        kwargs.set_item(intern!(py, "axis"), 0)?;
    }
    array::new(py, a)?.call_method(intern!(py, "take"), (index,), Some(&kwargs))
}

// ---------------------------------------------------------------------------------------------
// the module

/// `_check_bit_generator`
fn is_bit_generator(object: &Object<'_>) -> PyResult<bool> {
    let Some(capsule) = object.getattr_opt(intern!(object.py(), "capsule"))? else {
        return Ok(false);
    };
    // SAFETY: accepts any object.
    Ok(unsafe { ffi::PyCapsule_IsValid(capsule.as_ptr(), CAPSULE_NAME.as_ptr()) } != 0)
}

/// `default_rng`
pub fn default_rng(py: Python<'_>) -> Made<'_> {
    static SCOPE: Scope = Scope {
        class: None,
        owner: None,
        module: "numpy.random",
        file: FILE,
        docs: &docs::GENERATOR,
    };
    static FUNCTION: Function = Function::new("default_rng", "seed=None", |_, call| {
        let py = call.py();
        let none = py.None().into_bound(py);
        let seed = call.get(0).unwrap_or(&none);
        let class = GENERATOR.get(py)?;
        if is_bit_generator(seed)? {
            return class.call1((seed,));
        }
        if GENERATOR.is_instance(seed) {
            return Ok(seed.clone());
        }
        if super::mtrand::RANDOM_STATE.is_instance(seed) {
            return class.call1((seed.getattr(intern!(py, "_bit_generator"))?,));
        }
        class.call1((PCG64.get(py)?.call1((seed,))?,))
    });
    SCOPE.object(py, &FUNCTION)
}

/// `__pyx_unpickle_Enum`. Unlike the functions of other modules it has no `__self__`.
pub fn unpickle_enum(py: Python<'_>) -> Made<'_> {
    unsafe extern "C" fn without_self(
        _: *mut ffi::PyObject,
        args: *const *mut ffi::PyObject,
        n: ffi::Py_ssize_t,
        names: *mut ffi::PyObject,
    ) -> *mut ffi::PyObject {
        // SAFETY: a function with this signature (see below), which Python calls with valid
        // arguments. It needs an object as `self`.
        unsafe {
            let function = UNPICKLE_ENUM.raw().ml_meth.PyCFunctionFastWithKeywords;
            function(ffi::Py_None(), args, n, names)
        }
    }
    let mut definition = UNPICKLE_ENUM.raw();
    definition.ml_meth.PyCFunctionFastWithKeywords = without_self;
    // The function keeps a pointer to it.
    let definition = Box::leak(Box::new(definition));
    let module = PyString::new(py, "View.MemoryView");
    // SAFETY: a definition that lives forever; functions need no `self`.
    unsafe {
        let made = ffi::PyCFunction_NewEx(definition, std::ptr::null_mut(), module.as_ptr());
        Bound::from_owned_ptr_or_err(py, made)
    }
}

/// This belongs to a class of Cython that no module exports. No other class is accepted.
static UNPICKLE_ENUM: Method =
    Method::fastcall_keywords(c"__pyx_unpickle_Enum", |_, args: Args<'_, '_>| {
        const NAMES: [&str; 3] = ["__pyx_type", "__pyx_checksum", "__pyx_state"];
        let mut values: [Option<&Object<'_>>; 3] = [None; 3];
        let given = args.positional().len();
        let error = |message: String| Err(PyTypeError::new_err(message));
        let wrong = |given: usize| {
            error(format!(
                "__pyx_unpickle_Enum() takes exactly 3 positional arguments ({given} given)"
            ))
        };
        if given > 3 {
            return wrong(given);
        }
        for (value, argument) in values.iter_mut().zip(args.positional()) {
            *value = Some(argument);
        }
        for (name, value) in args.keywords() {
            let place = NAMES.iter().position(|known| name.eq(known).unwrap_or(false));
            match place {
                Some(place) if values[place].is_some() => {
                    return error(format!(
                        "__pyx_unpickle_Enum() got multiple values for keyword argument '{}'",
                        NAMES[place]
                    ));
                }
                Some(place) => values[place] = Some(value),
                None => {
                    return error(format!(
                        "__pyx_unpickle_Enum() got an unexpected keyword argument '{}'",
                        name.str()?.to_string_lossy()
                    ));
                }
            }
        }
        if let Some(missing) = values.iter().position(Option::is_none) {
            return wrong(missing);
        }
        let [Some(class), Some(checksum), Some(state)] = values else {
            unreachable!("all three are there");
        };
        let checksum = int64(checksum)?;
        if !state.is_none() && !state.is_exact_instance_of::<PyTuple>() {
            return error(format!(
                "Argument '__pyx_state' has incorrect type (expected tuple, got {})",
                state.get_type().name()?
            ));
        }
        if ![0x82a3537, 0x6ae9995, 0xb068931].contains(&checksum) {
            let error = args.py().import("pickle")?.getattr("PickleError")?;
            return Err(PyErr::from_value(error.call1((format!(
                "Incompatible checksums (0x{checksum:x} vs (0x82a3537, 0x6ae9995, 0xb068931) = \
                 (name))"
            ),))?));
        }
        let name = "numpy.random._generator.Enum";
        match class.cast::<pyo3::types::PyType>() {
            Ok(class) => {
                let shown = class.fully_qualified_name()?;
                error(format!("{name}.__new__({shown}): {shown} is not a subtype of {name}"))
            }
            Err(_) => error(format!(
                "{name}.__new__(X): X is not a type object ({})",
                class.get_type().name()?
            )),
        }
    });

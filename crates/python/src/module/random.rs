//! The modules of `numpy.random` (`random/*.pyx`).
//!
//! `__pyx_capi__` is empty: it holds C functions for other Cython modules, which cannot use ours.

use std::ffi::CStr;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use super::table::{
    Entry, Module, import, missing_class, missing_function, missing_object, object,
};
use crate::runtime::Object;

/// `__all__`
fn names<'py>(py: Python<'py>, names: &[&str]) -> PyResult<Object<'py>> {
    Ok(PyList::new(py, names)?.into_any())
}

fn empty(py: Python<'_>) -> PyResult<Object<'_>> {
    Ok(PyDict::new(py).into_any())
}

/// What a string that is the seed of a `SeedSequence` looks like.
fn decimal_pattern(py: Python<'_>) -> PyResult<Object<'_>> {
    py.import("re")?.call_method1("compile", ("[0-9]+",))
}

/// The class of `BitGenerator.ctypes` and `.cffi`.
fn interface(py: Python<'_>) -> PyResult<Object<'_>> {
    let fields =
        ["state_address", "state", "next_uint64", "next_uint32", "next_double", "bit_generator"];
    py.import("collections")?.call_method1("namedtuple", ("interface", fields))
}

/// `numpy.random._bounded_integers`
pub static BOUNDED_INTEGERS: Module =
    Module::new(c"numpy.random._bounded_integers", &[BOUNDED_INTEGERS_ENTRIES]);

#[rustfmt::skip]
static BOUNDED_INTEGERS_ENTRIES: &[Entry] = &[
    object(c"__pyx_capi__", empty),
    import(c"np", "numpy", ""),
    object(c"__all__", |py| names(py, &[])),
    object(c"__test__", empty),
];

/// `numpy.random._common`
pub static COMMON: Module = Module::new(c"numpy.random._common", &[COMMON_ENTRIES]);

#[rustfmt::skip]
static COMMON_ENTRIES: &[Entry] = &[
    object(c"__pyx_capi__", empty),
    import(c"namedtuple", "collections", "namedtuple"),
    import(c"sys", "sys", ""),
    import(c"np", "numpy", ""),
    object(c"__all__", |py| names(py, &["interface"])),
    object(c"interface", interface),
    object(c"__test__", empty),
];

const BIT_GENERATOR_DOC: &CStr =
    match CStr::from_bytes_with_nul(concat!(include_str!("bit_generator.txt"), "\0").as_bytes()) {
        Ok(doc) => doc,
        Err(_) => panic!("a NUL in the docstring"),
    };

/// `numpy.random.bit_generator`
pub static BIT_GENERATOR: Module =
    Module::new(c"numpy.random.bit_generator", &[BIT_GENERATOR_ENTRIES]).doc(BIT_GENERATOR_DOC);

#[rustfmt::skip]
static BIT_GENERATOR_ENTRIES: &[Entry] = &[
    missing_class(c"BitGenerator", c"numpy.random.bit_generator.BitGenerator").subclassable(),
    missing_class(c"SeedSequence", c"numpy.random.bit_generator.SeedSequence").subclassable(),
    missing_class(c"SeedlessSeedSequence", c"numpy.random.bit_generator.SeedlessSeedSequence").subclassable(),
    missing_class(c"SeedlessSequence", c"numpy.random.bit_generator.SeedlessSequence").subclassable(),
    import(c"abc", "abc", ""),
    import(c"cycle", "itertools", "cycle"),
    import(c"re", "re", ""),
    import(c"randbits", "secrets", "randbits"),
    import(c"RLock", "threading", "RLock"),
    import(c"np", "numpy", ""),
    object(c"__all__", |py| names(py, &["SeedSequence", "BitGenerator"])),
    object(c"DECIMAL_RE", decimal_pattern),
    missing_function(c"_int_to_uint32_array"),
    missing_function(c"_coerce_to_uint32_array"),
    missing_class(c"ISeedSequence", c"numpy.random.bit_generator.ISeedSequence").subclassable(),
    missing_class(c"ISpawnableSeedSequence", c"numpy.random.bit_generator.ISpawnableSeedSequence").base("ISeedSequence").subclassable(),
    missing_function(c"__pyx_unpickle_SeedlessSeedSequence"),
    missing_function(c"__pyx_unpickle_SeedSequence"),
    missing_function(c"__pyx_unpickle_SeedlessSequence"),
    object(c"__test__", empty),
];

/// `numpy.random._mt19937`
pub static MT19937: Module = Module::new(c"numpy.random._mt19937", &[MT19937_ENTRIES]);

#[rustfmt::skip]
static MT19937_ENTRIES: &[Entry] = &[
    missing_class(c"MT19937", c"numpy.random._mt19937.MT19937").base("numpy.random.bit_generator:BitGenerator").subclassable(),
    import(c"operator", "operator", ""),
    import(c"np", "numpy", ""),
    object(c"__all__", |py| names(py, &["MT19937"])),
    missing_function(c"__reduce_cython__"),
    missing_function(c"__setstate_cython__"),
    object(c"__test__", empty),
];

/// `numpy.random._pcg64`
pub static PCG64: Module = Module::new(c"numpy.random._pcg64", &[PCG64_ENTRIES]);

#[rustfmt::skip]
static PCG64_ENTRIES: &[Entry] = &[
    missing_class(c"PCG64", c"numpy.random._pcg64.PCG64").base("numpy.random.bit_generator:BitGenerator").subclassable(),
    missing_class(c"PCG64DXSM", c"numpy.random._pcg64.PCG64DXSM").base("numpy.random.bit_generator:BitGenerator").subclassable(),
    import(c"np", "numpy", ""),
    object(c"__all__", |py| names(py, &["PCG64"])),
    missing_function(c"__reduce_cython__"),
    missing_function(c"__setstate_cython__"),
    object(c"__test__", empty),
];

/// `numpy.random._philox`
pub static PHILOX: Module = Module::new(c"numpy.random._philox", &[PHILOX_ENTRIES]);

#[rustfmt::skip]
static PHILOX_ENTRIES: &[Entry] = &[
    missing_class(c"Philox", c"numpy.random._philox.Philox").base("numpy.random.bit_generator:BitGenerator").subclassable(),
    import(c"np", "numpy", ""),
    object(c"__all__", |py| names(py, &["Philox"])),
    missing_function(c"__reduce_cython__"),
    missing_function(c"__setstate_cython__"),
    object(c"__test__", empty),
];

/// `numpy.random._sfc64`
pub static SFC64: Module = Module::new(c"numpy.random._sfc64", &[SFC64_ENTRIES]);

#[rustfmt::skip]
static SFC64_ENTRIES: &[Entry] = &[
    missing_class(c"SFC64", c"numpy.random._sfc64.SFC64").base("numpy.random.bit_generator:BitGenerator").subclassable(),
    import(c"np", "numpy", ""),
    object(c"__all__", |py| names(py, &["SFC64"])),
    missing_function(c"__reduce_cython__"),
    missing_function(c"__setstate_cython__"),
    object(c"__test__", empty),
];

/// `numpy.random._generator`
pub static GENERATOR: Module = Module::new(c"numpy.random._generator", &[GENERATOR_ENTRIES]);

#[rustfmt::skip]
static GENERATOR_ENTRIES: &[Entry] = &[
    missing_class(c"Generator", c"numpy.random._generator.Generator").subclassable(),
    missing_function(c"__pyx_unpickle_Enum"),
    import(c"operator", "operator", ""),
    import(c"warnings", "warnings", ""),
    import(c"Sequence", "collections.abc", "Sequence"),
    import(c"np", "numpy", ""),
    import(c"normalize_axis_index", "numpy.lib.array_utils", "normalize_axis_index"),
    import(c"PCG64", "numpy.random._pcg64", "PCG64"),
    missing_function(c"default_rng"),
    object(c"__test__", empty),
];

/// `numpy.random.mtrand`
pub static MTRAND: Module = Module::new(c"numpy.random.mtrand", &[MTRAND_ENTRIES]);

#[rustfmt::skip]
static MTRAND_ENTRIES: &[Entry] = &[
    missing_class(c"RandomState", c"numpy.random.mtrand.RandomState").subclassable(),
    import(c"operator", "operator", ""),
    import(c"warnings", "warnings", ""),
    import(c"Sequence", "collections.abc", "Sequence"),
    import(c"np", "numpy", ""),
    import(c"_MT19937", "numpy.random._mt19937", "MT19937"),
    missing_object(c"_rand"),
    missing_function(c"beta"),
    missing_function(c"binomial"),
    missing_function(c"bytes"),
    missing_function(c"chisquare"),
    missing_function(c"choice"),
    missing_function(c"dirichlet"),
    missing_function(c"exponential"),
    missing_function(c"f"),
    missing_function(c"gamma"),
    missing_function(c"get_state"),
    missing_function(c"geometric"),
    missing_function(c"gumbel"),
    missing_function(c"hypergeometric"),
    missing_function(c"laplace"),
    missing_function(c"logistic"),
    missing_function(c"lognormal"),
    missing_function(c"logseries"),
    missing_function(c"multinomial"),
    missing_function(c"multivariate_normal"),
    missing_function(c"negative_binomial"),
    missing_function(c"noncentral_chisquare"),
    missing_function(c"noncentral_f"),
    missing_function(c"normal"),
    missing_function(c"pareto"),
    missing_function(c"permutation"),
    missing_function(c"poisson"),
    missing_function(c"power"),
    missing_function(c"rand"),
    missing_function(c"randint"),
    missing_function(c"randn"),
    missing_function(c"random"),
    missing_function(c"random_integers"),
    missing_function(c"random_sample"),
    missing_function(c"rayleigh"),
    missing_function(c"set_state"),
    missing_function(c"shuffle"),
    missing_function(c"standard_cauchy"),
    missing_function(c"standard_exponential"),
    missing_function(c"standard_gamma"),
    missing_function(c"standard_normal"),
    missing_function(c"standard_t"),
    missing_function(c"triangular"),
    missing_function(c"uniform"),
    missing_function(c"vonmises"),
    missing_function(c"wald"),
    missing_function(c"weibull"),
    missing_function(c"zipf"),
    missing_function(c"seed"),
    missing_function(c"get_bit_generator"),
    missing_function(c"set_bit_generator"),
    missing_function(c"sample"),
    missing_function(c"ranf"),
    object(c"__all__", |py| names(py, &["RandomState", "beta", "binomial", "bytes", "chisquare", "choice", "dirichlet", "exponential", "f", "gamma", "geometric", "get_bit_generator", "get_state", "gumbel", "hypergeometric", "laplace", "logistic", "lognormal", "logseries", "multinomial", "multivariate_normal", "negative_binomial", "noncentral_chisquare", "noncentral_f", "normal", "pareto", "permutation", "poisson", "power", "rand", "randint", "randn", "random", "random_integers", "random_sample", "ranf", "rayleigh", "sample", "seed", "set_bit_generator", "set_state", "shuffle", "standard_cauchy", "standard_exponential", "standard_gamma", "standard_normal", "standard_t", "triangular", "uniform", "vonmises", "wald", "weibull", "zipf"])),
    object(c"__test__", empty),
];

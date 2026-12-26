//! The modules of `numpy.random` (`random/*.pyx`).
//!
//! `__pyx_capi__` is empty: it holds C functions for other Cython modules, which cannot use ours.

use std::ffi::CStr;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use super::table::{Entry, Module, class, import, object};
use crate::random::{bit_generator, docs, engines, generator, mtrand, seed_sequence};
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
    import(c"__builtins__", "builtins", ""),
    object(c"__pyx_capi__", empty),
    import(c"np", "numpy", ""),
    object(c"__all__", |py| names(py, &[])),
    object(c"__test__", empty),
];

/// `numpy.random._common`
pub static COMMON: Module = Module::new(c"numpy.random._common", &[COMMON_ENTRIES]);

#[rustfmt::skip]
static COMMON_ENTRIES: &[Entry] = &[
    import(c"__builtins__", "builtins", ""),
    object(c"__pyx_capi__", empty),
    import(c"namedtuple", "collections", "namedtuple"),
    import(c"sys", "sys", ""),
    import(c"np", "numpy", ""),
    object(c"__all__", |py| names(py, &["interface"])),
    object(c"interface", interface),
    object(c"__test__", |py| docs::BIT_GENERATOR.tests(py)),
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
    import(c"__builtins__", "builtins", ""),
    class(c"BitGenerator", &bit_generator::BIT_GENERATOR),
    class(c"SeedSequence", &seed_sequence::SEED_SEQUENCE),
    class(c"SeedlessSeedSequence", &seed_sequence::SEEDLESS_SEED_SEQUENCE),
    class(c"SeedlessSequence", &seed_sequence::SEEDLESS_SEQUENCE),
    import(c"abc", "abc", ""),
    import(c"cycle", "itertools", "cycle"),
    import(c"re", "re", ""),
    import(c"randbits", "secrets", "randbits"),
    import(c"RLock", "threading", "RLock"),
    import(c"np", "numpy", ""),
    object(c"__all__", |py| names(py, &["SeedSequence", "BitGenerator"])),
    object(c"DECIMAL_RE", decimal_pattern),
    object(c"_int_to_uint32_array", seed_sequence::function::<0>),
    object(c"_coerce_to_uint32_array", seed_sequence::function::<1>),
    object(c"ISeedSequence", seed_sequence::seed_interface),
    object(c"ISpawnableSeedSequence", seed_sequence::spawnable_interface),
    object(c"__pyx_unpickle_SeedlessSeedSequence", seed_sequence::function::<3>),
    object(c"__pyx_unpickle_SeedSequence", seed_sequence::function::<2>),
    object(c"__pyx_unpickle_SeedlessSequence", seed_sequence::function::<4>),
    object(c"__test__", |py| docs::BIT_GENERATOR.tests(py)),
];

/// `numpy.random._mt19937`
pub static MT19937: Module = Module::new(c"numpy.random._mt19937", &[MT19937_ENTRIES]);

#[rustfmt::skip]
static MT19937_ENTRIES: &[Entry] = &[
    import(c"__builtins__", "builtins", ""),
    class(c"MT19937", &engines::MT19937),
    import(c"operator", "operator", ""),
    import(c"np", "numpy", ""),
    object(c"__all__", |py| names(py, &["MT19937"])),
    object(c"__reduce_cython__", |py| engines::pickling(py, &engines::MT19937_SCOPE, 0)),
    object(c"__setstate_cython__", |py| engines::pickling(py, &engines::MT19937_SCOPE, 1)),
    object(c"__test__", |py| docs::MT19937.tests(py)),
];

/// `numpy.random._pcg64`
pub static PCG64: Module = Module::new(c"numpy.random._pcg64", &[PCG64_ENTRIES]);

#[rustfmt::skip]
static PCG64_ENTRIES: &[Entry] = &[
    import(c"__builtins__", "builtins", ""),
    class(c"PCG64", &engines::PCG64),
    class(c"PCG64DXSM", &engines::PCG64DXSM),
    import(c"np", "numpy", ""),
    object(c"__all__", |py| names(py, &["PCG64"])),
    object(c"__reduce_cython__", |py| engines::pickling(py, &engines::PCG64DXSM_SCOPE, 0)),
    object(c"__setstate_cython__", |py| engines::pickling(py, &engines::PCG64DXSM_SCOPE, 1)),
    object(c"__test__", |py| docs::PCG64.tests(py)),
];

/// `numpy.random._philox`
pub static PHILOX: Module = Module::new(c"numpy.random._philox", &[PHILOX_ENTRIES]);

#[rustfmt::skip]
static PHILOX_ENTRIES: &[Entry] = &[
    import(c"__builtins__", "builtins", ""),
    class(c"Philox", &engines::PHILOX),
    import(c"np", "numpy", ""),
    object(c"__all__", |py| names(py, &["Philox"])),
    object(c"__reduce_cython__", |py| engines::pickling(py, &engines::PHILOX_SCOPE, 0)),
    object(c"__setstate_cython__", |py| engines::pickling(py, &engines::PHILOX_SCOPE, 1)),
    object(c"__test__", |py| docs::PHILOX.tests(py)),
];

/// `numpy.random._sfc64`
pub static SFC64: Module = Module::new(c"numpy.random._sfc64", &[SFC64_ENTRIES]);

#[rustfmt::skip]
static SFC64_ENTRIES: &[Entry] = &[
    import(c"__builtins__", "builtins", ""),
    class(c"SFC64", &engines::SFC64),
    import(c"np", "numpy", ""),
    object(c"__all__", |py| names(py, &["SFC64"])),
    object(c"__reduce_cython__", |py| engines::pickling(py, &engines::SFC64_SCOPE, 0)),
    object(c"__setstate_cython__", |py| engines::pickling(py, &engines::SFC64_SCOPE, 1)),
    object(c"__test__", |py| docs::SFC64.tests(py)),
];

/// `numpy.random._generator`
pub static GENERATOR: Module = Module::new(c"numpy.random._generator", &[GENERATOR_ENTRIES]);

#[rustfmt::skip]
static GENERATOR_ENTRIES: &[Entry] = &[
    import(c"__builtins__", "builtins", ""),
    class(c"Generator", &generator::GENERATOR),
    object(c"__pyx_unpickle_Enum", generator::unpickle_enum),
    import(c"operator", "operator", ""),
    import(c"warnings", "warnings", ""),
    import(c"Sequence", "collections.abc", "Sequence"),
    import(c"np", "numpy", ""),
    import(c"normalize_axis_index", "numpy.lib.array_utils", "normalize_axis_index"),
    import(c"PCG64", "numpy.random._pcg64", "PCG64"),
    object(c"default_rng", generator::default_rng),
    object(c"__test__", |py| docs::GENERATOR.tests(py)),
];

/// `numpy.random.mtrand`
pub static MTRAND: Module = Module::new(c"numpy.random.mtrand", &[MTRAND_ENTRIES]);

#[rustfmt::skip]
static MTRAND_ENTRIES: &[Entry] = &[
    import(c"__builtins__", "builtins", ""),
    class(c"RandomState", &mtrand::RANDOM_STATE),
    import(c"operator", "operator", ""),
    import(c"warnings", "warnings", ""),
    import(c"Sequence", "collections.abc", "Sequence"),
    import(c"np", "numpy", ""),
    import(c"_MT19937", "numpy.random._mt19937", "MT19937"),
    object(c"_rand", mtrand::global),
    object(c"beta", |py| mtrand::method(py, "beta")),
    object(c"binomial", |py| mtrand::method(py, "binomial")),
    object(c"bytes", |py| mtrand::method(py, "bytes")),
    object(c"chisquare", |py| mtrand::method(py, "chisquare")),
    object(c"choice", |py| mtrand::method(py, "choice")),
    object(c"dirichlet", |py| mtrand::method(py, "dirichlet")),
    object(c"exponential", |py| mtrand::method(py, "exponential")),
    object(c"f", |py| mtrand::method(py, "f")),
    object(c"gamma", |py| mtrand::method(py, "gamma")),
    object(c"get_state", |py| mtrand::method(py, "get_state")),
    object(c"geometric", |py| mtrand::method(py, "geometric")),
    object(c"gumbel", |py| mtrand::method(py, "gumbel")),
    object(c"hypergeometric", |py| mtrand::method(py, "hypergeometric")),
    object(c"laplace", |py| mtrand::method(py, "laplace")),
    object(c"logistic", |py| mtrand::method(py, "logistic")),
    object(c"lognormal", |py| mtrand::method(py, "lognormal")),
    object(c"logseries", |py| mtrand::method(py, "logseries")),
    object(c"multinomial", |py| mtrand::method(py, "multinomial")),
    object(c"multivariate_normal", |py| mtrand::method(py, "multivariate_normal")),
    object(c"negative_binomial", |py| mtrand::method(py, "negative_binomial")),
    object(c"noncentral_chisquare", |py| mtrand::method(py, "noncentral_chisquare")),
    object(c"noncentral_f", |py| mtrand::method(py, "noncentral_f")),
    object(c"normal", |py| mtrand::method(py, "normal")),
    object(c"pareto", |py| mtrand::method(py, "pareto")),
    object(c"permutation", |py| mtrand::method(py, "permutation")),
    object(c"poisson", |py| mtrand::method(py, "poisson")),
    object(c"power", |py| mtrand::method(py, "power")),
    object(c"rand", |py| mtrand::method(py, "rand")),
    object(c"randint", |py| mtrand::method(py, "randint")),
    object(c"randn", |py| mtrand::method(py, "randn")),
    object(c"random", |py| mtrand::method(py, "random")),
    object(c"random_integers", |py| mtrand::method(py, "random_integers")),
    object(c"random_sample", |py| mtrand::method(py, "random_sample")),
    object(c"rayleigh", |py| mtrand::method(py, "rayleigh")),
    object(c"set_state", |py| mtrand::method(py, "set_state")),
    object(c"shuffle", |py| mtrand::method(py, "shuffle")),
    object(c"standard_cauchy", |py| mtrand::method(py, "standard_cauchy")),
    object(c"standard_exponential", |py| mtrand::method(py, "standard_exponential")),
    object(c"standard_gamma", |py| mtrand::method(py, "standard_gamma")),
    object(c"standard_normal", |py| mtrand::method(py, "standard_normal")),
    object(c"standard_t", |py| mtrand::method(py, "standard_t")),
    object(c"triangular", |py| mtrand::method(py, "triangular")),
    object(c"uniform", |py| mtrand::method(py, "uniform")),
    object(c"vonmises", |py| mtrand::method(py, "vonmises")),
    object(c"wald", |py| mtrand::method(py, "wald")),
    object(c"weibull", |py| mtrand::method(py, "weibull")),
    object(c"zipf", |py| mtrand::method(py, "zipf")),
    object(c"seed", mtrand::function::<0>),
    object(c"get_bit_generator", mtrand::function::<1>),
    object(c"set_bit_generator", mtrand::function::<2>),
    object(c"sample", mtrand::function::<3>),
    object(c"ranf", mtrand::function::<4>),
    object(c"__all__", |py| names(py, &["RandomState", "beta", "binomial", "bytes", "chisquare", "choice", "dirichlet", "exponential", "f", "gamma", "geometric", "get_bit_generator", "get_state", "gumbel", "hypergeometric", "laplace", "logistic", "lognormal", "logseries", "multinomial", "multivariate_normal", "negative_binomial", "noncentral_chisquare", "noncentral_f", "normal", "pareto", "permutation", "poisson", "power", "rand", "randint", "randn", "random", "random_integers", "random_sample", "ranf", "rayleigh", "sample", "seed", "set_bit_generator", "set_state", "shuffle", "standard_cauchy", "standard_exponential", "standard_gamma", "standard_normal", "standard_t", "triangular", "uniform", "vonmises", "wald", "weibull", "zipf"])),
    object(c"__test__", |py| docs::MTRAND.tests(py)),
];

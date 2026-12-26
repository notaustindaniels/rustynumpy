//! The classes `MT19937`, `PCG64`, `PCG64DXSM`, `Philox` and `SFC64` (`random/_mt19937.pyx`,
//! `random/_pcg64.pyx`, `random/_philox.pyx`, `random/_sfc64.pyx`).

use std::ffi::CStr;
use std::sync::Arc;

use num_bigint::BigInt;
use pyo3::exceptions::{PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyTuple};
use rustynumpy_core::Result as CoreResult;
use rustynumpy_core::args::Casting;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::DType;
use rustynumpy_core::element::Element;
use rustynumpy_random::bitgen::{
    self, BitGenerator as Engine, BitGeneratorState, ISeedSequence, LegacySeed, Mt19937State,
    Pcg64State, PhiloxState, Seed, Sfc64State,
};

use super::bit_generator::{BIT_GENERATOR, NEW, SEED, this};
use super::convert::{self, elements, int, int64, uint32, uint64};
use super::cyfunction::{Call, Function, Parameters, Scope};
use super::docs::{self, Docs};
use super::seed_sequence::{no_keywords, seed_items_u64, seed_words_u32, seed_words_u64};
use crate::runtime::{Method, Object, OrRaise, Property, StaticType, TypeBuilder, slot};
use crate::{array, coerce};

/// Words that a seed sequence has generated, as the source of a generator's state.
#[derive(Debug)]
struct Words {
    halves: Vec<u32>,
    words: Vec<u64>,
}

impl ISeedSequence for Words {
    fn generate_state_u32(&self, _: usize) -> CoreResult<Vec<u32>> {
        Ok(self.halves.clone())
    }
    fn generate_state_u64(&self, _: usize) -> CoreResult<Vec<u64>> {
        Ok(self.words.clone())
    }
}

fn seed(halves: Vec<u32>, words: Vec<u64>) -> Seed {
    let words: Arc<dyn ISeedSequence> = Arc::new(Words { halves, words });
    Seed::from(words)
}

/// What the classes have in common. `state` is `Property::new(c"state", getter, setter)`.
struct Class {
    name: &'static CStr,
    docs: Docs,
    scope: &'static Scope,
    methods: &'static [Function],
    state: Property,
}

impl Class {
    fn build<'py>(
        self,
        py: Python<'py>,
        init: crate::runtime::Slot,
    ) -> PyResult<Bound<'py, pyo3::types::PyType>> {
        let name = self.scope.class.unwrap_or_default();
        let state = [self.state.doc(self.docs.text(&format!("{name}.state")))];
        let builder = TypeBuilder::new(self.name)
            .instances_of::<super::bit_generator::BitGenerator>()
            .base(&BIT_GENERATOR.get(py)?)
            .subclassable()
            .doc(self.docs.text(name))
            .slots(&[NEW, init])
            .methods(PICKLING)
            .properties(&state);
        self.scope.methods(builder, py, self.methods)?.build(py)
    }
}

macro_rules! scope {
    ($static:ident, $class:ident, $name:literal, $file:literal, $docs:ident) => {
        pub static $static: Scope = Scope {
            class: Some($name),
            owner: Some(&$class),
            module: concat!("numpy.random.", $file),
            file: concat!("numpy/random/", $file, ".pyx"),
            docs: &docs::$docs,
        };
    };
}
scope!(MT19937_SCOPE, MT19937, "MT19937", "_mt19937", MT19937);
scope!(PCG64_SCOPE, PCG64, "PCG64", "_pcg64", PCG64);
scope!(PCG64DXSM_SCOPE, PCG64DXSM, "PCG64DXSM", "_pcg64", PCG64);
scope!(PHILOX_SCOPE, PHILOX, "Philox", "_philox", PHILOX);
scope!(SFC64_SCOPE, SFC64, "SFC64", "_sfc64", SFC64);

// ---------------------------------------------------------------------------------------------
// pickling, which Cython refuses for classes with C structures; `BitGenerator` does it itself

fn no_pickling() -> PyErr {
    PyTypeError::new_err("self._bitgen cannot be converted to a Python object for pickling")
}

static PICKLING: &[Method] = &[
    Method::fastcall_keywords(c"__reduce_cython__", |_, args| {
        if !args.positional().is_empty() {
            return Err(PyTypeError::new_err(format!(
                "__reduce_cython__() takes exactly 0 positional arguments ({} given)",
                args.positional().len()
            )));
        }
        no_keywords("__reduce_cython__", args)?;
        Err(no_pickling())
    }),
    Method::fastcall_keywords(c"__setstate_cython__", |_, args| {
        let given = args.positional().len();
        if given + args.keyword_values().len() != 1 {
            return Err(PyTypeError::new_err(format!(
                "__setstate_cython__() takes exactly 1 positional argument ({given} given)"
            )));
        }
        if given == 0 && !args.keyword_name(0).eq("__pyx_state")? {
            no_keywords("__setstate_cython__", args)?;
        }
        Err(no_pickling())
    }),
];

/// The same as functions of the modules, one pair for each module.
static MODULE_PICKLING: [Function; 2] = [
    Function::new("__reduce_cython__", "self", |_, _| Err(no_pickling())),
    Function::new("__setstate_cython__", "self, __pyx_state", |_, _| Err(no_pickling())),
];

/// A function of [`MODULE_PICKLING`] for the module of a class.
pub fn pickling<'py>(py: Python<'py>, class: &Scope, index: usize) -> PyResult<Object<'py>> {
    Scope { owner: None, ..*class }.object(py, &MODULE_PICKLING[index])
}

// ---------------------------------------------------------------------------------------------
// state dictionaries

/// Check a dictionary with a state: `kind` is what NumPy calls the generator in the error.
fn check_state<'a, 'py>(
    slf: &Object<'py>,
    value: &'a Object<'py>,
    kind: &str,
) -> PyResult<&'a Bound<'py, PyDict>> {
    let Ok(state) = value.cast::<PyDict>() else {
        return Err(PyTypeError::new_err("state must be a dict"));
    };
    let py = slf.py();
    let given = value.call_method1(intern!(py, "get"), (intern!(py, "bit_generator"), ""))?;
    let class = slf.get_type().name()?;
    if given.ne(&class)? {
        return Err(PyValueError::new_err(format!("state must be for a {class} {kind}")));
    }
    Ok(state)
}

/// The value that a property is set to: none of these can be deleted.
fn given<'a, 'py>(value: Option<&'a Object<'py>>) -> PyResult<&'a Object<'py>> {
    value.ok_or_else(|| PyNotImplementedError::new_err("__del__"))
}

fn state_dict<'py>(slf: &Object<'py>, state: Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let made = PyDict::new(slf.py());
    made.set_item("bit_generator", slf.get_type().name()?)?;
    made.set_item("state", state)?;
    Ok(made)
}

fn finish<'py>(made: Bound<'py, PyDict>, has_uint32: i32, uinteger: u32) -> PyResult<Object<'py>> {
    made.set_item("has_uint32", has_uint32)?;
    made.set_item("uinteger", uinteger)?;
    Ok(made.into_any())
}

/// The state of a generator, read with the lock held.
fn current<T: Engine>(slf: &Object<'_>) -> PyResult<BitGeneratorState> {
    let this = this(slf);
    this.locked(slf.py(), || this.with_engine(|engine: &mut T| engine.state()))
}

fn restore<T: Engine>(slf: &Object<'_>, state: &BitGeneratorState) -> PyResult<()> {
    this(slf).with_engine(|engine: &mut T| engine.set_state(state))?.or_raise()
}

fn array_of<'py, T: Element>(py: Python<'py>, values: &[T]) -> PyResult<Object<'py>> {
    array::new(py, NdArray::from_slice(values))
}

/// Read `N` items from any object with `__getitem__`.
fn items<T: Copy + Default, const N: usize>(
    from: &Object<'_>,
    convert: fn(&Object<'_>) -> PyResult<T>,
) -> PyResult<[T; N]> {
    let mut made = [T::default(); N];
    for (i, item) in made.iter_mut().enumerate() {
        *item = convert(&from.get_item(i)?)?;
    }
    Ok(made)
}

/// The value that an element of a `uint64` array gets for an object.
fn stored_u64(value: &Object<'_>) -> PyResult<u64> {
    let element = coerce::element(&DType::U64, value)?;
    Ok(elements::<u64>(&element).next().unwrap_or_default())
}

/// `self.__class__()` with the state of `self`.
fn twin<'py>(slf: &Object<'py>, class: &StaticType) -> PyResult<Object<'py>> {
    let made = slf.getattr(intern!(slf.py(), "__class__"))?.call0()?;
    if !class.is_instance(&made) {
        let (made, wanted) = (made.get_type().name()?, class.get(slf.py())?.name()?);
        let message = format!("Cannot convert {made} to {wanted}");
        return Err(PyTypeError::new_err(message));
    }
    let name = intern!(slf.py(), "state");
    made.setattr(name, slf.getattr(name)?)?;
    Ok(made)
}

/// `wrap_int(value, bits)`: any number that has `&`.
fn wrapped(value: &Object<'_>, bits: u32) -> PyResult<BigInt> {
    let mask: BigInt = (BigInt::from(1) << bits) - 1;
    value.bitand(mask)?.extract()
}

// ---------------------------------------------------------------------------------------------
// MT19937

/// `numpy.random._mt19937.MT19937`
pub static MT19937: StaticType = StaticType::new(|py| {
    static METHODS: [Function; 2] = [
        Function::new("_legacy_seeding", "seed", |slf, call| {
            legacy_seeding(slf, call)?;
            Ok(call.py().None().into_bound(call.py()))
        }),
        Function::new("jumped", "jumps=1", |slf, call| {
            let jumps = call.get(0).map_or(Ok(1), int64)?;
            let made = twin(slf, &MT19937)?;
            this(&made)
                .with_engine(|engine: &mut bitgen::MT19937| {
                    let mut ahead = engine.jumped(jumps)?;
                    ahead.set_seed_seq(None);
                    *engine = ahead;
                    Ok(())
                })?
                .or_raise()?;
            Ok(made)
        }),
    ];
    Class {
        name: c"numpy.random._mt19937.MT19937",
        docs: docs::MT19937,
        scope: &MT19937_SCOPE,
        methods: &METHODS,
        state: Property::new(c"state", get_mt19937, |slf, value| set_mt19937(slf, given(value)?)),
    }
    .build(
        py,
        slot::tp_init(|slf, args, kwargs| {
            SEED.init(args, kwargs, |call| {
                let this = this(slf);
                this.init(slf, call.get(0))?;
                let words = seed_words_u32(&this.seed_seq(slf.py()), 624)?;
                this.install(bitgen::MT19937::new(seed(words, vec![])).or_raise()?)
            })
        }),
    )
});

fn get_mt19937<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let BitGeneratorState::MT19937(state) = current::<bitgen::MT19937>(slf)? else {
        unreachable!("the state of a MT19937");
    };
    let made = PyDict::new(slf.py());
    made.set_item("key", array_of(slf.py(), &state.key[..])?)?;
    made.set_item("pos", state.pos)?;
    Ok(state_dict(slf, made)?.into_any())
}

fn set_mt19937<'py>(slf: &Object<'py>, value: &Object<'py>) -> PyResult<()> {
    let mut value = value.clone();
    // The state as `RandomState.get_state` returns it.
    if let Ok(tuple) = value.cast::<PyTuple>() {
        if tuple.get_item(0)?.ne("MT19937")? || ![3, 5].contains(&tuple.len()) {
            return Err(PyValueError::new_err("state is not a legacy MT19937 state"));
        }
        let state = PyDict::new(slf.py());
        state.set_item("key", tuple.get_item(1)?)?;
        state.set_item("pos", tuple.get_item(2)?)?;
        let made = PyDict::new(slf.py());
        made.set_item("bit_generator", "MT19937")?;
        made.set_item("state", state)?;
        value = made.into_any();
    }
    check_state(slf, &value, "PRNG")?;
    let state = value.get_item("state")?;
    let key = state.get_item("key")?;
    this(slf).locked(slf.py(), || {
        let words = match array::extract(&key) {
            Some(array) if array.ndim() == 1 && array.dtype().is_same(&DType::U32) => {
                elements::<u32>(&array).take(624).collect()
            }
            _ => Vec::new(),
        };
        let words = match words.len() {
            624 => words,
            _ => items::<u32, 624>(&key, uint32)?.to_vec(),
        };
        let pos = int(&state.get_item("pos")?)?;
        let state = Mt19937State::new(&words, pos as isize).or_raise()?;
        restore::<bitgen::MT19937>(slf, &BitGeneratorState::MT19937(state))
    })
}

/// The way `np.random.seed` treats its argument.
fn legacy_seeding<'py>(slf: &Object<'py>, call: &Call<'_, 'py>) -> PyResult<()> {
    let (py, this) = (slf.py(), this(slf));
    this.locked(py, || {
        let seed = match call.given(0) {
            None => LegacySeed::Os,
            Some(seed) => {
                let squeeze = seed.getattr_opt(intern!(py, "squeeze"))?;
                let seed = squeeze.map_or_else(|| Ok(seed.clone()), |squeeze| squeeze.call0())?;
                // SAFETY: a valid object.
                let index = unsafe {
                    let index = pyo3::ffi::PyNumber_Index(seed.as_ptr());
                    Bound::from_owned_ptr_or_err(py, index)
                };
                match index {
                    Ok(index) => LegacySeed::Int(index.extract()?),
                    Err(error) if error.is_instance_of::<PyTypeError>(py) => legacy_array(&seed)?,
                    Err(error) => return Err(error),
                }
            }
        };
        this.with_engine(|engine: &mut bitgen::MT19937| {
            engine.legacy_seeding(seed)?;
            engine.set_seed_seq(None);
            Ok(())
        })?
        .or_raise()?;
        this.forget_seed_seq(py);
        Ok(())
    })
}

fn legacy_array(seed: &Object<'_>) -> PyResult<LegacySeed> {
    let array = coerce::to_array(seed, None)?;
    if array.size() == 0 {
        return Err(PyValueError::new_err("Seed must be non-empty"));
    }
    let array = convert::cast(&array, &DType::I64, Casting::Safe)?;
    if array.ndim() != 1 {
        return Err(PyValueError::new_err("Seed array must be 1-d"));
    }
    Ok(LegacySeed::Array(elements(&array).collect()))
}

// ---------------------------------------------------------------------------------------------
// PCG64 and PCG64DXSM

macro_rules! pcg64 {
    ($class:ident, $name:literal, $scope:ident) => {
        #[doc = concat!("`", $name, "`")]
        pub static $class: StaticType = StaticType::new(|py| {
            static METHODS: [Function; 2] = [
                Function::new("jumped", "jumps=1", |slf, call| {
                    let made = twin(slf, &$class)?;
                    // The golden ratio minus one, times 2**128.
                    let step = BigInt::from(0x9e3779b97f4a7c15f39cc0605cedc835u128);
                    let jumps = match call.get(0) {
                        Some(jumps) => call.py().get_type::<PyInt>().call1((jumps,))?.extract()?,
                        None => BigInt::from(1),
                    };
                    made.call_method1(intern!(call.py(), "advance"), (step * jumps,))?;
                    Ok(made)
                }),
                Function::new("advance", "delta", |slf, call| {
                    let delta = wrapped(call.required(0), 128)?;
                    let this = this(slf);
                    this.locked(call.py(), || {
                        this.with_engine(|engine: &mut bitgen::$class| engine.advance(delta))?
                            .or_raise()
                    })?;
                    Ok(slf.clone())
                }),
            ];
            Class {
                name: match CStr::from_bytes_with_nul(concat!($name, "\0").as_bytes()) {
                    Ok(name) => name,
                    Err(_) => unreachable!("one NUL at the end"),
                },
                docs: docs::PCG64,
                scope: &$scope,
                methods: &METHODS,
                state: Property::new(
                    c"state",
                    |slf| match current::<bitgen::$class>(slf)? {
                        BitGeneratorState::$class(state) => pcg64_dict(slf, &state),
                        _ => unreachable!("the state of this class"),
                    },
                    |slf, value| {
                        let state = pcg64_state(slf, given(value)?)?;
                        this(slf).locked(slf.py(), || {
                            restore::<bitgen::$class>(slf, &BitGeneratorState::$class(state))
                        })
                    },
                ),
            }
            .build(
                py,
                slot::tp_init(|slf, args, kwargs| {
                    SEED.init(args, kwargs, |call| {
                        let this = this(slf);
                        this.init(slf, call.get(0))?;
                        let words = seed_words_u64(&this.seed_seq(slf.py()), 4)?;
                        this.install(bitgen::$class::new(seed(vec![], words)).or_raise()?)
                    })
                }),
            )
        });
    };
}
pcg64!(PCG64, "numpy.random._pcg64.PCG64", PCG64_SCOPE);
pcg64!(PCG64DXSM, "numpy.random._pcg64.PCG64DXSM", PCG64DXSM_SCOPE);

fn pcg64_dict<'py>(slf: &Object<'py>, state: &Pcg64State) -> PyResult<Object<'py>> {
    let made = PyDict::new(slf.py());
    made.set_item("state", state.state)?;
    made.set_item("inc", state.inc)?;
    finish(state_dict(slf, made)?, state.has_uint32, state.uinteger)
}

fn pcg64_state<'py>(slf: &Object<'py>, value: &Object<'py>) -> PyResult<Pcg64State> {
    check_state(slf, value, "RNG")?;
    let wide = |name: &str| -> PyResult<u128> {
        let modulus: BigInt = BigInt::from(1) << 64;
        let modulus = modulus.into_pyobject(slf.py())?;
        let get = || value.get_item("state")?.get_item(name);
        let hi = stored_u64(&get()?.floor_div(&modulus)?)?;
        let lo = stored_u64(&get()?.rem(&modulus)?)?;
        Ok((hi as u128) << 64 | lo as u128)
    };
    Ok(Pcg64State {
        state: wide("state")?,
        inc: wide("inc")?,
        has_uint32: int(&value.get_item("has_uint32")?)?,
        uinteger: uint32(&value.get_item("uinteger")?)?,
    })
}

// ---------------------------------------------------------------------------------------------
// Philox

/// `numpy.random._philox.Philox`
pub static PHILOX: StaticType = StaticType::new(|py| {
    static PARAMETERS: Parameters = Parameters::new("seed=None, counter=None, key=None");
    static METHODS: [Function; 2] = [
        Function::new("jumped", "jumps=1", |slf, call| {
            let made = twin(slf, &PHILOX)?;
            let step: BigInt = BigInt::from(1) << 128;
            let delta = match call.get(0) {
                Some(jumps) => jumps.mul(step)?,
                None => step.into_pyobject(call.py())?.into_any(),
            };
            made.call_method1(intern!(call.py(), "advance"), (delta,))?;
            Ok(made)
        }),
        Function::new("advance", "delta", |slf, call| {
            let delta = wrapped(call.required(0), 256)?;
            let this = this(slf);
            this.locked(call.py(), || {
                this.with_engine(|engine: &mut bitgen::Philox| engine.advance(delta))?.or_raise()
            })?;
            Ok(slf.clone())
        }),
    ];
    Class {
        name: c"numpy.random._philox.Philox",
        docs: docs::PHILOX,
        scope: &PHILOX_SCOPE,
        methods: &METHODS,
        state: Property::new(c"state", get_philox, |slf, value| set_philox(slf, given(value)?)),
    }
    .build(
        py,
        slot::tp_init(|slf, args, kwargs| {
            PARAMETERS.init(args, kwargs, |call| init_philox(slf, call))
        }),
    )
});

fn init_philox<'py>(slf: &Object<'py>, call: &Call<'_, 'py>) -> PyResult<()> {
    let (py, this) = (slf.py(), this(slf));
    if call.given(0).is_some() && call.given(2).is_some() {
        return Err(PyValueError::new_err("seed and key cannot be both used"));
    }
    this.init(slf, call.get(0))?;
    let key: [u64; 2] = match call.given(2) {
        Some(key) => {
            let key = int_to_array(key, "key")?;
            this.forget_seed_seq(py);
            key
        }
        None => seed_items_u64(&this.seed_seq(py), 2)?.try_into().unwrap_or_default(),
    };
    let counter = match call.given(1) {
        Some(counter) => int_to_array(counter, "counter")?,
        None => [0; 4],
    };
    let mut engine = bitgen::Philox::new(seed(vec![], key.to_vec())).or_raise()?;
    let BitGeneratorState::Philox(state) = engine.state() else {
        unreachable!("the state of a Philox");
    };
    engine.set_state(&BitGeneratorState::Philox(PhiloxState { counter, ..state })).or_raise()?;
    this.install(engine)
}

/// `int_to_array`: a large integer as `N` words of 64 bits, or an array with them.
fn int_to_array<const N: usize>(value: &Object<'_>, name: &str) -> PyResult<[u64; N]> {
    let py = value.py();
    let plain = value.is_instance_of::<PyInt>();
    let array = if plain { None } else { Some(coerce::to_array(value, None)?) };
    let Some(array) = array.filter(|array| array.ndim() > 0) else {
        let value: BigInt = py.get_type::<PyInt>().call1((value,))?.extract()?;
        let bits = N * 64;
        let (sign, digits) = value.to_u64_digits();
        if sign == num_bigint::Sign::Minus || digits.len() > N {
            return Err(PyValueError::new_err(format!(
                "{name} must be positive and less than 2**{bits}."
            )));
        }
        let mut words = [0; N];
        words[..digits.len()].copy_from_slice(&digits);
        return Ok(words);
    };
    let array = convert::cast(&array, &DType::U64, Casting::Unsafe)?;
    if array.shape() != [N] {
        return Err(PyValueError::new_err(format!(
            "{name} must have {N} elements when using array form"
        )));
    }
    let mut words = [0; N];
    words.iter_mut().zip(elements(&array)).for_each(|(word, value)| *word = value);
    Ok(words)
}

fn get_philox<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let BitGeneratorState::Philox(state) = current::<bitgen::Philox>(slf)? else {
        unreachable!("the state of a Philox");
    };
    let inner = PyDict::new(py);
    inner.set_item("counter", array_of(py, &state.counter)?)?;
    inner.set_item("key", array_of(py, &state.key)?)?;
    let made = state_dict(slf, inner)?;
    made.set_item("buffer", array_of(py, &state.buffer)?)?;
    made.set_item("buffer_pos", state.buffer_pos)?;
    finish(made, state.has_uint32, state.uinteger)
}

fn set_philox<'py>(slf: &Object<'py>, value: &Object<'py>) -> PyResult<()> {
    check_state(slf, value, "PRNG")?;
    this(slf).locked(slf.py(), || {
        let state = value.get_item("state")?;
        let counter = items(&state.get_item("counter")?, uint64)?;
        let key = items(&state.get_item("key")?, uint64)?;
        let buffer = items(&value.get_item("buffer")?, uint64)?;
        let has_uint32 = int(&value.get_item("has_uint32")?)?;
        let uinteger = uint32(&value.get_item("uinteger")?)?;
        let buffer_pos = int(&value.get_item("buffer_pos")?)?;
        // NumPy would read what is in front of the buffer.
        let buffer_pos = usize::try_from(buffer_pos).map_err(|_| {
            PyValueError::new_err(format!("buffer_pos must not be negative, but is {buffer_pos}"))
        })?;
        let state = PhiloxState { counter, key, buffer, buffer_pos, has_uint32, uinteger };
        restore::<bitgen::Philox>(slf, &BitGeneratorState::Philox(state))
    })
}

// ---------------------------------------------------------------------------------------------
// SFC64

/// `numpy.random._sfc64.SFC64`
pub static SFC64: StaticType = StaticType::new(|py| {
    Class {
        name: c"numpy.random._sfc64.SFC64",
        docs: docs::SFC64,
        scope: &SFC64_SCOPE,
        methods: &[],
        state: Property::new(c"state", get_sfc64, |slf, value| set_sfc64(slf, given(value)?)),
    }
    .build(
        py,
        slot::tp_init(|slf, args, kwargs| {
            SEED.init(args, kwargs, |call| {
                let this = this(slf);
                this.init(slf, call.get(0))?;
                let words = seed_words_u64(&this.seed_seq(slf.py()), 3)?;
                this.install(bitgen::SFC64::new(seed(vec![], words)).or_raise()?)
            })
        }),
    )
});

fn get_sfc64<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let BitGeneratorState::SFC64(state) = current::<bitgen::SFC64>(slf)? else {
        unreachable!("the state of a SFC64");
    };
    let made = PyDict::new(slf.py());
    made.set_item("state", array_of(slf.py(), &state.state)?)?;
    finish(state_dict(slf, made)?, state.has_uint32, state.uinteger)
}

fn set_sfc64<'py>(slf: &Object<'py>, value: &Object<'py>) -> PyResult<()> {
    if let Err(error) = check_state(slf, value, "RNG") {
        return Err(match error.is_instance_of::<PyValueError>(slf.py()) {
            // NumPy forgot to fill in the name.
            true => PyValueError::new_err("state must be for a {self.__class__.__name__} RNG"),
            false => error,
        });
    }
    let words = NdArray::zeros(4, DType::U64).or_raise()?;
    coerce::copy_object(&words, &value.get_item("state")?.get_item("state")?)?;
    let mut state = [0; 4];
    state.iter_mut().zip(elements(&words)).for_each(|(word, value)| *word = value);
    let has_uint32 = int(&value.get_item("has_uint32")?)?;
    let uinteger = uint32(&value.get_item("uinteger")?)?;
    this(slf).locked(slf.py(), || {
        let state = Sfc64State { state, has_uint32, uinteger };
        restore::<bitgen::SFC64>(slf, &BitGeneratorState::SFC64(state))
    })
}

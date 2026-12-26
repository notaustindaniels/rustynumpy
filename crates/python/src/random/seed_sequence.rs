//! `SeedSequence` and its interfaces (`random/bit_generator.pyx`).

use std::cell::Cell;

use num_bigint::BigInt;
use pyo3::exceptions::{
    PyAttributeError, PyNotImplementedError, PyOverflowError, PyTypeError, PyValueError,
};
use pyo3::ffi;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::pyclass::CompareOp;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyFloat, PyInt, PyList, PyRange, PyString, PyTuple, PyType};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::DType;
use rustynumpy_random::bitgen::{DEFAULT_POOL_SIZE, entropy_pool, words_from_pool};

use super::cell::ObjectCell;
use super::convert::{self, elements, index, int64, uint32};
use super::cyfunction::{Call, Function, Parameters, Scope};
use super::docs;
use crate::coerce::converters;
use crate::runtime::imports::Import;
use crate::runtime::types::{Visit, data, new_instance};
use crate::runtime::{
    Args, Method, Object, OrRaise, Payload, Property, StaticType, TypeBuilder, slot,
};
use crate::{array, dtype};

const FILE: &str = "numpy/random/bit_generator.pyx";
const MODULE: &str = "numpy.random.bit_generator";

/// Functions of a class in `bit_generator.pyx`.
pub(super) const fn scope(
    class: Option<&'static str>,
    owner: Option<&'static StaticType>,
) -> Scope {
    Scope { class, owner, module: MODULE, file: FILE, docs: &docs::BIT_GENERATOR }
}

/// Is the object an instance of a class in the namespace of `numpy`? That is not there while a
/// compiled module is loaded alone, and then has no instances.
fn is_numpy_instance(object: &Object<'_>, class: &str) -> PyResult<bool> {
    match object.py().import("numpy")?.getattr_opt(class)? {
        Some(class) => object.is_instance(&class),
        None => Ok(false),
    }
}

// ---------------------------------------------------------------------------------------------
// integers of any size as words

/// `_int_to_uint32_array`
fn words_of_int(value: &Object<'_>, words: &mut Vec<u32>) -> PyResult<()> {
    if value.lt(0)? {
        return Err(PyValueError::new_err("expected non-negative integer"));
    }
    if value.eq(0)? {
        words.push(0);
        return Ok(());
    }
    // SAFETY: a valid object.
    let value =
        unsafe { Bound::from_owned_ptr_or_err(value.py(), ffi::PyNumber_Long(value.as_ptr()))? };
    if !value.eq(0)? {
        words.extend(value.extract::<BigInt>()?.magnitude().iter_u32_digits());
    }
    Ok(())
}

/// `_coerce_to_uint32_array`
fn coerce_words(value: &Object<'_>, words: &mut Vec<u32>) -> PyResult<()> {
    let py = value.py();
    if let Some(array) = array::extract(value) {
        if array.ndim() == 1 && array.dtype().is_equivalent(&DType::U32) {
            words.extend(elements::<u32>(&native(&array)?));
            return Ok(());
        }
        if array.dtype().is_equivalent(&DType::U32) {
            if array.ndim() == 0 {
                let message = "zero-dimensional arrays cannot be concatenated";
                return Err(PyValueError::new_err(message));
            }
            return Err(PyValueError::new_err(format!(
                "all the input arrays must have same number of dimensions, but the array at index 0 \
                 has {} dimension(s) and the array at index 1 has 1 dimension(s)",
                array.ndim()
            )));
        }
        if array.ndim() == 1 && array.dtype().num().is_integer() {
            return words_of_integers(&array, words);
        }
    }
    let mut value = value.clone();
    if let Ok(text) = value.cast::<PyString>() {
        let shown = text.to_string_lossy();
        let int = py.get_type::<PyInt>();
        value = if shown.starts_with("0x") {
            int.call1((text, 16))?
        } else if shown.starts_with(|c: char| c.is_ascii_digit()) {
            int.call1((text,))?
        } else {
            return Err(PyValueError::new_err("unrecognized seed string"));
        };
    }
    if value.is_instance_of::<PyInt>() || is_numpy_instance(&value, "integer")? {
        return words_of_int(&value, words);
    }
    if value.is_instance_of::<PyFloat>() || is_numpy_instance(&value, "inexact")? {
        return Err(PyTypeError::new_err("seed must be integer"));
    }
    if value.len()? == 0 {
        return Ok(());
    }
    for item in value.try_iter()? {
        let item = item?;
        if !item.is_instance_of::<PyString>() && item.hasattr(intern!(py, "__len__"))? {
            let message = "SeedSequence does not accept nested sequences.";
            return Err(PyTypeError::new_err(message));
        }
        coerce_words(&item, words)?;
    }
    Ok(())
}

fn native(array: &NdArray) -> PyResult<NdArray> {
    array.astype(DType::builtin(array.dtype().num())).or_raise()
}

/// The elements of an array of integers, one after the other.
fn words_of_integers(array: &NdArray, words: &mut Vec<u32>) -> PyResult<()> {
    let array = native(array)?;
    if array.dtype().num().is_signed() {
        let array = array.astype(DType::I64).or_raise()?;
        if elements::<i64>(&array).any(|value| value < 0) {
            return Err(PyValueError::new_err("expected non-negative integer"));
        }
    }
    for value in elements::<u64>(&array.astype(DType::U64).or_raise()?) {
        words.push(value as u32);
        if value > u32::MAX as u64 {
            words.push((value >> 32) as u32);
        }
    }
    Ok(())
}

/// The functions of the module.
pub static FUNCTIONS: [Function; 5] = [
    Function::new("_int_to_uint32_array", "n", |_, call| {
        let mut words = Vec::new();
        words_of_int(call.required(0), &mut words)?;
        array::new(call.py(), NdArray::from_vec(words))
    }),
    Function::new("_coerce_to_uint32_array", "x", |_, call| {
        let value = call.required(0);
        if let Some(array) = array::extract(value)
            && array.dtype().is_equivalent(&DType::U32)
        {
            return array::new(call.py(), array.copy().or_raise()?);
        }
        let mut words = Vec::new();
        coerce_words(value, &mut words)?;
        array::new(call.py(), NdArray::from_vec(words))
    }),
    Function::new("__pyx_unpickle_SeedSequence", UNPICKLE, |_, call| {
        unpickle(
            call,
            &SEED_SEQUENCE,
            &[0x3eaa222, 0xc464c19, 0xf88304a],
            "entropy, n_children_spawned, pool, pool_size, spawn_key",
        )
    }),
    Function::new("__pyx_unpickle_SeedlessSeedSequence", UNPICKLE, |_, call| {
        unpickle(call, &SEEDLESS_SEED_SEQUENCE, &NO_FIELDS, "")
    }),
    Function::new("__pyx_unpickle_SeedlessSequence", UNPICKLE, |_, call| {
        unpickle(call, &SEEDLESS_SEQUENCE, &NO_FIELDS, "")
    }),
];
pub static FUNCTION_SCOPE: Scope = scope(None, None);

/// A function of the module.
pub fn function<'py, const INDEX: usize>(py: Python<'py>) -> PyResult<Object<'py>> {
    static MADE: [PyOnceLock<Py<PyAny>>; 5] = [const { PyOnceLock::new() }; 5];
    let made = MADE[INDEX]
        .get_or_try_init(py, || FUNCTION_SCOPE.object(py, &FUNCTIONS[INDEX]).map(Bound::unbind))?;
    Ok(made.bind(py).clone())
}

// ---------------------------------------------------------------------------------------------
// pickling, as Cython adds it to classes with simple fields

const UNPICKLE: &str = "__pyx_type, __pyx_checksum, __pyx_state";
/// What Cython calculates from the names of the fields, first the one it writes.
const NO_FIELDS: [i64; 3] = [0xe3b0c44, 0xda39a3e, 0xd41d8cd];

/// `__pyx_unpickle_*`
fn unpickle<'py>(
    call: &Call<'_, 'py>,
    class: &StaticType,
    checksums: &[i64; 3],
    fields: &str,
) -> PyResult<Object<'py>> {
    let py = call.py();
    let state = call.required(2);
    let checksum = int64(call.required(1))?;
    if !state.is_none() && !state.is_exact_instance_of::<PyTuple>() {
        return Err(PyTypeError::new_err(format!(
            "Argument '__pyx_state' has incorrect type (expected tuple, got {})",
            state.get_type().name()?
        )));
    }
    if !checksums.contains(&checksum) {
        let error = py.import("pickle")?.getattr("PickleError")?;
        let [a, b, c] = checksums;
        return Err(PyErr::from_value(error.call1((format!(
            "Incompatible checksums (0x{checksum:x} vs (0x{a:x}, 0x{b:x}, 0x{c:x}) = ({fields}))"
        ),))?));
    }
    let made = class.get(py)?.call_method1(intern!(py, "__new__"), (call.required(0),))?;
    if !state.is_none() {
        set_state(&made, state)?;
    }
    Ok(made)
}

/// The state that `__reduce_cython__` made, for all three classes.
fn set_state<'py>(slf: &Object<'py>, state: &Object<'py>) -> PyResult<()> {
    let py = slf.py();
    if state.is_none() {
        return Err(PyTypeError::new_err(
            "cannot pass None into a C function argument that is declared 'not None'",
        ));
    }
    let Ok(state) = state.cast_exact::<PyTuple>() else { return Err(expected_tuple(state)?) };
    let mut fields = 0;
    if let Some(this) = data::<SeedSequence>(slf) {
        this.entropy.set(py, Some(state.get_item(0)?));
        this.n_children_spawned.set(uint32(&state.get_item(1)?)?);
        this.pool.set(py, Some(state.get_item(2)?));
        this.pool_size.set(index(&state.get_item(3)?)?);
        let spawn_key = state.get_item(4)?;
        if !spawn_key.is_none() && !spawn_key.is_exact_instance_of::<PyTuple>() {
            return Err(expected_tuple(&spawn_key)?);
        }
        this.spawn_key.set(py, Some(spawn_key));
        fields = 5;
    }
    if state.len() > fields {
        // Instances of subclasses have attributes.
        let Some(dict) = slf.getattr_opt(intern!(py, "__dict__"))? else {
            return Err(PyAttributeError::new_err("This object has no __dict__"));
        };
        dict.call_method1(intern!(py, "update"), (state.get_item(fields)?,))?;
    }
    Ok(())
}

fn expected_tuple(given: &Object<'_>) -> PyResult<PyErr> {
    let given = given.get_type().name()?;
    Ok(PyTypeError::new_err(format!("Expected tuple, got {given}")))
}

/// `__reduce_cython__`
fn reduce<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let mut state = Vec::new();
    let (function, checksum) = if let Some(this) = data::<SeedSequence>(slf) {
        state.push(this.entropy.or_none(py));
        state.push(this.n_children_spawned.get().into_pyobject(py)?.into_any());
        state.push(this.pool.or_none(py));
        state.push(this.pool_size.get().into_pyobject(py)?.into_any());
        state.push(this.spawn_key.or_none(py));
        (function::<2>(py)?, 0x3eaa222)
    } else if SEEDLESS_SEED_SEQUENCE.is_instance(slf) {
        (function::<3>(py)?, NO_FIELDS[0])
    } else {
        (function::<4>(py)?, NO_FIELDS[0])
    };
    let mut later = state.len() == 5 && [0, 2, 4].iter().any(|&i| !state[i].is_none());
    if let Some(dict) = slf.getattr_opt(intern!(py, "__dict__"))? {
        state.push(dict);
        later = true;
    }
    let state = PyTuple::new(py, state)?;
    let class = slf.get_type();
    let made = match later {
        // The state can refer to the object itself.
        true => (function, (class, checksum, py.None()), state).into_pyobject(py)?,
        false => (function, (class, checksum, state)).into_pyobject(py)?,
    };
    Ok(made.into_any())
}

static PICKLING: [Function; 2] = [
    Function::new("__reduce_cython__", "", |slf, _| reduce(slf)),
    Function::new("__setstate_cython__", "__pyx_state", |slf, call| {
        set_state(slf, call.required(0))?;
        Ok(call.py().None().into_bound(call.py()))
    }),
];

/// `__reduce__` and `__setstate__` are methods as C has them, unlike those above.
static C_PICKLING: &[Method] = &[
    Method::fastcall_keywords(c"__reduce__", |slf, args| {
        if !args.positional().is_empty() {
            return Err(PyTypeError::new_err(format!(
                "__reduce_cython__() takes exactly 0 positional arguments ({} given)",
                args.positional().len()
            )));
        }
        no_keywords("__reduce_cython__", args)?;
        reduce(slf)
    }),
    Method::fastcall_keywords(c"__setstate__", |slf, args| {
        let keyword = match args.keywords().next() {
            Some((name, value)) if name.eq("__pyx_state")? => Some(value),
            _ => None,
        };
        let state = match (args.positional(), keyword) {
            ([state], None) => {
                no_keywords("__setstate_cython__", args)?;
                state
            }
            ([], Some(state)) if args.keyword_values().len() == 1 => state,
            (given, _) => {
                return Err(PyTypeError::new_err(format!(
                    "__setstate_cython__() takes exactly 1 positional argument ({} given)",
                    given.len()
                )));
            }
        };
        set_state(slf, state)?;
        Ok(slf.py().None().into_bound(slf.py()))
    }),
];

pub(super) fn no_keywords(function: &str, args: Args<'_, '_>) -> PyResult<()> {
    match args.keywords().next() {
        Some((name, _)) => Err(PyTypeError::new_err(format!(
            "{function}() got an unexpected keyword argument '{}'",
            name.str()?.to_string_lossy()
        ))),
        None => Ok(()),
    }
}

// ---------------------------------------------------------------------------------------------
// SeedSequence

/// An instance of `SeedSequence`.
pub struct SeedSequence {
    entropy: ObjectCell,
    spawn_key: ObjectCell,
    /// The array `pool`, which Python code can change.
    pool: ObjectCell,
    pool_size: Cell<isize>,
    n_children_spawned: Cell<u32>,
}

// SAFETY: the type is made with `instances_of`.
unsafe impl Payload for SeedSequence {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &SEED_SEQUENCE;
    const GC: bool = true;

    fn traverse(&self, visit: &mut Visit) {
        [&self.entropy, &self.spawn_key, &self.pool].iter().for_each(|cell| cell.traverse(visit));
    }
    fn clear(&self) {
        [&self.entropy, &self.spawn_key, &self.pool].iter().for_each(|cell| cell.clear());
    }
}

/// `numpy.random.bit_generator.SeedSequence`
pub static SEED_SEQUENCE: StaticType = StaticType::new(|py| {
    static SCOPE: Scope = scope(Some("SeedSequence"), Some(&SEED_SEQUENCE));
    static PARAMETERS: Parameters =
        Parameters::new("entropy=None, *, spawn_key=(), pool_size=4, n_children_spawned=0");
    let builder = TypeBuilder::new(c"numpy.random.bit_generator.SeedSequence")
        .instances_of::<SeedSequence>()
        .subclassable()
        .doc(docs::BIT_GENERATOR.text("SeedSequence"))
        .slots(&[
            slot::tp_new(|class, _, _| {
                let empty = SeedSequence {
                    entropy: ObjectCell::empty(),
                    spawn_key: ObjectCell::empty(),
                    pool: ObjectCell::empty(),
                    pool_size: Cell::new(0),
                    n_children_spawned: Cell::new(0),
                };
                new_instance(class.py(), Some(class), empty)
            }),
            slot::tp_init(|slf, args, kwargs| {
                PARAMETERS.init(args, kwargs, |call| this(slf).init(call))
            }),
            slot::tp_repr(repr),
        ])
        .properties(PROPERTIES)
        .methods(C_PICKLING);
    let builder = SCOPE.methods(builder, py, &METHODS)?;
    let class = SCOPE.methods(builder, py, &PICKLING)?.build(py)?;
    register(&class)?;
    Ok(class)
});

fn this<'a>(slf: &'a Object<'_>) -> &'a SeedSequence {
    match data(slf) {
        Some(this) => this,
        None => unreachable!("the type of `self` is checked"),
    }
}

static METHODS: [Function; 2] = [
    Function::new("generate_state", "n_words, dtype=np.uint32", |slf, call| {
        let wide = match call.get(1) {
            Some(wanted) => {
                let wanted = dtype::from_object(wanted)?;
                if !wanted.is_equivalent(&DType::U32) && !wanted.is_equivalent(&DType::U64) {
                    let message = "only support uint32 or uint64";
                    return Err(PyValueError::new_err(message));
                }
                wanted.is_equivalent(&DType::U64)
            }
            None => false,
        };
        let mut n_words = call.required(0).clone();
        if wide {
            n_words = n_words.mul(2)?;
        }
        array::make::lengths(&converters::shape(&n_words)?)?;
        let words = this(slf).words(call.py(), index(&n_words)? as usize)?;
        let made = match wide {
            true => NdArray::from_vec(pairs(&words)),
            false => NdArray::from_vec(words),
        };
        array::new(call.py(), made)
    }),
    Function::new("spawn", "n_children", |slf, call| {
        let (py, this) = (call.py(), this(slf));
        let n_children = call.required(0);
        if n_children.lt(0)? {
            return Err(PyValueError::new_err("n_children must be non-negative"));
        }
        let first = this.n_children_spawned.get();
        // NumPy never stops counting if the end does not fit.
        let end = u32::try_from(index(n_children)?).ok().and_then(|n| first.checked_add(n));
        let too_many = || PyOverflowError::new_err("value too large to convert to uint32_t");
        let end = end.ok_or_else(too_many)?;
        let made = PyList::empty(py);
        for i in first..end {
            let kwargs = PyDict::new(py);
            let key = this.spawn_key.or_none(py).add(PyTuple::new(py, [i])?)?;
            kwargs.set_item(intern!(py, "spawn_key"), key)?;
            kwargs.set_item(intern!(py, "pool_size"), this.pool_size.get())?;
            made.append(slf.get_type().call((this.entropy.or_none(py),), Some(&kwargs))?)?;
        }
        let spawned = this.n_children_spawned.get().checked_add(end - first);
        this.n_children_spawned.set(spawned.ok_or_else(too_many)?);
        Ok(made.into_any())
    }),
];

/// Words of 64 bits, the lower half first.
fn pairs(words: &[u32]) -> Vec<u64> {
    words.as_chunks::<2>().0.iter().map(|&[lo, hi]| lo as u64 | (hi as u64) << 32).collect()
}

static PROPERTIES: &[Property] = &[
    Property::read_only(c"state", |slf| {
        let made = PyDict::new(slf.py());
        for name in ["entropy", "spawn_key", "pool_size", "n_children_spawned"] {
            let value = slf.getattr(name)?;
            if !value.is_none() {
                made.set_item(name, value)?;
            }
        }
        Ok(made.into_any())
    }),
    Property::read_only(c"entropy", |slf| Ok(this(slf).entropy.or_none(slf.py()))),
    Property::read_only(c"spawn_key", |slf| Ok(this(slf).spawn_key.or_none(slf.py()))),
    Property::read_only(c"pool_size", |slf| {
        Ok(this(slf).pool_size.get().into_pyobject(slf.py())?.into_any())
    }),
    Property::read_only(c"pool", |slf| Ok(this(slf).pool.or_none(slf.py()))),
    Property::read_only(c"n_children_spawned", |slf| {
        Ok(this(slf).n_children_spawned.get().into_pyobject(slf.py())?.into_any())
    }),
];

fn repr<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let (py, this) = (slf.py(), this(slf));
    let parts = PyList::empty(py);
    let line = |name: &str, value: Object<'py>| -> PyResult<()> {
        parts.append(format!("\n    {name}="))?;
        parts.append(value.repr()?)?;
        parts.append(",")
    };
    parts.append(slf.get_type().name()?)?;
    parts.append("(")?;
    line("entropy", this.entropy.or_none(py))?;
    let spawn_key = this.spawn_key.or_none(py);
    if spawn_key.is_truthy()? {
        line("spawn_key", spawn_key)?;
    }
    if this.pool_size.get() != DEFAULT_POOL_SIZE as isize {
        line("pool_size", this.pool_size.get().into_pyobject(py)?.into_any())?;
    }
    if this.n_children_spawned.get() != 0 {
        line("n_children_spawned", this.n_children_spawned.get().into_pyobject(py)?.into_any())?;
    }
    parts.append("\n)")?;
    PyString::new(py, "").call_method1(intern!(py, "join"), (parts,))
}

static RANDBITS: Import = Import::new("secrets", "randbits");

impl SeedSequence {
    fn init(&self, call: &Call<'_, '_>) -> PyResult<()> {
        let py = call.py();
        let default = || Ok(DEFAULT_POOL_SIZE.into_pyobject(py)?.into_any());
        let pool_size = call.get(2).map_or_else(default, |size| PyResult::Ok(size.clone()))?;
        if pool_size.rich_compare(DEFAULT_POOL_SIZE, CompareOp::Lt)?.is_truthy()? {
            return Err(PyValueError::new_err(format!(
                "The size of the entropy pool should be at least {DEFAULT_POOL_SIZE}"
            )));
        }
        let entropy = match call.given(0) {
            None => RANDBITS.get(py)?.call1((pool_size.mul(32)?,))?,
            Some(entropy) => {
                let known = entropy.is_instance_of::<PyInt>()
                    || entropy.is_instance_of::<PyList>()
                    || entropy.is_instance_of::<PyTuple>()
                    || entropy.is_instance_of::<PyRange>()
                    || array::is_array(entropy)
                    || is_numpy_instance(entropy, "integer")?;
                if !known {
                    return Err(PyTypeError::new_err(format!(
                        "SeedSequence expects int or sequence of ints for entropy not {}",
                        convert::formatted(entropy)?
                    )));
                }
                entropy.clone()
            }
        };
        let spawn_key = match call.get(1) {
            Some(key) => py.get_type::<PyTuple>().call1((key,))?.cast_into::<PyTuple>()?,
            None => PyTuple::empty(py),
        };
        let size = index(&pool_size)?;
        let spawned = call.get(3).map_or(Ok(0), uint32)?;
        self.entropy.set(py, Some(entropy.clone()));
        self.spawn_key.set(py, Some(spawn_key.clone().into_any()));
        self.pool_size.set(size);
        self.n_children_spawned.set(spawned);
        let pool = NdArray::zeros(size as usize, DType::U32).or_raise()?;
        self.pool.set(py, Some(array::new(py, pool.clone())?));

        let mut words = Vec::new();
        coerce_words(&entropy, &mut words)?;
        let mut key = Vec::new();
        coerce_words(spawn_key.as_any(), &mut key)?;
        if !key.is_empty() && words.len() < size as usize {
            // Without the padding a spawn key could be mistaken for entropy. Sequences without a
            // key stay unpadded because older NumPy versions did not pad.
            words.resize(size as usize, 0);
        }
        words.extend(key);
        let mixed = entropy_pool(&words, size as usize).or_raise()?;
        pool.assign(&NdArray::from_vec(mixed)).or_raise()
    }

    /// `n_words` words of 32 bits from the pool.
    fn words(&self, py: Python<'_>, n_words: usize) -> PyResult<Vec<u32>> {
        let pool = self.pool.or_none(py);
        let words = match array::extract(&pool) {
            Some(array) if array.ndim() == 1 && array.dtype().is_same(&DType::U32) => {
                elements::<u32>(&array).collect()
            }
            _ => pool.try_iter()?.map(|word| uint32(&word?)).collect::<PyResult<Vec<_>>>()?,
        };
        words_from_pool(&words, n_words).or_raise()
    }
}

/// `seed_seq.generate_state(n_words, np.uint32)`, for bit generators.
pub fn seed_words_u32(seed_seq: &Object<'_>, n_words: usize) -> PyResult<Vec<u32>> {
    let py = seed_seq.py();
    if SEED_SEQUENCE.is_exact(seed_seq) {
        return this(seed_seq).words(py, n_words);
    }
    let words = generate(seed_seq, n_words, &DType::U32)?;
    if let Some(array) = array::extract(&words)
        && array.ndim() == 1
        && array.dtype().is_same(&DType::U32)
        && array.size() >= n_words
    {
        return Ok(elements::<u32>(&array).take(n_words).collect());
    }
    // The first one is not used.
    let rest = (1..n_words).map(|i| uint32(&words.get_item(i)?));
    std::iter::once(Ok(0)).chain(rest).collect()
}

/// `seed_seq.generate_state(n_words, np.uint64)`, for bit generators that read the items.
pub fn seed_items_u64(seed_seq: &Object<'_>, n_words: usize) -> PyResult<Vec<u64>> {
    if SEED_SEQUENCE.is_exact(seed_seq) {
        return Ok(pairs(&this(seed_seq).words(seed_seq.py(), 2 * n_words)?));
    }
    let words = generate(seed_seq, n_words, &DType::U64)?;
    (0..n_words).map(|i| convert::uint64(&words.get_item(i)?)).collect()
}

/// The same for bit generators that read the memory of an array.
pub fn seed_words_u64(seed_seq: &Object<'_>, n_words: usize) -> PyResult<Vec<u64>> {
    if SEED_SEQUENCE.is_exact(seed_seq) {
        return Ok(pairs(&this(seed_seq).words(seed_seq.py(), 2 * n_words)?));
    }
    let words = generate(seed_seq, n_words, &DType::U64)?;
    let Some(array) = array::extract(&words) else {
        let given = words.get_type().name()?;
        let message = format!("Cannot convert {given} to numpy.ndarray");
        return Err(PyTypeError::new_err(message));
    };
    if !array.dtype().is_equivalent(&DType::U64) || array.size() < n_words {
        return Err(PyValueError::new_err(format!(
            "generate_state must return an array of {n_words} uint64 values"
        )));
    }
    Ok(elements::<u64>(&native(&array)?).take(n_words).collect())
}

fn generate<'py>(seed_seq: &Object<'py>, n_words: usize, wanted: &DType) -> PyResult<Object<'py>> {
    let py = seed_seq.py();
    let name = if wanted.is_same(&DType::U64) { "uint64" } else { "uint32" };
    let class = match py.import("numpy")?.getattr_opt(name)? {
        Some(class) => class,
        None => dtype::object(py, wanted)?,
    };
    seed_seq.call_method1(intern!(py, "generate_state"), (n_words, class))
}

// ---------------------------------------------------------------------------------------------
// classes without state

/// `SeedlessSeedSequence` and `SeedlessSequence` have the size of `object`.
fn seedless<'py>(py: Python<'py>, name: &'static std::ffi::CStr) -> TypeBuilder<'static, 'py> {
    let _ = py;
    TypeBuilder::new(name)
        .subclassable()
        .slots(&[slot::tp_new(|class, _, _| {
            // Arguments are ignored.
            let py = class.py();
            // SAFETY: a type derived from `object`, whose instances need no more than memory.
            unsafe {
                let class = class.as_type_ptr();
                match (*class).tp_alloc {
                    Some(alloc) => Bound::from_owned_ptr_or_err(py, alloc(class, 0)),
                    None => unreachable!("every type has it"),
                }
            }
        })])
        .methods(C_PICKLING)
}

/// `numpy.random.bit_generator.SeedlessSeedSequence`
pub static SEEDLESS_SEED_SEQUENCE: StaticType = StaticType::new(|py| {
    static SCOPE: Scope = scope(Some("SeedlessSeedSequence"), Some(&SEEDLESS_SEED_SEQUENCE));
    static METHODS: [Function; 2] = [
        Function::new("generate_state", "n_words, dtype=np.uint32", |_, _| {
            Err(PyNotImplementedError::new_err("seedless SeedSequences cannot generate state"))
        }),
        Function::new("spawn", "n_children", |slf, call| {
            let n_children = call.required(0);
            if n_children.lt(0)? {
                return Err(PyValueError::new_err("n_children must be non-negative"));
            }
            PyList::new(call.py(), [slf])?.into_any().mul(n_children)
        }),
    ];
    let builder = seedless(py, c"numpy.random.bit_generator.SeedlessSeedSequence")
        .doc(docs::BIT_GENERATOR.text("SeedlessSeedSequence"));
    let builder = SCOPE.methods(builder, py, &METHODS)?;
    let class = SCOPE.methods(builder, py, &PICKLING)?.build(py)?;
    register(&class)?;
    Ok(class)
});

/// `numpy.random.bit_generator.SeedlessSequence`, which NumPy only has for old pickles.
pub static SEEDLESS_SEQUENCE: StaticType = StaticType::new(|py| {
    static SCOPE: Scope = scope(Some("SeedlessSequence"), Some(&SEEDLESS_SEQUENCE));
    let builder = seedless(py, c"numpy.random.bit_generator.SeedlessSequence");
    SCOPE.methods(builder, py, &PICKLING)?.build(py)
});

// ---------------------------------------------------------------------------------------------
// interfaces

/// An abstract class with one abstract method, made by `abc.ABCMeta`.
fn interface<'py>(
    name: &'static str,
    base: Object<'py>,
    scope: &'static Scope,
    method: &'static Function,
    method_name: &str,
) -> PyResult<Object<'py>> {
    let py = base.py();
    let members = PyDict::new(py);
    members.set_item("__module__", MODULE)?;
    members.set_item("__doc__", docs::BIT_GENERATOR.find(name).1)?;
    let function = scope.object(py, method)?;
    members
        .set_item(method_name, py.import("abc")?.call_method1("abstractmethod", (function,))?)?;
    py.import("abc")?.call_method1("ABCMeta", (name, (base,), members))
}

/// `numpy.random.bit_generator.ISeedSequence`
pub fn seed_interface(py: Python<'_>) -> PyResult<Object<'_>> {
    static CLASS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    static SCOPE: Scope = scope(Some("ISeedSequence"), None);
    static METHOD: Function =
        Function::new("generate_state", "self, n_words, dtype=np.uint32", |_, call| {
            Ok(call.py().None().into_bound(call.py()))
        });
    let made = CLASS.get_or_try_init(py, || {
        let base = py.import("abc")?.getattr("ABC")?;
        interface("ISeedSequence", base, &SCOPE, &METHOD, "generate_state").map(Bound::unbind)
    })?;
    Ok(made.bind(py).clone())
}

/// `numpy.random.bit_generator.ISpawnableSeedSequence`
pub fn spawnable_interface(py: Python<'_>) -> PyResult<Object<'_>> {
    static CLASS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    static SCOPE: Scope = scope(Some("ISpawnableSeedSequence"), None);
    static METHOD: Function = Function::new("spawn", "self, n_children", |_, call| {
        Ok(call.py().None().into_bound(call.py()))
    });
    let made = CLASS.get_or_try_init(py, || {
        let base = seed_interface(py)?;
        interface("ISpawnableSeedSequence", base, &SCOPE, &METHOD, "spawn").map(Bound::unbind)
    })?;
    Ok(made.bind(py).clone())
}

fn register(class: &Bound<'_, PyType>) -> PyResult<()> {
    spawnable_interface(class.py())?.call_method1("register", (class,))?;
    Ok(())
}

/// `isinstance(object, ISeedSequence)`
pub fn is_seed_sequence(object: &Object<'_>) -> PyResult<bool> {
    Ok(SEED_SEQUENCE.is_exact(object) || object.is_instance(&seed_interface(object.py())?)?)
}

/// `isinstance(object, ISpawnableSeedSequence)`
pub fn is_spawnable(object: &Object<'_>) -> PyResult<bool> {
    Ok(SEED_SEQUENCE.is_exact(object) || object.is_instance(&spawnable_interface(object.py())?)?)
}

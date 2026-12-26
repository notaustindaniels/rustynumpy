//! `bit_generator.pyx`: `SeedSequence` and the abstract classes around it. The
//! class `BitGenerator` is in `bitgens`.

use super::docs;
use super::{array_of, c_integer, class_doc, document, elements_of, finish_functions, np};
use crate::prelude::*;
use crate::scalar;
use crate::support::convert::{int_arg, shape_arg};
use crate::support::{Collect, Field, Instance, StaticType, check_exact};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::sync::PyOnceLock;
use rustynumpy_core::random_kernels::seed_sequence::{
    DEFAULT_POOL_SIZE, assemble_entropy, generate_state_u32, generate_state_u64, mix_entropy,
    words_from_le_bytes,
};
use std::cell::Cell;

pub static SEED_SEQUENCE: StaticType = StaticType::new();
static SEEDLESS_SEED_SEQUENCE: StaticType = StaticType::new();
static SEEDLESS_SEQUENCE: StaticType = StaticType::new();

/// The classes of the module `bit_generator`, except for `BitGenerator`.
pub static CLASSES: [&StaticType; 3] =
    [&SEED_SEQUENCE, &SEEDLESS_SEED_SEQUENCE, &SEEDLESS_SEQUENCE];

static I_SEED_SEQUENCE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static I_SPAWNABLE_SEED_SEQUENCE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// `cdef class SeedSequence`
struct SeedSequence {
    entropy: Field,
    /// A tuple.
    spawn_key: Field,
    /// An array of `uint32`.
    pool: Field,
    pool_size: Cell<isize>,
    n_children_spawned: Cell<u32>,
}

impl Collect for SeedSequence {
    fn fields(&self) -> SmallVec<[&Field; 8]> {
        SmallVec::from_slice(&[&self.entropy, &self.spawn_key, &self.pool])
    }
}

fn value<'a>(slf: &'a Obj<'_>) -> &'a SeedSequence {
    // SAFETY: the functions here are only called for instances of the type.
    unsafe { Instance::value(slf) }
}

/// Whether an object is an array of the dtype `uint32`.
fn as_words<'a, 'py>(obj: &'a Obj<'py>) -> Option<&'a Arr<'py>> {
    let array = obj.cast::<PyArray>().ok()?;
    (*array.dtype() == super::dtype_of::<u32>()).then_some(array)
}

/// Appends the 32-bit words of a non-negative integer, lowest first
/// (`_int_to_uint32_array`).
fn append_integer(obj: &Obj<'_>, words: &mut Vec<u32>) -> PyResult<()> {
    let py = obj.py();
    // SAFETY: a plain C API call on a live object.
    let number = unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyNumber_Long(obj.as_ptr()))? };
    if number.lt(0)? {
        return Err(PyValueError::new_err("expected non-negative integer"));
    }
    if let Ok(small) = number.extract::<u64>() {
        words.push(small as u32);
        if small >> 32 != 0 {
            words.push((small >> 32) as u32);
        }
        return Ok(());
    }
    let bits: usize = number.call_method0(intern!(py, "bit_length"))?.extract()?;
    let bytes = number.call_method1(intern!(py, "to_bytes"), (bits.div_ceil(8), "little"))?;
    words.extend(words_from_le_bytes(bytes.cast::<PyBytes>()?.as_bytes()));
    Ok(())
}

/// Appends the words that stand for an integer, a string or a sequence of
/// them.
fn append_words(obj: &Obj<'_>, words: &mut Vec<u32>) -> PyResult<()> {
    let py = obj.py();
    if let Some(array) = as_words(obj) {
        words.extend(elements_of::<u32>(array)?);
        return Ok(());
    }
    if let Ok(string) = obj.cast::<PyString>() {
        let text = string.to_cow()?;
        let int = py.get_type::<pyo3::types::PyInt>();
        let number = if text.starts_with("0x") {
            int.call1((string, 16))?
        } else if text.starts_with(|c: char| c.is_ascii_digit()) {
            int.call1((string,))?
        } else {
            return Err(PyValueError::new_err("unrecognized seed string"));
        };
        return append_integer(&number, words);
    }
    if obj.is_instance_of::<pyo3::types::PyInt>() || is_integer_scalar(obj) {
        return append_integer(obj, words);
    }
    let is_inexact = scalar::typenum_of(obj).is_some_and(|num| num.is_inexact());
    if obj.is_instance_of::<pyo3::types::PyFloat>() || is_inexact {
        return Err(PyTypeError::new_err("seed must be integer"));
    }
    if obj.len()? == 0 {
        return Ok(());
    }
    for item in obj.try_iter()? {
        let item = item?;
        if !item.is_instance_of::<PyString>() && item.hasattr(intern!(py, "__len__"))? {
            return Err(PyTypeError::new_err(
                "SeedSequence does not accept nested sequences.",
            ));
        }
        append_words(&item, words)?;
    }
    Ok(())
}

/// Whether an object is an `np.integer`.
fn is_integer_scalar(obj: &Obj<'_>) -> bool {
    scalar::typenum_of(obj).is_some_and(|num| num.is_integer() || num == TypeNum::Timedelta)
}

/// `_coerce_to_uint32_array(x)`, in a form that can be joined with others.
fn words_of(obj: &Obj<'_>) -> PyResult<Vec<u32>> {
    let py = obj.py();
    if let Some(array) = as_words(obj)
        && array.ndim() != 1
    {
        // Raises an error about the number of dimensions.
        let none = array_of::<u32>(py, &[])?;
        np(py)?.call_method1("concatenate", ((obj, none),))?;
    }
    let mut words = Vec::new();
    append_words(obj, &mut words)?;
    Ok(words)
}

fn coerce_to_uint32_array<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([obj], []) = args.parse_cython("_coerce_to_uint32_array", ["x"], [])?;
    if as_words(obj).is_some() {
        return obj.call_method0("copy");
    }
    let mut words = Vec::new();
    append_words(obj, &mut words)?;
    Ok(array_of(py, &words)?.into_any())
}

fn int_to_uint32_array<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([obj], []) = args.parse_cython("_int_to_uint32_array", ["n"], [])?;
    let mut words = Vec::new();
    append_integer(obj, &mut words)?;
    Ok(array_of(py, &words)?.into_any())
}

fn new<'py>(cls: &Bound<'py, PyType>, _args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = cls.py();
    let empty = SeedSequence {
        entropy: Field::none(py),
        spawn_key: Field::none(py),
        pool: Field::none(py),
        pool_size: Cell::new(0),
        n_children_spawned: Cell::new(0),
    };
    // SAFETY: the types below have this layout.
    unsafe { Instance::create(cls, empty) }
}

fn init_seed_sequence<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<()> {
    let py = slf.py();
    let ([], [entropy, spawn_key, pool_size, n_children_spawned]) = args.parse_cython(
        "__init__",
        [],
        ["entropy", "$spawn_key", "$pool_size", "$n_children_spawned"],
    )?;
    let pool_size = match pool_size {
        Some(size) if size.lt(DEFAULT_POOL_SIZE)? => {
            return Err(PyValueError::new_err(format!(
                "The size of the entropy pool should be at least {DEFAULT_POOL_SIZE}"
            )));
        }
        Some(size) => index_arg(size)?,
        None => DEFAULT_POOL_SIZE as isize,
    };
    let entropy = match entropy {
        Some(entropy) if !entropy.is_none() => entropy.clone(),
        _ => super::native(py, "bit_generator")?
            .getattr("randbits")?
            .call1((pool_size * 32,))?,
    };
    let is_valid = entropy.is_instance_of::<pyo3::types::PyInt>()
        || is_integer_scalar(&entropy)
        || entropy.is_instance_of::<PyList>()
        || entropy.is_instance_of::<PyTuple>()
        || entropy.is_instance_of::<pyo3::types::PyRange>()
        || entropy.is_instance_of::<PyArray>();
    if !is_valid {
        return Err(PyTypeError::new_err(format!(
            "SeedSequence expects int or sequence of ints for entropy not {}",
            entropy.str()?
        )));
    }
    let spawn_key = match spawn_key {
        Some(key) => py.get_type::<PyTuple>().call1((key,))?,
        None => PyTuple::empty(py).into_any(),
    };
    let n_children_spawned = match n_children_spawned {
        Some(n) => c_integer(n, "uint32_t")?,
        None => 0,
    };
    let words = assemble_entropy(
        &words_of(&entropy)?,
        &words_of(&spawn_key)?,
        pool_size as usize,
    );
    let mut pool = vec![0; pool_size as usize];
    mix_entropy(&mut pool, &words);

    let this = value(slf);
    this.pool.set(array_of(py, &pool)?.into_any());
    this.entropy.set(entropy);
    this.spawn_key.set(spawn_key);
    this.pool_size.set(pool_size);
    this.n_children_spawned.set(n_children_spawned);
    Ok(())
}

/// Something with `__index__`.
fn index_arg(obj: &Obj<'_>) -> PyResult<isize> {
    // SAFETY: a plain C API call on a live object.
    let index =
        unsafe { Bound::from_owned_ptr_or_err(obj.py(), ffi::PyNumber_Index(obj.as_ptr()))? };
    index.extract()
}

fn repr<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let this = value(slf);
    let mut text = format!(
        "{}(\n    entropy={},\n",
        slf.get_type().name()?,
        this.entropy.get(py).repr()?
    );
    let spawn_key = this.spawn_key.get(py);
    if spawn_key.is_truthy()? {
        text += &format!("    spawn_key={},\n", spawn_key.repr()?);
    }
    if this.pool_size.get() != DEFAULT_POOL_SIZE as isize {
        text += &format!("    pool_size={},\n", this.pool_size.get());
    }
    if this.n_children_spawned.get() != 0 {
        text += &format!(
            "    n_children_spawned={},\n",
            this.n_children_spawned.get()
        );
    }
    text.push(')');
    Ok(PyString::new(py, &text).into_any())
}

fn state<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let dict = PyDict::new(slf.py());
    for name in ["entropy", "spawn_key", "pool_size", "n_children_spawned"] {
        let item = slf.getattr(name)?;
        if !item.is_none() {
            dict.set_item(name, item)?;
        }
    }
    Ok(dict.into_any())
}

/// The words of the entropy pool.
fn pool_of(this: &SeedSequence, py: Python<'_>, n_words: usize) -> PyResult<Vec<u32>> {
    let pool = elements_of::<u32>(&this.pool.get(py))?;
    if pool.is_empty() && n_words > 0 {
        return Err(PyValueError::new_err("the entropy pool is empty"));
    }
    Ok(pool)
}

fn generate_state<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([n_words], [dtype]) = args.parse_cython("generate_state", ["n_words"], ["|dtype"])?;
    let is_64_bit = match dtype {
        None => false,
        Some(obj) => {
            let dtype = crate::descr::construct::from_object(obj, false)?;
            if *dtype.dtype() == super::dtype_of::<u32>() {
                false
            } else if *dtype.dtype() == super::dtype_of::<u64>() {
                true
            } else {
                return Err(PyValueError::new_err("only support uint32 or uint64"));
            }
        }
    };
    shape_arg(n_words)?;
    let n_words = index_arg(n_words)?;
    if n_words < 0 {
        return Err(PyValueError::new_err("negative dimensions are not allowed"));
    }
    generate(py, value(slf), n_words as usize, is_64_bit)
}

fn generate<'py>(
    py: Python<'py>,
    this: &SeedSequence,
    n_words: usize,
    is_64_bit: bool,
) -> PyResult<Obj<'py>> {
    let pool = pool_of(this, py, n_words)?;
    let shape = [n_words as isize];
    // SAFETY (both): new contiguous arrays of that many elements.
    let array = if is_64_bit {
        let array = PyArray::zeros(py, &shape, &super::dtype_of::<u64>(), Order::C)?;
        generate_state_u64(&pool, unsafe {
            std::slice::from_raw_parts_mut(array.data().cast(), n_words)
        });
        array
    } else {
        let array = PyArray::zeros(py, &shape, &super::dtype_of::<u32>(), Order::C)?;
        generate_state_u32(&pool, unsafe {
            std::slice::from_raw_parts_mut(array.data().cast(), n_words)
        });
        array
    };
    Ok(array.into_any())
}

fn negative_children() -> PyErr {
    PyValueError::new_err("n_children must be non-negative")
}

fn spawn<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([n_children], []) = args.parse_cython("spawn", ["n_children"], [])?;
    if n_children.lt(0)? {
        return Err(negative_children());
    }
    let n_children = index_arg(n_children)?;
    let this = value(slf);
    let class = slf.get_type();
    let first = this.n_children_spawned.get() as isize;
    let children = PyList::empty(py);
    for i in first..first.saturating_add(n_children) {
        let i: u32 = i.try_into().map_err(|_| too_many_children())?;
        let kwargs = PyDict::new(py);
        let key = this.spawn_key.get(py).add(PyTuple::new(py, [i])?)?;
        kwargs.set_item(intern!(py, "spawn_key"), key)?;
        kwargs.set_item(intern!(py, "pool_size"), this.pool_size.get())?;
        children.append(class.call((this.entropy.get(py),), Some(&kwargs))?)?;
    }
    let spawned = this.n_children_spawned.get() as isize + n_children;
    this.n_children_spawned
        .set(spawned.try_into().map_err(|_| too_many_children())?);
    Ok(children.into_any())
}

fn too_many_children() -> PyErr {
    pyo3::exceptions::PyOverflowError::new_err("value too large to convert to uint32_t")
}

/// The checksum that Cython computed for the attributes of the class. Any of
/// the three is accepted when unpickling.
const CHECKSUMS: [i64; 3] = [0x3eaa222, 0xc464c19, 0xf88304a];
const NO_FIELDS_CHECKSUMS: [i64; 3] = [0xe3b0c44, 0xda39a3e, 0xd41d8cd];

fn reduce<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none("__reduce__")?;
    let py = slf.py();
    let this = value(slf);
    let mut state = vec![
        this.entropy.get(py),
        this.n_children_spawned.get().into_pyobject(py)?.into_any(),
        this.pool.get(py),
        this.pool_size.get().into_pyobject(py)?.into_any(),
        this.spawn_key.get(py),
    ];
    let mut use_setstate = [0, 2, 4].iter().any(|&i: &usize| !state[i].is_none());
    if let Some(dict) = slf.getattr_opt("__dict__")? {
        state.push(dict);
        use_setstate = true;
    }
    let state = PyTuple::new(py, state)?;
    let unpickle = super::native(py, "bit_generator")?.getattr("__pyx_unpickle_SeedSequence")?;
    let class = slf.get_type();
    if use_setstate {
        (unpickle, (class, CHECKSUMS[0], py.None()), state).into_bound_py_any(py)
    } else {
        (unpickle, (class, CHECKSUMS[0], state)).into_bound_py_any(py)
    }
}

fn set_state<'py>(slf: &Obj<'py>, state: &Obj<'py>) -> PyResult<()> {
    let Ok(state) = state.cast::<PyTuple>() else {
        return Err(PyTypeError::new_err(format!(
            "Expected tuple, got {}",
            state.get_type().name()?
        )));
    };
    let py = slf.py();
    let this = value(slf);
    this.entropy.set(state.get_item(0)?);
    this.n_children_spawned
        .set(c_integer(&state.get_item(1)?, "uint32_t")?);
    this.pool.set(state.get_item(2)?);
    this.pool_size.set(int_arg(&state.get_item(3)?)?);
    let spawn_key = state.get_item(4)?;
    if !spawn_key.is_none() && !spawn_key.is_instance_of::<PyTuple>() {
        return Err(PyTypeError::new_err(format!(
            "Expected tuple, got {}",
            spawn_key.get_type().name()?
        )));
    }
    this.spawn_key.set(spawn_key);
    if state.len() > 5
        && let Some(dict) = slf.getattr_opt("__dict__")?
    {
        dict.call_method1(intern!(py, "update"), (state.get_item(5)?,))?;
    }
    Ok(())
}

fn setstate<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    set_state(slf, args.one("__setstate__")?)?;
    Ok(slf.py().None().into_bound(slf.py()))
}

/// Checks the arguments of an unpickling function and creates the object.
fn unpickled<'py>(
    py: Python<'py>,
    args: &Args<'_, 'py>,
    base: &StaticType,
    checksums: [i64; 3],
    names: &str,
) -> PyResult<(Obj<'py>, Obj<'py>)> {
    let ([class, checksum, state], []) = args.parse_cython(
        &format!("__pyx_unpickle_{}", base.bind(py).name()?),
        ["__pyx_type", "__pyx_checksum", "__pyx_state"],
        [],
    )?;
    let checksum: i64 = c_integer(checksum, "long")?;
    if !checksums.contains(&checksum) {
        let [a, b, c] = checksums;
        let message = format!(
            "Incompatible checksums (0x{checksum:x} vs (0x{a:x}, 0x{b:x}, 0x{c:x}) = ({names}))"
        );
        let error = imported_from!(py, "pickle", "PickleError")?;
        return Err(PyErr::from_value(error.call1((message,))?));
    }
    let result = base
        .bind(py)
        .call_method1(intern!(py, "__new__"), (class,))?;
    Ok((result, state.clone()))
}

fn unpickle_seed_sequence<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let names = "entropy, n_children_spawned, pool, pool_size, spawn_key";
    let (result, state) = unpickled(py, args, &SEED_SEQUENCE, CHECKSUMS, names)?;
    if !state.is_none() {
        set_state(&result, &state)?;
    }
    Ok(result)
}

fn unpickle_seedless_seed_sequence<'py>(
    py: Python<'py>,
    args: &Args<'_, 'py>,
) -> PyResult<Obj<'py>> {
    let (result, state) = unpickled(py, args, &SEEDLESS_SEED_SEQUENCE, NO_FIELDS_CHECKSUMS, "")?;
    seedless_set_state(&result, &state)?;
    Ok(result)
}

fn unpickle_seedless_sequence<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (result, state) = unpickled(py, args, &SEEDLESS_SEQUENCE, NO_FIELDS_CHECKSUMS, "")?;
    seedless_set_state(&result, &state)?;
    Ok(result)
}

/// Restores the attributes that a Python subclass added.
fn seedless_set_state<'py>(slf: &Obj<'py>, state: &Obj<'py>) -> PyResult<()> {
    if let Ok(state) = state.cast::<PyTuple>()
        && !state.is_empty()
        && let Some(dict) = slf.getattr_opt("__dict__")?
    {
        dict.call_method1("update", (state.get_item(0)?,))?;
    }
    Ok(())
}

fn seedless_new<'py>(cls: &Bound<'py, PyType>, _args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    // SAFETY: the types below have this layout.
    unsafe { Instance::create(cls, ()) }
}

fn seedless_generate_state<'py>(_slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.parse_cython("generate_state", ["n_words"], ["dtype"])?;
    Err(PyNotImplementedError::new_err(
        "seedless SeedSequences cannot generate state",
    ))
}

fn seedless_spawn<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([n_children], []) = args.parse_cython("spawn", ["n_children"], [])?;
    if n_children.lt(0)? {
        return Err(negative_children());
    }
    PyList::new(slf.py(), [slf])?.mul(n_children)
}

fn seedless_reduce<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none("__reduce__")?;
    let py = slf.py();
    let name = if slf.is_instance(&SEEDLESS_SEQUENCE.bind(py))? {
        "__pyx_unpickle_SeedlessSequence"
    } else {
        "__pyx_unpickle_SeedlessSeedSequence"
    };
    let unpickle = super::native(py, "bit_generator")?.getattr(name)?;
    let class = slf.get_type();
    match slf.getattr_opt("__dict__")? {
        Some(dict) => (
            unpickle,
            (class, NO_FIELDS_CHECKSUMS[0], py.None()),
            (dict,),
        )
            .into_bound_py_any(py),
        None => (
            unpickle,
            (class, NO_FIELDS_CHECKSUMS[0], PyTuple::empty(py)),
        )
            .into_bound_py_any(py),
    }
}

fn seedless_setstate<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    seedless_set_state(slf, args.one("__setstate__")?)?;
    Ok(slf.py().None().into_bound(slf.py()))
}

macro_rules! getters {
    ($($name:ident => |$py:ident, $this:ident| $value:expr;)*) => {$(
        fn $name<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
            let ($py, $this) = (slf.py(), value(slf));
            Ok($value)
        }
    )*};
}

getters! {
    entropy => |py, this| this.entropy.get(py);
    spawn_key => |py, this| this.spawn_key.get(py);
    pool => |py, this| this.pool.get(py);
    pool_size => |py, this| this.pool_size.get().into_pyobject(py)?.into_any();
    n_children_spawned => |py, this| this.n_children_spawned.get().into_pyobject(py)?.into_any();
}

pub fn init(py: Python<'_>) -> PyResult<()> {
    let base_type = ffi::Py_TPFLAGS_BASETYPE;
    // SAFETY: runs once; the slots match the layouts.
    unsafe {
        SEED_SEQUENCE.ready(
            py,
            qualified!(".random.bit_generator.SeedSequence"),
            size_of::<Instance<SeedSequence>>(),
            |t| {
                Instance::<SeedSequence>::collect(t);
                t.tp_flags |= base_type;
                t.tp_doc = class_doc(docs::SEED_SEQUENCE);
                t.tp_new = Some(slot!(new new));
                t.tp_init = Some(slot!(init PyAny, init_seed_sequence));
                t.tp_repr = Some(slot!(unary PyAny, repr));
                let methods = methods!(PyAny {
                    "generate_state" => generate_state,
                    "spawn" => spawn,
                    "__reduce__" => reduce,
                    "__setstate__" => setstate,
                });
                t.tp_methods = document(methods, docs::SEED_SEQUENCE);
                t.tp_getset = getset!(PyAny {
                    "entropy" => entropy;
                    "spawn_key" => spawn_key;
                    "pool" => pool;
                    "pool_size" => pool_size;
                    "n_children_spawned" => n_children_spawned;
                    "state" => state;
                });
            },
        )?;
        SEEDLESS_SEED_SEQUENCE.ready(
            py,
            qualified!(".random.bit_generator.SeedlessSeedSequence"),
            size_of::<Instance<()>>(),
            |t| {
                t.tp_flags |= base_type;
                t.tp_doc = class_doc(docs::SEEDLESS_SEED_SEQUENCE);
                t.tp_new = Some(slot!(new seedless_new));
                t.tp_dealloc = Some(slot!(dealloc Instance::<()>::dealloc));
                let methods = methods!(PyAny {
                    "generate_state" => seedless_generate_state,
                    "spawn" => seedless_spawn,
                    "__reduce__" => seedless_reduce,
                    "__setstate__" => seedless_setstate,
                });
                t.tp_methods = document(methods, docs::SEEDLESS_SEED_SEQUENCE);
            },
        )?;
        SEEDLESS_SEQUENCE.ready(
            py,
            qualified!(".random.bit_generator.SeedlessSequence"),
            size_of::<Instance<()>>(),
            |t| {
                t.tp_flags |= base_type;
                t.tp_new = Some(slot!(new seedless_new));
                t.tp_dealloc = Some(slot!(dealloc Instance::<()>::dealloc));
                t.tp_methods = methods!(PyAny {
                    "__reduce__" => seedless_reduce,
                    "__setstate__" => seedless_setstate,
                });
            },
        )
    }
}

/// The abstract classes are ordinary Python classes.
const ABSTRACT_CLASSES: &std::ffi::CStr = c"
class ISeedSequence(abc.ABC):
    @abc.abstractmethod
    def generate_state(self, n_words, dtype=np.uint32):
        pass


class ISpawnableSeedSequence(ISeedSequence):
    @abc.abstractmethod
    def spawn(self, n_children):
        pass
";

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, full_name!(".random.bit_generator"))?;
    m.setattr("abc", py.import("abc")?)?;
    m.setattr("cycle", imported_from!(py, "itertools", "cycle")?)?;
    m.setattr("re", py.import("re")?)?;
    m.setattr("randbits", imported_from!(py, "secrets", "randbits")?)?;
    m.setattr("RLock", imported_from!(py, "threading", "RLock")?)?;
    m.setattr("np", np(py)?)?;
    m.setattr(
        "DECIMAL_RE",
        py.import("re")?.call_method1("compile", ("[0-9]+",))?,
    )?;
    m.setattr("__all__", ["SeedSequence", "BitGenerator"])?;
    functions!(&m => {
        "_int_to_uint32_array" => int_to_uint32_array,
        "_coerce_to_uint32_array" => coerce_to_uint32_array,
        "__pyx_unpickle_SeedSequence" => unpickle_seed_sequence,
        "__pyx_unpickle_SeedlessSeedSequence" => unpickle_seedless_seed_sequence,
        "__pyx_unpickle_SeedlessSequence" => unpickle_seedless_sequence,
    })?;
    finish_functions(&m, docs::BIT_GENERATOR_MODULE, &[])?;
    py.run(ABSTRACT_CLASSES, Some(&m.dict()), None)?;
    // `run` leaves this behind.
    m.dict().del_item("__builtins__")?;

    let base = m.getattr("ISeedSequence")?;
    let spawnable = m.getattr("ISpawnableSeedSequence")?;
    for (class, docs) in [
        (&base, docs::I_SEED_SEQUENCE),
        (&spawnable, docs::I_SPAWNABLE_SEED_SEQUENCE),
    ] {
        for (name, doc) in docs {
            let doc = doc.to_str().expect("documentation is UTF-8");
            match *name {
                "" => class.setattr("__doc__", doc)?,
                name => {
                    let doc = doc.split_once("\n--\n\n").map_or(doc, |(_, doc)| doc);
                    class.getattr(name)?.setattr("__doc__", doc)?;
                }
            }
        }
    }
    for class in [&SEEDLESS_SEED_SEQUENCE, &SEED_SEQUENCE] {
        spawnable.call_method1("register", (class.bind(py),))?;
    }
    I_SEED_SEQUENCE.get_or_init(py, || base.unbind());
    I_SPAWNABLE_SEED_SEQUENCE.get_or_init(py, || spawnable.unbind());

    m.setattr("SeedSequence", SEED_SEQUENCE.bind(py))?;
    m.setattr("SeedlessSeedSequence", SEEDLESS_SEED_SEQUENCE.bind(py))?;
    m.setattr("SeedlessSequence", SEEDLESS_SEQUENCE.bind(py))?;
    m.setattr("BitGenerator", super::bitgens::BIT_GENERATOR.bind(py))?;
    Ok(m)
}

/// `isinstance(obj, ISeedSequence)`
pub fn is_seed_sequence(obj: &Obj<'_>) -> PyResult<bool> {
    let class = I_SEED_SEQUENCE
        .get(obj.py())
        .expect("the module was created");
    Ok(check_exact(obj, &SEED_SEQUENCE) || obj.is_instance(class.bind(obj.py()))?)
}

/// `isinstance(obj, ISpawnableSeedSequence)`
pub fn can_spawn(obj: &Obj<'_>) -> PyResult<bool> {
    let class = I_SPAWNABLE_SEED_SEQUENCE
        .get(obj.py())
        .expect("the module was created");
    obj.is_instance(class.bind(obj.py()))
}

/// `SeedSequence(entropy)`
pub fn new_seed_sequence<'py>(py: Python<'py>, entropy: Option<&Obj<'py>>) -> PyResult<Obj<'py>> {
    match entropy {
        Some(entropy) => SEED_SEQUENCE.bind(py).call1((entropy,)),
        None => SEED_SEQUENCE.bind(py).call0(),
    }
}

/// `seed_seq.generate_state(n_words, np.uint32)` or `np.uint64`.
pub fn state_words<T: rustynumpy_core::Element>(
    seed_seq: &Obj<'_>,
    n_words: usize,
) -> PyResult<Vec<T>> {
    let py = seed_seq.py();
    let is_64_bit = size_of::<T>() == 8;
    let state = if check_exact(seed_seq, &SEED_SEQUENCE) {
        generate(py, value(seed_seq), n_words, is_64_bit)?
    } else {
        let name = if is_64_bit { "uint64" } else { "uint32" };
        let dtype = np(py)?.getattr(name)?;
        seed_seq.call_method1(intern!(py, "generate_state"), (n_words, dtype))?
    };
    let words = elements_of::<T>(&state)?;
    if words.len() < n_words {
        return Err(PyValueError::new_err(format!(
            "generate_state returned {} words instead of {n_words}",
            words.len()
        )));
    }
    Ok(words)
}

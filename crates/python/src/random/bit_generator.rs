//! `BitGenerator`, the base class of the generators of random bits, and what the instances of all of
//! them hold (`random/bit_generator.pyx`, with `random_raw` and the interfaces for ctypes and cffi
//! of `random/_common.pyx`).

use std::any::Any;
use std::cell::Cell;
use std::ptr::NonNull;

use pyo3::exceptions::{PyImportError, PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rustynumpy_core::dtype::DType;
use rustynumpy_random::bitgen::BitGenerator as Engine;
use rustynumpy_random::common::Target;

use super::cell::ObjectCell;
use super::common;
use super::convert::{self, elements, index, int};
use super::cyfunction::{Function, Parameters, Scope};
use super::docs;
use super::seed_sequence::{SEED_SEQUENCE, is_seed_sequence, is_spawnable, scope};
use super::source::{BitGen, Bits, CAPSULE_NAME, with_lock};
use crate::array;
use crate::coerce;
use crate::runtime::imports::Import;
use crate::runtime::types::{Visit, data, new_instance};
use crate::runtime::{Object, OrRaise, Payload, Property, Slot, StaticType, TypeBuilder, slot};

/// An instance of `BitGenerator` or of a class derived from it.
pub struct BitGenerator {
    /// What the capsule points to. The object, and so this field, does not move.
    bitgen: Cell<BitGen>,
    /// The generator, made by `Box::into_raw` and freed with the object. It keeps its type and its
    /// address, because others have copies of `bitgen`.
    engine: Cell<Option<NonNull<dyn Engine>>>,
    seed_seq: ObjectCell,
    lock: ObjectCell,
    ctypes: ObjectCell,
    cffi: ObjectCell,
    capsule: ObjectCell,
}

// SAFETY: the type is made with `instances_of`.
unsafe impl Payload for BitGenerator {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &BIT_GENERATOR;
    const GC: bool = true;

    fn traverse(&self, visit: &mut Visit) {
        self.cells().iter().for_each(|cell| cell.traverse(visit));
    }
    fn clear(&self) {
        self.cells().iter().for_each(|cell| cell.clear());
    }
}

impl Drop for BitGenerator {
    fn drop(&mut self) {
        if let Some(engine) = self.engine.take() {
            // SAFETY: from `Box::into_raw`, and nothing uses it any more: whoever draws from the
            // capsule keeps the object alive.
            drop(unsafe { Box::from_raw(engine.as_ptr()) });
        }
    }
}

/// `numpy.random.bit_generator.BitGenerator`
pub static BIT_GENERATOR: StaticType = StaticType::new(|py| {
    static SCOPE: Scope = scope(Some("BitGenerator"), Some(&BIT_GENERATOR));
    let doc = |name| docs::BIT_GENERATOR.text(name);
    let properties = [
        Property::new(c"state", |_| Err(not_in_base()), |_, _| Err(not_in_base()))
            .doc(doc("BitGenerator.state")),
        Property::read_only(c"seed_seq", |slf| Ok(this(slf).seed_seq.or_none(slf.py())))
            .doc(doc("BitGenerator.seed_seq")),
        Property::read_only(c"ctypes", |slf| cached(slf, |this| &this.ctypes, ctypes_interface))
            .doc(doc("BitGenerator.ctypes")),
        Property::read_only(c"cffi", |slf| cached(slf, |this| &this.cffi, cffi_interface))
            .doc(doc("BitGenerator.cffi")),
        Property::read_only(c"_seed_seq", |slf| Ok(this(slf).seed_seq.or_none(slf.py()))),
        Property::read_only(c"lock", |slf| Ok(this(slf).lock.or_none(slf.py()))),
        Property::read_only(c"_ctypes", |slf| Ok(this(slf).ctypes.or_none(slf.py()))),
        Property::read_only(c"_cffi", |slf| Ok(this(slf).cffi.or_none(slf.py()))),
        Property::read_only(c"capsule", |slf| Ok(this(slf).capsule.or_none(slf.py()))),
    ];
    let builder = TypeBuilder::new(c"numpy.random.bit_generator.BitGenerator")
        .instances_of::<BitGenerator>()
        .subclassable()
        .doc(doc("BitGenerator"))
        .slots(&[
            NEW,
            slot::tp_init(|slf, args, kwargs| {
                SEED.init(args, kwargs, |call| this(slf).init(slf, call.get(0)))
            }),
        ])
        .properties(&properties);
    SCOPE.methods(builder, py, &METHODS)?.build(py)
});

/// The parameters of `__init__` in most classes.
pub static SEED: Parameters = Parameters::new("seed=None");

/// `tp_new`, which leaves everything to `__init__` and ignores its arguments.
pub static NEW: Slot = slot::tp_new(|class, _, _| {
    let empty = BitGenerator {
        bitgen: Cell::new(BitGen::EMPTY),
        engine: Cell::new(None),
        seed_seq: ObjectCell::empty(),
        lock: ObjectCell::empty(),
        ctypes: ObjectCell::empty(),
        cffi: ObjectCell::empty(),
        capsule: ObjectCell::empty(),
    };
    new_instance(class.py(), Some(class), empty)
});

pub fn this<'a>(slf: &'a Object<'_>) -> &'a BitGenerator {
    match data(slf) {
        Some(this) => this,
        None => unreachable!("the type of `self` is checked"),
    }
}

fn not_in_base() -> PyErr {
    PyNotImplementedError::new_err("Not implemented in base BitGenerator")
}

static RLOCK: Import = Import::new("threading", "RLock");
static CONSTRUCTOR: Import = Import::new("numpy.random._pickle", "__bit_generator_ctor");
static INTERFACE: Import = Import::new("numpy.random._common", "interface");

impl BitGenerator {
    fn cells(&self) -> [&ObjectCell; 5] {
        [&self.seed_seq, &self.lock, &self.ctypes, &self.cffi, &self.capsule]
    }

    /// `BitGenerator.__init__`
    pub fn init<'py>(&self, slf: &Object<'py>, seed: Option<&Object<'py>>) -> PyResult<()> {
        let py = slf.py();
        self.lock.set(py, Some(RLOCK.get(py)?.call0()?));
        if BIT_GENERATOR.is_exact(slf) {
            let message = "BitGenerator is a base class and cannot be instantized";
            return Err(PyNotImplementedError::new_err(message));
        }
        self.ctypes.set(py, None);
        self.cffi.set(py, None);
        // SAFETY: the capsule points into the object. Its users have to keep that alive, as they
        // always had to.
        let capsule = unsafe {
            let made = ffi::PyCapsule_New(self.bitgen.as_ptr().cast(), CAPSULE_NAME.as_ptr(), None);
            Bound::from_owned_ptr_or_err(py, made)?
        };
        self.capsule.set(py, Some(capsule));
        let seed = match seed {
            Some(seed) if is_seed_sequence(seed)? => seed.clone(),
            Some(seed) => SEED_SEQUENCE.get(py)?.call1((seed,))?,
            None => SEED_SEQUENCE.get(py)?.call0()?,
        };
        self.seed_seq.set(py, Some(seed));
        Ok(())
    }

    pub fn seed_seq<'py>(&self, py: Python<'py>) -> Object<'py> {
        self.seed_seq.or_none(py)
    }

    /// Forget the seed sequence: the state does not come from it any more.
    pub fn forget_seed_seq(&self, py: Python<'_>) {
        self.seed_seq.set(py, Some(py.None().into_bound(py)));
    }

    /// Use a generator, in the place of the old one if there is one.
    pub fn install<T: Engine>(&self, mut engine: T) -> PyResult<()> {
        // It would only be an object that the garbage collector cannot see.
        engine.set_seed_seq(None);
        if self.engine.get().is_some() {
            return self.with_engine(|old: &mut T| *old = engine);
        }
        let engine = Box::into_raw(Box::new(engine));
        self.bitgen.set(BitGen::of(engine));
        self.engine.set(NonNull::new(engine as *mut dyn Engine));
        Ok(())
    }

    /// Look at the generator or change it. `body` must not run Python code.
    pub fn with_engine<T: Engine, R>(&self, body: impl FnOnce(&mut T) -> R) -> PyResult<R> {
        let Some(engine) = self.engine.get() else {
            return Err(PyValueError::new_err("the bit generator was not initialized"));
        };
        // SAFETY: the generator lives as long as the object. No other reference exists: those of
        // the functions in `bitgen` end with each call.
        let engine: &mut dyn Any = unsafe { &mut *engine.as_ptr() };
        match engine.downcast_mut::<T>() {
            Some(engine) => Ok(body(engine)),
            None => Err(PyTypeError::new_err("the bit generator has the state of another class")),
        }
    }

    /// `with self.lock:`
    pub fn locked<R>(&self, py: Python<'_>, body: impl FnOnce() -> PyResult<R>) -> PyResult<R> {
        with_lock(&self.lock.or_none(py), body)
    }

    fn draw<R>(&self, py: Python<'_>, body: impl FnOnce(&mut Bits) -> R) -> PyResult<R> {
        self.locked(py, || {
            // SAFETY: the state belongs to this object.
            match unsafe { Bits::new(&self.bitgen.get()) } {
                Some(mut bits) => Ok(body(&mut bits)),
                None => Err(PyValueError::new_err("the bit generator was not initialized")),
            }
        })
    }
}

static METHODS: [Function; 6] = [
    Function::new("__getstate__", "", |slf, call| {
        let state = slf.getattr(intern!(call.py(), "state"))?;
        Ok((state, this(slf).seed_seq(call.py())).into_pyobject(call.py())?.into_any())
    }),
    Function::new("__setstate__", "state_seed_seq", |slf, call| {
        let (py, given) = (call.py(), call.required(0));
        if given.is_instance_of::<PyDict>() {
            // Before 2.0 only the state was saved.
            slf.setattr(intern!(py, "state"), given)?;
        } else {
            this(slf).seed_seq.set(py, Some(given.get_item(1)?));
            slf.setattr(intern!(py, "state"), given.get_item(0)?)?;
        }
        Ok(py.None().into_bound(py))
    }),
    Function::new("__reduce__", "", |slf, call| {
        let py = call.py();
        let constructor = CONSTRUCTOR.get(py)?;
        let state = slf.getattr(intern!(py, "state"))?;
        let state = (state, this(slf).seed_seq(py));
        Ok((constructor, (slf.get_type(),), state).into_pyobject(py)?.into_any())
    }),
    Function::new("spawn", "n_children", |slf, call| {
        let (py, this) = (call.py(), this(slf));
        let n_children = int(call.required(0))?;
        if n_children < 0 {
            return Err(PyValueError::new_err("n_children must be non-negative"));
        }
        let seed_seq = this.seed_seq(py);
        if !is_spawnable(&seed_seq)? {
            let message = "The underlying SeedSequence does not implement spawning.";
            return Err(PyTypeError::new_err(message));
        }
        let made = PyList::empty(py);
        let children = seed_seq.call_method1(intern!(py, "spawn"), (n_children,))?;
        for child in children.try_iter()? {
            let kwargs = PyDict::new(py);
            kwargs.set_item(intern!(py, "seed"), child?)?;
            made.append(slf.get_type().call((), Some(&kwargs))?)?;
        }
        Ok(made.into_any())
    }),
    Function::new("random_raw", "size=None, output=True", |slf, call| {
        let (py, this, size) = (call.py(), this(slf), call.given(0));
        if !call.truth(1, true)? {
            let n = size.map_or(Ok(1), total)?;
            this.draw(py, |bits| {
                (0..n).for_each(|_| {
                    rustynumpy_random::BitSource::next_raw(bits);
                })
            })?;
            return Ok(py.None().into_bound(py));
        }
        let next = |bits: &mut Bits| rustynumpy_random::BitSource::next_raw(bits);
        let Some(size) = size else {
            return Ok(this.draw(py, next)?.into_pyobject(py)?.into_any());
        };
        let target = Target::<u64>::zeros(&convert::shape(size)?).or_raise()?;
        // SAFETY: a new array.
        this.draw(py, |bits| unsafe { target.fill(|| next(bits)) })?;
        common::finish(py, Ok(target.into_drawn()), None)
    }),
    Function::new("_benchmark", "cnt, method='uint64'", |slf, call| {
        let py = call.py();
        let count = index(call.required(0))?;
        let is = |name: &str| call.get(1).map_or(Ok(name == "uint64"), |method| method.eq(name));
        if is("uint64")? {
            this(slf).draw(py, |bits| {
                (0..count).for_each(|_| {
                    rustynumpy_random::BitSource::next_u64(bits);
                })
            })?;
        } else if is("double")? {
            this(slf).draw(py, |bits| {
                (0..count).for_each(|_| {
                    rustynumpy_random::BitSource::next_double(bits);
                })
            })?;
        } else {
            return Err(PyValueError::new_err("Unknown method"));
        }
        Ok(py.None().into_bound(py))
    }),
];

/// `np.asarray(size).sum()`
fn total(size: &Object<'_>) -> PyResult<isize> {
    let array = coerce::to_array(size, None)?;
    if array.dtype().num().is_integer() || array.dtype().num().is_bool() {
        let array = convert::cast(&array, &DType::I64, rustynumpy_core::args::Casting::Unsafe)?;
        return Ok(elements::<i64>(&array).fold(0i64, i64::wrapping_add) as isize);
    }
    index(&array::new(size.py(), array)?.call_method0(intern!(size.py(), "sum"))?)
}

fn cached<'py>(
    slf: &Object<'py>,
    cell: fn(&BitGenerator) -> &ObjectCell,
    make: fn(Python<'py>, &BitGen, usize) -> PyResult<Object<'py>>,
) -> PyResult<Object<'py>> {
    let (py, this) = (slf.py(), this(slf));
    if let Some(known) = cell(this).get(py).filter(|known| !known.is_none()) {
        return Ok(known);
    }
    let made = make(py, &this.bitgen.get(), this.bitgen.as_ptr() as usize)?;
    cell(this).set(py, Some(made.clone()));
    Ok(made)
}

/// The addresses of `next_uint64`, `next_uint32` and `next_double`.
fn addresses(bitgen: &BitGen) -> [usize; 3] {
    [
        bitgen.next_uint64.map_or(0, |f| f as usize),
        bitgen.next_uint32.map_or(0, |f| f as usize),
        bitgen.next_double.map_or(0, |f| f as usize),
    ]
}

/// `prepare_ctypes`
fn ctypes_interface<'py>(
    py: Python<'py>,
    bitgen: &BitGen,
    address: usize,
) -> PyResult<Object<'py>> {
    let ctypes = py.import("ctypes")?;
    let pointer = ctypes.getattr("c_void_p")?;
    let function = |name: &str, address: usize| {
        let result = ctypes.getattr(name)?;
        ctypes
            .call_method1("cast", (address, ctypes.call_method1("CFUNCTYPE", (result, &pointer))?))
    };
    let state = bitgen.state as usize;
    let [next_uint64, next_uint32, next_double] = addresses(bitgen);
    INTERFACE.get(py)?.call1((
        state,
        pointer.call1((state,))?,
        function("c_uint64", next_uint64)?,
        function("c_uint32", next_uint32)?,
        function("c_double", next_double)?,
        pointer.call1((address,))?,
    ))
}

/// `prepare_cffi`
fn cffi_interface<'py>(py: Python<'py>, bitgen: &BitGen, address: usize) -> PyResult<Object<'py>> {
    let cffi = match py.import("cffi") {
        Ok(cffi) => cffi,
        Err(cause) if cause.is_instance_of::<PyImportError>(py) => {
            let error = PyImportError::new_err("cffi cannot be imported.");
            error.set_cause(py, Some(cause));
            return Err(error);
        }
        Err(error) => return Err(error),
    };
    let ffi = cffi.call_method0("FFI")?;
    let cast = |class: &str, address: usize| ffi.call_method1("cast", (class, address));
    let state = bitgen.state as usize;
    let [next_uint64, next_uint32, next_double] = addresses(bitgen);
    INTERFACE.get(py)?.call1((
        state,
        cast("void *", state)?,
        cast("uint64_t (*)(void *)", next_uint64)?,
        cast("uint32_t (*)(void *)", next_uint32)?,
        cast("double (*)(void *)", next_double)?,
        cast("void *", address)?,
    ))
}

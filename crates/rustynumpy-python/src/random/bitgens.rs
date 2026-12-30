//! `BitGenerator` and its subclasses: `bit_generator.pyx`, `_mt19937.pyx`,
//! `_pcg64.pyx`, `_philox.pyx` and `_sfc64.pyx`.

use super::seed::{self, state_items, state_words};
use super::{
    OrRaiseRandom, array_of, c_integer, c_ssize, class_doc, class_name, docs, document,
    document_attributes, elements_of, np, with_lock,
};
use crate::prelude::*;
use crate::support::{Collect, Field, Instance, StaticType, detach_if};
use pyo3::exceptions::{
    PyAttributeError, PyImportError, PyNotImplementedError, PyTypeError, PyValueError,
};
use pyo3::types::PyInt;
use rustynumpy_core::random_kernels::{BitGen, CBitGen, Mt19937, Pcg64, Pcg64Dxsm, Philox, Sfc64};
use std::cell::UnsafeCell;
use std::ffi::{CStr, c_void};
use std::hint::black_box;
use std::mem::MaybeUninit;
use std::rc::Rc;

pub static BIT_GENERATOR: StaticType = StaticType::new();
pub static MT19937: StaticType = StaticType::new();
pub static PCG64: StaticType = StaticType::new();
static PCG64DXSM: StaticType = StaticType::new();
static PHILOX: StaticType = StaticType::new();
static SFC64: StaticType = StaticType::new();

/// `BitGenerator` and its subclasses.
pub static CLASSES: [&StaticType; 6] = [
    &BIT_GENERATOR,
    &MT19937,
    &PCG64,
    &PCG64DXSM,
    &PHILOX,
    &SFC64,
];

/// Name of the capsules that hold a `bitgen_t *`.
pub const CAPSULE_NAME: &CStr = c"BitGenerator";

/// Whether an object is the capsule of a bit generator.
pub fn is_capsule(obj: &Obj<'_>) -> bool {
    // SAFETY: a plain C API call on a live object.
    unsafe { ffi::PyCapsule_IsValid(obj.as_ptr(), CAPSULE_NAME.as_ptr()) != 0 }
}

/// Whether this is the capsule of `obj` itself, and not one that `obj` has from somewhere else.
pub fn is_capsule_of(capsule: &Obj<'_>, obj: &Obj<'_>) -> bool {
    BIT_GENERATOR.is_type_of(obj) && base(obj).capsule.get(obj.py()).is(capsule)
}

/// The interface in a capsule. Subclasses of `BitGenerator` that are written in
/// Python have a capsule without functions.
pub fn from_capsule(capsule: &Obj<'_>) -> Option<CBitGen> {
    if !is_capsule(capsule) {
        return None;
    }
    // SAFETY: the name of a valid capsule says what it holds.
    unsafe {
        let pointer = ffi::PyCapsule_GetPointer(capsule.as_ptr(), CAPSULE_NAME.as_ptr());
        CBitGen::from_ptr(pointer)
    }
}

/// `cdef class BitGenerator`
#[repr(C)]
struct Base {
    // Public Cython layout, in random/bit_generator.pxd. The object header
    // precedes these fields. Cython reads them without calling a getter.
    seed_seq: Field,
    lock: Field,
    bitgen: UnsafeCell<MaybeUninit<CBitGen>>,
    ctypes: Field,
    cffi: Field,
    capsule: Field,
}

const _: () = assert!(size_of::<Instance<Base>>() == 96);

impl Collect for Base {
    fn fields(&self) -> SmallVec<[&Field; 8]> {
        // The capsule contains no PyObject references. Keep it until Drop,
        // including when cyclic garbage collection first clears the fields.
        SmallVec::from_slice(&[&self.lock, &self.seed_seq, &self.ctypes, &self.cffi])
    }
}

impl Drop for Base {
    fn drop(&mut self) {
        // SAFETY: our Cython subclasses fill the in-object interface. Mark
        // such a capsule invalid before freeing it. Built-in engines put
        // independent storage behind the capsule and remain callable.
        unsafe {
            let capsule = self.capsule.get(Python::assume_attached());
            if is_capsule(&capsule)
                && ffi::PyCapsule_GetPointer(capsule.as_ptr(), CAPSULE_NAME.as_ptr())
                    == self.bitgen.get().cast()
            {
                ffi::PyCapsule_SetName(capsule.as_ptr(), c"expired BitGenerator".as_ptr());
            }
        }
    }
}

/// A generator and its capsule own the same state. A consumer can retain a
/// capsule after Python releases the generator, without a reference cycle.
/// Only refcounts use the GIL. Callbacks use the bit generator's lock.
struct Storage<G> {
    interface: UnsafeCell<MaybeUninit<CBitGen>>,
    generator: UnsafeCell<G>,
}

#[repr(C)]
struct Engine<G> {
    base: Base,
    storage: Rc<Storage<G>>,
}

impl<G> Collect for Engine<G> {
    fn fields(&self) -> SmallVec<[&Field; 8]> {
        self.base.fields()
    }
}

/// The generators as they are before `__init__`.
trait Blank: BitGen {
    fn blank() -> Self;
}

impl Blank for Mt19937 {
    fn blank() -> Mt19937 {
        Mt19937 {
            key: [0; 624],
            pos: 0,
        }
    }
}

macro_rules! blank_pcg {
    ($t:ident) => {
        impl Blank for $t {
            fn blank() -> $t {
                $t {
                    state: 0,
                    inc: 0,
                    has_uint32: 0,
                    uinteger: 0,
                }
            }
        }
    };
}
blank_pcg!(Pcg64);
blank_pcg!(Pcg64Dxsm);

impl Blank for Philox {
    fn blank() -> Philox {
        Philox::from_key([0; 2], [0; 4])
    }
}

impl Blank for Sfc64 {
    fn blank() -> Sfc64 {
        Sfc64 {
            state: [0; 4],
            has_uint32: 0,
            uinteger: 0,
        }
    }
}

fn base<'a>(slf: &'a Obj<'_>) -> &'a Base {
    // SAFETY: only called for instances of `BitGenerator`; all subclasses start
    // with these fields at the same place.
    unsafe { Instance::value(slf) }
}

fn new_base(py: Python<'_>) -> Base {
    Base {
        bitgen: UnsafeCell::new(MaybeUninit::zeroed()),
        lock: Field::none(py),
        capsule: Field::none(py),
        seed_seq: Field::none(py),
        ctypes: Field::none(py),
        cffi: Field::none(py),
    }
}

fn new<'py>(cls: &Bound<'py, PyType>, _args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    // SAFETY: the type has this layout.
    unsafe { Instance::create(cls, new_base(cls.py())) }
}

fn new_engine<'py, G: Blank>(
    cls: &Bound<'py, PyType>,
    _args: &Args<'_, 'py>,
) -> PyResult<Obj<'py>> {
    let engine = Engine {
        base: new_base(cls.py()),
        storage: Rc::new(Storage {
            generator: UnsafeCell::new(G::blank()),
            interface: UnsafeCell::new(MaybeUninit::zeroed()),
        }),
    };
    // SAFETY: the types with this function have this layout.
    unsafe { Instance::create(cls, engine) }
}

/// The interface to the generator, or an error if there is none.
fn interface_of(slf: &Obj<'_>) -> PyResult<CBitGen> {
    // SAFETY: zeroed or written by `init_engine`.
    unsafe { CBitGen::from_ptr(base(slf).bitgen.get().cast::<c_void>()) }.ok_or_else(|| {
        PyValueError::new_err("Invalid bit generator. The bit generator must be instantiated.")
    })
}

/// Runs `f` on the generator inside an object while holding its lock. `f` must
/// not run any Python code.
fn with_generator<G: Blank, T>(slf: &Obj<'_>, f: impl FnOnce(&mut G) -> T) -> PyResult<T> {
    let py = slf.py();
    let lock = base(slf).lock.get(py);
    if lock.is_none() {
        // `__init__` never ran.
        return Err(PyAttributeError::new_err("__exit__"));
    }
    with_lock(&lock, || {
        // SAFETY: only called for instances of the class for `G`. The lock
        // keeps other threads out, and `f` does not call back into Python.
        Ok(f(unsafe {
            &mut *Instance::<Engine<G>>::value(slf).storage.generator.get()
        }))
    })
}

/// Changes the state of a generator step by step. If a step fails, those before it have
/// their effect, like in NumPy.
fn change_state<G: Blank + Clone>(
    slf: &Obj<'_>,
    change: impl FnOnce(&mut G) -> PyResult<()>,
) -> PyResult<()> {
    let mut state = with_generator(slf, |this: &mut G| this.clone())?;
    let result = change(&mut state);
    with_generator(slf, |this: &mut G| *this = state)?;
    result
}

/// Sets the interface up.
fn connect<G: Blank>(slf: &Obj<'_>) -> PyResult<()> {
    unsafe extern "C" fn release<G>(capsule: *mut ffi::PyObject) {
        // SAFETY: the context owns one strong reference if setup succeeded.
        unsafe {
            let raw = ffi::PyCapsule_GetContext(capsule).cast::<Storage<G>>();
            if !raw.is_null() {
                drop(Rc::from_raw(raw));
            }
        }
    }
    // SAFETY: the class for G owns this allocation, which cannot move. The
    // capsule has the same callbacks and state as the inline Cython interface.
    unsafe {
        let engine = Instance::<Engine<G>>::value(slf);
        let storage = &engine.storage;
        let functions = CBitGen::from_generator(storage.generator.get());
        (*engine.base.bitgen.get()).write(functions);
        (*storage.interface.get()).write(functions);
        let py = slf.py();
        let capsule = Bound::from_owned_ptr_or_err(
            py,
            ffi::PyCapsule_New(
                storage.interface.get().cast(),
                CAPSULE_NAME.as_ptr(),
                Some(release::<G>),
            ),
        )?;
        let raw = Rc::into_raw(Rc::clone(storage));
        if ffi::PyCapsule_SetContext(capsule.as_ptr(), raw.cast_mut().cast()) != 0 {
            drop(Rc::from_raw(raw));
            return Err(PyErr::fetch(py));
        }
        engine.base.capsule.set(capsule);
        Ok(())
    }
}

/// `BitGenerator.__init__`
fn init_base<'py>(slf: &Obj<'py>, seed: Option<&Obj<'py>>) -> PyResult<()> {
    let py = slf.py();
    let this = base(slf);
    this.lock
        .set(imported_from!(py, "threading", "RLock")?.call0()?);
    // SAFETY: the object is not in use yet; zero means that there is no
    // generator.
    unsafe { *this.bitgen.get() = MaybeUninit::zeroed() };
    if slf.get_type().is(BIT_GENERATOR.bind(py)) {
        return Err(PyNotImplementedError::new_err(
            "BitGenerator is a base class and cannot be instantized",
        ));
    }
    this.ctypes.set(py.None().into_bound(py));
    this.cffi.set(py.None().into_bound(py));
    let seed_seq = match seed {
        Some(seed) if seed::is_seed_sequence(seed)? => seed.clone(),
        seed => seed::new_seed_sequence(py, seed)?,
    };
    this.seed_seq.set(seed_seq);
    Ok(())
}

fn init_abstract<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<()> {
    let ([], [seed]) = args.parse_cython("__init__", [], ["|seed"])?;
    init_base(slf, seed)?;
    let this = base(slf);
    // Reinitialization must leave every outstanding capsule pointing
    // at storage we can invalidate when the subclass goes away.
    if !this.capsule.get(slf.py()).is_none() {
        return Ok(());
    }
    // SAFETY: a Cython subclass assigns the callback fields after this
    // constructor returns. Its capsule must point at that exact struct.
    unsafe {
        let capsule = Bound::from_owned_ptr_or_err(
            slf.py(),
            ffi::PyCapsule_New(this.bitgen.get().cast(), CAPSULE_NAME.as_ptr(), None),
        )?;
        this.capsule.set(capsule);
    }
    Ok(())
}

/// `__init__(self, seed=None)` of a subclass.
fn init_engine<'py, G: Blank>(
    slf: &Obj<'py>,
    args: &Args<'_, 'py>,
    seeded: impl FnOnce(&Obj<'py>) -> PyResult<G>,
) -> PyResult<()> {
    let ([], [seed]) = args.parse_cython("__init__", [], ["|seed"])?;
    init_base(slf, seed)?;
    let generator = seeded(&base(slf).seed_seq.get(slf.py()))?;
    with_generator(slf, |this: &mut G| *this = generator)?;
    connect::<G>(slf)
}

fn getstate<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none("__getstate__")?;
    let py = slf.py();
    let state = slf.getattr(intern!(py, "state"))?;
    Ok((state, base(slf).seed_seq.get(py))
        .into_pyobject(py)?
        .into_any())
}

fn setstate<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([state], []) = args.parse_cython("__setstate__", ["state_seed_seq"], [])?;
    let py = slf.py();
    if state.is_instance_of::<PyDict>() {
        // Pickles made before NumPy 2.
        slf.setattr(intern!(py, "state"), state)?;
    } else {
        base(slf).seed_seq.set(state.get_item(1)?);
        slf.setattr(intern!(py, "state"), state.get_item(0)?)?;
    }
    Ok(py.None().into_bound(py))
}

fn reduce<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none("__reduce__")?;
    let py = slf.py();
    let state = slf.getattr(intern!(py, "state"))?;
    let rebuild = imported!(py, ".random._pickle", "__bit_generator_ctor")?;
    let result = (
        rebuild,
        (slf.get_type(),),
        (state, base(slf).seed_seq.get(py)),
    );
    Ok(result.into_pyobject(py)?.into_any())
}

fn abstract_state<'py>(_slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Err(PyNotImplementedError::new_err(
        "Not implemented in base BitGenerator",
    ))
}

fn set_abstract_state<'py>(slf: &Obj<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    not_deleted(value)?;
    abstract_state(slf).map(drop)
}

/// The new value of an attribute that cannot be deleted.
fn not_deleted<'a, 'py>(value: Option<&'a Obj<'py>>) -> PyResult<&'a Obj<'py>> {
    value.ok_or_else(|| PyNotImplementedError::new_err("__del__"))
}

fn spawn<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([n_children], []) = args.parse_cython("spawn", ["n_children"], [])?;
    let n_children: i32 = c_integer(n_children, "int")?;
    if n_children < 0 {
        return Err(PyValueError::new_err("n_children must be non-negative"));
    }
    let py = slf.py();
    let seed_seq = base(slf).seed_seq.get(py);
    if !seed::can_spawn(&seed_seq)? {
        return Err(PyTypeError::new_err(
            "The underlying SeedSequence does not implement spawning.",
        ));
    }
    let class = slf.get_type();
    let children = PyList::empty(py);
    for seed in seed_seq
        .call_method1(intern!(py, "spawn"), (n_children,))?
        .try_iter()?
    {
        let kwargs = PyDict::new(py);
        kwargs.set_item(intern!(py, "seed"), seed?)?;
        children.append(class.call((), Some(&kwargs))?)?;
    }
    Ok(children.into_any())
}

fn random_raw<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([], [size, output]) = args.parse_cython("random_raw", [], ["|size", "|output"])?;
    raw(
        interface_of(slf)?,
        &base(slf).lock.get(slf.py()),
        size,
        output,
    )
}

pub(super) fn raw<'py>(
    mut bitgen: CBitGen,
    lock: &Obj<'py>,
    size: Option<&Obj<'py>>,
    output: Option<&Obj<'py>>,
) -> PyResult<Obj<'py>> {
    let py = lock.py();
    let output = output.map_or(Ok(true), |output| output.is_truthy())?;
    let Some(size) = size.filter(|size| !size.is_none()) else {
        let value = with_lock(lock, || Ok(bitgen.next_raw()))?;
        return Ok(if output {
            value.into_pyobject(py)?.into_any()
        } else {
            py.None().into_bound(py)
        });
    };
    if !output {
        // The sum, not the product, is what NumPy uses.
        let n = np(py)?
            .call_method1("asarray", (size,))?
            .call_method0("sum")?;
        let n = c_ssize(&n)?;
        with_lock(lock, || {
            detach_if(py, true, || {
                for _ in 0..n {
                    black_box(bitgen.next_raw());
                }
            });
            Ok(())
        })?;
        return Ok(py.None().into_bound(py));
    }
    let shape = crate::support::convert::shape_arg(size)?;
    let array = PyArray::empty(py, &shape, &super::dtype_of::<u64>(), Order::C)?;
    let (data, n) = (array.data().cast::<u64>(), array.size());
    with_lock(lock, || {
        detach_if(py, true, || {
            for i in 0..n {
                // SAFETY: the array has `n` elements and nobody else knows it.
                unsafe { data.add(i).write(bitgen.next_raw()) };
            }
        });
        Ok(())
    })?;
    Ok(array.into_any())
}

/// Draws numbers without returning them, to measure the speed.
fn benchmark<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([cnt], [method]) = args.parse_cython("_benchmark", ["cnt"], ["|method"])?;
    bench(
        interface_of(slf)?,
        &base(slf).lock.get(slf.py()),
        c_ssize(cnt)?,
        method,
    )
}

pub(super) fn bench<'py>(
    mut bitgen: CBitGen,
    lock: &Obj<'py>,
    cnt: isize,
    method: Option<&Obj<'py>>,
) -> PyResult<Obj<'py>> {
    let py = lock.py();
    let is_double = match method {
        None => false,
        Some(method) if method.eq("uint64")? => false,
        Some(method) if method.eq("double")? => true,
        Some(_) => return Err(PyValueError::new_err("Unknown method")),
    };
    with_lock(lock, || {
        detach_if(py, true, || {
            for _ in 0..cnt {
                if is_double {
                    black_box(bitgen.next_f64());
                } else {
                    black_box(bitgen.next_u64());
                }
            }
        });
        Ok(())
    })?;
    Ok(py.None().into_bound(py))
}

/// `_common.interface`, a named tuple of the addresses in a `bitgen_t`.
pub fn interface(py: Python<'_>) -> PyResult<Obj<'_>> {
    static CLASS: pyo3::sync::PyOnceLock<Py<PyAny>> = pyo3::sync::PyOnceLock::new();
    let class = CLASS.get_or_try_init(py, || -> PyResult<_> {
        let fields = [
            "state_address",
            "state",
            "next_uint64",
            "next_uint32",
            "next_double",
            "bit_generator",
        ];
        let kwargs = PyDict::new(py);
        kwargs.set_item("module", full_name!(".random._common"))?;
        let namedtuple = imported_from!(py, "collections", "namedtuple")?;
        Ok(namedtuple
            .call(("interface", fields), Some(&kwargs))?
            .unbind())
    })?;
    Ok(class.bind(py).clone())
}

/// The addresses of the state, of the functions `next_uint64`, `next_uint32`
/// and `next_double`, and of the whole struct.
fn addresses(slf: &Obj<'_>) -> PyResult<[usize; 5]> {
    let bitgen = interface_of(slf)?;
    let capsule = base(slf).capsule.get(slf.py());
    // SAFETY: this capsule belongs to this initialized generator.
    let pointer = unsafe { ffi::PyCapsule_GetPointer(capsule.as_ptr(), CAPSULE_NAME.as_ptr()) };
    if pointer.is_null() {
        return Err(PyErr::fetch(slf.py()));
    }
    Ok(raw_addresses(bitgen, pointer))
}

pub(super) fn raw_addresses(bitgen: CBitGen, pointer: *mut c_void) -> [usize; 5] {
    [
        bitgen.state_ptr() as usize,
        bitgen.next_uint64_fn() as usize,
        bitgen.next_uint32_fn() as usize,
        bitgen.next_double_fn() as usize,
        pointer as usize,
    ]
}

fn ctypes<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let known = base(slf).ctypes.get(py);
    if !known.is_none() {
        return Ok(known);
    }
    let value = prepare_ctypes(py, addresses(slf)?)?;
    base(slf).ctypes.set(value.clone());
    Ok(value)
}

pub(super) fn prepare_ctypes(py: Python<'_>, addresses: [usize; 5]) -> PyResult<Obj<'_>> {
    let [state, next_uint64, next_uint32, next_double, bitgen] = addresses;
    let ctypes = py.import("ctypes")?;
    let pointer = ctypes.getattr("c_void_p")?;
    let function = |address: usize, result: &str| {
        let kind = ctypes.call_method1("CFUNCTYPE", (ctypes.getattr(result)?, &pointer))?;
        ctypes.call_method1("cast", (address, kind))
    };
    interface(py)?.call1((
        state,
        pointer.call1((state,))?,
        function(next_uint64, "c_uint64")?,
        function(next_uint32, "c_uint32")?,
        function(next_double, "c_double")?,
        pointer.call1((bitgen,))?,
    ))
}

fn cffi<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let known = base(slf).cffi.get(py);
    if !known.is_none() {
        return Ok(known);
    }
    let value = prepare_cffi(py, addresses(slf)?)?;
    base(slf).cffi.set(value.clone());
    Ok(value)
}

pub(super) fn prepare_cffi(py: Python<'_>, addresses: [usize; 5]) -> PyResult<Obj<'_>> {
    let cffi = py.import("cffi").map_err(|cause| {
        if !cause.is_instance_of::<PyImportError>(py) {
            return cause;
        }
        let err = PyImportError::new_err("cffi cannot be imported.");
        err.set_cause(py, Some(cause));
        err
    })?;
    let [state, next_uint64, next_uint32, next_double, bitgen] = addresses;
    let ffi = cffi.call_method0("FFI")?;
    let cast = |kind: &str, address: usize| ffi.call_method1("cast", (kind, address));
    interface(py)?.call1((
        state,
        cast("void *", state)?,
        cast("uint64_t (*)(void *)", next_uint64)?,
        cast("uint32_t (*)(void *)", next_uint32)?,
        cast("double (*)(void *)", next_double)?,
        cast("void *", bitgen)?,
    ))
}

fn lock<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(base(slf).lock.get(slf.py()))
}

fn capsule<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(base(slf).capsule.get(slf.py()))
}

fn seed_seq<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(base(slf).seed_seq.get(slf.py()))
}

/// `{'bit_generator': name, 'state': {…}}`
fn state_dict<'py>(name: &Obj<'py>, state: &[(&str, Obj<'py>)]) -> PyResult<Bound<'py, PyDict>> {
    let py = name.py();
    let inner = PyDict::new(py);
    for (name, value) in state {
        inner.set_item(name, value)?;
    }
    let dict = PyDict::new(py);
    dict.set_item(intern!(py, "bit_generator"), name)?;
    dict.set_item(intern!(py, "state"), inner)?;
    Ok(dict)
}

/// Checks that `value` is the state of a generator of the same class. The message can have
/// the name of the class in it.
fn check_state<'py>(
    slf: &Obj<'py>,
    value: &Obj<'py>,
    message: fn(&Obj<'py>) -> String,
) -> PyResult<()> {
    let Ok(dict) = value.cast::<PyDict>() else {
        return Err(PyTypeError::new_err("state must be a dict"));
    };
    let name = class_name(slf)?;
    let is_same = match dict.get_item(intern!(slf.py(), "bit_generator"))? {
        Some(given) => !given.ne(&name)?,
        None => false,
    };
    if is_same {
        Ok(())
    } else {
        Err(PyValueError::new_err(message(&name)))
    }
}

/// `value['has_uint32']`
fn has_uint32_of(value: &Obj<'_>) -> PyResult<i32> {
    c_integer(&value.get_item("has_uint32")?, "int")
}

/// `value['uinteger']`
fn uinteger_of(value: &Obj<'_>) -> PyResult<u32> {
    c_integer(&value.get_item("uinteger")?, "uint32_t")
}

/// A new generator of the same class with the same state, for `jumped`.
fn duplicate<'py>(slf: &Obj<'py>, class: &StaticType) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let copy = slf.getattr(intern!(py, "__class__"))?.call0()?;
    if !class.is_type_of(&copy) {
        return Err(PyTypeError::new_err(format!(
            "Cannot convert {} to {}",
            crate::support::type_name_of(&copy),
            crate::support::py_type_name(&class.bind(py)),
        )));
    }
    copy.setattr(intern!(py, "state"), slf.getattr(intern!(py, "state"))?)?;
    Ok(copy)
}

/// `value & (2**bits - 1)`, the low bits in two's complement.
pub(super) fn wrap_int<'py>(value: &Obj<'py>, bits: u32) -> PyResult<Obj<'py>> {
    let mask = PyInt::new(value.py(), 1).lshift(bits)?.sub(1)?;
    value.bitand(mask)
}

/// `int(2**exponent)`
fn power_of_two(py: Python<'_>, exponent: u32) -> PyResult<Obj<'_>> {
    PyInt::new(py, 1).lshift(exponent)
}

/// Splits an integer of `N * 64` bits, or converts an array of `N` elements
/// (`int_to_array` with `uint_size=64`).
fn int_to_array<const N: usize>(value: &Obj<'_>, name: &str) -> PyResult<[u64; N]> {
    let py = value.py();
    let bits = N as u32 * 64;
    let value = np(py)?.call_method1("asarray", (value,))?;
    if value.cast::<PyArray>()?.ndim() == 0 {
        let value = py.get_type::<PyInt>().call1((value,))?;
        if value.lt(0)? || value.ge(power_of_two(py, bits)?)? {
            return Err(PyValueError::new_err(format!(
                "{name} must be positive and less than 2**{bits}."
            )));
        }
        let bytes = value.call_method1(intern!(py, "to_bytes"), (N * 8, "little"))?;
        let bytes = bytes.cast::<PyBytes>()?.as_bytes();
        let word =
            |i: usize| u64::from_le_bytes(bytes[i * 8..][..8].try_into().expect("eight bytes"));
        return Ok(std::array::from_fn(word));
    }
    let uint64 = PyDescr::from_dtype(py, &super::dtype_of::<u64>());
    let words = value.call_method1(intern!(py, "astype"), (uint64,))?;
    if words.cast::<PyArray>()?.dims() != [N as isize] {
        return Err(PyValueError::new_err(format!(
            "{name} must have {N} elements when using array form"
        )));
    }
    let words = elements_of::<u64>(&words)?;
    Ok(words.try_into().expect("the shape was checked"))
}

// MT19937

fn init_mt19937<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<()> {
    init_engine(slf, args, |seed_seq| {
        Ok(Mt19937::from_seed_words(&state_items(seed_seq)?))
    })
}

/// `_legacy_seeding(seed)`: what `np.random.seed` does.
fn legacy_seeding<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([seed], []) = args.parse_cython("_legacy_seeding", ["seed"], [])?;
    reseed(slf, Some(seed))?;
    Ok(slf.py().None().into_bound(slf.py()))
}

pub fn reseed<'py>(slf: &Obj<'py>, seed: Option<&Obj<'py>>) -> PyResult<()> {
    let py = slf.py();
    match seed {
        Some(seed) if !seed.is_none() => {
            let mut seed = seed.clone();
            match integer_seed(&mut seed) {
                Ok(seed) => with_generator(slf, |this: &mut Mt19937| this.legacy_seed(seed))?,
                Err(err) if err.is_instance_of::<PyTypeError>(py) => {
                    let key = array_seed(&seed)?;
                    with_generator(slf, |this: &mut Mt19937| this.legacy_seed_by_array(&key))?
                        .or_raise()?;
                }
                Err(err) => return Err(err),
            }
        }
        _ => {
            let words = state_items(&seed::new_seed_sequence(py, None)?)?;
            with_generator(slf, |this: &mut Mt19937| this.replace_key(&words))?;
        }
    }
    base(slf).seed_seq.set(py.None().into_bound(py));
    Ok(())
}

fn seed_out_of_range() -> PyErr {
    PyValueError::new_err("Seed must be between 0 and 2**32 - 1")
}

/// A seed that is an integer. An array is squeezed, also for the caller, who takes it for a
/// sequence of integers after a `TypeError`.
fn integer_seed(seed: &mut Obj<'_>) -> PyResult<u32> {
    let py = seed.py();
    if let Some(squeeze) = seed.getattr_opt(intern!(py, "squeeze"))? {
        *seed = squeeze.call0()?;
    }
    // SAFETY: a plain C API call on a live object.
    let index = unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyNumber_Index(seed.as_ptr()))? };
    index.extract::<u32>().map_err(|_| seed_out_of_range())?;
    // The number is only checked. Cython converts the object itself, which needs `__int__`.
    c_integer(seed, "uint32_t")
}

fn array_seed(seed: &Obj<'_>) -> PyResult<Vec<u32>> {
    let py = seed.py();
    let array = np(py)?.call_method1("asarray", (seed,))?;
    let array = array.cast::<PyArray>()?;
    if array.size() == 0 {
        return Err(PyValueError::new_err("Seed must be non-empty"));
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("casting", "safe")?;
    let int64 = PyDescr::from_dtype(py, &super::dtype_of::<i64>());
    let array = array.call_method("astype", (int64,), Some(&kwargs))?;
    let array = array.cast::<PyArray>()?;
    if array.ndim() != 1 {
        return Err(PyValueError::new_err("Seed array must be 1-d"));
    }
    elements_of::<i64>(array)?
        .into_iter()
        .map(|value| u32::try_from(value).map_err(|_| seed_out_of_range()))
        .collect()
}

fn mt19937_jumped<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([], [jumps]) = args.parse_cython("jumped", [], ["|jumps"])?;
    let jumps: isize = jumps.map_or(Ok(1), |jumps| c_integer(jumps, "npy_intp"))?;
    let copy = duplicate(slf, &MT19937)?;
    let start = with_generator(&copy, |this: &mut Mt19937| this.clone())?;
    let result = detach_if(slf.py(), true, || start.jumped(jumps));
    with_generator(&copy, |this: &mut Mt19937| *this = result)?;
    Ok(copy)
}

fn mt19937_state<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let Mt19937 { key, pos } = with_generator(slf, |this: &mut Mt19937| this.clone())?;
    let state = [
        ("key", array_of(py, &key)?.into_any()),
        ("pos", pos.into_pyobject(py)?.into_any()),
    ];
    Ok(state_dict(&class_name(slf)?, &state)?.into_any())
}

fn set_mt19937_state<'py>(slf: &Obj<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let py = slf.py();
    let mut value = not_deleted(value)?.clone();
    if let Ok(legacy) = value.cast::<PyTuple>() {
        if legacy.get_item(0)?.ne("MT19937")? || ![3, 5].contains(&legacy.len()) {
            return Err(PyValueError::new_err("state is not a legacy MT19937 state"));
        }
        let state = [("key", legacy.get_item(1)?), ("pos", legacy.get_item(2)?)];
        value = state_dict(PyString::new(py, "MT19937").as_any(), &state)?.into_any();
    }
    check_state(slf, &value, |name| {
        format!("state must be for a {name} PRNG")
    })?;
    let state = value.get_item("state")?;
    let key = state.get_item("key")?;
    change_state(slf, |this: &mut Mt19937| {
        match key.cast::<PyArray>() {
            Ok(array)
                if *array.dtype() == super::dtype_of::<u32>()
                    && array.ndim() == 1
                    && array.size() >= 624 =>
            {
                this.key.copy_from_slice(&elements_of::<u32>(&key)?[..624]);
            }
            _ => {
                for (i, word) in this.key.iter_mut().enumerate() {
                    *word = c_integer(&key.get_item(i)?, "uint32_t")?;
                }
            }
        }
        this.pos = c_integer(&state.get_item("pos")?, "int")?;
        Ok(())
    })
}

// PCG64 and PCG64DXSM

/// The two variants of PCG64 differ in how they step.
trait Pcg: Blank + Clone {
    const CLASS: &'static StaticType;
    fn from_words(words: [u64; 4]) -> Self;
    fn from_parts(state: u128, inc: u128, has_uint32: i32, uinteger: u32) -> Self;
    fn parts(&self) -> (u128, u128, i32, u32);
    fn advance_by(&mut self, delta: u128);
}

macro_rules! impl_pcg {
    ($t:ident, $class:ident) => {
        impl Pcg for $t {
            const CLASS: &'static StaticType = &$class;

            fn from_words(words: [u64; 4]) -> $t {
                $t::from_seed_words(words)
            }

            fn from_parts(state: u128, inc: u128, has_uint32: i32, uinteger: u32) -> $t {
                $t {
                    state,
                    inc,
                    has_uint32,
                    uinteger,
                }
            }

            fn parts(&self) -> (u128, u128, i32, u32) {
                (self.state, self.inc, self.has_uint32, self.uinteger)
            }

            fn advance_by(&mut self, delta: u128) {
                self.advance(delta);
            }
        }
    };
}
impl_pcg!(Pcg64, PCG64);
impl_pcg!(Pcg64Dxsm, PCG64DXSM);

fn init_pcg<'py, G: Pcg>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<()> {
    init_engine(slf, args, |seed_seq| {
        state_words(seed_seq).map(G::from_words)
    })
}

fn pcg_advance<'py, G: Pcg>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([delta], []) = args.parse_cython("advance", ["delta"], [])?;
    let delta = split_words(&wrap_int(delta, 128)?)?;
    with_generator(slf, |this: &mut G| this.advance_by(delta))?;
    Ok(slf.clone())
}

fn pcg_jumped<'py, G: Pcg>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([], [jumps]) = args.parse_cython("jumped", [], ["|jumps"])?;
    let py = slf.py();
    let copy = duplicate(slf, G::CLASS)?;
    // The golden ratio times 2**128, made odd.
    let step = 0x9e3779b97f4a7c15f39cc0605cedc835_u128.into_pyobject(py)?;
    let int = py.get_type::<PyInt>();
    let jumps = match jumps {
        Some(jumps) => int.call1((jumps,))?,
        None => PyInt::new(py, 1).into_any(),
    };
    copy.call_method1(intern!(py, "advance"), (step.mul(jumps)?,))?;
    Ok(copy)
}

fn pcg_state<'py, G: Pcg>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let (state, inc, has_uint32, uinteger) = with_generator(slf, |this: &mut G| this.parts())?;
    let state = [
        ("state", state.into_pyobject(py)?.into_any()),
        ("inc", inc.into_pyobject(py)?.into_any()),
    ];
    let dict = state_dict(&class_name(slf)?, &state)?;
    dict.set_item("has_uint32", has_uint32)?;
    dict.set_item("uinteger", uinteger)?;
    Ok(dict.into_any())
}

/// A number of 128 bits, converted by way of two elements of an array.
fn split_words(value: &Obj<'_>) -> PyResult<u128> {
    let py = value.py();
    let words = PyArray::empty(py, &[2], &super::dtype_of::<u64>(), Order::C)?;
    let modulus = power_of_two(py, 64)?;
    words.set_item(0, value.floor_div(&modulus)?)?;
    words.set_item(1, value.rem(&modulus)?)?;
    // SAFETY: a new array of this type.
    let words = unsafe { super::elements::<u64>(&words) };
    Ok(u128::from(words[0]) << 64 | u128::from(words[1]))
}

fn set_pcg_state<'py, G: Pcg>(slf: &Obj<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let value = not_deleted(value)?;
    check_state(slf, value, |name| format!("state must be for a {name} RNG"))?;
    let state = value.get_item("state")?;
    let number = split_words(&state.get_item("state")?)?;
    let inc = split_words(&state.get_item("inc")?)?;
    let state = G::from_parts(number, inc, has_uint32_of(value)?, uinteger_of(value)?);
    with_generator(slf, |this: &mut G| *this = state)
}

// Philox

fn init_philox<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<()> {
    let ([], given) = args.parse_cython("__init__", [], ["seed", "counter", "key"])?;
    let [seed, counter, key] = given.map(|arg| arg.filter(|arg| !arg.is_none()));
    let py = slf.py();
    if seed.is_some() && key.is_some() {
        return Err(PyValueError::new_err("seed and key cannot be both used"));
    }
    init_base(slf, seed)?;
    let this = base(slf);
    let key = match key {
        Some(key) => {
            let key = int_to_array::<2>(key, "key")?;
            this.seed_seq.set(py.None().into_bound(py));
            key
        }
        None => state_items(&this.seed_seq.get(py))?,
    };
    let counter = match counter {
        Some(counter) => int_to_array::<4>(counter, "counter")?,
        None => [0; 4],
    };
    let generator = Philox::from_key(key, counter);
    with_generator(slf, |this: &mut Philox| *this = generator)?;
    connect::<Philox>(slf)
}

fn philox_state<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let this = with_generator(slf, |this: &mut Philox| this.clone())?;
    let state = [
        ("counter", array_of(py, &this.counter)?.into_any()),
        ("key", array_of(py, &this.key)?.into_any()),
    ];
    let dict = state_dict(&class_name(slf)?, &state)?;
    dict.set_item("buffer", array_of(py, &this.buffer)?)?;
    dict.set_item("buffer_pos", this.buffer_pos)?;
    dict.set_item("has_uint32", this.has_uint32)?;
    dict.set_item("uinteger", this.uinteger)?;
    Ok(dict.into_any())
}

fn set_philox_state<'py>(slf: &Obj<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let value = not_deleted(value)?;
    check_state(slf, value, |name| {
        format!("state must be for a {name} PRNG")
    })?;
    let word = |items: &Obj<'py>, i: usize| c_integer(&items.get_item(i)?, "uint64_t");
    change_state(slf, |this: &mut Philox| {
        for i in 0..4 {
            this.counter[i] = word(&value.get_item("state")?.get_item("counter")?, i)?;
            if i < 2 {
                this.key[i] = word(&value.get_item("state")?.get_item("key")?, i)?;
            }
        }
        for i in 0..4 {
            this.buffer[i] = word(&value.get_item("buffer")?, i)?;
        }
        this.has_uint32 = has_uint32_of(value)?;
        this.uinteger = uinteger_of(value)?;
        this.buffer_pos = c_integer(&value.get_item("buffer_pos")?, "int")?;
        Ok(())
    })
}

fn philox_advance<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([delta], []) = args.parse_cython("advance", ["delta"], [])?;
    let delta = int_to_array::<4>(&wrap_int(delta, 256)?, "step")?;
    with_generator(slf, |this: &mut Philox| this.advance(delta))?;
    Ok(slf.clone())
}

fn philox_jumped<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([], [jumps]) = args.parse_cython("jumped", [], ["|jumps"])?;
    let py = slf.py();
    let copy = duplicate(slf, &PHILOX)?;
    let step = power_of_two(py, 128)?;
    let delta = match jumps {
        Some(jumps) => jumps.mul(step)?,
        None => step,
    };
    copy.call_method1(intern!(py, "advance"), (delta,))?;
    Ok(copy)
}

// SFC64

fn init_sfc64<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<()> {
    init_engine(slf, args, |seed_seq| {
        state_words(seed_seq).map(Sfc64::from_seed_words)
    })
}

fn sfc64_state<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let this = with_generator(slf, |this: &mut Sfc64| this.clone())?;
    let state = [("state", array_of(py, &this.state)?.into_any())];
    let dict = state_dict(&class_name(slf)?, &state)?;
    dict.set_item("has_uint32", this.has_uint32)?;
    dict.set_item("uinteger", this.uinteger)?;
    Ok(dict.into_any())
}

fn set_sfc64_state<'py>(slf: &Obj<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let py = slf.py();
    let value = not_deleted(value)?;
    check_state(slf, value, |_| {
        // NumPy forgot that this is a template.
        "state must be for a {self.__class__.__name__} RNG".to_owned()
    })?;
    let words = PyArray::empty(py, &[4], &super::dtype_of::<u64>(), Order::C)?;
    // Broadcasts and converts like any assignment to an array.
    let all = pyo3::types::PySlice::full(py);
    words.set_item(all, value.get_item("state")?.get_item("state")?)?;
    let words = elements_of::<u64>(&words)?;
    let state = Sfc64 {
        state: [words[0], words[1], words[2], words[3]],
        has_uint32: has_uint32_of(value)?,
        uinteger: uinteger_of(value)?,
    };
    with_generator(slf, |this: &mut Sfc64| *this = state)
}

/// Fills in one of the subclasses.
macro_rules! engine_type {
    ($py:expr, $class:ident, $generator:ty, $name:literal, $init:expr, $methods:expr, $attributes:expr) => {
        $class.ready(
            $py,
            qualified!($name),
            size_of::<Instance<Engine<$generator>>>(),
            |t| {
                Instance::<Engine<$generator>>::collect(t);
                t.tp_flags |= ffi::Py_TPFLAGS_BASETYPE;
                t.tp_base = BIT_GENERATOR.as_ptr();
                t.tp_doc = class_doc(docs::$class);
                t.tp_new = Some(slot!(new new_engine::<$generator>));
                t.tp_init = Some(slot!(init PyAny, $init));
                t.tp_methods = document($methods, docs::$class);
                t.tp_getset = document_attributes($attributes, docs::$class);
            },
        )?
    };
}

pub fn init(py: Python<'_>) -> PyResult<()> {
    // SAFETY: runs once; the slots match the layouts.
    unsafe {
        BIT_GENERATOR.ready(
            py,
            qualified!(".random.bit_generator.BitGenerator"),
            size_of::<Instance<Base>>(),
            |t| {
                Instance::<Base>::collect(t);
                t.tp_flags |= ffi::Py_TPFLAGS_BASETYPE;
                t.tp_doc = class_doc(docs::BIT_GENERATOR);
                t.tp_new = Some(slot!(new new));
                t.tp_init = Some(slot!(init PyAny, init_abstract));
                let methods = methods!(PyAny {
                    "__getstate__" => getstate,
                    "__setstate__" => setstate,
                    "__reduce__" => reduce,
                    "spawn" => spawn,
                    "random_raw" => random_raw,
                    "_benchmark" => benchmark,
                });
                t.tp_methods = document(methods, docs::BIT_GENERATOR);
                let attributes = getset!(PyAny {
                    "lock" => lock;
                    "capsule" => capsule;
                    "_seed_seq" => seed_seq;
                    "_ctypes" => stored_ctypes;
                    "_cffi" => stored_cffi;
                    "state" => abstract_state, set set_abstract_state;
                    "seed_seq" => seed_seq;
                    "ctypes" => ctypes;
                    "cffi" => cffi;
                });
                t.tp_getset = document_attributes(attributes, docs::BIT_GENERATOR);
            },
        )?;
        engine_type!(
            py,
            MT19937,
            Mt19937,
            ".random._mt19937.MT19937",
            init_mt19937,
            methods!(PyAny {
                "_legacy_seeding" => legacy_seeding,
                "jumped" => mt19937_jumped,
            }),
            getset!(PyAny { "state" => mt19937_state, set set_mt19937_state; })
        );
        engine_type!(
            py,
            PCG64,
            Pcg64,
            ".random._pcg64.PCG64",
            init_pcg::<Pcg64>,
            methods!(PyAny {
                "jumped" => pcg_jumped::<Pcg64>,
                "advance" => pcg_advance::<Pcg64>,
            }),
            getset!(PyAny { "state" => pcg_state::<Pcg64>, set set_pcg_state::<Pcg64>; })
        );
        engine_type!(
            py,
            PCG64DXSM,
            Pcg64Dxsm,
            ".random._pcg64.PCG64DXSM",
            init_pcg::<Pcg64Dxsm>,
            methods!(PyAny {
                "jumped" => pcg_jumped::<Pcg64Dxsm>,
                "advance" => pcg_advance::<Pcg64Dxsm>,
            }),
            getset!(PyAny { "state" => pcg_state::<Pcg64Dxsm>, set set_pcg_state::<Pcg64Dxsm>; })
        );
        engine_type!(
            py,
            PHILOX,
            Philox,
            ".random._philox.Philox",
            init_philox,
            methods!(PyAny {
                "jumped" => philox_jumped,
                "advance" => philox_advance,
            }),
            getset!(PyAny { "state" => philox_state, set set_philox_state; })
        );
        engine_type!(
            py,
            SFC64,
            Sfc64,
            ".random._sfc64.SFC64",
            init_sfc64,
            methods!(PyAny {}),
            getset!(PyAny { "state" => sfc64_state, set set_sfc64_state; })
        );
    }
    Ok(())
}

fn stored_ctypes<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(base(slf).ctypes.get(slf.py()))
}

fn stored_cffi<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(base(slf).cffi.get(slf.py()))
}

pub fn mt19937_module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, full_name!(".random._mt19937"))?;
    m.setattr("operator", py.import("operator")?)?;
    m.setattr("np", np(py)?)?;
    m.setattr("__all__", ["MT19937"])?;
    m.setattr("MT19937", MT19937.bind(py))?;
    Ok(m)
}

pub fn pcg64_module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, full_name!(".random._pcg64"))?;
    m.setattr("np", np(py)?)?;
    m.setattr("__all__", ["PCG64"])?;
    m.setattr("PCG64", PCG64.bind(py))?;
    m.setattr("PCG64DXSM", PCG64DXSM.bind(py))?;
    Ok(m)
}

pub fn philox_module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, full_name!(".random._philox"))?;
    m.setattr("np", np(py)?)?;
    m.setattr("__all__", ["Philox"])?;
    m.setattr("Philox", PHILOX.bind(py))?;
    Ok(m)
}

pub fn sfc64_module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, full_name!(".random._sfc64"))?;
    m.setattr("np", np(py)?)?;
    m.setattr("__all__", ["SFC64"])?;
    m.setattr("SFC64", SFC64.bind(py))?;
    Ok(m)
}

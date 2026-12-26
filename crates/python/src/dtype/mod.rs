//! The type `numpy.dtype`, its metaclass and the DType classes
//! (`_core/src/multiarray/{descriptor,dtypemeta,abstractdtypes,usertypes,convert_datatype}.c`).
//!
//! An instance of `numpy.dtype` holds a core [`DType`]. [`object`] and [`from_object`] convert
//! between them, and [`of`] looks into an object. The builtin dtypes have one object each, so
//! `np.dtype("i4") is np.dtype("int32")`; for all others every call of [`object`] makes a new one.
//! Keep the object somebody gave you, or use [`convert::convert`], if its identity matters.
//!
//! | file | contents |
//! |---|---|
//! | [`classes`] | `numpy._DTypeMeta`, `numpy.dtypes.*`, from classes to objects and back |
//! | [`attributes`] | attributes of dtypes, texts, comparisons and access to fields |
//! | [`convert`] | `np.dtype(anything)` |
//! | [`pickle`] | `__reduce__` and `__setstate__` |
//! | [`stringdtype`] | `numpy.dtypes.StringDType` |
//! | [`casting`] | the objects that `_get_castingimpl` returns |
//! | [`functions`] | `can_cast`, `result_type` and other functions of the module |
//! | [`elements`], [`datetime`] | elements from and to Python objects |
//! | [`user`] | registration of dtypes that do not belong to NumPy |

pub mod attributes;
pub mod casting;
pub mod classes;
pub mod convert;
pub mod datetime;
pub mod elements;
pub mod functions;
pub mod pickle;
pub mod renames;
pub mod stringdtype;
pub mod user;

use std::cell::{Cell, OnceCell, RefCell};
use std::ffi::CStr;
use std::ptr;
use std::rc::Rc;
use std::sync::Arc;

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyTuple};
use rustynumpy_core::NdArray;
use rustynumpy_core::dtype::{DType, DTypeClass, DateTimeMeta, Metadata, TypeArg, TypeNum};
use rustynumpy_core::scalar::Scalar;

use crate::runtime::{Object, Payload, StaticType, TypeBuilder, slot, types};

pub use attributes::description;
pub use classes::{DTYPE_META, class_object, class_of};
pub use convert::{
    for_new_array, from_object, optional_for_new_array, optional_from_object, optional_type_arg,
    type_arg_from_object,
};

/// `numpy.dtype`
pub static DTYPE: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy.dtype")
        .metaclass(&DTYPE_META.get(py)?)
        .instances_of::<Descriptor>()
        .subclassable()
        .slots(&[slot::tp_new(convert::tp_new)])
        .slots(attributes::SLOTS)
        .methods(attributes::METHODS)
        .properties(attributes::PROPERTIES)
        .build(py)
});

/// The value of a dtype object, and the Python objects made from it when they are asked for.
struct State {
    dtype: DType,
    /// `dtype.names`
    names: OnceCell<Py<PyTuple>>,
    /// The dictionary behind `dtype.fields`.
    fields: OnceCell<Py<PyDict>>,
    /// `dtype.subdtype`
    subdtype: OnceCell<Py<PyTuple>>,
    /// The hash, or -1.
    hash: Cell<isize>,
}

impl State {
    fn new(dtype: DType) -> State {
        State {
            dtype,
            names: OnceCell::new(),
            fields: OnceCell::new(),
            subdtype: OnceCell::new(),
            hash: Cell::new(-1),
        }
    }
}

/// What an instance of `numpy.dtype` holds.
///
/// `__setstate__` and assignments to `names` change the value. References to the old one may be in
/// use at that time, so old values stay until the object goes away.
pub struct Descriptor {
    first: State,
    /// Later values, which stay where they are when the vector moves.
    later: RefCell<Vec<Rc<State>>>,
    /// The last of `later`, or null for `first`.
    current: Cell<*const State>,
}

// SAFETY: the type is made with `instances_of`.
unsafe impl Payload for Descriptor {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &DTYPE;
}

impl Descriptor {
    fn new(dtype: DType) -> Descriptor {
        Descriptor {
            first: State::new(dtype),
            later: RefCell::default(),
            current: Cell::new(ptr::null()),
        }
    }

    #[inline]
    fn state(&self) -> &State {
        // SAFETY: null, or a value in `later`, which only grows.
        unsafe { self.current.get().as_ref() }.unwrap_or(&self.first)
    }

    fn replace(&self, dtype: DType) {
        let state = Rc::new(State::new(dtype));
        self.current.set(Rc::as_ptr(&state));
        self.later.borrow_mut().push(state);
    }
}

/// The value of a cell, which `make` provides at first. `make` may run Python code that gets here
/// again; the first value stays.
fn cached<T>(cell: &OnceCell<T>, make: impl FnOnce() -> PyResult<T>) -> PyResult<&T> {
    if let Some(value) = cell.get() {
        return Ok(value);
    }
    let value = make()?;
    Ok(cell.get_or_init(|| value))
}

/// Does the object have this attribute? One that fails with any error counts as missing
/// (`PyObject_HasAttrString`).
fn has_attribute(object: &Object<'_>, name: &CStr) -> bool {
    // SAFETY: a valid object and a text that ends with a zero.
    unsafe { ffi::PyObject_HasAttrString(object.as_ptr(), name.as_ptr()) != 0 }
}

/// The descriptor if the object is a `numpy.dtype`.
#[inline]
pub fn of<'a>(object: &'a Object<'_>) -> Option<&'a DType> {
    types::data::<Descriptor>(object).map(|d| &d.state().dtype)
}

/// The descriptor of `self`.
#[inline]
fn this<'a>(slf: &'a Object<'_>) -> &'a DType {
    &descriptor(slf).state().dtype
}

fn descriptor<'a>(slf: &'a Object<'_>) -> &'a Descriptor {
    match types::data(slf) {
        Some(descriptor) => descriptor,
        None => unreachable!("Python checks the type of `self`"),
    }
}

/// The one object of a builtin dtype, without looking at the dtype's parameters.
pub fn builtin(py: Python<'_>, num: TypeNum) -> PyResult<Object<'_>> {
    const COUNT: usize = 32;
    static KNOWN: [PyOnceLock<Py<PyAny>>; COUNT] = [const { PyOnceLock::new() }; COUNT];
    let dtype = DType::builtin(num);
    match KNOWN.get(num as usize) {
        // Each `StringDType()` is another object, because its strings belong to it.
        Some(known) if num.is_legacy() => {
            let known = known.get_or_try_init(py, || fresh(py, dtype).map(Bound::unbind))?;
            Ok(known.bind(py).clone())
        }
        _ => fresh(py, dtype),
    }
}

/// Is it one of the dtypes that [`builtin`] has an object for?
fn is_builtin(dtype: &DType) -> bool {
    let num = dtype.num();
    dtype.ext().is_none()
        && num.is_legacy()
        && !dtype.is_swapped()
        && dtype.itemsize() == num.itemsize()
        && dtype.datetime_meta() == DateTimeMeta::GENERIC
}

/// The `numpy.dtype` for a descriptor. Builtin dtypes have one object each.
pub fn object<'py>(py: Python<'py>, dtype: &DType) -> PyResult<Object<'py>> {
    if is_builtin(dtype) {
        return builtin(py, dtype.num());
    }
    if let DTypeClass::User(class) = dtype.class()
        && let Some(known) = user::singleton(py, class, dtype)?
    {
        return Ok(known);
    }
    fresh(py, dtype.clone())
}

/// A new object, also for builtin dtypes (`PyArray_DescrNew`).
pub fn fresh(py: Python<'_>, dtype: DType) -> PyResult<Object<'_>> {
    let class = class_object(py, dtype.class())?;
    types::new_instance(py, Some(&class), Descriptor::new(dtype))
}

/// The object for an operand type: a dtype or a DType class.
pub fn type_arg<'py>(py: Python<'py>, arg: &TypeArg) -> PyResult<Object<'py>> {
    match arg {
        TypeArg::Instance(dtype) => object(py, dtype),
        TypeArg::Class(class) => Ok(class_object(py, *class)?.into_any()),
    }
}

/// Is it a type whose descriptor has no parameters?
pub fn is_plain(num: TypeNum) -> bool {
    num.is_bool() || num.is_number() || matches!(num, TypeNum::Object)
}

/// A Python object as an attachment of a core dtype: `metadata`, a title, a scalar type or the
/// missing value of a `StringDType`.
pub fn attach(object: &Object<'_>) -> Metadata {
    Arc::new(object.clone().unbind())
}

/// The Python object behind an attachment made with [`attach`]; `None` stands for foreign ones.
pub fn attached<'py>(py: Python<'py>, attachment: &Metadata) -> Object<'py> {
    match attachment.downcast_ref::<Py<PyAny>>() {
        Some(object) => object.bind(py).clone(),
        None => py.None().into_bound(py),
    }
}

/// `SAME_METADATA`: equal objects, or two NaN (`na_eq_cmp`).
pub fn same_attachment(py: Python<'_>, a: &Metadata, b: &Metadata) -> bool {
    same_or_nan(&attached(py, a), &attached(py, b))
}

/// Is a value the missing value of a `StringDType`? NumPy compares it as a NumPy scalar.
pub fn is_attachment(py: Python<'_>, value: &Scalar, attachment: &Metadata) -> bool {
    let scalar = crate::array::make::new(py, NdArray::from_scalar(value))
        .and_then(|array| crate::scalars::from_array0d(&array));
    scalar.is_ok_and(|scalar| same_or_nan(&scalar, &attached(py, attachment)))
}

fn same_or_nan<'py>(a: &Object<'py>, b: &Object<'py>) -> bool {
    if a.is(b) {
        return true;
    }
    let nan = |o: &Object<'_>| o.extract::<f64>().is_ok_and(f64::is_nan);
    let float = |o: &Object<'_>| o.is_instance_of::<pyo3::types::PyFloat>();
    if float(a) && float(b) && nan(a) && nan(b) {
        return true;
    }
    // Objects that cannot be compared, or whose answer is neither yes nor no, differ.
    a.eq(b).unwrap_or(false)
}

/// `METADATA_REPR`
pub fn attachment_repr(py: Python<'_>, attachment: &Metadata) -> String {
    let shown = attached(py, attachment).repr();
    shown.map_or_else(|_| "<object>".to_owned(), |shown| crate::runtime::text::lossy(&shown))
}

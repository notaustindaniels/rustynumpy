//! Dtypes that do not belong to NumPy (`_core/src/multiarray/usertypes.c`, and
//! `PyArrayInitDTypeMeta_FromSpec` in `dtypemeta.c`).
//!
//! A dtype consists of a [`UserDType`], which tells the core crates how it is cast, promoted and
//! sorted, and a [`Conversion`] between its elements and Python objects:
//!
//! * [`register`] is `PyArray_RegisterDataType`: the dtype has no parameters, a type number and one
//!   object, `numpy.dtype[scalar_type]` is made as its class, and `np.dtype(scalar_type)` finds it.
//! * [`register_class`] is for dtypes of the new style, which bring their class along. Make it with
//!   `TypeBuilder::new(..).base(&DTYPE.get(py)?).instances_of::<Descriptor>()` and a `tp_new` that
//!   returns [`super::fresh`]`(py, class.dtype(Some(parameters)))`.
//!
//! Registered dtypes stay until the process ends.

use std::ffi::CString;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, Ordering};

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyType;
use rustynumpy_core::dtype::{DType, DTypeClass, UserClass, UserDType};

use super::{DTYPE, Descriptor, classes, fresh};
use crate::runtime::{Object, OrRaise, TypeBuilder};
use crate::scalars::types as scalars;

/// `dtype.item(element)`: makes an object of the element at the address, which can be unaligned.
pub type LoadFn = for<'py> unsafe fn(Python<'py>, &DType, *const u8) -> PyResult<Object<'py>>;
/// Converts an object and writes it to the element at the address, which can be unaligned.
pub type StoreFn = for<'py> unsafe fn(&Object<'py>, &DType, *mut u8) -> PyResult<()>;

/// Conversion between elements and Python objects (`getitem`, `setitem`).
#[derive(Clone, Copy)]
pub struct Conversion {
    pub load: LoadFn,
    pub store: StoreFn,
    /// Names of the casts from and to other classes and whether they take unaligned elements, as
    /// `_get_castingimpl` shows them; `None` for `legacy_cast`, which does not.
    pub cast_name: Option<fn(DTypeClass, DTypeClass) -> Option<(&'static str, bool)>>,
    /// Does `store` take objects of this type, besides those of the scalar type? `None` stands for
    /// the types of Python's numbers and strings. Others are converted to their own dtype first,
    /// and then cast (`is_known_scalar_type`).
    pub is_known: Option<fn(&Bound<'_, PyType>) -> bool>,
    /// The dtype for an object; `None` stands for the default dtype of the class
    /// (`discover_descr_from_pyobject`).
    pub discover: Option<fn(&Object<'_>) -> PyResult<DType>>,
}

struct Entry {
    class: UserClass,
    conversion: Conversion,
    object: Py<PyType>,
    scalar_type: Option<Py<PyType>>,
    /// The dtype object of a class without parameters.
    singleton: PyOnceLock<Py<PyAny>>,
}

/// Was a class with a scalar type registered? Every object that is converted is looked up.
static HAS_SCALARS: AtomicBool = AtomicBool::new(false);
static ENTRIES: RwLock<Vec<&'static Entry>> = RwLock::new(Vec::new());

fn find(matches: impl Fn(&Entry) -> bool) -> Option<&'static Entry> {
    let entries = ENTRIES.read().unwrap_or_else(|e| e.into_inner());
    entries.iter().copied().find(|e| matches(e))
}

fn entry(class: UserClass) -> PyResult<&'static Entry> {
    find(|e| e.class == class)
        .ok_or_else(|| PyRuntimeError::new_err("the dtype was not registered with Python"))
}

/// Add a dtype without parameters for the elements of `scalar_type`. Registering it a second time
/// returns the class it has.
pub fn register(
    py: Python<'_>,
    dtype: &'static dyn UserDType,
    conversion: Conversion,
    scalar_type: &Bound<'_, PyType>,
) -> PyResult<UserClass> {
    let same = |other: &'static dyn UserDType| {
        // Values without a size can share their address.
        std::ptr::addr_eq(std::ptr::from_ref(dtype), std::ptr::from_ref(other))
            && dtype.class_name() == other.class_name()
    };
    if let Some(known) = find(|e| same(e.class.get())) {
        return Ok(known.class);
    }
    if matches!(dtype.kind(), 'S' | 'U' | 'V') && dtype.itemsize() == 0 {
        return Err(PyValueError::new_err("cannot register a flexible data-type"));
    }
    if !dtype.is_legacy() || dtype.is_parametric() {
        return Err(PyTypeError::new_err("the dtype needs a class of its own"));
    }
    let name = CString::new(dtype.class_name())?;
    let class = TypeBuilder::new(Box::leak(name.into_boxed_c_str()))
        .base(&DTYPE.get(py)?)
        .instances_of::<Descriptor>()
        .slots(classes::PLAIN)
        .build(py)?;
    add(dtype, conversion, &class, Some(scalar_type))
}

/// Add a class of dtypes with its own Python type.
pub fn register_class(
    py: Python<'_>,
    dtype: &'static dyn UserDType,
    conversion: Conversion,
    class: &Bound<'_, PyType>,
    scalar_type: Option<&Bound<'_, PyType>>,
) -> PyResult<UserClass> {
    if !class.is_subclass(DTYPE.get(py)?.as_any())? {
        return Err(PyTypeError::new_err("the class must be derived from numpy.dtype"));
    }
    add(dtype, conversion, class, scalar_type)
}

fn add(
    dtype: &'static dyn UserDType,
    conversion: Conversion,
    object: &Bound<'_, PyType>,
    scalar_type: Option<&Bound<'_, PyType>>,
) -> PyResult<UserClass> {
    if let Some(ty) = scalar_type
        && dtype.is_legacy()
        && (class_of_scalar_type(ty).is_some() || scalars::number_of(ty).is_some())
    {
        return Err(PyRuntimeError::new_err("Can only map one python type to DType."));
    }
    let class = UserClass::register(dtype).or_raise()?;
    let entry = Entry {
        class,
        conversion,
        object: object.clone().unbind(),
        scalar_type: scalar_type.map(|ty| ty.clone().unbind()),
        singleton: PyOnceLock::new(),
    };
    HAS_SCALARS.fetch_or(scalar_type.is_some(), Ordering::Relaxed);
    let mut entries = ENTRIES.write().unwrap_or_else(|e| e.into_inner());
    entries.push(Box::leak(Box::new(entry)));
    Ok(class)
}

/// The class that a Python type is; `None` for others.
pub(super) fn class_of(ty: &Bound<'_, PyType>) -> Option<UserClass> {
    find(|e| e.object.is(ty)).map(|e| e.class)
}

/// The class whose elements are of a Python type.
pub fn class_of_scalar_type(ty: &Bound<'_, PyType>) -> Option<UserClass> {
    if !HAS_SCALARS.load(Ordering::Relaxed) {
        return None;
    }
    find(|e| e.scalar_type.as_ref().is_some_and(|own| own.is(ty)) && e.class.get().is_legacy())
        .map(|e| e.class)
}

/// Does the class convert objects of this type itself? `None` if it has no rule of its own.
pub fn is_known_scalar_type(class: UserClass, ty: &Bound<'_, PyType>) -> Option<bool> {
    let entry = entry(class).ok()?;
    if entry.scalar_type.as_ref().is_some_and(|own| own.is(ty)) {
        return Some(true);
    }
    entry.conversion.is_known.map(|is_known| is_known(ty))
}

/// The dtype of the class for an object. `None` if it has no rule of its own.
pub fn discover(class: UserClass, object: &Object<'_>) -> Option<PyResult<DType>> {
    entry(class).ok()?.conversion.discover.map(|discover| discover(object))
}

pub(super) fn class_object(py: Python<'_>, class: UserClass) -> PyResult<Bound<'_, PyType>> {
    Ok(entry(class)?.object.bind(py).clone())
}

pub(super) fn scalar_type(py: Python<'_>, class: UserClass) -> PyResult<Option<Bound<'_, PyType>>> {
    Ok(entry(class)?.scalar_type.as_ref().map(|ty| ty.bind(py).clone()))
}

/// The one object of a dtype without parameters, or `None` if `dtype` is not that.
pub(super) fn singleton<'py>(
    py: Python<'py>,
    class: UserClass,
    dtype: &DType,
) -> PyResult<Option<Object<'py>>> {
    let entry = entry(class)?;
    let plain = !class.get().is_parametric()
        && dtype.is_native()
        && dtype.metadata().is_none()
        && dtype.scalar_type().is_none();
    if !plain {
        return Ok(None);
    }
    let made =
        entry.singleton.get_or_try_init(py, || fresh(py, class.dtype(None)).map(Bound::unbind))?;
    Ok(Some(made.bind(py).clone()))
}

pub(super) fn cast_name(
    class: UserClass,
    from: DTypeClass,
    to: DTypeClass,
) -> Option<(&'static str, bool)> {
    entry(class).ok()?.conversion.cast_name.and_then(|name| name(from, to))
}

/// # Safety
/// `src` must hold an element of `dtype`.
pub(super) unsafe fn load<'py>(
    py: Python<'py>,
    class: UserClass,
    dtype: &DType,
    src: *const u8,
) -> PyResult<Object<'py>> {
    // SAFETY: passed on.
    unsafe { (entry(class)?.conversion.load)(py, dtype, src) }
}

/// # Safety
/// `dst` must hold an element of `dtype`.
pub(super) unsafe fn store(
    object: &Object<'_>,
    class: UserClass,
    dtype: &DType,
    dst: *mut u8,
) -> PyResult<()> {
    // SAFETY: passed on.
    unsafe { (entry(class)?.conversion.store)(object, dtype, dst) }
}

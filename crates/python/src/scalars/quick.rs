//! Short cuts for the operations that take only a few nanoseconds.
//!
//! Usually [`call::ffi_call`] stands between Python and a function. It costs about as much as the
//! addition of two scalars does. The slots made here first look for the frequent case: both operands
//! have the type of the scalar, or are a `float` or `int` that fits into it, and nothing happens that
//! somebody would have to be told. Only when this is not so do they call the function that
//! can do everything, which starts from the beginning.
//!
//! What runs outside of `ffi_call` must neither panic nor drop references to Python objects.

use std::ffi::{c_int, c_void};
use std::ptr;

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyType;
use rustynumpy_core::dtype::TypeNum;

use super::hash::Hash;
use super::layout::{self, Bool, Double, Kind, new_raw, value};
use super::number::{Arithmetic, Integer, Loose, Loosen};
use crate::runtime::call::{self, instance};
use crate::runtime::{Object, Slot};

type Raw = *mut ffi::PyObject;

/// The number of a Python `float` or `int`, if it fits.
///
/// # Safety
/// A valid object of the type `class`.
#[inline(always)]
unsafe fn from_python<K: Kind<Value: Arithmetic>>(
    object: Raw,
    class: *mut ffi::PyTypeObject,
) -> Option<K::Value> {
    // SAFETY: the type was checked. The conversion of an `int` cannot fail otherwise.
    unsafe {
        if class == &raw mut ffi::PyFloat_Type {
            return K::Value::quick_float(ffi::PyFloat_AS_DOUBLE(object));
        }
        if class == &raw mut ffi::PyLong_Type {
            let mut overflow = 0;
            let number = ffi::PyLong_AsLongLongAndOverflow(object, &mut overflow);
            return if overflow == 0 { K::Value::quick_int(number) } else { None };
        }
    }
    None
}

/// The operand as a number of the type.
///
/// # Safety
/// A valid object.
#[inline(always)]
unsafe fn plain<K: Kind<Value: Arithmetic>>(object: Raw) -> Option<K::Value> {
    // SAFETY: the type was checked.
    unsafe {
        let class = ffi::Py_TYPE(object);
        if class == K::CLASS.as_ptr() {
            return Some(value::<K>(object));
        }
        from_python::<K>(object, class)
    }
}

/// `numpy.True_` or `numpy.False_`; null without an exception if that is not possible.
#[inline(always)]
unsafe fn truth(value: bool) -> Raw {
    // SAFETY: Python calls the functions below from threads that are attached.
    unsafe {
        match layout::booleans(Python::assume_attached()) {
            Ok(both) => {
                let object = both.add(value as usize).cast();
                ffi::Py_INCREF(object);
                object
            }
            Err(error) => {
                error.restore(Python::assume_attached());
                ffi::PyErr_Clear();
                ptr::null_mut()
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// two operands

/// The slot `id` for an operator of numbers of the type `K` with a result of the same type. `quick`
/// returns `None` if there is something to report.
pub(super) const fn binary<K, Q, F>(id: c_int, _quick: Q, _full: F) -> Slot
where
    K: Kind<Value: Arithmetic>,
    Q: Fn(K::Value, K::Value) -> Option<K::Value> + Copy,
    F: for<'a, 'py> Fn(&'a Object<'py>, &'a Object<'py>) -> PyResult<Object<'py>> + Copy,
{
    unsafe extern "C" fn entry<K, Q, F>(a: Raw, b: Raw) -> Raw
    where
        K: Kind<Value: Arithmetic>,
        Q: Fn(K::Value, K::Value) -> Option<K::Value> + Copy,
        F: for<'a, 'py> Fn(&'a Object<'py>, &'a Object<'py>) -> PyResult<Object<'py>> + Copy,
    {
        // SAFETY: Python passes valid objects. One of them is an instance of the type, which thus
        // exists.
        unsafe {
            if let Some(x) = plain::<K>(a)
                && let Some(y) = plain::<K>(b)
                && let Some(result) = instance::<Q>()(x, y)
            {
                let made = new_raw::<K>(K::CLASS.as_ptr(), result);
                if !made.is_null() {
                    return made;
                }
            }
            call::binary::<F>(a, b)
        }
    }
    // SAFETY: the slots of binary operators have this signature.
    unsafe { Slot::raw(id, entry::<K, Q, F> as *mut c_void) }
}

/// The slot `id` for an operator of `numpy.bool`.
pub(super) const fn boolean<Q, F>(id: c_int, _quick: Q, _full: F) -> Slot
where
    Q: Fn(bool, bool) -> bool + Copy,
    F: for<'a, 'py> Fn(&'a Object<'py>, &'a Object<'py>) -> PyResult<Object<'py>> + Copy,
{
    unsafe extern "C" fn entry<Q, F>(a: Raw, b: Raw) -> Raw
    where
        Q: Fn(bool, bool) -> bool + Copy,
        F: for<'a, 'py> Fn(&'a Object<'py>, &'a Object<'py>) -> PyResult<Object<'py>> + Copy,
    {
        // SAFETY: Python passes valid objects, and the types are checked.
        unsafe {
            let class = Bool::CLASS.as_ptr();
            if ffi::Py_TYPE(a) == class && ffi::Py_TYPE(b) == class {
                let made = truth(instance::<Q>()(value::<Bool>(a), value::<Bool>(b)));
                if !made.is_null() {
                    return made;
                }
            }
            call::binary::<F>(a, b)
        }
    }
    // SAFETY: the slots of binary operators have this signature.
    unsafe { Slot::raw(id, entry::<Q, F> as *mut c_void) }
}

/// `tp_richcompare`
pub(super) const fn compare<K, F>(_full: F) -> Slot
where
    K: Kind<Value: Arithmetic>,
    F: for<'a, 'py> Fn(&'a Object<'py>, &'a Object<'py>, c_int) -> PyResult<Object<'py>> + Copy,
{
    unsafe extern "C" fn entry<K, F>(a: Raw, b: Raw, op: c_int) -> Raw
    where
        K: Kind<Value: Arithmetic>,
        F: for<'a, 'py> Fn(&'a Object<'py>, &'a Object<'py>, c_int) -> PyResult<Object<'py>> + Copy,
    {
        // SAFETY: Python passes valid objects, the first of which is an instance of the type.
        unsafe {
            if let Some(other) = plain::<K>(b) {
                let made = truth(value::<K>(a).compare(other, op));
                if !made.is_null() {
                    return made;
                }
            }
            call::compare::<F>(a, b, op)
        }
    }
    // SAFETY: the signature of the slot.
    unsafe { Slot::raw(ffi::Py_tp_richcompare, entry::<K, F> as *mut c_void) }
}

// ---------------------------------------------------------------------------------------------
// one operand

/// The slot `id` for an operator with one operand and a result of the same type.
pub(super) const fn unary<K, Q, F>(id: c_int, _quick: Q, _full: F) -> Slot
where
    K: Kind,
    Q: Fn(K::Value) -> Option<K::Value> + Copy,
    F: for<'a, 'py> Fn(&'a Object<'py>) -> PyResult<Object<'py>> + Copy,
{
    unsafe extern "C" fn entry<K, Q, F>(a: Raw) -> Raw
    where
        K: Kind,
        Q: Fn(K::Value) -> Option<K::Value> + Copy,
        F: for<'a, 'py> Fn(&'a Object<'py>) -> PyResult<Object<'py>> + Copy,
    {
        // SAFETY: Python passes an instance of the type, which thus exists.
        unsafe {
            if let Some(result) = instance::<Q>()(value::<K>(a)) {
                let made = new_raw::<K>(K::CLASS.as_ptr(), result);
                if !made.is_null() {
                    return made;
                }
            }
            call::unary::<F>(a)
        }
    }
    // SAFETY: the slots of unary operators have this signature.
    unsafe { Slot::raw(id, entry::<K, Q, F> as *mut c_void) }
}

/// The slots `nb_int`, `nb_index` (for integers) and `nb_float`: the Python number for the scalar.
/// `full` is for complex numbers, which cause a warning, and for long doubles, which have messages of
/// their own.
pub(super) const fn python_number<K, F>(id: c_int, _full: F) -> Slot
where
    K: Kind<Value: Arithmetic>,
    F: for<'a, 'py> Fn(&'a Object<'py>) -> PyResult<Object<'py>> + Copy,
{
    unsafe extern "C" fn int<K, F>(a: Raw) -> Raw
    where
        K: Kind<Value: Arithmetic>,
        F: for<'a, 'py> Fn(&'a Object<'py>) -> PyResult<Object<'py>> + Copy,
    {
        // SAFETY: Python passes an instance of the type. The functions return a new reference, or
        // null and set an exception.
        unsafe {
            match value::<K>(a).loosen() {
                Loose::Signed(number) => ffi::PyLong_FromLongLong(number),
                Loose::Unsigned(number) => ffi::PyLong_FromUnsignedLongLong(number),
                Loose::Real(number) if !matches!(K::NUM, TypeNum::LongDouble) => {
                    ffi::PyLong_FromDouble(number)
                }
                _ => call::unary::<F>(a),
            }
        }
    }
    unsafe extern "C" fn float<K, F>(a: Raw) -> Raw
    where
        K: Kind<Value: Arithmetic>,
        F: for<'a, 'py> Fn(&'a Object<'py>) -> PyResult<Object<'py>> + Copy,
    {
        // SAFETY: as above.
        unsafe {
            match value::<K>(a).loosen() {
                Loose::Signed(number) => ffi::PyFloat_FromDouble(number as f64),
                Loose::Unsigned(number) => ffi::PyFloat_FromDouble(number as f64),
                Loose::Real(number) => ffi::PyFloat_FromDouble(number),
                Loose::Complex(..) => call::unary::<F>(a),
            }
        }
    }
    let function = match id {
        ffi::Py_nb_float => float::<K, F> as *mut c_void,
        _ => int::<K, F> as *mut c_void,
    };
    // SAFETY: the slots of unary operators have this signature.
    unsafe { Slot::raw(id, function) }
}

/// `nb_bool`, which cannot fail.
pub(super) const fn nonzero<K: Kind<Value: Arithmetic>>() -> Slot {
    unsafe extern "C" fn entry<K: Kind<Value: Arithmetic>>(a: Raw) -> c_int {
        // SAFETY: Python passes an instance of the type.
        unsafe { value::<K>(a) }.is_nonzero().into()
    }
    // SAFETY: the signature of the slot.
    unsafe { Slot::raw(ffi::Py_nb_bool, entry::<K> as *mut c_void) }
}

/// `tp_hash`, which cannot fail either.
pub(super) const fn hash<K: Kind<Value: Hash>>() -> Slot {
    unsafe extern "C" fn entry<K: Kind<Value: Hash>>(a: Raw) -> ffi::Py_hash_t {
        // SAFETY: Python passes an instance of the type, from a thread that is attached.
        unsafe { value::<K>(a).hash(call::borrow(Python::assume_attached(), &a)) }
    }
    // SAFETY: the signature of the slot.
    unsafe { Slot::raw(ffi::Py_tp_hash, entry::<K> as *mut c_void) }
}

// ---------------------------------------------------------------------------------------------
// constructors

/// `tp_new`: a `float` or an `int` as the only argument needs no more than its number.
pub(super) const fn new<K, F>(_full: F) -> Slot
where
    K: Kind<Value: Arithmetic>,
    F: for<'a, 'py> Fn(
            &'a Bound<'py, PyType>,
            &'a Object<'py>,
            Option<&'a Object<'py>>,
        ) -> PyResult<Object<'py>>
        + Copy,
{
    unsafe extern "C" fn entry<K, F>(class: *mut ffi::PyTypeObject, args: Raw, kwargs: Raw) -> Raw
    where
        K: Kind<Value: Arithmetic>,
        F: for<'a, 'py> Fn(
                &'a Bound<'py, PyType>,
                &'a Object<'py>,
                Option<&'a Object<'py>>,
            ) -> PyResult<Object<'py>>
            + Copy,
    {
        // SAFETY: Python passes a type and a tuple.
        unsafe {
            if class == K::CLASS.as_ptr() && kwargs.is_null() && ffi::PyTuple_GET_SIZE(args) == 1 {
                let object = ffi::PyTuple_GET_ITEM(args, 0);
                if let Some(number) = from_python::<K>(object, ffi::Py_TYPE(object)) {
                    let made = new_raw::<K>(class, number);
                    if !made.is_null() {
                        return made;
                    }
                }
            }
            call::new::<F>(class, args, kwargs)
        }
    }
    // SAFETY: the signature of the slot.
    unsafe { Slot::raw(ffi::Py_tp_new, entry::<K, F> as *mut c_void) }
}

/// `a / b` of integers, which is a `numpy.float64`.
pub(super) const fn divide_integers<K, F>(_full: F) -> Slot
where
    K: Kind<Value: Integer>,
    F: for<'a, 'py> Fn(&'a Object<'py>, &'a Object<'py>) -> PyResult<Object<'py>> + Copy,
{
    unsafe extern "C" fn entry<K, F>(a: Raw, b: Raw) -> Raw
    where
        K: Kind<Value: Integer>,
        F: for<'a, 'py> Fn(&'a Object<'py>, &'a Object<'py>) -> PyResult<Object<'py>> + Copy,
    {
        let class = Double::CLASS.as_ptr();
        // SAFETY: as for `binary`; the other type is checked.
        unsafe {
            if !class.is_null()
                && let Some(x) = plain::<K>(a)
                && let Some(y) = plain::<K>(b)
                && let Some(result) = x.to_double().quick_divide(y.to_double())
            {
                let made = new_raw::<Double>(class, result);
                if !made.is_null() {
                    return made;
                }
            }
            call::binary::<F>(a, b)
        }
    }
    // SAFETY: the signature of the slot.
    unsafe { Slot::raw(ffi::Py_nb_true_divide, entry::<K, F> as *mut c_void) }
}

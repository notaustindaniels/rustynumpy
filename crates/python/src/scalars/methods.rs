//! Methods that only some scalars have (`_core/src/multiarray/scalartypes.c.src`): `bit_count`,
//! `is_integer`, `as_integer_ratio`, `__round__`, `__complex__`, `__class_getitem__`.

use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyComplex, PyInt, PyTuple, PyType};
use rustynumpy_math::real;

use super::generic::forward;
use super::layout::{Kind, value};
use super::number::{Arithmetic, Loose, Loosen, float_to_int};
use super::types;
use crate::parse_tuple;

use crate::runtime::{Method, Object, Property};

fn truth<'py>(py: Python<'py>, value: bool) -> PyResult<Object<'py>> {
    Ok(PyBool::new(py, value).to_owned().into_any())
}

// ---------------------------------------------------------------------------------------------
// type parameters, for annotations

/// `class_name[parameters]`
fn alias<'py>(class: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    // SAFETY: valid objects; the call returns a new reference or sets an exception.
    unsafe {
        let made = ffi::Py_GenericAlias(class.as_ptr(), args.as_ptr());
        Bound::from_owned_ptr_or_err(class.py(), made)
    }
}

/// The name of a type as in the messages of C code.
fn name_of(class: &Object<'_>) -> PyResult<String> {
    let class = class.cast::<PyType>()?;
    // SAFETY: every type has a name.
    let name = unsafe { std::ffi::CStr::from_ptr((*class.as_type_ptr()).tp_name) };
    Ok(name.to_string_lossy().into_owned())
}

/// `numpy.number[int]`: `numpy.complexfloating` has two parameters, all others one.
fn abstract_class_getitem<'py>(class: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let given = args.cast::<PyTuple>().map_or(1, |args| args.len());
    let is_complex =
        class.cast::<PyType>()?.is_subclass(types::COMPLEXFLOATING.get(class.py())?.as_any())?;
    let expected = if is_complex { 2 } else { 1 };
    if given == 0 || given > expected {
        let what = if given == 0 { "few" } else { "many" };
        return Err(PyTypeError::new_err(format!("Too {what} arguments for {}", name_of(class)?)));
    }
    alias(class, args)
}

/// `numpy.float64[int]` has nothing left to say.
fn concrete_class_getitem<'py>(class: &Object<'py>, _: &Object<'py>) -> PyResult<Object<'py>> {
    Err(PyTypeError::new_err(format!("There are no type variables left in {}", name_of(class)?)))
}

const CONCRETE: Method =
    Method::one_arg(c"__class_getitem__", concrete_class_getitem).flags(ffi::METH_CLASS);

/// Methods of `numpy.number`.
pub(super) static NUMBER: &[Method] =
    &[Method::one_arg(c"__class_getitem__", abstract_class_getitem).flags(ffi::METH_CLASS)];
/// Methods of `numpy.bool` and `numpy.datetime64`.
pub(super) static GENERIC_ALIAS: &[Method] =
    &[Method::one_arg(c"__class_getitem__", alias).flags(ffi::METH_CLASS)];
/// Methods of `numpy.complex128` and `numpy.timedelta64`.
pub(super) static NO_PARAMETERS: &[Method] = &[CONCRETE];

// ---------------------------------------------------------------------------------------------
// rounding

/// `__round__(ndigits=None)`: `round(x)` gives an `int`, `round(x, n)` a scalar of the same type.
fn round<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"|O:__round__", [c"ndigits"],
        ndigits: crate::runtime::args::optional());
    let py = slf.py();
    match ndigits.filter(|n| !n.is_none()) {
        Some(ndigits) => {
            let args = PyTuple::new(py, [ndigits])?;
            forward(slf, c"round", Some(args.as_any()), None)
        }
        None => {
            let rounded = forward(slf, c"round", None, None)?;
            // SAFETY: a valid object; the call returns a new reference or sets an exception.
            unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyNumber_Long(rounded.as_ptr())) }
        }
    }
}

/// Methods of `numpy.integer`.
pub(super) static INTEGER: &[Method] = &[
    Method::varargs_keywords(c"__round__", round),
    Method::no_args(c"is_integer", |slf| truth(slf.py(), true)),
];
/// Attributes of `numpy.integer`.
pub(super) static INTEGER_PROPERTIES: &[Property] = &[
    Property::read_only(c"numerator", |slf| Ok(slf.clone()))
        .doc(c"numerator of value (the value itself)"),
    Property::read_only(c"denominator", |slf| Ok(1i32.into_pyobject(slf.py())?.into_any()))
        .doc(c"denominator of value (1)"),
];
/// Methods of `numpy.floating`.
pub(super) static FLOATING: &[Method] = &[Method::varargs_keywords(c"__round__", round)];

// ---------------------------------------------------------------------------------------------
// methods of single types

fn bit_count<'py, K: Kind<Value: real::Integer>>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    // SAFETY: a method of this type.
    let count = real::popcount(unsafe { value::<K>(slf.as_ptr()) });
    Ok(count.into_pyobject(slf.py())?.into_any())
}

pub(super) const fn integer<K: Kind<Value: real::Integer>>() -> [Method; 2] {
    [CONCRETE, Method::no_args(c"bit_count", bit_count::<K>)]
}

/// The value as a `float`.
fn double<K: Kind<Value: Arithmetic>>(slf: &Object<'_>) -> f64 {
    // SAFETY: a method of this type.
    match unsafe { value::<K>(slf.as_ptr()) }.loosen() {
        Loose::Real(number) | Loose::Complex(number, _) => number,
        Loose::Signed(number) => number as f64,
        Loose::Unsigned(number) => number as f64,
    }
}

fn is_integer<'py, K: Kind<Value: Arithmetic>>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let number = double::<K>(slf);
    truth(slf.py(), number.is_finite() && number.floor() == number)
}

/// The numerator and denominator of the fraction with the same value.
fn as_integer_ratio<'py, K: Kind<Value: Arithmetic>>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let number = double::<K>(slf);
    if number.is_nan() {
        return Err(PyValueError::new_err("cannot convert NaN to integer ratio"));
    }
    if number.is_infinite() {
        return Err(PyOverflowError::new_err("cannot convert Infinity to integer ratio"));
    }
    let (mut mantissa, mut exponent) = real::frexp(number);
    while mantissa != mantissa.floor() {
        mantissa *= 2.0;
        exponent -= 1;
    }
    let shift = |number: Object<'py>, by: i32| -> PyResult<Object<'py>> {
        match by > 0 {
            true => number.lshift(by),
            false => Ok(number),
        }
    };
    let numerator = shift(float_to_int(py, mantissa, false)?, exponent)?;
    let denominator = shift(PyInt::new(py, 1).into_any(), -exponent)?;
    Ok((numerator, denominator).into_pyobject(py)?.into_any())
}

pub(super) const fn floating<K: Kind<Value: Arithmetic>>() -> [Method; 3] {
    [
        Method::no_args(c"as_integer_ratio", as_integer_ratio::<K>),
        Method::no_args(c"is_integer", is_integer::<K>),
        CONCRETE,
    ]
}

/// `complex(x)` for the complex numbers that are not derived from `complex`. NumPy does not look
/// at arguments.
fn to_complex<'py, K: Kind<Value: Arithmetic>>(
    slf: &Object<'py>,
    _args: &Object<'py>,
    _kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    // SAFETY: a method of this type.
    let (re, im) = match unsafe { value::<K>(slf.as_ptr()) }.loosen() {
        Loose::Complex(re, im) => (re, im),
        _ => (double::<K>(slf), 0.0),
    };
    Ok(PyComplex::from_doubles(slf.py(), re, im).into_any())
}

pub(super) const fn complex<K: Kind<Value: Arithmetic>>() -> [Method; 2] {
    [CONCRETE, Method::varargs_keywords(c"__complex__", to_complex::<K>)]
}

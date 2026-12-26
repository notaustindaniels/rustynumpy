//! `numpy._core._rational_tests.rational` and `rational2`: the types of single elements
//! (`_core/src/umath/_rational_tests.c`).

use std::ffi::c_long;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::pyclass::CompareOp;
use pyo3::types::{PyBool, PyBytes, PyFloat, PyInt, PyString, PyTuple, PyType};

use super::number::{Faults, Rational};
use crate::runtime::objects::type_name;
use crate::runtime::types::{data, new_instance};
use crate::runtime::{Object, OrRaise, Payload, Property, Slot, StaticType, TypeBuilder, slot};
use crate::scalars::types::GENERIC;

// SAFETY: the types are built with `instances_of::<Rational>()`.
unsafe impl Payload for Rational {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &RATIONAL;
}

/// `numpy._core._rational_tests.rational`
pub static RATIONAL: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy._core._rational_tests.rational")
        .doc(c"Fixed precision rational numbers")
        .base(&GENERIC.get(py)?)
        .subclassable()
        .instances_of::<Rational>()
        .slots(SLOTS)
        .properties(&[
            Property::read_only(c"n", |slf| int(slf.py(), of(slf).n)).doc(c"numerator"),
            Property::read_only(c"d", |slf| int(slf.py(), of(slf).denominator()))
                .doc(c"denominator"),
        ])
        .build(py)
});

/// `numpy._core._rational_tests.rational2`: for the elements of the second dtype, which give
/// objects of the first type nevertheless.
pub static RATIONAL2: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy._core._rational_tests.rational2")
        .base(&RATIONAL.get(py)?)
        .instances_of::<Rational>()
        .build(py)
});

/// The value of `self`.
fn of(slf: &Object<'_>) -> Rational {
    data::<Rational>(slf).copied().unwrap_or_default()
}

/// An object for the value.
pub fn new(py: Python<'_>, value: Rational) -> PyResult<Object<'_>> {
    new_instance(py, None, value)
}

fn int(py: Python<'_>, value: i32) -> PyResult<Object<'_>> {
    Ok(PyInt::new(py, value).into_any())
}

/// `object == value` with an `int`: does the object have exactly the value it was converted to?
fn is_exactly(object: &Object<'_>, value: impl Into<i64>) -> PyResult<bool> {
    let value = PyInt::new(object.py(), value.into());
    // SAFETY: two objects.
    match unsafe { ffi::PyObject_RichCompareBool(object.as_ptr(), value.as_ptr(), ffi::Py_EQ) } {
        -1 => Err(PyErr::fetch(object.py())),
        same => Ok(same != 0),
    }
}

/// `PyLong_AsLong`
fn as_long(object: &Object<'_>) -> PyResult<c_long> {
    // SAFETY: an object.
    let value = unsafe { ffi::PyLong_AsLong(object.as_ptr()) };
    match PyErr::take(object.py()) {
        Some(error) if value == -1 => Err(error),
        _ => Ok(value),
    }
}

/// The value for an element: a fraction or a whole number (`npyrational_setitem`).
pub fn to_element(object: &Object<'_>) -> PyResult<Rational> {
    if let Some(value) = data::<Rational>(object) {
        return Ok(*value);
    }
    let n = as_long(object)?;
    if !is_exactly(object, n)? {
        return Err(PyTypeError::new_err(format!("expected rational, got {}", type_name(object))));
    }
    let mut faults = Faults::default();
    let value = Rational::from_int(n, &mut faults);
    faults.check().or_raise()?;
    Ok(value)
}

// ---------------------------------------------------------------------------------------------
// making one

/// `rational(n=0, d=1)`, `rational(other)` or `rational(b"n/d")`
fn tp_new<'py>(
    cls: &Bound<'py, PyType>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = cls.py();
    if kwargs.is_some_and(|k| k.len().is_ok_and(|n| n != 0)) {
        return Err(PyTypeError::new_err("constructor takes no keyword arguments"));
    }
    let args = args.cast::<PyTuple>()?;
    if args.len() > 2 {
        let text = "expected rational or numerator and optional denominator";
        return Err(PyTypeError::new_err(text));
    }
    let mut faults = Faults::default();
    if args.len() == 1 {
        let given = args.get_item(0)?;
        if let Some(value) = data::<Rational>(&given) {
            if given.get_type().is(cls) {
                return Ok(given);
            }
            return new_instance(py, Some(cls), *value);
        }
        if let Ok(text) = given.cast::<PyBytes>() {
            let value = parse(text.as_bytes(), &mut faults)?;
            faults.check().or_raise()?;
            return new_instance(py, Some(cls), value);
        }
    }
    let mut parts = [0, 1];
    for (i, (part, given)) in parts.iter_mut().zip(args.iter()).enumerate() {
        let wrong = || {
            let which = if i == 0 { "numerator" } else { "denominator" };
            let text = format!("expected integer {which}, got {}", type_name(&given));
            PyTypeError::new_err(text)
        };
        *part = match as_long(&given) {
            Err(e) if e.is_instance_of::<PyTypeError>(py) => return Err(wrong()),
            other => other?,
        };
        if !is_exactly(&given, *part)? {
            return Err(wrong());
        }
    }
    let value = Rational::new(parts[0], parts[1], &mut faults);
    faults.check().or_raise()?;
    new_instance(py, Some(cls), value)
}

fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t'..=b'\r')
}

/// A decimal number after white space and the rest, like `sscanf("%ld%n")`. Numbers out of range
/// become the largest or smallest one.
fn scan(text: &[u8]) -> Option<(i64, &[u8])> {
    let start = text.iter().position(|c| !is_space(*c))?;
    let text = &text[start..];
    let sign = usize::from(matches!(text.first(), Some(b'+' | b'-')));
    let digits = text[sign..].iter().take_while(|c| c.is_ascii_digit()).count();
    if digits == 0 {
        return None;
    }
    let negative = text[0] == b'-';
    let value = text[sign..sign + digits].iter().fold(0i64, |value, digit| {
        let digit = i64::from(digit - b'0');
        let value = value.saturating_mul(10);
        if negative { value.saturating_sub(digit) } else { value.saturating_add(digit) }
    });
    Some((value, &text[sign + digits..]))
}

/// `b"1/2"` (`scan_rational`). The message shows what could not be read.
fn parse(text: &[u8], faults: &mut Faults) -> PyResult<Rational> {
    // The text ends with a zero in C.
    let text = text.split(|c| *c == 0).next().unwrap_or_default();
    let wrong = |rest: &[u8]| {
        let rest = String::from_utf8_lossy(rest);
        Err(PyValueError::new_err(format!("invalid rational literal '{rest}'")))
    };
    let Some((n, rest)) = scan(text) else { return wrong(text) };
    let (value, rest) = match rest.strip_prefix(b"/") {
        None => (Rational::from_int(n, faults), rest),
        Some(below) => match scan(below) {
            Some((d, rest)) if d > 0 => (Rational::new(n, d, faults), rest),
            _ => return wrong(text),
        },
    };
    if rest.iter().all(|c| is_space(*c)) { Ok(value) } else { wrong(rest) }
}

// ---------------------------------------------------------------------------------------------
// arithmetic

/// The value of an operand; `None` if the other operand should decide (`AS_RATIONAL`).
fn operand(object: &Object<'_>, faults: &mut Faults) -> PyResult<Option<Rational>> {
    if let Some(value) = data::<Rational>(object) {
        return Ok(Some(*value));
    }
    let n = match as_long(object) {
        Err(e) if e.is_instance_of::<PyTypeError>(object.py()) => return Ok(None),
        other => other?,
    };
    Ok(is_exactly(object, n)?.then(|| Rational::from_int(n, faults)))
}

fn binary<'py>(
    a: &Object<'py>,
    b: &Object<'py>,
    f: fn(Rational, Rational, &mut Faults) -> Rational,
) -> PyResult<Object<'py>> {
    let py = a.py();
    let mut faults = Faults::default();
    // Not both at once: the second one is not looked at if the first one is not known.
    let Some(x) = operand(a, &mut faults)? else { return Ok(py.NotImplemented().into_bound(py)) };
    let Some(y) = operand(b, &mut faults)? else { return Ok(py.NotImplemented().into_bound(py)) };
    let value = f(x, y, &mut faults);
    faults.check().or_raise()?;
    new(py, value)
}

fn unary<T>(slf: &Object<'_>, f: fn(Rational, &mut Faults) -> T) -> PyResult<T> {
    let mut faults = Faults::default();
    let value = f(of(slf), &mut faults);
    faults.check().or_raise()?;
    Ok(value)
}

fn compare<'py>(a: &Object<'py>, b: &Object<'py>, op: i32) -> PyResult<Object<'py>> {
    let py = a.py();
    let mut faults = Faults::default();
    let Some(x) = operand(a, &mut faults)? else { return Ok(py.NotImplemented().into_bound(py)) };
    let Some(y) = operand(b, &mut faults)? else { return Ok(py.NotImplemented().into_bound(py)) };
    faults.check().or_raise()?;
    let result = match CompareOp::from_raw(op) {
        Some(CompareOp::Eq) => x == y,
        Some(CompareOp::Ne) => x != y,
        Some(op) => op.matches(x.cmp(&y)),
        None => false,
    };
    Ok(PyBool::new(py, result).to_owned().into_any())
}

const SLOTS: &[Slot] = &[
    slot::tp_new(tp_new),
    slot::tp_repr(|slf| {
        let value = of(slf);
        let text = match value.denominator() {
            1 => format!("rational({})", value.n),
            d => format!("rational({},{d})", value.n),
        };
        Ok(PyString::new(slf.py(), &text).into_any())
    }),
    slot::tp_str(|slf| Ok(PyString::new(slf.py(), &of(slf).to_string()).into_any())),
    slot::tp_hash(|slf| {
        let Rational { n, less } = of(slf);
        let hash = 131071i32.wrapping_mul(n).wrapping_add(524287i32.wrapping_mul(less));
        Ok(if hash == -1 { 2 } else { hash as isize })
    }),
    slot::tp_richcompare(compare),
    slot::nb_add(|a, b| binary(a, b, Rational::add)),
    slot::nb_subtract(|a, b| binary(a, b, Rational::sub)),
    slot::nb_multiply(|a, b| binary(a, b, Rational::mul)),
    slot::nb_remainder(|a, b| binary(a, b, Rational::rem)),
    slot::nb_floor_divide(|a, b| binary(a, b, Rational::floor_div)),
    slot::nb_true_divide(|a, b| binary(a, b, Rational::div)),
    slot::nb_negative(|slf| new(slf.py(), unary(slf, Rational::neg)?)),
    slot::nb_positive(|slf| Ok(slf.clone())),
    slot::nb_absolute(|slf| new(slf.py(), of(slf).abs())),
    slot::nb_bool(|slf| Ok(of(slf).is_true())),
    slot::nb_int(|slf| int(slf.py(), unary(slf, Rational::trunc)?)),
    slot::nb_float(|slf| Ok(PyFloat::new(slf.py(), of(slf).to_f64()).into_any())),
];

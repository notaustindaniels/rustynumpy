//! The types of single fractions, `rational` and `rational2`.

use super::number::{Faults, Rational, parse};
use crate::prelude::*;
use crate::scalar::GENERIC;
use crate::support::docs::{Docs, document_attributes};
use crate::support::{Instance, StaticType, leak_table, type_name_of};
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::types::{PyBytes, PyFloat, PyInt};

pub static RATIONAL: StaticType = StaticType::new();
/// A subclass that has nothing of its own but a dtype.
pub static RATIONAL2: StaticType = StaticType::new();

const DOCS: &Docs = &[("n", c"numerator"), ("d", c"denominator")];

pub fn ready(py: Python<'_>) -> PyResult<()> {
    let size = size_of::<Instance<Rational>>();
    // SAFETY: called once. All slots are for this layout, which begins like that of the base
    // class.
    unsafe {
        RATIONAL.ready(
            py,
            qualified!("._core._rational_tests.rational"),
            size,
            |t| {
                t.tp_flags |= ffi::Py_TPFLAGS_BASETYPE;
                t.tp_base = GENERIC.as_ptr();
                t.tp_doc = c"Fixed precision rational numbers".as_ptr();
                t.tp_new = Some(slot!(new new));
                t.tp_repr = Some(slot!(unary PyAny, repr));
                t.tp_str = Some(slot!(unary PyAny, str));
                t.tp_hash = Some(slot!(hash PyAny, |slf: &Obj<'py>| Ok(own_value(slf).hash())));
                t.tp_richcompare = Some(slot!(richcompare PyAny, richcompare));
                t.tp_as_number = leak_table([number_table()]);
                let getset = getset!(PyAny { "n" => numerator; "d" => denominator; });
                t.tp_getset = document_attributes(getset, DOCS);
            },
        )?;
        RATIONAL2.ready(
            py,
            qualified!("._core._rational_tests.rational2"),
            size,
            |t| {
                t.tp_base = RATIONAL.as_ptr();
            },
        )
    }
}

/// The value of an instance of `rational` or one of its subclasses.
pub fn value(obj: &Obj<'_>) -> Option<Rational> {
    // SAFETY: the type exists as soon as anyone can ask for the value.
    let is_rational = unsafe { ffi::PyObject_TypeCheck(obj.as_ptr(), RATIONAL.as_ptr()) } != 0;
    is_rational.then(|| own_value(obj))
}

/// The value of an object that is known to have one.
fn own_value(slf: &Obj<'_>) -> Rational {
    // SAFETY: the caller has checked the type, or is a slot of it.
    unsafe { *Instance::value(slf) }
}

pub fn create(py: Python<'_>, value: Rational) -> PyResult<Obj<'_>> {
    create_as(&RATIONAL.bind(py), value)
}

fn create_as<'py>(ty: &Bound<'py, PyType>, value: Rational) -> PyResult<Obj<'py>> {
    // SAFETY: only called for `rational` and its subclasses.
    unsafe { Instance::create(ty, value) }
}

/// `PyLong_AsLong`
fn as_long(obj: &Obj<'_>) -> PyResult<i64> {
    // SAFETY: a live object.
    checked(obj, unsafe { ffi::PyLong_AsLong(obj.as_ptr()) } as i64)
}

/// `PyLong_AsLongLong`, which is the same here but for the message about large numbers.
pub fn as_long_long(obj: &Obj<'_>) -> PyResult<i64> {
    // SAFETY: a live object.
    checked(obj, unsafe { ffi::PyLong_AsLongLong(obj.as_ptr()) })
}

/// The result of a function of Python for `obj`, which is -1 if there is an exception.
fn checked(obj: &Obj<'_>, value: i64) -> PyResult<i64> {
    match PyErr::take(obj.py()) {
        Some(err) if value == -1 => Err(err),
        _ => Ok(value),
    }
}

/// `rational(n=0, d=1)`, `rational(other)` or `rational(b"3/4")`
fn new<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    if args.has_keywords() {
        return Err(PyTypeError::new_err(
            "constructor takes no keyword arguments",
        ));
    }
    if args.positional.len() > 2 {
        return Err(PyTypeError::new_err(
            "expected rational or numerator and optional denominator",
        ));
    }
    let mut faults = Faults::default();
    if let [obj] = args.positional {
        if let Some(value) = value(obj) {
            return if obj.get_type().is(cls) {
                Ok(obj.clone())
            } else {
                create_as(cls, value)
            };
        }
        if let Ok(bytes) = obj.cast::<PyBytes>() {
            // A zero ends the text, as it does in C.
            let text = bytes.as_bytes().split(|&c| c == 0).next();
            let value = parse(text.unwrap_or_default(), &mut faults).map_err(|blamed| {
                let blamed = String::from_utf8_lossy(blamed);
                PyValueError::new_err(format!("invalid rational literal '{blamed}'"))
            })?;
            faults.check().or_raise()?;
            return create_as(cls, value);
        }
    }
    let mut parts = [0, 1];
    let names = ["numerator", "denominator"];
    for ((part, name), obj) in parts.iter_mut().zip(names).zip(args.positional) {
        let wrong = || {
            PyTypeError::new_err(format!(
                "expected integer {name}, got {}",
                type_name_of(obj)
            ))
        };
        *part = as_long(obj).map_err(|err| match err.is_instance_of::<PyTypeError>(obj.py()) {
            true => wrong(),
            false => err,
        })?;
        if !obj.eq(*part)? {
            return Err(wrong());
        }
    }
    let value = Rational::new(parts[0], parts[1], &mut faults);
    faults.check().or_raise()?;
    create_as(cls, value)
}

/// The value of an operand, `None` if it is neither a fraction nor an integer.
fn operand(obj: &Obj<'_>, faults: &mut Faults) -> PyResult<Option<Rational>> {
    if let Some(value) = value(obj) {
        return Ok(Some(value));
    }
    let n = match as_long(obj) {
        Err(err) if err.is_instance_of::<PyTypeError>(obj.py()) => return Ok(None),
        n => n?,
    };
    Ok(obj.eq(n)?.then(|| Rational::integer(n, faults)))
}

fn operands(
    a: &Obj<'_>,
    b: &Obj<'_>,
    faults: &mut Faults,
) -> PyResult<Option<(Rational, Rational)>> {
    let Some(a) = operand(a, faults)? else {
        return Ok(None);
    };
    Ok(operand(b, faults)?.map(|b| (a, b)))
}

fn binary<'py>(
    a: &Obj<'py>,
    b: &Obj<'py>,
    f: fn(Rational, Rational, &mut Faults) -> Rational,
) -> PyResult<Obj<'py>> {
    let py = a.py();
    let mut faults = Faults::default();
    let Some((a, b)) = operands(a, b, &mut faults)? else {
        return Ok(py.NotImplemented().into_bound(py));
    };
    let value = f(a, b, &mut faults);
    faults.check().or_raise()?;
    create(py, value)
}

fn unary<'py>(slf: &Obj<'py>, f: fn(Rational, &mut Faults) -> Rational) -> PyResult<Obj<'py>> {
    let mut faults = Faults::default();
    let value = f(own_value(slf), &mut faults);
    faults.check().or_raise()?;
    create(slf.py(), value)
}

fn number_table() -> ffi::PyNumberMethods {
    macro_rules! binary {
        ($f:ident) => {
            Some(slot!(binary |a: &Obj<'py>, b: &Obj<'py>| binary(a, b, Rational::$f)))
        };
    }
    macro_rules! unary {
        ($f:ident) => {
            Some(slot!(unary PyAny, |slf: &Obj<'py>| unary(slf, Rational::$f)))
        };
    }
    ffi::PyNumberMethods {
        nb_add: binary!(add),
        nb_subtract: binary!(subtract),
        nb_multiply: binary!(multiply),
        nb_remainder: binary!(remainder),
        nb_floor_divide: binary!(floor_divide),
        nb_true_divide: binary!(divide),
        nb_negative: unary!(negative),
        nb_positive: Some(slot!(unary PyAny, |slf: &Obj<'py>| Ok(slf.clone()))),
        nb_absolute: unary!(absolute),
        nb_bool: Some(slot!(truth PyAny, |slf: &Obj<'py>| Ok(!own_value(slf).is_zero()))),
        nb_int: Some(slot!(unary PyAny, int)),
        nb_float: Some(slot!(unary PyAny, float)),
        // SAFETY: a table without any functions is valid.
        ..unsafe { std::mem::zeroed() }
    }
}

fn int<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let mut faults = Faults::default();
    let value = own_value(slf).to_integer(&mut faults);
    faults.check().or_raise()?;
    Ok(PyInt::new(slf.py(), value).into_any())
}

fn float<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(PyFloat::new(slf.py(), own_value(slf).to_float()).into_any())
}

fn richcompare<'py>(slf: &Obj<'py>, other: &Obj<'py>, op: CompareOp) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let mut faults = Faults::default();
    let Some((a, b)) = operands(slf, other, &mut faults)? else {
        return Ok(py.NotImplemented().into_bound(py));
    };
    faults.check().or_raise()?;
    let result = match op {
        CompareOp::Lt => a.is_below(b),
        CompareOp::Le => !b.is_below(a),
        CompareOp::Eq => a == b,
        CompareOp::Ne => a != b,
        CompareOp::Gt => b.is_below(a),
        CompareOp::Ge => !a.is_below(b),
    };
    Ok(PyBool::new(py, result).to_owned().into_any())
}

fn repr<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let value = own_value(slf);
    let text = match value.d() {
        1 => format!("rational({})", value.n),
        d => format!("rational({},{d})", value.n),
    };
    Ok(PyString::new(slf.py(), &text).into_any())
}

fn str<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let value = own_value(slf);
    let text = match value.d() {
        1 => value.n.to_string(),
        d => format!("{}/{d}", value.n),
    };
    Ok(PyString::new(slf.py(), &text).into_any())
}

fn numerator<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(PyInt::new(slf.py(), own_value(slf).n).into_any())
}

fn denominator<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(PyInt::new(slf.py(), own_value(slf).d()).into_any())
}

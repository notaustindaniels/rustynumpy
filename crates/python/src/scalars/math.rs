//! Operators of numbers (`_core/src/umath/scalarmath.c.src`, `bool_arrtype_*` in
//! `_core/src/multiarray/scalartypes.c.src`).
//!
//! If the other operand can be converted to the type of the scalar without loss, the result is
//! computed here. If the other scalar is the one that can hold both, the operation is left to it.
//! In all other cases ufuncs find out what to do. The arithmetic itself is in [`super::number`].

use std::ffi::c_int;

use pyo3::exceptions::PyValueError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyComplex, PyFloat, PyInt, PyTuple};
use rustynumpy_core::dtype::{DType, TypeNum, can_cast_types};
use rustynumpy_core::element::Element;
use rustynumpy_core::errstate;
use rustynumpy_core::warnings::Category;
use rustynumpy_math::fpe::FpFlags;

use super::generic::{self, Number as Method, number_method};
use super::layout::{self, Bool, Double, Kind, for_kind, make, value};
use super::number::{
    Arithmetic, Division, Fraction, Integer, Loose, Loosen, float_to_int, without_error,
};
use super::{number_of, quick, types};
use crate::array::lookup;
use crate::runtime::{Object, OrRaise, Slot, objects, slot, warnings};

/// Is the conversion between two types of numbers free of loss? Long doubles count as more precise
/// than doubles, although they are the same here.
const fn is_safe(from: TypeNum, to: TypeNum) -> bool {
    let long = matches!(from, TypeNum::LongDouble | TypeNum::CLongDouble);
    let to_long = matches!(to, TypeNum::LongDouble | TypeNum::CLongDouble);
    can_cast_types(from, to) && (!long || to_long)
}

/// What the other operand is (`conversion_result`).
enum Other<T> {
    /// A number that fits into the type of the scalar.
    Value(T),
    /// A Python number that adapts to the type of the scalar, perhaps with an error.
    Python,
    /// A scalar of a type that can hold both numbers.
    Defer,
    /// Something for the ufuncs.
    Unknown,
}

/// See what the other operand is (`convert_to_@name@`). The second result says that its type might
/// want to have the operation for itself.
#[inline]
fn convert<K: Kind<Value: Arithmetic>>(object: &Object<'_>) -> PyResult<(Other<K::Value>, bool)> {
    if K::CLASS.is_exact(object) {
        // SAFETY: the type was checked.
        return Ok((Other::Value(unsafe { value::<K>(object.as_ptr()) }), false));
    }
    let weak = |from: TypeNum| match (from, K::NUM.is_integer(), K::NUM.is_complex()) {
        // Floats and complex numbers do not adapt to integers, nor complex numbers to floats.
        (TypeNum::Double, true, _) | (TypeNum::CDouble, _, false) => Other::Unknown,
        _ => Other::Python,
    };
    if object.is_exact_instance_of::<PyFloat>() {
        if const { !is_safe(TypeNum::Double, K::NUM) } {
            return Ok((weak(TypeNum::Double), false));
        }
        // SAFETY: a `float`.
        let number = unsafe { ffi::PyFloat_AS_DOUBLE(object.as_ptr()) };
        return Ok((Other::Value(Loose::Real(number).into_value()), false));
    }
    if object.is_exact_instance_of::<PyInt>() {
        if const { !is_safe(TypeNum::Long, K::NUM) } {
            return Ok((Other::Python, false));
        }
        let mut overflow = 0;
        // SAFETY: an `int`, so that no other error is possible.
        let number = unsafe { ffi::PyLong_AsLongLongAndOverflow(object.as_ptr(), &mut overflow) };
        return Ok(match overflow {
            0 => (Other::Value(Loose::Signed(number).into_value()), false),
            _ => (Other::Python, false),
        });
    }
    convert_other::<K>(object, weak)
}

/// [`convert`] for everything but the frequent types.
fn convert_other<K: Kind<Value: Arithmetic>>(
    object: &Object<'_>,
    weak: impl Fn(TypeNum) -> Other<K::Value>,
) -> PyResult<(Other<K::Value>, bool)> {
    if K::CLASS.is_instance(object) {
        // SAFETY: the type was checked.
        return Ok((Other::Value(unsafe { value::<K>(object.as_ptr()) }), true));
    }
    if let Ok(truth) = object.cast::<PyBool>() {
        return Ok((Other::Value(Loose::Signed(truth.is_true().into()).into_value()), false));
    }
    if let Ok(number) = object.cast_exact::<PyComplex>() {
        if !is_safe(TypeNum::CDouble, K::NUM) {
            return Ok((weak(TypeNum::CDouble), false));
        }
        return Ok((
            Other::Value(Loose::Complex(number.real(), number.imag()).into_value()),
            false,
        ));
    }
    let Some(num) = number_of(object) else {
        return Ok((Other::Unknown, true));
    };
    let is_subclass = types::number_of(&object.get_type()).is_none();
    let number = for_kind!(num,
        // SAFETY: the type was checked.
        F => unsafe { value::<F>(object.as_ptr()) }.loosen(),
        _ => return Ok((Other::Unknown, true)),
    );
    let other = if is_safe(num, K::NUM) {
        Other::Value(number.into_value())
    } else if is_safe(K::NUM, num) {
        Other::Defer
    } else {
        Other::Unknown
    };
    Ok((other, is_subclass))
}

/// An operator with two operands.
struct Operator {
    /// How warnings and errors call it.
    name: &'static str,
    /// Its place in the type.
    method: Method,
    /// What ufuncs make of it.
    generic: for<'py> fn(&Object<'py>, &Object<'py>) -> PyResult<Object<'py>>,
}

/// What an operator does with its operands.
enum Plan<'py, T> {
    /// Compute it with these.
    Compute(T, T),
    /// This is the result already.
    Done(Object<'py>),
}

fn not_implemented<'py, T>(py: Python<'py>) -> PyResult<Plan<'py, T>> {
    Ok(Plan::Done(py.NotImplemented().into_bound(py)))
}

/// Convert the operands of a binary operator, one of which is an instance of `K::CLASS`. `adapt`
/// converts Python numbers that have to adapt.
#[inline]
fn operands<'py, K: Kind<Value: Arithmetic>, T>(
    a: &Object<'py>,
    b: &Object<'py>,
    operator: &Operator,
    from_own: impl Fn(K::Value) -> T,
    adapt: impl Fn(&Object<'py>) -> PyResult<T>,
) -> PyResult<Plan<'py, T>> {
    let forward = K::CLASS.is_exact(a) || (!K::CLASS.is_exact(b) && K::CLASS.is_instance(a));
    let (own, other) = if forward { (a, b) } else { (b, a) };
    let (converted, may_defer) = convert::<K>(other)?;
    if may_defer {
        let theirs = number_method(b.get_type_ptr(), operator.method);
        if theirs.is_some()
            && theirs != number_method(K::CLASS.as_ptr(), operator.method)
            && lookup::should_defer(a, b, false)
        {
            return not_implemented(a.py());
        }
    }
    let other = match converted {
        Other::Value(number) => from_own(number),
        Other::Python => adapt(other)?,
        Other::Defer => return not_implemented(a.py()),
        Other::Unknown => return (operator.generic)(a, b).map(Plan::Done),
    };
    // SAFETY: Python calls the slots of the type if one operand is an instance of it.
    let own = from_own(unsafe { value::<K>(own.as_ptr()) });
    Ok(if forward { Plan::Compute(own, other) } else { Plan::Compute(other, own) })
}

/// A Python number as an element of the type.
fn adapted<K: Kind>(object: &Object<'_>) -> PyResult<K::Value> {
    let mut element = [0u64; 2];
    let at = element.as_mut_ptr().cast::<u8>();
    // SAFETY: numbers have at most 16 bytes.
    unsafe {
        objects::store(object, &DType::builtin(K::NUM), at)?;
        Ok(K::Value::read(at))
    }
}

/// `a <operator> b`
#[inline]
fn binary<'py, K: Kind<Value: Arithmetic>, R>(
    a: &Object<'py>,
    b: &Object<'py>,
    operator: &Operator,
    compute: impl Fn(K::Value, K::Value) -> (R, FpFlags),
    wrap: impl Fn(Python<'py>, R) -> PyResult<Object<'py>>,
) -> PyResult<Object<'py>> {
    match operands::<K, _>(a, b, operator, |x| x, adapted::<K>)? {
        Plan::Done(result) => Ok(result),
        Plan::Compute(x, y) => {
            let (result, flags) = compute(x, y);
            errstate::report(operator.name, flags).or_raise()?;
            wrap(a.py(), result)
        }
    }
}

/// The function that belongs to each operator of numbers.
macro_rules! binary_operators {
    ($($name:ident: $bound:ident, $text:literal, $slot:ident;)*) => {$(
        fn $name<'py, K: Kind<Value: $bound>>(
            a: &Object<'py>,
            b: &Object<'py>,
        ) -> PyResult<Object<'py>> {
            static OPERATOR: Operator = Operator {
                name: concat!("scalar ", $text),
                method: |n| n.$slot.map_or(0, |f| f as usize),
                generic: generic::$name,
            };
            binary::<K, _>(a, b, &OPERATOR, |x, y| x.$name(y), make::<K>)
        }
    )*};
}

binary_operators! {
    add: Arithmetic, "add", nb_add;
    subtract: Arithmetic, "subtract", nb_subtract;
    multiply: Arithmetic, "multiply", nb_multiply;
    remainder: Division, "remainder", nb_remainder;
    floor_divide: Division, "floor_divide", nb_floor_divide;
    lshift: Integer, "lshift", nb_lshift;
    rshift: Integer, "rshift", nb_rshift;
    and: Integer, "and", nb_and;
    or: Integer, "or", nb_or;
    xor: Integer, "xor", nb_xor;
}

static TRUE_DIVIDE: Operator = Operator {
    name: "scalar divide",
    method: |n| n.nb_true_divide.map_or(0, |f| f as usize),
    generic: generic::true_divide,
};

/// `a / b` of floats and complex numbers
fn true_divide<'py, K: Kind<Value: Fraction>>(
    a: &Object<'py>,
    b: &Object<'py>,
) -> PyResult<Object<'py>> {
    binary::<K, _>(a, b, &TRUE_DIVIDE, |x, y| x.divide(y), make::<K>)
}

/// `a / b` of integers, which is a `numpy.float64`
fn true_divide_integers<'py, K: Kind<Value: Integer>>(
    a: &Object<'py>,
    b: &Object<'py>,
) -> PyResult<Object<'py>> {
    // An `int` too large for the type is still a number for this operator.
    let plan = operands::<K, f64>(a, b, &TRUE_DIVIDE, |x| x.to_double(), adapted::<Double>)?;
    match plan {
        Plan::Done(result) => Ok(result),
        Plan::Compute(x, y) => {
            let (result, flags) = x.divide(y);
            errstate::report(TRUE_DIVIDE.name, flags).or_raise()?;
            make::<Double>(a.py(), result)
        }
    }
}

fn divmod<'py, K: Kind<Value: Division>>(
    a: &Object<'py>,
    b: &Object<'py>,
) -> PyResult<Object<'py>> {
    static OPERATOR: Operator = Operator {
        name: "scalar divmod",
        method: |n| n.nb_divmod.map_or(0, |f| f as usize),
        generic: generic::divmod,
    };
    binary::<K, _>(
        a,
        b,
        &OPERATOR,
        |x, y| x.divmod(y),
        |py, (quotient, rest)| {
            let both = [make::<K>(py, quotient)?, make::<K>(py, rest)?];
            Ok(PyTuple::new(py, both)?.into_any())
        },
    )
}

fn power<'py, K: Kind<Value: Arithmetic>>(
    a: &Object<'py>,
    b: &Object<'py>,
    modulo: &Object<'py>,
) -> PyResult<Object<'py>> {
    static OPERATOR: Operator = Operator {
        name: "scalar power",
        method: |n| n.nb_power.map_or(0, |f| f as usize),
        generic: |a, b| generic::power(a, b, &a.py().None().into_bound(a.py())),
    };
    let py = a.py();
    if !modulo.is_none() {
        return Ok(py.NotImplemented().into_bound(py));
    }
    match operands::<K, _>(a, b, &OPERATOR, |x| x, adapted::<K>)? {
        Plan::Done(result) => Ok(result),
        Plan::Compute(x, y) => {
            let Some((result, flags)) = x.power(y) else {
                return Err(PyValueError::new_err(
                    "Integers to negative integer powers are not allowed.",
                ));
            };
            errstate::report(OPERATOR.name, flags).or_raise()?;
            make::<K>(py, result)
        }
    }
}

/// Operators that complex numbers do not have. Without them, they would inherit those of
/// `numpy.generic`.
fn undefined<'py>(a: &Object<'py>, _: &Object<'py>) -> PyResult<Object<'py>> {
    Ok(a.py().NotImplemented().into_bound(a.py()))
}

/// `-a`, `+a` and `~a`
macro_rules! unary_operators {
    ($($name:ident: $bound:ident, $text:literal;)*) => {$(
        fn $name<'py, K: Kind<Value: $bound>>(a: &Object<'py>) -> PyResult<Object<'py>> {
            // SAFETY: the slot of this type.
            let (result, flags) = unsafe { value::<K>(a.as_ptr()) }.$name();
            errstate::report($text, flags).or_raise()?;
            make::<K>(a.py(), result)
        }
    )*};
}

unary_operators! {
    negative: Arithmetic, "scalar negative";
    invert: Integer, "scalar invert";
}

fn positive<'py, K: Kind>(a: &Object<'py>) -> PyResult<Object<'py>> {
    // SAFETY: the slot of this type.
    make::<K>(a.py(), unsafe { value::<K>(a.as_ptr()) })
}

/// `abs(a)`, where `P` is the type of the result: that of the parts for complex numbers.
fn absolute<'py, K, P>(a: &Object<'py>) -> PyResult<Object<'py>>
where
    P: Kind,
    K: Kind<Value: Arithmetic<Absolute = P::Value>>,
{
    // SAFETY: the slot of this type.
    let (result, flags) = unsafe { value::<K>(a.as_ptr()) }.absolute();
    errstate::report("scalar absolute", flags).or_raise()?;
    make::<P>(a.py(), result)
}

/// The real part, with a warning for complex numbers that the other part gets lost.
fn real_part<K: Kind<Value: Arithmetic>>(a: &Object<'_>) -> PyResult<Loose> {
    // SAFETY: the slot of this type.
    match unsafe { value::<K>(a.as_ptr()) }.loosen() {
        Loose::Complex(real, _) => {
            let message = "Casting complex values to real discards the imaginary part";
            warnings::warn(a.py(), Category::Complex, message)?;
            Ok(Loose::Real(real))
        }
        number => Ok(number),
    }
}

/// `int(a)`
pub(super) fn int<'py, K: Kind<Value: Arithmetic>>(a: &Object<'py>) -> PyResult<Object<'py>> {
    let py = a.py();
    match real_part::<K>(a)? {
        Loose::Signed(number) => Ok(number.into_pyobject(py)?.into_any()),
        Loose::Unsigned(number) => Ok(number.into_pyobject(py)?.into_any()),
        Loose::Real(number) | Loose::Complex(number, _) => {
            let long = matches!(K::NUM, TypeNum::LongDouble | TypeNum::CLongDouble);
            float_to_int(py, number, long)
        }
    }
}

/// `float(a)`
pub(super) fn float<'py, K: Kind<Value: Arithmetic>>(a: &Object<'py>) -> PyResult<Object<'py>> {
    let number = match real_part::<K>(a)? {
        Loose::Signed(number) => number as f64,
        Loose::Unsigned(number) => number as f64,
        Loose::Real(number) | Loose::Complex(number, _) => number,
    };
    Ok(PyFloat::new(a.py(), number).into_any())
}

/// Comparison with an `int` of any size.
fn compare_with_int<'py>(
    own: Loose,
    a: &Object<'py>,
    b: &Object<'py>,
    op: c_int,
) -> PyResult<bool> {
    let mut overflow = 0;
    // SAFETY: an `int`, so that no other error is possible.
    let other = unsafe { ffi::PyLong_AsLongLongAndOverflow(b.as_ptr(), &mut overflow) };
    let own = match own {
        Loose::Signed(number) => Some(number),
        Loose::Unsigned(number) => i64::try_from(number).ok(),
        _ => None,
    };
    if let (Some(own), 0) = (own, overflow) {
        return Ok(own.compare(other, op));
    }
    let int = a.call_method0(pyo3::intern!(a.py(), "__index__"))?;
    // SAFETY: two `int`.
    match unsafe { ffi::PyObject_RichCompareBool(int.as_ptr(), b.as_ptr(), op) } {
        -1 => Err(PyErr::fetch(a.py())),
        result => Ok(result != 0),
    }
}

fn compare<'py, K: Kind<Value: Arithmetic>>(
    a: &Object<'py>,
    b: &Object<'py>,
    op: c_int,
) -> PyResult<Object<'py>> {
    let py = a.py();
    // SAFETY: the slot of this type.
    let own = unsafe { value::<K>(a.as_ptr()) };
    if K::NUM.is_integer() && b.is_exact_instance_of::<PyInt>() {
        return layout::boolean(py, compare_with_int(own.loosen(), a, b, op)?);
    }
    let (converted, may_defer) = convert::<K>(b)?;
    if may_defer && lookup::should_defer(a, b, false) {
        return Ok(py.NotImplemented().into_bound(py));
    }
    let other = match converted {
        Other::Value(number) => number,
        Other::Python => adapted::<K>(b)?,
        Other::Defer => return Ok(py.NotImplemented().into_bound(py)),
        Other::Unknown => return generic::rich_compare(a, b, op),
    };
    layout::boolean(py, own.compare(other, op))
}

// ---------------------------------------------------------------------------------------------
// slots

/// The operators that all numbers have.
fn common<K, P>() -> [Slot; 9]
where
    P: Kind,
    K: Kind<Value: Arithmetic<Absolute = P::Value>>,
{
    [
        quick::binary::<K, _, _>(ffi::Py_nb_add, K::Value::quick_add, add::<K>),
        quick::binary::<K, _, _>(ffi::Py_nb_subtract, K::Value::quick_subtract, subtract::<K>),
        quick::binary::<K, _, _>(ffi::Py_nb_multiply, K::Value::quick_multiply, multiply::<K>),
        slot::nb_power(power::<K>),
        quick::unary::<K, _, _>(ffi::Py_nb_negative, K::Value::quick_negative, negative::<K>),
        quick::unary::<K, _, _>(ffi::Py_nb_positive, Some, positive::<K>),
        slot::nb_absolute(absolute::<K, P>),
        quick::nonzero::<K>(),
        quick::compare::<K, _>(compare::<K>),
    ]
}

/// `int(a)` and `float(a)`
fn python_numbers<K: Kind<Value: Arithmetic>>() -> [Slot; 2] {
    [
        quick::python_number::<K, _>(ffi::Py_nb_int, int::<K>),
        quick::python_number::<K, _>(ffi::Py_nb_float, float::<K>),
    ]
}

pub(super) fn integer<K>() -> Vec<Slot>
where
    K: Kind<Value: Integer + Arithmetic<Absolute = K::Value>>,
{
    /// An operator whose errors the function itself reports.
    macro_rules! operator {
        ($id:ident, $name:ident) => {
            quick::binary::<K, _, _>(
                ffi::$id,
                |x: K::Value, y: K::Value| without_error(x.$name(y)),
                $name::<K>,
            )
        };
    }
    let mut slots = Vec::from(common::<K, K>());
    slots.extend(python_numbers::<K>());
    slots.extend([
        operator!(Py_nb_remainder, remainder),
        operator!(Py_nb_floor_divide, floor_divide),
        slot::nb_divmod(divmod::<K>),
        quick::divide_integers::<K, _>(true_divide_integers::<K>),
        operator!(Py_nb_lshift, lshift),
        operator!(Py_nb_rshift, rshift),
        operator!(Py_nb_and, and),
        operator!(Py_nb_or, or),
        operator!(Py_nb_xor, xor),
        quick::unary::<K, _, _>(
            ffi::Py_nb_invert,
            |x: K::Value| without_error(x.invert()),
            invert::<K>,
        ),
        quick::python_number::<K, _>(ffi::Py_nb_index, int::<K>),
    ]);
    slots
}

pub(super) fn floating<K>() -> Vec<Slot>
where
    K: Kind<Value: Division + Fraction + Arithmetic<Absolute = K::Value>>,
{
    let mut slots = Vec::from(common::<K, K>());
    slots.extend(python_numbers::<K>());
    slots.extend([
        slot::nb_remainder(remainder::<K>),
        slot::nb_floor_divide(floor_divide::<K>),
        slot::nb_divmod(divmod::<K>),
        quick::binary::<K, _, _>(ffi::Py_nb_true_divide, K::Value::quick_divide, true_divide::<K>),
    ]);
    slots
}

pub(super) fn complex<K, P>() -> Vec<Slot>
where
    P: Kind,
    K: Kind<Value: Fraction + Arithmetic<Absolute = P::Value>>,
{
    let mut slots = Vec::from(common::<K, P>());
    slots.extend(python_numbers::<K>());
    slots.extend([
        slot::nb_remainder(undefined),
        slot::nb_floor_divide(undefined),
        slot::nb_divmod(undefined),
        slot::nb_true_divide(true_divide::<K>),
    ]);
    slots
}

// ---------------------------------------------------------------------------------------------
// numpy.bool

/// `a & b`, `a | b` and `a ^ b` of two `numpy.bool`; anything else is for the ufuncs.
macro_rules! bool_operators {
    ($($name:ident = $operator:tt;)*) => {
        mod boolean {
            use super::*;
            $(
                pub(super) fn $name<'py>(
                    a: &Object<'py>,
                    b: &Object<'py>,
                ) -> PyResult<Object<'py>> {
                    match (layout::value_of::<Bool>(a), layout::value_of::<Bool>(b)) {
                        (Some(x), Some(y)) => layout::boolean(a.py(), x $operator y),
                        _ => generic::$name(a, b),
                    }
                }
            )*
        }
    };
}

bool_operators! {
    and = &;
    or = |;
    xor = ^;
}

pub(super) static BOOL: [Slot; 5] = [
    quick::boolean(ffi::Py_nb_and, |x, y| x & y, boolean::and),
    quick::boolean(ffi::Py_nb_or, |x, y| x | y, boolean::or),
    quick::boolean(ffi::Py_nb_xor, |x, y| x ^ y, boolean::xor),
    slot::nb_bool(|a| Ok(layout::value_of::<Bool>(a) == Some(true))),
    slot::tp_richcompare(generic::rich_compare),
];

//! Arithmetic operators and conversions to numbers (`_core/src/multiarray/number.c`,
//! `common/binop_override.h`).

use std::cell::Cell;
use std::ffi::c_double;

use pyo3::exceptions::{PyRecursionError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyDict, PyFloat, PyInt, PyList, PyTuple};
use rustynumpy_core::args::Casting;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::{DType, TypeNum, can_cast_dtypes};
use rustynumpy_core::dtype_ops::is_true as is_true_element;

use super::convert::natural;
use super::lookup::should_defer;
use super::{Array, NDARRAY, this};
use crate::runtime::{Object, OrRaise, Slot, imports, slot, types};
use crate::{dtype, ufunc};

/// One of the functions in `tp_as_number`, to see whether two types have the same.
type Number = fn(&ffi::PyNumberMethods) -> usize;

/// Is the operation left to `other` (`BINOP_GIVE_UP_IF_NEEDED`)?
///
/// Python calls the same function for `array + other` and for `other + array`. If `other` has our
/// function too, both sides are arrays and there is nobody to leave it to.
fn gives_up(slf: &Object<'_>, other: &Object<'_>, number: Number, inplace: bool) -> bool {
    // SAFETY: types of living objects and the type of arrays, one of which exists.
    let forward = unsafe {
        let methods = |ty: *mut ffi::PyTypeObject| (*ty).tp_as_number.as_ref().map(number);
        match methods(ffi::Py_TYPE(other.as_ptr())) {
            Some(theirs) => Some(theirs) != methods(NDARRAY.as_ptr()),
            None => false,
        }
    };
    forward && should_defer(slf, other, inplace)
}

fn not_implemented<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    Ok(slf.py().NotImplemented().into_bound(slf.py()))
}

fn binary<'py>(
    a: &Object<'py>,
    b: &Object<'py>,
    number: Number,
    name: &'static str,
) -> PyResult<Object<'py>> {
    if gives_up(a, b, number, false) {
        return not_implemented(a);
    }
    ufunc::call(a.py(), name, &[a, b], None)
}

fn inplace<'py>(
    a: &Object<'py>,
    b: &Object<'py>,
    number: Number,
    name: &'static str,
) -> PyResult<Object<'py>> {
    if gives_up(a, b, number, true) {
        return not_implemented(a);
    }
    ufunc::call(a.py(), name, &[a, b, a], None)
}

/// `slot::nb_add` for the ufunc of a name.
macro_rules! operators {
    ($($function:ident $slot:ident $name:literal;)*) => {[$(
        slot::$slot(|a, b| $function(a, b, |n| n.$slot.map_or(0, |f| f as usize), $name))
    ),*]};
}
macro_rules! unary {
    ($($slot:ident $name:literal;)*) => {
        [$(slot::$slot(|a| ufunc::call(a.py(), $name, &[a], None))),*]
    };
}

pub(super) static OPERATORS: &[Slot] = &operators! {
    binary nb_add "add";
    binary nb_subtract "subtract";
    binary nb_multiply "multiply";
    binary nb_remainder "remainder";
    binary nb_divmod "divmod";
    binary nb_lshift "left_shift";
    binary nb_rshift "right_shift";
    binary nb_and "bitwise_and";
    binary nb_xor "bitwise_xor";
    binary nb_or "bitwise_or";
    binary nb_floor_divide "floor_divide";
    binary nb_true_divide "divide";
    binary nb_matrix_multiply "matmul";
    inplace nb_inplace_add "add";
    inplace nb_inplace_subtract "subtract";
    inplace nb_inplace_multiply "multiply";
    inplace nb_inplace_remainder "remainder";
    inplace nb_inplace_lshift "left_shift";
    inplace nb_inplace_rshift "right_shift";
    inplace nb_inplace_and "bitwise_and";
    inplace nb_inplace_xor "bitwise_xor";
    inplace nb_inplace_or "bitwise_or";
    inplace nb_inplace_floor_divide "floor_divide";
    inplace nb_inplace_true_divide "divide";
};

pub(super) static UNARY: &[Slot] = &unary! {
    nb_negative "negative";
    nb_positive "positive";
    nb_absolute "absolute";
    nb_invert "invert";
};

pub(super) static SLOTS: &[Slot] = &[
    slot::nb_power(power),
    slot::nb_inplace_power(inplace_power),
    slot::nb_inplace_matrix_multiply(inplace_matmul),
    slot::nb_bool(truth),
    slot::nb_int(|a| through_scalar(a, ffi::PyNumber_Long, " in ndarray.__int__")),
    slot::nb_float(|a| through_scalar(a, ffi::PyNumber_Float, " in ndarray.__float__")),
    slot::nb_index(index),
];

// ---------------------------------------------------------------------------------------------
// powers

/// The ufunc that replaces `a ** exponent` for some plain numbers (`fast_scalar_power`).
fn fast_power(a: &Object<'_>, exponent: &Object<'_>) -> Option<&'static str> {
    // The other operand can be the array of a reflected operation.
    let num = types::data::<Array>(a)?.borrow().dtype().num();
    let name = if exponent.is_exact_instance_of::<PyInt>() {
        match exponent.extract::<i64>() {
            Ok(-1) => "reciprocal",
            Ok(2) => "square",
            _ => return None,
        }
    } else if exponent.is_exact_instance_of::<PyFloat>() {
        match exponent.extract::<f64>() {
            Ok(0.5) => "sqrt",
            _ => return None,
        }
    } else {
        return None;
    };
    let fits = num != TypeNum::Object && (name == "square" || num.is_float() || num.is_complex());
    fits.then_some(name)
}

fn power<'py>(a: &Object<'py>, b: &Object<'py>, modulo: &Object<'py>) -> PyResult<Object<'py>> {
    let number: Number = |n| n.nb_power.map_or(0, |f| f as usize);
    if !modulo.is_none() || gives_up(a, b, number, false) {
        return not_implemented(a);
    }
    match fast_power(a, b) {
        Some(name) => ufunc::call(a.py(), name, &[a], None),
        None => ufunc::call(a.py(), "power", &[a, b], None),
    }
}

fn inplace_power<'py>(
    a: &Object<'py>,
    b: &Object<'py>,
    _modulo: &Object<'py>,
) -> PyResult<Object<'py>> {
    let number: Number = |n| n.nb_inplace_power.map_or(0, |f| f as usize);
    if gives_up(a, b, number, true) {
        return not_implemented(a);
    }
    match fast_power(a, b) {
        Some(name) => ufunc::call(a.py(), name, &[a, a], None),
        None => ufunc::call(a.py(), "power", &[a, b, a], None),
    }
}

/// `a @= b`. The result must have the shape of `a`, so the second operand has to be a matrix, which
/// `axes=` makes sure of.
fn inplace_matmul<'py>(a: &Object<'py>, b: &Object<'py>) -> PyResult<Object<'py>> {
    let number: Number = |n| n.nb_inplace_matrix_multiply.map_or(0, |f| f as usize);
    if gives_up(a, b, number, true) {
        return not_implemented(a);
    }
    let py = a.py();
    let axes = |axes: &[&[isize]]| -> PyResult<Bound<'py, PyList>> {
        let tuples = axes.iter().map(|a| PyTuple::new(py, *a)).collect::<PyResult<Vec<_>>>()?;
        PyList::new(py, tuples)
    };
    let kwargs = PyDict::new(py);
    kwargs.set_item(
        "axes",
        match this(a).borrow().ndim() {
            1 => axes(&[&[-1], &[-2, -1], &[-1]])?,
            _ => axes(&[&[-2, -1], &[-2, -1], &[-2, -1]])?,
        },
    )?;
    ufunc::call(py, "matmul", &[a, b, a], Some(&kwargs)).map_err(|error| {
        match error.matches(py, imports::AXIS_ERROR.get(py).ok()).unwrap_or(false) {
            true => PyValueError::new_err(
                "inplace matrix multiplication requires the first operand to have at least one \
                 and the second at least two dimensions.",
            ),
            false => error,
        }
    })
}

// ---------------------------------------------------------------------------------------------
// conversions

/// Run `f` one level deeper, as arrays of objects can contain themselves.
///
/// Python's own limit fits the small stack frames of C. This one is lower, but still far away from
/// everything that ends.
fn recursive<T>(place: &str, f: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    const LIMIT: usize = 1000;
    thread_local!(static DEPTH: Cell<usize> = const { Cell::new(0) });
    struct Level;
    impl Drop for Level {
        fn drop(&mut self) {
            DEPTH.set(DEPTH.get() - 1);
        }
    }

    if DEPTH.get() == LIMIT {
        let message = format!("maximum recursion depth exceeded{place}");
        return Err(PyRecursionError::new_err(message));
    }
    DEPTH.set(DEPTH.get() + 1);
    let _level = Level;
    f()
}

/// `bool(a)`
fn truth(slf: &Object<'_>) -> PyResult<bool> {
    let handle = this(slf).handle();
    match handle.size() {
        1 => recursive(" while converting array to bool", || is_true(slf, &handle)),
        0 => Err(PyValueError::new_err(
            "The truth value of an empty array is ambiguous. Use `array.size > 0` to check that \
             an array is not empty.",
        )),
        _ => Err(PyValueError::new_err(
            "The truth value of an array with more than one element is ambiguous. Use a.any() or \
             a.all()",
        )),
    }
}

fn is_true(slf: &Object<'_>, handle: &NdArray) -> PyResult<bool> {
    if handle.dtype().num() == TypeNum::Object {
        return natural(slf)?.is_truthy();
    }
    // SAFETY: the only element.
    unsafe { is_true_element(handle.dtype(), handle.data_ptr()).or_raise() }
}

/// `check_is_convertible_to_scalar`
fn require_no_axes(handle: &NdArray) -> PyResult<()> {
    match handle.ndim() {
        0 => Ok(()),
        _ => Err(PyTypeError::new_err(
            "only 0-dimensional arrays can be converted to Python scalars",
        )),
    }
}

/// `int(a.item())` and `float(a.item())` (`array_scalar_forward`)
fn through_scalar<'py>(
    slf: &Object<'py>,
    convert: unsafe extern "C" fn(*mut ffi::PyObject) -> *mut ffi::PyObject,
    place: &str,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    let handle = this(slf).handle();
    require_no_axes(&handle)?;
    let scalar = natural(slf)?;
    // SAFETY: a valid object; the function returns a new reference or an exception.
    let convert = || unsafe { Bound::from_owned_ptr_or_err(py, convert(scalar.as_ptr())) };
    if handle.dtype().is_refcounted() { recursive(place, convert) } else { convert() }
}

fn index<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let is_integer = {
        let handle = this(slf).borrow();
        handle.ndim() == 0 && handle.dtype().num().is_integer()
    };
    if is_integer {
        return natural(slf);
    }
    Err(PyTypeError::new_err("only integer scalar arrays can be converted to a scalar index"))
}

/// `__complex__()`
pub(super) fn complex<'py>(slf: &Object<'py>, _args: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let handle = this(slf).handle();
    require_no_axes(&handle)?;
    if handle.dtype().num() == TypeNum::Object {
        return py.get_type::<PyComplex>().call1((natural(slf)?,));
    }
    if !can_cast_dtypes(handle.dtype(), &DType::C128, Casting::SameKind) {
        let shown = dtype::object(py, handle.dtype())?.repr()?;
        return Err(PyTypeError::new_err(format!(
            "Unable to convert {} to complex",
            crate::runtime::text::lossy(&shown)
        )));
    }
    let value = handle.astype(DType::C128).or_raise()?;
    let value = value.item::<rustynumpy_core::element::c128>().or_raise()?;
    Ok(PyComplex::from_doubles(py, value.re as c_double, value.im as c_double).into_any())
}

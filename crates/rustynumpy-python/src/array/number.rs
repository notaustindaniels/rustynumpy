//! Operators of arrays, which call the ufunc of the same name (`number.c`).

use super::{element, temporary};
use crate::prelude::*;
use crate::support::Recursion;
use crate::ufunc::{PyUfunc, lookup};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::types::{PyFloat, PyInt};
use rustynumpy_core::select::NonzeroTest;
use std::ffi::CStr;

/// The ufuncs behind the operators (`n_ops`).
macro_rules! operators {
    ($($name:ident,)*) => {
        #[derive(Clone, Copy)]
        #[allow(non_camel_case_types)]
        pub enum Op { $($name),* }

        const NAMES: &[&str] = &[$(stringify!($name)),*];

        impl Op {
            pub const ALL: &[Op] = &[$(Op::$name),*];
        }
    };
}

operators! {
    add, subtract, multiply, remainder, divmod, power, square, reciprocal, sqrt, negative, positive, absolute, invert,
    left_shift, right_shift, bitwise_and, bitwise_or, bitwise_xor, less, less_equal, equal, not_equal, greater,
    greater_equal, floor_divide, divide, logical_or, logical_and, matmul,
}

/// The ufunc of an operator.
#[inline]
pub fn ufunc_of(py: Python<'_>, op: Op) -> &Bound<'_, PyUfunc> {
    static TABLE: pyo3::sync::PyOnceLock<Vec<Py<PyUfunc>>> = pyo3::sync::PyOnceLock::new();
    let table = TABLE.get_or_init(py, || {
        NAMES
            .iter()
            .map(|name| lookup(py, name).expect("a built-in ufunc").unbind())
            .collect()
    });
    table[op as usize].bind(py)
}

/// Calls the ufunc of an operator.
#[inline]
pub fn apply<'py>(op: Op, args: &[&Obj<'py>]) -> PyResult<Obj<'py>> {
    let py = args[0].py();
    let pointers: SmallVec<[*mut ffi::PyObject; 4]> = args.iter().map(|arg| arg.as_ptr()).collect();
    // SAFETY: follows the vectorcall protocol.
    unsafe {
        let func = ufunc_of(py, op).as_ptr();
        let result = ffi::PyObject_Vectorcall(
            func,
            pointers.as_ptr(),
            pointers.len(),
            std::ptr::null_mut(),
        );
        Bound::from_owned_ptr_or_err(py, result)
    }
}

impl Op {
    /// The address of the function that a type uses for a binary operator, or 0.
    #[inline(always)]
    pub fn slot(self, table: &ffi::PyNumberMethods) -> usize {
        let slot = match self {
            Op::add => table.nb_add,
            Op::subtract => table.nb_subtract,
            Op::multiply => table.nb_multiply,
            Op::remainder => table.nb_remainder,
            Op::divmod => table.nb_divmod,
            Op::power => return table.nb_power.map_or(0, |function| function as usize),
            Op::left_shift => table.nb_lshift,
            Op::right_shift => table.nb_rshift,
            Op::bitwise_and => table.nb_and,
            Op::bitwise_or => table.nb_or,
            Op::bitwise_xor => table.nb_xor,
            Op::floor_divide => table.nb_floor_divide,
            Op::divide => table.nb_true_divide,
            Op::matmul => table.nb_matrix_multiply,
            _ => None,
        };
        slot.map_or(0, |function| function as usize)
    }

    /// Python's operator, for all of the above but `power`.
    pub fn python(self) -> ffi::binaryfunc {
        match self {
            Op::add => ffi::PyNumber_Add,
            Op::subtract => ffi::PyNumber_Subtract,
            Op::multiply => ffi::PyNumber_Multiply,
            Op::remainder => ffi::PyNumber_Remainder,
            Op::divmod => ffi::PyNumber_Divmod,
            Op::left_shift => ffi::PyNumber_Lshift,
            Op::right_shift => ffi::PyNumber_Rshift,
            Op::bitwise_and => ffi::PyNumber_And,
            Op::bitwise_or => ffi::PyNumber_Or,
            Op::bitwise_xor => ffi::PyNumber_Xor,
            Op::floor_divide => ffi::PyNumber_FloorDivide,
            Op::divide => ffi::PyNumber_TrueDivide,
            Op::matmul => ffi::PyNumber_MatrixMultiply,
            _ => unreachable!("not a binary operator"),
        }
    }

    /// Whether the operands of a binary operator of numbers may change places.
    pub fn is_commutative(self) -> bool {
        use Op::*;
        matches!(
            self,
            add | multiply | bitwise_and | bitwise_or | bitwise_xor
        )
    }
}

/// Whether an operator of arrays should be left to the second operand.
#[inline]
fn gives_up(
    a: &Obj<'_>,
    b: &Obj<'_>,
    inplace: bool,
    function: impl Fn(&ffi::PyNumberMethods) -> usize,
) -> bool {
    crate::support::binop::gives_up(a, b, super::ARRAY_TYPE.as_ptr(), inplace, function)
}

fn not_implemented(py: Python<'_>) -> PyResult<Obj<'_>> {
    Ok(py.NotImplemented().into_bound(py))
}

/// The address of a slot function, or 0.
macro_rules! address {
    ($slot:ident) => {
        |table: &ffi::PyNumberMethods| table.$slot.map_or(0, |function| function as usize)
    };
}

/// The slot of a binary operator. If that of the in-place operator is given as well, large
/// temporary operands are overwritten.
macro_rules! binary {
    ($slot:ident, $op:ident $(, $inplace_slot:ident)?) => {
        slot!(binary |a: &Obj<'py>, b: &Obj<'py>| -> PyResult<Obj<'py>> {
            if gives_up(a, b, false, address!($slot)) {
                return not_implemented(a.py());
            }
            $(if let Some((a, b)) = temporary::find_replaceable(Op::$op, a, b) {
                return apply_inplace(Op::$op, a, b, address!($inplace_slot));
            })?
            apply(Op::$op, &[a, b])
        })
    };
}

macro_rules! inplace {
    ($slot:ident, $op:ident) => {
        slot!(binary |a: &Obj<'py>, b: &Obj<'py>| apply_inplace(Op::$op, a, b, address!($slot)))
    };
}

macro_rules! unary {
    ($op:ident) => {
        slot!(unary PyAny, |a: &Obj<'py>| apply_unary(Op::$op, a))
    };
}

/// Stores the result of an operator in its first operand.
#[inline]
fn apply_inplace<'py>(
    op: Op,
    a: &Obj<'py>,
    b: &Obj<'py>,
    function: impl Fn(&ffi::PyNumberMethods) -> usize,
) -> PyResult<Obj<'py>> {
    if gives_up(a, b, true, function) {
        return not_implemented(a.py());
    }
    apply(op, &[a, b, a])
}

/// Calls an operator with one operand, which is overwritten if it is a large temporary array.
#[inline]
fn apply_unary<'py>(op: Op, a: &Obj<'py>) -> PyResult<Obj<'py>> {
    if temporary::is_replaceable(op, a) {
        apply(op, &[a, a])
    } else {
        apply(op, &[a])
    }
}

/// Powers with a faster ufunc of their own (`fast_scalar_power`).
fn fast_power(base: &Arr<'_>, exponent: &Obj<'_>) -> Option<Op> {
    let num = base.dtype().num();
    let op = if exponent.is_exact_instance_of::<PyInt>() {
        match exponent.extract::<i64>() {
            Ok(-1) => Op::reciprocal,
            Ok(2) => Op::square,
            _ => return None,
        }
    } else if exponent.is_exact_instance_of::<PyFloat>()
        && exponent.extract::<f64>().ok() == Some(0.5)
    {
        Op::sqrt
    } else {
        return None;
    };
    let allowed = !num.is_object() && (matches!(op, Op::square) || num.is_inexact());
    allowed.then_some(op)
}

fn power<'py>(a: &Obj<'py>, b: &Obj<'py>, modulo: &Obj<'py>) -> PyResult<Obj<'py>> {
    if !modulo.is_none() || gives_up(a, b, false, address!(nb_power)) {
        return not_implemented(a.py());
    }
    match a.cast::<PyArray>().ok().and_then(|a| fast_power(a, b)) {
        Some(op) => apply_unary(op, a),
        None => apply(Op::power, &[a, b]),
    }
}

fn inplace_power<'py>(a: &Obj<'py>, b: &Obj<'py>, _modulo: &Obj<'py>) -> PyResult<Obj<'py>> {
    if gives_up(a, b, true, address!(nb_inplace_power)) {
        return not_implemented(a.py());
    }
    match a.cast::<PyArray>().ok().and_then(|a| fast_power(a, b)) {
        Some(op) => apply(op, &[a, a]),
        None => apply(Op::power, &[a, b, a]),
    }
}

fn inplace_matmul<'py>(a: &Obj<'py>, b: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = a.py();
    if gives_up(a, b, true, address!(nb_inplace_matrix_multiply)) {
        return not_implemented(py);
    }
    // The result must have the shape of the first operand, so that a second one
    // with one dimension is only possible if both have.
    let kwargs = PyDict::new(py);
    let one_dimensional = a.cast::<PyArray>().is_ok_and(|a| a.ndim() == 1);
    if one_dimensional {
        let axes = ((-1,), (-2, -1), (-1,));
        kwargs.set_item("axes", PyList::new(py, axes.into_pyobject(py)?.iter())?)?;
    } else {
        let axes = [(-2, -1); 3];
        kwargs.set_item("axes", PyList::new(py, axes)?)?;
    }
    ufunc_of(py, Op::matmul).call((a, b, a), Some(&kwargs)).map_err(|err| {
        let is_axis_error = imported!(py, ".exceptions", "AxisError").is_ok_and(|class| err.is_instance(py, class));
        if !is_axis_error {
            return err;
        }
        PyValueError::new_err(
            "inplace matrix multiplication requires the first operand to have at least one and the second at least \
             two dimensions.",
        )
    })
}

/// `bool(arr)`
fn truth(array: &Arr<'_>) -> PyResult<bool> {
    match array.size() {
        1 => {
            let _guard = Recursion::enter(array.py(), c" while converting array to bool")?;
            // SAFETY: the array has one element.
            unsafe { NonzeroTest::new(array.dtype()).and_then(|test| test.test(array.data())) }
                .or_raise()
        }
        0 => Err(PyValueError::new_err(
            "The truth value of an empty array is ambiguous. Use `array.size > 0` to check that an array is not empty.",
        )),
        _ => Err(PyValueError::new_err(
            "The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()",
        )),
    }
}

/// `check_is_convertible_to_scalar`
pub fn check_convertible_to_scalar(array: &Arr<'_>) -> PyResult<()> {
    if array.ndim() == 0 {
        return Ok(());
    }
    Err(PyTypeError::new_err(
        "only 0-dimensional arrays can be converted to Python scalars",
    ))
}

/// Converts the only element with a function of the interpreter
/// (`array_scalar_forward`).
fn convert_element<'py>(
    array: &Arr<'py>,
    convert: unsafe extern "C" fn(*mut ffi::PyObject) -> *mut ffi::PyObject,
    context: &CStr,
) -> PyResult<Obj<'py>> {
    let py = array.py();
    check_convertible_to_scalar(array)?;
    // SAFETY: the array has one element.
    let value = unsafe { element::getitem(py, array.dtype(), array.data())? };
    let _guard = Recursion::enter(py, context)?;
    // SAFETY: returns a new reference or fails.
    unsafe { Bound::from_owned_ptr_or_err(py, convert(value.as_ptr())) }
}

fn float<'py>(array: &Arr<'py>) -> PyResult<Obj<'py>> {
    convert_element(array, ffi::PyNumber_Float, c" in ndarray.__float__")
}

fn int<'py>(array: &Arr<'py>) -> PyResult<Obj<'py>> {
    convert_element(array, ffi::PyNumber_Long, c" in ndarray.__int__")
}

fn index<'py>(array: &Arr<'py>) -> PyResult<Obj<'py>> {
    if !array.dtype().num().is_integer() || array.ndim() != 0 {
        return Err(PyTypeError::new_err(
            "only integer scalar arrays can be converted to a scalar index",
        ));
    }
    // SAFETY: the array has one element.
    unsafe { element::getitem(array.py(), array.dtype(), array.data()) }
}

/// The `tp_as_number` table of `ndarray`.
pub fn table() -> ffi::PyNumberMethods {
    ffi::PyNumberMethods {
        nb_add: Some(binary!(nb_add, add, nb_inplace_add)),
        nb_subtract: Some(binary!(nb_subtract, subtract, nb_inplace_subtract)),
        nb_multiply: Some(binary!(nb_multiply, multiply, nb_inplace_multiply)),
        nb_remainder: Some(binary!(nb_remainder, remainder)),
        nb_divmod: Some(binary!(nb_divmod, divmod)),
        nb_power: Some(slot!(ternary power)),
        nb_negative: Some(unary!(negative)),
        nb_positive: Some(unary!(positive)),
        nb_absolute: Some(unary!(absolute)),
        nb_bool: Some(slot!(truth PyArray, truth)),
        nb_invert: Some(unary!(invert)),
        nb_lshift: Some(binary!(nb_lshift, left_shift, nb_inplace_lshift)),
        nb_rshift: Some(binary!(nb_rshift, right_shift, nb_inplace_rshift)),
        nb_and: Some(binary!(nb_and, bitwise_and, nb_inplace_and)),
        nb_xor: Some(binary!(nb_xor, bitwise_xor, nb_inplace_xor)),
        nb_or: Some(binary!(nb_or, bitwise_or, nb_inplace_or)),
        nb_int: Some(slot!(unary PyArray, int)),
        nb_reserved: std::ptr::null_mut(),
        nb_float: Some(slot!(unary PyArray, float)),
        nb_inplace_add: Some(inplace!(nb_inplace_add, add)),
        nb_inplace_subtract: Some(inplace!(nb_inplace_subtract, subtract)),
        nb_inplace_multiply: Some(inplace!(nb_inplace_multiply, multiply)),
        nb_inplace_remainder: Some(inplace!(nb_inplace_remainder, remainder)),
        nb_inplace_power: Some(slot!(ternary inplace_power)),
        nb_inplace_lshift: Some(inplace!(nb_inplace_lshift, left_shift)),
        nb_inplace_rshift: Some(inplace!(nb_inplace_rshift, right_shift)),
        nb_inplace_and: Some(inplace!(nb_inplace_and, bitwise_and)),
        nb_inplace_xor: Some(inplace!(nb_inplace_xor, bitwise_xor)),
        nb_inplace_or: Some(inplace!(nb_inplace_or, bitwise_or)),
        nb_floor_divide: Some(binary!(
            nb_floor_divide,
            floor_divide,
            nb_inplace_floor_divide
        )),
        nb_true_divide: Some(binary!(nb_true_divide, divide, nb_inplace_true_divide)),
        nb_inplace_floor_divide: Some(inplace!(nb_inplace_floor_divide, floor_divide)),
        nb_inplace_true_divide: Some(inplace!(nb_inplace_true_divide, divide)),
        nb_index: Some(slot!(unary PyArray, index)),
        nb_matrix_multiply: Some(binary!(nb_matrix_multiply, matmul)),
        nb_inplace_matrix_multiply: Some(slot!(binary inplace_matmul)),
    }
}

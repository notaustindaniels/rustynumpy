//! What all scalars have from `numpy.generic`: the attributes and methods of arrays, and operators
//! for types that have none of their own (`gentype_*` in
//! `_core/src/multiarray/scalartypes.c.src`).
//!
//! Most of them make an array without dimensions and ask that.

use std::ffi::{CStr, c_int};

use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyComplex, PyDict, PyFloat, PyInt, PyMemoryView, PyString, PyTuple,
};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::{DType, TypeNum};

use super::layout::{
    self, CDouble, CFloat, CLongDouble, Double, Float, LongDouble, Void, for_kind,
};
use super::layout::{make, value_of};
use super::{
    buffer, dtype_object_of, dtype_of, from_handle, is_scalar, number_of, pickle, text,
    to_array_object, to_array0d, types,
};
use crate::array::{self, attributes, flags, lookup, scalar_or_array};
use crate::runtime::args::{boolean, optional, optional_boolean, typed, with};
use crate::runtime::{Method, Object, OrRaise, Property, Slot, objects, slot};
use crate::ufunc::ops::{self, Op};
use crate::{coerce, dtype, nditer, parse_tuple};

// ---------------------------------------------------------------------------------------------
// methods

/// The method of that name of an array without dimensions with the value
/// (`gentype_generic_method`).
pub(super) fn forward<'py>(
    slf: &Object<'py>,
    name: &'static CStr,
    args: Option<&Object<'py>>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let method =
        to_array_object(slf)?.getattr(PyString::intern(slf.py(), &name.to_string_lossy()))?;
    let result = match args {
        Some(args) => {
            let kwargs = kwargs.map(|kwargs| kwargs.cast::<PyDict>()).transpose()?;
            method.call(args.cast::<PyTuple>()?, kwargs)?
        }
        None => method.call0()?,
    };
    scalar_or_array(result)
}

/// The Python number for a number or a `numpy.bool`. Long doubles have none.
pub(super) fn natural_number<'py>(slf: &Object<'py>) -> Option<PyResult<Object<'py>>> {
    let num = number_of(slf)?;
    if matches!(num, TypeNum::LongDouble | TypeNum::CLongDouble) {
        return None;
    }
    let py = slf.py();
    for_kind!(num,
        K => {
            // SAFETY: the type was checked.
            let value = unsafe { layout::value::<K>(slf.as_ptr()) };
            let at = (&raw const value).cast();
            // SAFETY: the address of a value of this type.
            Some(unsafe { objects::load(py, &DType::builtin(<K as layout::Kind>::NUM), at) })
        },
        _ => None,
    )
}

/// `item(*args)` and `tolist()`, without an array for the frequent case.
fn item<'py>(slf: &Object<'py>, name: &'static CStr, args: &Object<'py>) -> PyResult<Object<'py>> {
    if args.cast::<PyTuple>()?.is_empty()
        && let Some(number) = natural_number(slf)
    {
        return number;
    }
    forward(slf, name, Some(args), None)
}

/// Methods of arrays that take the arguments as they are.
macro_rules! forwarded {
    (positional: $($plain:literal)*; keywords: $($keyword:literal)*;) => {
        [
            $(Method::varargs($plain, |slf, args| forward(slf, $plain, Some(args), None)),)*
            $(Method::varargs_keywords($keyword, |slf, args, kwargs| {
                forward(slf, $keyword, Some(args), kwargs)
            }),)*
        ]
    };
}

pub(super) static FORWARDED: &[Method] = &forwarded! {
    positional: c"swapaxes" c"conj" c"conjugate" c"nonzero" c"fill" c"transpose";
    keywords: c"take" c"getfield" c"put" c"repeat" c"tofile" c"mean" c"trace" c"diagonal" c"clip"
        c"std" c"var" c"sum" c"cumsum" c"prod" c"cumprod" c"compress" c"sort" c"argsort" c"round"
        c"argmax" c"argmin" c"max" c"min" c"any" c"all" c"astype" c"resize" c"reshape" c"choose"
        c"tobytes" c"copy" c"searchsorted" c"view" c"flatten" c"ravel" c"squeeze";
};

pub(super) static METHODS: &[Method] = &[
    Method::varargs(c"tolist", |slf, args| item(slf, c"tolist", args)),
    Method::varargs(c"item", |slf, args| item(slf, c"item", args)),
    Method::varargs_keywords(c"byteswap", byteswap),
    Method::varargs_keywords(c"setfield", |_, _, _| {
        Err(PyTypeError::new_err("Can't set fields in a non-void array scalar."))
    }),
    Method::varargs(c"__array__", to_array)
        .doc(c"sc.__array__(dtype) return 0-dim array from scalar with specified dtype"),
    Method::varargs(c"__array_wrap__", array_wrap)
        .doc(c"__array_wrap__ implementation for scalar types"),
    Method::no_args(c"__sizeof__", size_of),
    Method::no_args(c"__copy__", |slf| match Void::of(slf) {
        Some(_) => forward(slf, c"__copy__", None, None),
        None => Ok(slf.clone()),
    }),
    Method::varargs(c"__deepcopy__", |slf, args| {
        match Void::of(slf).is_some() || args.cast::<PyTuple>()?.len() != 1 {
            // The array reports a wrong number of arguments.
            true => forward(slf, c"__deepcopy__", Some(args), None),
            false => Ok(slf.clone()),
        }
    }),
    Method::varargs(c"__reduce__", pickle::reduce),
    Method::varargs(c"__setstate__", |slf, _| Ok(slf.py().None().into_bound(slf.py()))),
    Method::varargs(c"dumps", pickle::dumps),
    Method::varargs(c"dump", pickle::dump),
    Method::varargs(c"__format__", text::format).doc(c"NumPy array scalar formatter"),
    Method::varargs_keywords(c"setflags", |slf, _, _| Ok(slf.py().None().into_bound(slf.py()))),
    Method::varargs_keywords(c"__array_namespace__", attributes::array_namespace),
    Method::varargs_keywords(c"to_device", attributes::to_device),
];

/// `byteswap(inplace=False)`
fn byteswap<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"|O&:byteswap", [c"inplace"], inplace: with(boolean));
    if inplace == Some(true) {
        return Err(PyValueError::new_err("cannot byteswap a scalar in-place"));
    }
    from_handle(slf.py(), to_array0d(slf)?.byteswap(false).or_raise()?)
}

/// `__array__(dtype, /)`
fn to_array<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"|O&:__array__",
        wanted: with(|o| Ok((o.clone().unbind(), dtype::from_object(o)?))));
    let made = to_array_object(slf)?;
    let Some((given, wanted)) = wanted else { return Ok(made) };
    let made = coerce::from_any(&made, Some(&wanted))?;
    array::keep_dtype_object(&made, given.bind(slf.py()));
    Ok(made)
}

/// `__array_wrap__(array, context=None, return_scalar=True, /)`
fn array_wrap<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"O!|OO&:__array_wrap__",
        array: typed(&array::NDARRAY.get(slf.py())?),
        _context: optional(),
        return_scalar: with(optional_boolean),
    );
    let Some(array) = array else {
        return Err(PyTypeError::new_err("__array_wrap__ needs an array"));
    };
    match return_scalar.flatten() {
        Some(false) => Ok(array),
        _ => scalar_or_array(array),
    }
}

/// `__sizeof__()`
fn size_of<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    // SAFETY: a valid object; types without items may have other uses for the size.
    let (basic, items) = unsafe {
        let class = ffi::Py_TYPE(slf.as_ptr());
        let item = (*class).tp_itemsize as usize;
        let count = if item == 0 { 0 } else { ffi::Py_SIZE(slf.as_ptr()) as usize };
        ((*class).tp_basicsize as usize, count * item)
    };
    let size = dtype_of(slf)?.itemsize() + basic + items;
    Ok(size.into_pyobject(slf.py())?.into_any())
}

// ---------------------------------------------------------------------------------------------
// attributes

pub(super) static PROPERTIES: &[Property] = &[
    Property::read_only(c"ndim", |slf| Ok(0i32.into_pyobject(slf.py())?.into_any())),
    Property::read_only(c"flags", |slf| flags::object(slf.py(), None)),
    Property::read_only(c"shape", empty_tuple),
    Property::read_only(c"strides", empty_tuple),
    Property::read_only(c"data", |slf| Ok(PyMemoryView::from(slf)?.into_any())),
    Property::read_only(c"itemsize", itemsize),
    Property::read_only(c"size", |slf| Ok(1i32.into_pyobject(slf.py())?.into_any())),
    Property::read_only(c"nbytes", itemsize),
    Property::read_only(c"base", |slf| Ok(slf.py().None().into_bound(slf.py()))),
    Property::read_only(c"dtype", dtype_object_of),
    Property::read_only(c"real", real),
    Property::read_only(c"imag", imag),
    Property::read_only(c"flat", |slf| nditer::flatiter(&to_array_object(slf)?)),
    Property::read_only(c"T", |slf| Ok(slf.clone())),
    Property::read_only(c"device", |slf| Ok(pyo3::intern!(slf.py(), "cpu").clone().into_any())),
    Property::read_only(c"__array_interface__", interface).doc(c"Array protocol: Python side"),
    Property::read_only(c"__array_struct__", |slf| {
        attributes::interface_struct(&to_array_object(slf)?, false)
    })
    .doc(c"Array protocol: struct"),
    Property::read_only(c"__array_priority__", |slf| {
        Ok(PyFloat::new(slf.py(), lookup::SCALAR_PRIORITY).into_any())
    })
    .doc(c"Array priority."),
];

fn empty_tuple<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    Ok(PyTuple::empty(slf.py()).into_any())
}

fn itemsize<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    Ok(dtype_of(slf)?.itemsize().into_pyobject(slf.py())?.into_any())
}

fn real<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    if let Some(value) = value_of::<CDouble>(slf) {
        make::<Double>(py, value.re)
    } else if let Some(value) = value_of::<CFloat>(slf) {
        make::<Float>(py, value.re)
    } else if let Some(value) = value_of::<CLongDouble>(slf) {
        make::<LongDouble>(py, value.re)
    } else {
        Ok(slf.clone())
    }
}

fn imag<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    if let Some(value) = value_of::<CDouble>(slf) {
        make::<Double>(py, value.im)
    } else if let Some(value) = value_of::<CFloat>(slf) {
        make::<Float>(py, value.im)
    } else if let Some(value) = value_of::<CLongDouble>(slf) {
        make::<LongDouble>(py, value.im)
    } else {
        from_handle(py, NdArray::zeros((), &dtype_of(slf)?).or_raise()?)
    }
}

/// `__array_interface__`
fn interface<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let dtype = dtype_of(slf)?;
    let typestr = dtype.typestr();
    let dict = PyDict::new(py);
    dict.set_item("data", (buffer::address(slf)? as usize, true))?;
    dict.set_item("strides", PyTuple::empty(py))?;
    dict.set_item(
        "descr",
        match dtype.descr() {
            Ok(fields) => dtype::description(py, &fields)?,
            Err(_) => vec![("", &typestr)].into_pyobject(py)?,
        },
    )?;
    dict.set_item("typestr", &typestr)?;
    dict.set_item("shape", PyTuple::empty(py))?;
    dict.set_item("version", 3)?;
    Ok(dict.into_any())
}

// ---------------------------------------------------------------------------------------------
// operators

/// One of the functions in `tp_as_number`, to see whether two types have the same.
pub(super) type Number = fn(&ffi::PyNumberMethods) -> usize;

/// The address of a function in `tp_as_number`; `None` for types without numeric operations.
pub(super) fn number_method(class: *mut ffi::PyTypeObject, number: Number) -> Option<usize> {
    // SAFETY: the caller passes a type.
    unsafe { (*class).tp_as_number.as_ref().map(number) }
}

fn not_implemented<'py>(py: Python<'py>) -> PyResult<Object<'py>> {
    Ok(py.NotImplemented().into_bound(py))
}

/// How an operation of a scalar with some other object goes on.
enum Path<'py> {
    /// Use the ufunc for this in place of the other operand.
    Ufunc(Object<'py>),
    /// Try the operator again with the Python object for the scalar.
    Retry(Object<'py>),
    /// There is nothing to try.
    Impossible,
}

/// Find out what `other` is (`find_binary_operation_path`).
///
/// If ufuncs do not know the object they would turn the scalar into a Python number and try again,
/// which is done here directly.
fn path<'py>(slf: &Object<'py>, other: &Object<'py>) -> PyResult<Path<'py>> {
    let py = slf.py();
    if is_scalar(other)
        || other.is_exact_instance_of::<PyInt>()
        || other.is_exact_instance_of::<PyFloat>()
        || other.is_exact_instance_of::<PyComplex>()
        || other.is_exact_instance_of::<PyBool>()
        || array::is_array(other)
    {
        // Python numbers must stay what they are, as they adapt their type.
        return Ok(Path::Ufunc(other.clone()));
    }
    // Errors of the lookup are ignored, as in NumPy.
    if let Ok(Some(_)) = lookup::on_type(other, pyo3::intern!(py, "__array_ufunc__")) {
        return Ok(Path::Ufunc(other.clone()));
    }
    let converted = coerce::from_any(other, None)?;
    let is_object = {
        let handle = array::this(&converted).borrow();
        handle.ndim() == 0 && handle.dtype().num() == TypeNum::Object
    };
    // The array of an object with `__array__` is meant to be one.
    if !is_object || other.getattr_opt(pyo3::intern!(py, "__array__"))?.is_some() {
        return Ok(Path::Ufunc(converted));
    }
    let item = slf.call_method0(pyo3::intern!(py, "item"))?;
    match item.get_type().is(slf.get_type()) {
        true => Ok(Path::Impossible),
        false => Ok(Path::Retry(item)),
    }
}

/// A binary operator of the types that have none of their own.
fn binary<'py>(
    a: &Object<'py>,
    b: &Object<'py>,
    number: Number,
    ufunc: &'static Op,
    operator: impl Fn(&Object<'py>, &Object<'py>) -> PyResult<Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = a.py();
    // The operation is not left to types that have the same function (`BINOP_GIVE_UP_IF_NEEDED`).
    let theirs = number_method(b.get_type_ptr(), number);
    if theirs.is_some()
        && theirs != number_method(types::GENERIC.as_ptr(), number)
        && lookup::should_defer(a, b, false)
    {
        return not_implemented(py);
    }
    let forward = !is_scalar(b);
    let (slf, other) = if forward { (a, b) } else { (b, a) };
    match (path(slf, other)?, forward) {
        (Path::Ufunc(other), true) => ufunc.call(py, &[a, &other]),
        (Path::Ufunc(other), false) => ufunc.call(py, &[&other, b]),
        (Path::Retry(item), true) => operator(&item, b),
        (Path::Retry(item), false) => operator(a, &item),
        (Path::Impossible, _) => not_implemented(py),
    }
}

/// Call an operator of Python.
fn python<'py>(
    a: &Object<'py>,
    b: &Object<'py>,
    function: unsafe extern "C" fn(*mut ffi::PyObject, *mut ffi::PyObject) -> *mut ffi::PyObject,
) -> PyResult<Object<'py>> {
    // SAFETY: valid objects; the functions return a new reference or an exception.
    unsafe { Bound::from_owned_ptr_or_err(a.py(), function(a.as_ptr(), b.as_ptr())) }
}

macro_rules! operators {
    ($($function:ident $slot:ident $ufunc:ident $operator:ident;)*) => {
        $(
            pub(super) fn $function<'py>(
                a: &Object<'py>,
                b: &Object<'py>,
            ) -> PyResult<Object<'py>> {
                binary(a, b, |n| n.$slot.map_or(0, |f| f as usize), &ops::$ufunc, |a, b| {
                    python(a, b, ffi::$operator)
                })
            }
        )*
    };
}

operators! {
    add_numbers nb_add ADD PyNumber_Add;
    multiply_numbers nb_multiply MULTIPLY PyNumber_Multiply;
    subtract nb_subtract SUBTRACT PyNumber_Subtract;
    remainder nb_remainder REMAINDER PyNumber_Remainder;
    divmod nb_divmod DIVMOD PyNumber_Divmod;
    lshift nb_lshift LEFT_SHIFT PyNumber_Lshift;
    rshift nb_rshift RIGHT_SHIFT PyNumber_Rshift;
    and nb_and BITWISE_AND PyNumber_And;
    xor nb_xor BITWISE_XOR PyNumber_Xor;
    or nb_or BITWISE_OR PyNumber_Or;
    floor_divide nb_floor_divide FLOOR_DIVIDE PyNumber_FloorDivide;
    true_divide nb_true_divide DIVIDE PyNumber_TrueDivide;
}

pub(super) fn add<'py>(a: &Object<'py>, b: &Object<'py>) -> PyResult<Object<'py>> {
    // Python's strings concatenate themselves.
    if a.is_instance_of::<PyBytes>() || a.is_instance_of::<PyString>() {
        return not_implemented(a.py());
    }
    add_numbers(a, b)
}

/// Does the type repeat things for `x * 3`, like a list, and has no multiplication?
fn only_repeats(object: &Object<'_>) -> bool {
    if is_scalar(object) {
        return false;
    }
    let class = object.get_type_ptr();
    // SAFETY: the type of a living object.
    let repeats =
        unsafe { (*class).tp_as_sequence.as_ref().is_some_and(|s| s.sq_repeat.is_some()) };
    repeats
        && number_method(class, |n| n.nb_multiply.map_or(0, |f| f as usize)).is_none_or(|f| f == 0)
}

pub(super) fn multiply<'py>(a: &Object<'py>, b: &Object<'py>) -> PyResult<Object<'py>> {
    if only_repeats(a) || only_repeats(b) {
        return not_implemented(a.py());
    }
    multiply_numbers(a, b)
}

pub(super) fn power<'py>(
    a: &Object<'py>,
    b: &Object<'py>,
    modulo: &Object<'py>,
) -> PyResult<Object<'py>> {
    let py = a.py();
    if !modulo.is_none() {
        return not_implemented(py);
    }
    binary(
        a,
        b,
        |n| n.nb_power.map_or(0, |f| f as usize),
        &ops::POWER,
        |a, b| {
            // SAFETY: valid objects; the call returns a new reference or an exception.
            unsafe {
                let made = ffi::PyNumber_Power(a.as_ptr(), b.as_ptr(), ffi::Py_None());
                Bound::from_owned_ptr_or_err(py, made)
            }
        },
    )
}

/// Call an operator of the array with the value.
fn through_array<'py>(
    slf: &Object<'py>,
    function: unsafe extern "C" fn(*mut ffi::PyObject) -> *mut ffi::PyObject,
) -> PyResult<Object<'py>> {
    let array = to_array_object(slf)?;
    // SAFETY: a valid object; the functions return a new reference or an exception.
    unsafe { Bound::from_owned_ptr_or_err(slf.py(), function(array.as_ptr())) }
}

/// `scalar == other` and so on.
pub(super) fn rich_compare<'py>(
    slf: &Object<'py>,
    other: &Object<'py>,
    op: c_int,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    if other.is_none() && matches!(op, ffi::Py_EQ | ffi::Py_NE) {
        return Ok(PyBool::new(py, op == ffi::Py_NE).to_owned().into_any());
    }
    if lookup::should_defer(slf, other, false) {
        return not_implemented(py);
    }
    let (a, b) = match path(slf, other)? {
        // One of the two must be an array, or this function would be called again.
        Path::Ufunc(other) => (to_array_object(slf)?, other),
        Path::Retry(item) => (item, other.clone()),
        Path::Impossible => return not_implemented(py),
    };
    // SAFETY: valid objects; the call returns a new reference or an exception.
    unsafe {
        Bound::from_owned_ptr_or_err(py, ffi::PyObject_RichCompare(a.as_ptr(), b.as_ptr(), op))
    }
}

pub(super) static OPERATORS: &[Slot] = &[
    slot::nb_add(add),
    slot::nb_subtract(subtract),
    slot::nb_multiply(multiply),
    slot::nb_remainder(remainder),
    slot::nb_divmod(divmod),
    slot::nb_power(power),
    slot::nb_negative(|a| through_array(a, ffi::PyNumber_Negative)),
    slot::nb_positive(|a| through_array(a, ffi::PyNumber_Positive)),
    slot::nb_absolute(|a| through_array(a, ffi::PyNumber_Absolute)),
    slot::nb_invert(|a| through_array(a, ffi::PyNumber_Invert)),
    slot::nb_bool(|a| to_array_object(a)?.is_truthy()),
    slot::nb_lshift(lshift),
    slot::nb_rshift(rshift),
    slot::nb_and(and),
    slot::nb_xor(xor),
    slot::nb_or(or),
    slot::nb_int(|a| through_array(a, ffi::PyNumber_Long)),
    slot::nb_float(|a| through_array(a, ffi::PyNumber_Float)),
    slot::nb_floor_divide(floor_divide),
    slot::nb_true_divide(true_divide),
    slot::tp_richcompare(rich_compare),
    slot::mp_subscript(subscript),
    slot::bf_getbuffer(buffer::registered),
];

/// `scalar[index]` for the types that have no items (`gen_arrtype_subscript`): `...` gives an array,
/// `()` the scalar, and `None` new axes.
pub(super) fn subscript<'py>(slf: &Object<'py>, index: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    to_array_object(slf)?.get_item(index).map_err(|error| {
        match error.is_instance_of::<PyIndexError>(py) {
            true => PyIndexError::new_err("invalid index to scalar variable."),
            false => error,
        }
    })
}

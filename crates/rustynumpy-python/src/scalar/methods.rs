//! Methods and attributes of array scalars (`scalartypes.c.src`).

use super::api::{Number, data_of, descr_of, from_memory, number_of, unwrap_0d};
use super::{COMPLEX_FLOATING, VoidScalarObject, typenum_of};
use crate::array::ctors::{from_scalar, new_copy};
use crate::array::{self, ARRAY_TYPE, convert::swap_in_place};
use crate::descr::construct::from_object;
use crate::docs;
use crate::index::mapping;
use crate::prelude::*;
use crate::support::binop::should_defer;
use crate::support::convert::{bool_arg, optional_bool_arg};
use crate::support::docs::{document, document_attributes};
use crate::support::{py_type_name, type_name_of};
use pyo3::basic::CompareOp;
use pyo3::exceptions::*;
use pyo3::types::{PyComplex, PyInt};
use rustynumpy::dtype::ItemFlags;

pub fn generic_methods() -> *mut ffi::PyMethodDef {
    let methods = methods!(PyAny {
        "tolist" => tolist,
        "item" => item,
        "tobytes" => tobytes,
        "tofile" => tofile,
        "byteswap" => byteswap,
        "astype" => astype,
        "getfield" => getfield,
        "setfield" => setfield,
        "copy" => copy,
        "resize" => resize,
        "__array__" => get_array,
        "__array_wrap__" => array_wrap,
        "__sizeof__" => sizeof,
        "__copy__" => shallow_copy,
        "__deepcopy__" => deepcopy,
        "__reduce__" => reduce,
        "__setstate__" => setstate,
        "dumps" => dumps,
        "dump" => dump,
        "fill" => fill,
        "transpose" => transpose,
        "take" => take,
        "put" => put,
        "repeat" => repeat,
        "choose" => choose,
        "sort" => sort,
        "argsort" => argsort,
        "searchsorted" => searchsorted,
        "argmax" => argmax,
        "argmin" => argmin,
        "reshape" => reshape,
        "squeeze" => squeeze,
        "view" => view,
        "swapaxes" => swapaxes,
        "max" => max,
        "min" => min,
        "mean" => mean,
        "trace" => trace,
        "diagonal" => diagonal,
        "clip" => clip,
        "conj" => conj,
        "conjugate" => conjugate,
        "nonzero" => nonzero,
        "std" => std,
        "var" => var,
        "sum" => sum,
        "cumsum" => cumsum,
        "prod" => prod,
        "cumprod" => cumprod,
        "all" => all,
        "any" => any,
        "compress" => compress,
        "flatten" => flatten,
        "ravel" => ravel,
        "round" => round,
        "__format__" => super::text::format,
        "setflags" => setflags,
        "__array_namespace__" => array_namespace,
        "to_device" => to_device,
    });
    document(methods, docs::GENERIC)
}

pub fn generic_getset() -> *mut ffi::PyGetSetDef {
    let attributes = getset!(PyAny {
        "ndim" => ndim;
        "flags" => flags;
        "shape" => empty_tuple;
        "strides" => empty_tuple;
        "data" => data;
        "itemsize" => itemsize;
        "size" => size;
        "nbytes" => itemsize;
        "base" => base;
        "dtype" => dtype;
        "real" => real;
        "imag" => imag;
        "flat" => flat;
        "T" => itself;
        "device" => device;
        "__array_interface__" => array::interface::scalar_interface;
        "__array_struct__" => array::interface::scalar_struct;
        "__array_priority__" => priority;
    });
    document_attributes(attributes, docs::GENERIC)
}

pub fn number_methods() -> *mut ffi::PyMethodDef {
    methods!(PyAny {} class { "__class_getitem__" => abstract_class_getitem })
}

pub fn integer_methods() -> *mut ffi::PyMethodDef {
    methods!(PyAny { "__round__" => dunder_round, "is_integer" => integer_is_integer })
}

pub fn integer_getset() -> *mut ffi::PyGetSetDef {
    let attributes = getset!(PyAny { "numerator" => itself; "denominator" => denominator; });
    document_attributes(attributes, docs::INTEGER)
}

pub fn floating_methods() -> *mut ffi::PyMethodDef {
    methods!(PyAny { "__round__" => dunder_round })
}

/// Methods that only one concrete type has; null for none.
pub fn methods_for(num: TypeNum) -> *mut ffi::PyMethodDef {
    let methods = match num {
        TypeNum::Void => {
            methods!(PyAny { "getfield" => void_getfield, "setfield" => void_setfield })
        }
        TypeNum::Bool | TypeNum::Datetime => {
            methods!(PyAny {} class { "__class_getitem__" => generic_alias })
        }
        TypeNum::Timedelta | TypeNum::CDouble => {
            methods!(PyAny {} class { "__class_getitem__" => concrete_class_getitem })
        }
        TypeNum::CFloat | TypeNum::CLongDouble => {
            methods!(PyAny { "__complex__" => complex } class { "__class_getitem__" => concrete_class_getitem })
        }
        num if num.is_float() => methods!(PyAny {
            "as_integer_ratio" => as_integer_ratio,
            "is_integer" => float_is_integer,
        } class { "__class_getitem__" => concrete_class_getitem }),
        num if num.is_integer() => {
            methods!(PyAny { "bit_count" => bit_count } class { "__class_getitem__" => concrete_class_getitem })
        }
        _ => return std::ptr::null_mut(),
    };
    document(methods, docs::SCALAR)
}

pub fn void_getset() -> *mut ffi::PyGetSetDef {
    let attributes = getset!(PyAny { "flags" => void_flags; "dtype" => dtype; "base" => void_base; });
    document_attributes(attributes, docs::VOID)
}

pub fn void_mapping() -> *mut ffi::PyMappingMethods {
    crate::support::leak_table([ffi::PyMappingMethods {
        mp_length: Some(slot!(len PyAny, void_len)),
        mp_subscript: Some(slot!(subscript PyAny, void_subscript)),
        mp_ass_subscript: Some(slot!(assign PyAny, void_assign)),
    }])
}

pub fn void_sequence() -> *mut ffi::PySequenceMethods {
    // SAFETY: null slots are valid.
    let empty: ffi::PySequenceMethods = unsafe { std::mem::zeroed() };
    crate::support::leak_table([ffi::PySequenceMethods {
        sq_length: Some(slot!(len PyAny, void_len)),
        sq_item: Some(slot!(item PyAny, void_item)),
        sq_ass_item: Some(void_assign_slot),
        ..empty
    }])
}

/// `tp_hash`, or `None` to inherit.
pub fn hash_slot(num: TypeNum) -> Option<ffi::hashfunc> {
    match num {
        TypeNum::String | TypeNum::Unicode => None,
        _ => Some(slot!(hash PyAny, super::hash::hash)),
    }
}

/// `tp_repr`, or `None` to inherit.
pub fn repr_slot(num: TypeNum) -> Option<ffi::reprfunc> {
    (num != TypeNum::Object).then(|| slot!(unary PyAny, super::text::repr) as ffi::reprfunc)
}

/// `tp_str`, or `None` to inherit.
pub fn str_slot(num: TypeNum) -> Option<ffi::reprfunc> {
    (num != TypeNum::Object).then(|| slot!(unary PyAny, super::text::str) as ffi::reprfunc)
}

/// Which operands an operation on a scalar and something else continues with
/// (`find_binary_operation_path`).
pub enum Path<'py> {
    /// With this instead of the other operand, using a ufunc.
    Other(Obj<'py>),
    /// With this Python object instead of the scalar, using Python's operator.
    Scalar(Obj<'py>),
    NotImplemented,
}

pub fn operation_path<'py>(slf: &Obj<'py>, other: &Obj<'py>) -> PyResult<Path<'py>> {
    let py = slf.py();
    if super::is_scalar(other)
        || other.is_exact_instance_of::<PyInt>()
        || other.is_exact_instance_of::<pyo3::types::PyFloat>()
        || other.is_exact_instance_of::<PyComplex>()
        || other.is_instance_of::<PyBool>()
        || other.is_instance_of::<PyArray>()
    {
        return Ok(Path::Other(other.clone()));
    }
    if let Ok(Some(_)) = crate::support::attr::special(other, intern!(py, "__array_ufunc__")) {
        return Ok(Path::Other(other.clone()));
    }
    let (array, was_scalar) = array::ctors::from_any(
        other,
        &array::ctors::Wanted::ANYTHING,
        0,
        0,
        array::ctors::Requirements::NONE,
    )?;
    if !was_scalar || !array.dtype().num().is_object() {
        return Ok(Path::Other(array.into_any()));
    }
    // An unknown object: let it see a Python scalar.
    let item = slf.call_method0(intern!(py, "item"))?;
    if item.get_type().is(slf.get_type()) {
        // Avoids an infinite recursion.
        return Ok(Path::NotImplemented);
    }
    Ok(Path::Scalar(item))
}

pub fn richcompare<'py>(slf: &Obj<'py>, other: &Obj<'py>, op: CompareOp) -> PyResult<Obj<'py>> {
    let py = slf.py();
    if other.is_none() {
        match op {
            CompareOp::Eq => return Ok(PyBool::new(py, false).to_owned().into_any()),
            CompareOp::Ne => return Ok(PyBool::new(py, true).to_owned().into_any()),
            _ => {}
        }
    }
    let not_implemented = || Ok(py.NotImplemented().into_bound(py));
    if should_defer(slf, other, false) {
        return not_implemented();
    }
    match operation_path(slf, other)? {
        Path::Other(other) => from_scalar(slf, None)?.as_any().rich_compare(other, op),
        Path::Scalar(value) => value.rich_compare(other, op),
        Path::NotImplemented => not_implemented(),
    }
}

/// `scalar[()]` and `scalar[...]`
pub fn subscript<'py>(slf: &Obj<'py>, key: &Obj<'py>) -> PyResult<Obj<'py>> {
    mapping::subscript(&from_scalar(slf, None)?, key)
        .map_err(|_| PyIndexError::new_err("invalid index to scalar variable."))
}

/// Methods that are those of a 0-d array (`gentype_generic_method`).
fn forward<'py>(
    slf: &Obj<'py>,
    args: &Args<'_, 'py>,
    name: &Bound<'py, PyString>,
) -> PyResult<Obj<'py>> {
    let array = from_scalar(slf, None)?;
    let method = ARRAY_TYPE.bind(slf.py()).getattr(name)?;
    match array::methods::forward(&array, args, &method)?.cast_into::<PyArray>() {
        Ok(result) => unwrap_0d(result),
        Err(err) => Ok(err.into_inner()),
    }
}

macro_rules! forwarded {
    ($($name:ident)* ; positional: $($positional:ident)*) => {
        $(pub fn $name<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
            forward(slf, args, intern!(slf.py(), stringify!($name)))
        })*
        $(pub fn $positional<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
            args.no_keywords(concat!("generic.", stringify!($positional)))?;
            forward(slf, args, intern!(slf.py(), stringify!($positional)))
        })*
    };
}

forwarded! {
    tobytes tofile astype getfield copy resize take put repeat choose sort argsort searchsorted argmax argmin
    reshape squeeze view max min mean trace diagonal clip std var sum cumsum prod cumprod all any compress flatten
    ravel round;
    positional: tolist fill transpose swapaxes conj conjugate nonzero
}

pub fn item<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    if args.is_empty() {
        let num = typenum_of(slf).expect("a method of scalars");
        // Extended precision has no Python type and stays as it is.
        let exact = !matches!(num, TypeNum::LongDouble | TypeNum::CLongDouble);
        match number_of(slf, num) {
            Some(Number::UInt(value)) if num == TypeNum::Bool => {
                return Ok(PyBool::new(py, value != 0).to_owned().into_any());
            }
            Some(Number::UInt(value)) => return Ok(value.into_pyobject(py)?.into_any()),
            Some(Number::Int(value)) => return Ok(value.into_pyobject(py)?.into_any()),
            Some(Number::Float(value)) if exact => return Ok(value.into_pyobject(py)?.into_any()),
            Some(Number::Complex(re, im)) if exact => {
                return Ok(PyComplex::from_doubles(py, re, im).into_any());
            }
            _ => {}
        }
    }
    args.no_keywords("generic.item")?;
    forward(slf, args, intern!(py, "item"))
}

pub fn byteswap<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([], [inplace]) = args.parse_c("byteswap", [], ["inplace"])?;
    if bool_arg(inplace, false)? {
        return Err(PyValueError::new_err("cannot byteswap a scalar in-place"));
    }
    let array = new_copy(&from_scalar(slf, None)?, Order::Keep)?;
    // SAFETY: a new array with one element.
    unsafe {
        swap_in_place(&array.raw())?;
        from_memory(array.data(), array.descr(), Some(array.as_any()))
    }
}

pub fn setfield<'py>(_slf: &Obj<'py>, _args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    Err(PyTypeError::new_err(
        "Can't set fields in a non-void array scalar.",
    ))
}

pub fn get_array<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.no_keywords("generic.__array__")?;
    args.between("__array__", 0, 1)?;
    let descr = args
        .positional
        .first()
        .map(|dtype| from_object(dtype, false))
        .transpose()?;
    Ok(from_scalar(slf, descr.as_ref().map(|descr| descr.dtype()))?.into_any())
}

pub fn array_wrap<'py>(_slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.no_keywords("generic.__array_wrap__")?;
    args.between("__array_wrap__", 1, 3)?;
    let Ok(array) = args.positional[0].cast::<PyArray>() else {
        return Err(PyTypeError::new_err(format!(
            "__array_wrap__() argument 1 must be numpy.ndarray, not {}",
            type_name_of(&args.positional[0])
        )));
    };
    match optional_bool_arg(args.positional.get(2), true)? {
        true => unwrap_0d(array.clone()),
        false => Ok(array.clone().into_any()),
    }
}

pub fn sizeof<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none("generic.__sizeof__")?;
    // SAFETY: a live object; only `bytes_` has items after the object.
    let own = unsafe {
        let ty = ffi::Py_TYPE(slf.as_ptr());
        let items = if (*ty).tp_itemsize == 0 {
            0
        } else {
            ffi::Py_SIZE(slf.as_ptr())
        };
        ((*ty).tp_basicsize + items * (*ty).tp_itemsize) as usize
    };
    Ok((own + descr_of(slf)?.dtype().itemsize())
        .into_pyobject(slf.py())?
        .into_any())
}

fn is_void(slf: &Obj<'_>) -> bool {
    typenum_of(slf) == Some(TypeNum::Void)
}

/// `copy.copy(scalar)`: only `void` scalars can change.
pub fn shallow_copy<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none("generic.__copy__")?;
    if is_void(slf) {
        forward(slf, args, intern!(slf.py(), "__copy__"))
    } else {
        Ok(slf.clone())
    }
}

pub fn deepcopy<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.no_keywords("generic.__deepcopy__")?;
    if is_void(slf) || args.positional.len() != 1 {
        return forward(slf, args, intern!(slf.py(), "__deepcopy__"));
    }
    Ok(slf.clone())
}

/// Pickles a scalar as its dtype and bytes.
pub fn reduce<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    args.no_keywords("generic.__reduce__")?;
    let scalar = imported!(py, "._core._multiarray_umath", "scalar")?;
    let descr = descr_of(slf)?;
    let dtype = descr.dtype();
    let value = if dtype.flags().contains(ItemFlags::LIST_PICKLE) {
        from_scalar(slf, None)?.into_any()
    } else {
        // SAFETY: the value of the scalar has this size.
        let bytes = unsafe {
            match dtype.itemsize() {
                0 => &[],
                n => std::slice::from_raw_parts(data_of(slf)?, n),
            }
        };
        PyBytes::new(py, bytes).into_any()
    };
    Ok((scalar, (descr, value)).into_pyobject(py)?.into_any())
}

pub fn setstate<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.no_keywords("generic.__setstate__")?;
    Ok(slf.py().None().into_bound(slf.py()))
}

pub fn dumps<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.no_keywords("generic.dumps")?;
    args.exactly::<0>("")?;
    imported!(slf.py(), "._core._methods", "_dumps")?.call1((slf, 2))
}

pub fn dump<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.no_keywords("generic.dump")?;
    let [file] = args.exactly("dump")?;
    imported!(slf.py(), "._core._methods", "_dump")?.call1((slf, file, 2))?;
    Ok(slf.py().None().into_bound(slf.py()))
}

pub fn setflags<'py>(slf: &Obj<'py>, _args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    Ok(slf.py().None().into_bound(slf.py()))
}

pub fn array_namespace<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    array::methods::namespace(slf.py(), args)
}

pub fn to_device<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    array::methods::check_to_device(args)?;
    Ok(slf.clone())
}

pub fn ndim<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(PyInt::new(slf.py(), 0).into_any())
}

pub fn size<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(PyInt::new(slf.py(), 1).into_any())
}

pub fn denominator<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(PyInt::new(slf.py(), 1).into_any())
}

pub fn flags<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    array::flags::for_scalar(slf.py())
}

pub fn empty_tuple<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(PyTuple::empty(slf.py()).into_any())
}

pub fn itself<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(slf.clone())
}

pub fn data<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    // SAFETY: returns a new reference or fails.
    unsafe { Bound::from_owned_ptr_or_err(slf.py(), ffi::PyMemoryView_FromObject(slf.as_ptr())) }
}

pub fn itemsize<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(descr_of(slf)?
        .dtype()
        .itemsize()
        .into_pyobject(slf.py())?
        .into_any())
}

pub fn base<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(slf.py().None().into_bound(slf.py()))
}

pub fn dtype<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(descr_of(slf)?.into_any())
}

/// The type of the parts of a complex scalar.
pub fn part_type(num: TypeNum) -> Option<TypeNum> {
    match num {
        TypeNum::CFloat => Some(TypeNum::Float),
        TypeNum::CDouble => Some(TypeNum::Double),
        TypeNum::CLongDouble => Some(TypeNum::LongDouble),
        _ => None,
    }
}

pub fn real<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    match typenum_of(slf).and_then(part_type) {
        // SAFETY: the real part comes first.
        Some(part) => unsafe {
            from_memory(data_of(slf)?, &PyDescr::builtin(slf.py(), part), None)
        },
        None => Ok(slf.clone()),
    }
}

pub fn imag<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    if let Some(part) = typenum_of(slf).and_then(part_type) {
        // SAFETY: the imaginary part follows the real one.
        return unsafe {
            from_memory(
                data_of(slf)?.add(part.itemsize()),
                &PyDescr::builtin(slf.py(), part),
                None,
            )
        };
    }
    let descr = descr_of(slf)?;
    let zero = Allocated::zeros(&[], descr.dtype().clone(), Order::C).or_raise()?;
    // SAFETY: the array has one element.
    unsafe { from_memory(zero.raw().data, &descr, None) }
}

pub fn flat<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    crate::iter::flatiter::new(&from_scalar(slf, None)?)
}

pub fn device<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(intern!(slf.py(), "cpu").clone().into_any())
}

pub fn priority<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(crate::support::binop::SCALAR_PRIORITY
        .into_pyobject(slf.py())?
        .into_any())
}

/// `round(scalar, ndigits)`: without `ndigits` the result is an `int`.
pub fn dunder_round<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([], [ndigits]) = args.parse_c("__round__", [], ["ndigits"])?;
    let ndigits = ndigits.filter(|ndigits| !ndigits.is_none());
    let rounded = forward(
        slf,
        &Args::from_slice(py, ndigits.map_or(&[], std::slice::from_ref)),
        intern!(py, "round"),
    )?;
    if ndigits.is_some() {
        Ok(rounded)
    } else {
        py.get_type::<PyInt>().call1((rounded,))
    }
}

pub fn integer_is_integer<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none("integer.is_integer")?;
    Ok(PyBool::new(slf.py(), true).to_owned().into_any())
}

pub fn bit_count<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let name = type_name_of(slf);
    args.none(&format!(
        "{}.bit_count",
        name.rsplit('.').next().unwrap_or(&name)
    ))?;
    let count = match typenum_of(slf).and_then(|num| number_of(slf, num)) {
        // The sign does not count.
        Some(Number::Int(value)) => value.unsigned_abs().count_ones(),
        Some(Number::UInt(value)) => value.count_ones(),
        _ => unreachable!("a method of integers"),
    };
    Ok(count.into_pyobject(slf.py())?.into_any())
}

fn float_value(slf: &Obj<'_>) -> f64 {
    match typenum_of(slf).and_then(|num| number_of(slf, num)) {
        Some(Number::Float(value)) => value,
        _ => unreachable!("a method of floating point numbers"),
    }
}

pub fn float_is_integer<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none("is_integer")?;
    let value = float_value(slf);
    Ok(
        PyBool::new(slf.py(), value.is_finite() && value.floor() == value)
            .to_owned()
            .into_any(),
    )
}

pub fn as_integer_ratio<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    args.none("as_integer_ratio")?;
    let value = float_value(slf);
    if value.is_nan() {
        return Err(PyValueError::new_err("cannot convert NaN to integer ratio"));
    }
    if value.is_infinite() {
        return Err(PyOverflowError::new_err(
            "cannot convert Infinity to integer ratio",
        ));
    }
    // The mantissa as an odd integer and the exponent that belongs to it.
    let (mut mantissa, mut exponent) = rustynumpy::math::real::frexp(value);
    while mantissa != mantissa.floor() {
        mantissa *= 2.0;
        exponent -= 1;
    }
    let shifted = |n: i64| {
        n.into_pyobject(py)?
            .call_method1("__lshift__", (exponent.unsigned_abs(),))
    };
    let mantissa = mantissa as i64;
    let ratio = if exponent > 0 {
        (shifted(mantissa)?, 1i64.into_pyobject(py)?.into_any())
    } else {
        (mantissa.into_pyobject(py)?.into_any(), shifted(1)?)
    };
    Ok(ratio.into_pyobject(py)?.into_any())
}

pub fn complex<'py>(slf: &Obj<'py>, _args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    match typenum_of(slf).and_then(|num| number_of(slf, num)) {
        Some(Number::Complex(re, im)) => Ok(PyComplex::from_doubles(slf.py(), re, im).into_any()),
        _ => unreachable!("a method of complex numbers"),
    }
}

fn alias<'py>(cls: &Bound<'py, PyType>, item: &Obj<'py>) -> PyResult<Obj<'py>> {
    // SAFETY: returns a new reference or fails.
    unsafe {
        Bound::from_owned_ptr_or_err(cls.py(), ffi::Py_GenericAlias(cls.as_ptr(), item.as_ptr()))
    }
}

/// `np.bool[...]` and `np.datetime64[...]`
pub fn generic_alias<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    alias(cls, args.one("__class_getitem__")?)
}

/// `np.floating[...]` and other abstract types.
pub fn abstract_class_getitem<'py>(
    cls: &Bound<'py, PyType>,
    args: &Args<'_, 'py>,
) -> PyResult<Obj<'py>> {
    let item = args.one("number.__class_getitem__")?;
    let given = item.cast::<PyTuple>().map_or(1, |items| items.len());
    let expected = if cls.is_subclass(&COMPLEX_FLOATING.bind(cls.py()))? {
        2
    } else {
        1
    };
    if given == 0 || given > expected {
        return Err(PyTypeError::new_err(format!(
            "Too {} arguments for {}",
            if given == 0 { "few" } else { "many" },
            py_type_name(cls)
        )));
    }
    alias(cls, item)
}

/// `np.float64[...]` and other types that say all there is to say.
pub fn concrete_class_getitem<'py>(
    cls: &Bound<'py, PyType>,
    args: &Args<'_, 'py>,
) -> PyResult<Obj<'py>> {
    args.one("__class_getitem__")?;
    Err(PyTypeError::new_err(format!(
        "There are no type variables left in {}",
        py_type_name(cls)
    )))
}

// -- void ---------------------------------------------------------------------

fn void_parts<'a>(slf: &'a Obj<'_>) -> &'a VoidScalarObject {
    // SAFETY: only used by the methods of `void`.
    unsafe { &*slf.as_ptr().cast() }
}

pub fn void_flags<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    array::flags::create(slf.py(), None, ArrayFlags(void_parts(slf).flags as _))
}

pub fn void_base<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    // SAFETY: null or an object the scalar owns.
    let base = unsafe { Bound::from_borrowed_ptr_or_opt(slf.py(), void_parts(slf).base) };
    Ok(base.unwrap_or_else(|| slf.py().None().into_bound(slf.py())))
}

/// The number of fields.
pub fn void_len(slf: &Obj<'_>) -> PyResult<usize> {
    Ok(descr_of(slf)?
        .dtype()
        .fields()
        .map_or(0, |fields| fields.len()))
}

/// The name of a field given by its number.
fn field_name<'py>(slf: &Obj<'py>, index: isize) -> PyResult<Obj<'py>> {
    let descr = descr_of(slf)?;
    if !descr.dtype().has_fields() {
        return Err(PyIndexError::new_err(
            "can't index void scalar without fields",
        ));
    }
    let names = descr
        .getattr(intern!(slf.py(), "names"))?
        .cast_into::<PyTuple>()?;
    let len = names.len() as isize;
    let position = if index < 0 { index + len } else { index };
    if !(0..len).contains(&position) {
        return Err(PyIndexError::new_err(format!("invalid index ({position})")));
    }
    names.get_item(position as usize)
}

pub fn void_item<'py>(slf: &Obj<'py>, index: isize) -> PyResult<Obj<'py>> {
    void_subscript(slf, &field_name(slf, index)?)
}

pub fn void_subscript<'py>(slf: &Obj<'py>, key: &Obj<'py>) -> PyResult<Obj<'py>> {
    if descr_of(slf)?.dtype().has_fields()
        && let Ok(index) = crate::support::convert::int_arg(key)
    {
        return void_item(slf, index);
    }
    let array = from_scalar(slf, None)?;
    if key.is(slf.py().Ellipsis()) {
        return Ok(array.into_any());
    }
    match mapping::subscript(&array, key)?.cast_into::<PyArray>() {
        Ok(result) => unwrap_0d(result),
        Err(err) => Ok(err.into_inner()),
    }
}

/// `sq_ass_item`, which numbers the field with an integer object.
unsafe extern "C" fn void_assign_slot(
    slf: *mut ffi::PyObject,
    index: ffi::Py_ssize_t,
    value: *mut ffi::PyObject,
) -> std::ffi::c_int {
    // SAFETY: called by the interpreter with live objects.
    unsafe {
        let key = ffi::PyLong_FromSsize_t(index);
        if key.is_null() {
            return -1;
        }
        let assign: ffi::objobjargproc = slot!(assign PyAny, void_assign);
        let result = assign(slf, key, value);
        ffi::Py_DECREF(key);
        result
    }
}

fn void_assign_item<'py>(slf: &Obj<'py>, index: isize, value: Option<&Obj<'py>>) -> PyResult<()> {
    void_assign(slf, &field_name(slf, index)?, value)
}

pub fn void_assign<'py>(slf: &Obj<'py>, key: &Obj<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    if !descr_of(slf)?.dtype().has_fields() {
        return Err(PyIndexError::new_err(
            "can't index void scalar without fields",
        ));
    }
    let Some(value) = value else {
        return Err(PyValueError::new_err("cannot delete scalar field"));
    };
    if key.is_instance_of::<PyString>() {
        let field = from_scalar(slf, None)?.get_item(key)?;
        return field.set_item(PyTuple::empty(slf.py()), value);
    }
    let Ok(index) = crate::support::convert::int_arg(key) else {
        return Err(PyIndexError::new_err("invalid index"));
    };
    void_assign_item(slf, index, Some(value))
}

pub fn void_getfield<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    forward(slf, args, intern!(slf.py(), "getfield"))
}

pub fn void_setfield<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let Some((value, rest)) = args.positional.split_first() else {
        return Err(PyIndexError::new_err("tuple index out of range"));
    };
    let getfield = from_scalar(slf, None)?.getattr(intern!(py, "getfield"))?;
    let rest = PyTuple::new(py, &rest[..rest.len().min(2)])?;
    let field = getfield.call(rest, args.keyword_dict()?.as_ref())?;
    field.set_item(PyTuple::empty(py), value)?;
    Ok(py.None().into_bound(py))
}

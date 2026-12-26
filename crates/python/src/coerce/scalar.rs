//! Which dtype a Python object asks for on its own (`discover_dtype_from_pyobject` in
//! `_core/src/multiarray/array_coercion.c`, and the slots `is_known_scalar_type` and
//! `discover_descr_from_pyobject` in `dtypemeta.c`, `abstractdtypes.c`, `stringdtype/dtype.c` and
//! `datetime.c`).

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{
    PyBytes, PyComplex, PyDate, PyDateTime, PyDelta, PyFloat, PyInt, PyString, PyType,
};
use rustynumpy_core::args::Casting;
use rustynumpy_core::dtype::{DType, DTypeClass, DateTimeMeta, DateTimeUnit, TypeNum};

use crate::array::NDARRAY;
use crate::dtype;
use crate::runtime::Object;
use crate::runtime::objects::type_name;
use crate::scalars::types as scalars;

/// The class for exactly this Python type, `Some(None)` for lists, tuples and arrays, and `None`
/// for types that are not registered (`npy_discover_dtype_from_pytype`).
#[inline]
fn class_of_type(ty: &Bound<'_, PyType>) -> Option<Option<DTypeClass>> {
    let raw = ty.as_type_ptr();
    let class = {
        if raw == &raw mut ffi::PyFloat_Type {
            DTypeClass::PyFloat
        } else if raw == &raw mut ffi::PyLong_Type {
            DTypeClass::PyInt
        } else if raw == NDARRAY.as_ptr()
            || raw == &raw mut ffi::PyList_Type
            || raw == &raw mut ffi::PyTuple_Type
        {
            return Some(None);
        } else if raw == &raw mut ffi::PyBool_Type {
            TypeNum::Bool.into()
        } else if raw == &raw mut ffi::PyUnicode_Type {
            TypeNum::Unicode.into()
        } else if raw == &raw mut ffi::PyBytes_Type {
            TypeNum::String.into()
        } else if raw == &raw mut ffi::PyComplex_Type {
            DTypeClass::PyComplex
        } else {
            return registered(ty).map(Some);
        }
    };
    Some(Some(class))
}

/// The class of a type of NumPy's scalars, or of a dtype that was added.
fn registered(ty: &Bound<'_, PyType>) -> Option<DTypeClass> {
    if let Some(num) = scalars::number_of(ty) {
        return Some(num.into());
    }
    dtype::user::class_of_scalar_type(ty).map(DTypeClass::User)
}

fn is_subtype(ty: &Bound<'_, PyType>, of: *mut ffi::PyTypeObject) -> bool {
    // SAFETY: both are types; types that were never made have no subclasses.
    !of.is_null() && unsafe { ffi::PyType_IsSubtype(ty.as_type_ptr(), of) != 0 }
}

/// `python_builtins_are_known_scalar_types`
fn is_python_scalar(ty: &Bound<'_, PyType>) -> bool {
    let raw = ty.as_type_ptr();
    raw == &raw mut ffi::PyFloat_Type
        || raw == &raw mut ffi::PyLong_Type
        || raw == &raw mut ffi::PyBool_Type
        || raw == &raw mut ffi::PyComplex_Type
        || raw == &raw mut ffi::PyUnicode_Type
        || raw == &raw mut ffi::PyBytes_Type
}

/// Does the class convert objects of this type itself, without going through the dtype that the
/// type stands for?
fn is_known(class: DTypeClass, ty: &Bound<'_, PyType>) -> bool {
    let num = match class {
        DTypeClass::User(class) => {
            return dtype::user::is_known_scalar_type(class, ty)
                .unwrap_or_else(|| is_python_scalar(ty));
        }
        // Integers and floats of Python are among the types that every class knows.
        DTypeClass::Concrete(num) => num,
        _ => return is_python_scalar(ty),
    };
    if is_python_scalar(ty) || scalars::number_of(ty) == Some(num) {
        return true;
    }
    if num.is_signed() {
        // Raises an error for NaN and unsigned numbers that are too large.
        return is_subtype(ty, scalars::GENERIC.as_ptr());
    }
    match num {
        // Finds the unit of any string.
        TypeNum::DateTime => {
            is_subtype(ty, &raw mut ffi::PyBytes_Type)
                || is_subtype(ty, &raw mut ffi::PyUnicode_Type)
        }
        // Dates are not cast to shorter strings, but `str(object)` is cut.
        TypeNum::String | TypeNum::Unicode => is_subtype(ty, scalars::DATETIME64.as_ptr()),
        TypeNum::VString => scalars::number_of(ty)
            .is_some_and(|num| !matches!(num, TypeNum::Object | TypeNum::String | TypeNum::Void)),
        _ => false,
    }
}

/// The class for an object that is a scalar; `None` for all others, which can be sequences or
/// arrays. `fixed` is the class that was asked for. Without `subclasses`, instances of classes
/// derived from Python's numbers and strings are not recognised.
#[inline]
pub fn class_of(
    object: &Object<'_>,
    fixed: Option<DTypeClass>,
    subclasses: bool,
) -> PyResult<Option<DTypeClass>> {
    let ty = object.get_type();
    if let Some(fixed) = fixed
        && is_known(fixed, &ty)
    {
        return Ok(Some(fixed));
    }
    match class_of_type(&ty) {
        Some(class) => Ok(class),
        None => class_of_instance(object, &ty, subclasses),
    }
}

fn class_of_instance(
    object: &Object<'_>,
    ty: &Bound<'_, PyType>,
    subclasses: bool,
) -> PyResult<Option<DTypeClass>> {
    if is_subtype(ty, scalars::GENERIC.as_ptr()) {
        return crate::scalars::dtype_of(object).map(|dtype| Some(dtype.class()));
    }
    if !subclasses {
        return Ok(None);
    }
    Ok(if object.is_instance_of::<PyBytes>() {
        // As in NumPy, which mistakes the number of `int8` for that of `bytes`.
        Some(TypeNum::Byte.into())
    } else if object.is_instance_of::<PyString>() {
        Some(TypeNum::Unicode.into())
    } else if object.is_instance_of::<PyFloat>() {
        Some(TypeNum::Double.into())
    } else if object.is_instance_of::<PyComplex>() {
        Some(TypeNum::CDouble.into())
    } else if object.is_instance_of::<PyInt>() {
        Some(int_dtype(object).class())
    } else {
        None
    })
}

/// The smallest of `int64`, `longlong`, `ulonglong` and `object` that holds an `int`
/// (`discover_descriptor_from_pylong`).
pub fn int_dtype(object: &Object<'_>) -> DType {
    let py = object.py();
    // SAFETY: an instance of `int`. The errors only tell that it is out of range.
    unsafe {
        let value = ffi::PyLong_AsLongLong(object.as_ptr());
        if value != -1 || PyErr::take(py).is_none() {
            return match isize::try_from(value) {
                Ok(_) => DType::I64,
                Err(_) => DType::builtin(TypeNum::LongLong),
            };
        }
        let value = ffi::PyLong_AsUnsignedLongLong(object.as_ptr());
        if value != u64::MAX || PyErr::take(py).is_none() {
            return DType::builtin(TypeNum::ULongLong);
        }
    }
    DType::builtin(TypeNum::Object)
}

/// The dtype of the class that can hold the object (`discover_descr_from_pyobject`).
pub fn dtype_of(object: &Object<'_>, class: DTypeClass) -> PyResult<DType> {
    let num = match class {
        DTypeClass::PyInt => return Ok(int_dtype(object)),
        DTypeClass::PyFloat => return Ok(DType::F64),
        DTypeClass::PyComplex => return Ok(DType::C128),
        DTypeClass::User(user) => {
            return match dtype::user::discover(user, object) {
                Some(found) => found,
                None => Ok(class.default_dtype()),
            };
        }
        DTypeClass::Concrete(num) => num,
    };
    match num {
        TypeNum::String | TypeNum::Unicode => string_dtype(object, num),
        TypeNum::Void => {
            if scalars::VOID.is_instance(object) {
                return crate::scalars::dtype_of(object);
            }
            let Ok(bytes) = object.cast::<PyBytes>() else {
                return Err(PyTypeError::new_err(format!(
                    "A bytes-like object is required, not '{}'",
                    type_name(object)
                )));
            };
            match bytes.as_bytes().len() {
                n if n > i32::MAX as usize => {
                    Err(PyTypeError::new_err("byte-like to large to store inside array."))
                }
                n => Ok(DType::void(n)),
            }
        }
        TypeNum::DateTime | TypeNum::TimeDelta => {
            let scalar =
                scalars::DATETIME64.is_instance(object) || scalars::TIMEDELTA64.is_instance(object);
            let meta = match (scalar, num) {
                (true, _) => crate::scalars::dtype_of(object)?.datetime_meta(),
                (false, TypeNum::DateTime) => datetime_meta(object)?,
                _ if object.is_instance_of::<PyDelta>() => MICROSECONDS,
                _ => DateTimeMeta::GENERIC,
            };
            Ok(match num {
                TypeNum::DateTime => DType::datetime(meta),
                _ => DType::timedelta(meta),
            })
        }
        TypeNum::VString => {
            dtype::stringdtype::text_of(object, true)?;
            Ok(class.default_dtype())
        }
        _ => Ok(class.default_dtype()),
    }
}

/// `string_discover_descr_from_pyobject`
fn string_dtype(object: &Object<'_>, num: TypeNum) -> PyResult<DType> {
    let (length, printed) = if let Ok(bytes) = object.cast::<PyBytes>() {
        (bytes.as_bytes().len(), false)
    } else if let Ok(text) = object.cast::<PyString>() {
        (text.len()?, false)
    } else {
        (object.str()?.len()?, true)
    };
    let most = i32::MAX as usize / if num == TypeNum::Unicode { 4 } else { 1 };
    if length > most {
        return Err(PyTypeError::new_err(match printed {
            true => format!("string of length {length} is too large to store inside array."),
            false => "string too large to store inside array.".to_owned(),
        }));
    }
    Ok(if num == TypeNum::Unicode { DType::str_(length) } else { DType::bytes(length) })
}

const MICROSECONDS: DateTimeMeta = DateTimeMeta::new(DateTimeUnit::Us, 1);

/// The unit of a string or a date of Python (`find_object_datetime64_meta`).
fn datetime_meta(object: &Object<'_>) -> PyResult<DateTimeMeta> {
    let text = object.is_instance_of::<PyBytes>() || object.is_instance_of::<PyString>();
    if text {
        let found = dtype::datetime::datetime_from_object(object, None, Casting::Unsafe);
        return match found {
            Ok((_, meta)) => Ok(meta),
            Err(error) if error.is_instance_of::<PyValueError>(object.py()) => {
                Ok(DateTimeMeta::GENERIC)
            }
            Err(error) => Err(error),
        };
    }
    Ok(if object.is_instance_of::<PyDateTime>() {
        MICROSECONDS
    } else if object.is_instance_of::<PyDate>() {
        DateTimeMeta::new(DateTimeUnit::D, 1)
    } else {
        DateTimeMeta::GENERIC
    })
}

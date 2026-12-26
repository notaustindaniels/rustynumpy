//! Constructors of the scalar types (`scalartypes.c.src`, `@name@_arrtype_new`).

use super::api::{from_memory, unwrap_0d};
use super::types::bool_singleton;
use super::{DatetimeScalarObject, VoidScalarObject, builtin_type, new_scalar, value_ptr};
use crate::array::ctors::{Wanted, from_any};
use crate::array::pickle::pickles_as_list;
use crate::datetime::convert as time;
use crate::descr::construct::optional_descr;
use crate::prelude::*;
use crate::support::convert::wrong_argument;
use crate::support::deprecated;
use pyo3::exceptions::*;
use pyo3::types::{PyComplex, PyFloat, PyInt};
use rustynumpy_core::Casting;
use rustynumpy_core::datetime::error::TimeKind;
use rustynumpy_core::dtype::{DatetimeMeta, DatetimeUnit};
use std::ptr::null_mut;

/// `tp_new` for a concrete scalar type.
pub fn slot_for(num: TypeNum) -> ffi::newfunc {
    macro_rules! number {
        ($($name:ident)*) => {
            match num {
                TypeNum::Bool => slot!(new boolean),
                TypeNum::Object => slot!(new object),
                TypeNum::Datetime => slot!(new datetime64),
                TypeNum::Timedelta => slot!(new timedelta64),
                TypeNum::Void => slot!(new void),
                $(TypeNum::$name => {
                    fn create<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
                        scalar_of(TypeNum::$name, cls, args)
                    }
                    slot!(new create)
                })*
                TypeNum::VString => unreachable!("StringDType elements are Python strings"),
                TypeNum::User(_) => unreachable!("only the builtin types are created here"),
            }
        };
    }
    number! {
        Byte UByte Short UShort Int UInt Long ULong LongLong ULongLong Half Float Double LongDouble
        CFloat CDouble CLongDouble String Unicode
    }
}

/// The value of an object as a new array of at least 0 dimensions.
fn converted<'py>(obj: &Obj<'py>, dtype: &DType) -> PyResult<Arr<'py>> {
    Ok(from_any(
        obj,
        &Wanted::from(dtype),
        0,
        0,
        ArrayFlags::FORCECAST.into(),
    )?
    .0)
}

/// Lets the Python type that a scalar type extends do the conversion. `None` if
/// NumPy should try instead.
fn from_superclass<'py>(
    num: TypeNum,
    cls: &Bound<'py, PyType>,
    args: &Args<'_, 'py>,
) -> PyResult<Option<Obj<'py>>> {
    if num == TypeNum::Double
        && let ([value], []) = (args.positional, args.values)
        && let Ok(value) = value.cast_exact::<PyFloat>()
        && cls.as_type_ptr() == builtin_type(num).as_ptr()
    {
        return Ok(Some(new_scalar(cls.py(), value.value())));
    }
    let superclass = match num {
        TypeNum::Double => &raw mut ffi::PyFloat_Type,
        TypeNum::String => &raw mut ffi::PyBytes_Type,
        TypeNum::Unicode => &raw mut ffi::PyUnicode_Type,
        _ => return Ok(None),
    };
    let positional = args.positional_tuple()?;
    let keywords = args.keyword_dict()?;
    // SAFETY: `cls` is a subclass, and the arguments have the right types.
    let result = unsafe {
        let new = (*superclass).tp_new.expect("Python's types have tp_new");
        let keywords = keywords.as_ref().map_or(null_mut(), |dict| dict.as_ptr());
        Bound::from_owned_ptr_or_err(
            cls.py(),
            new(cls.as_type_ptr(), positional.as_ptr(), keywords),
        )
    };
    match result {
        Ok(scalar) => Ok(Some(scalar)),
        // NumPy may know what to do with the argument, for instance with lists.
        Err(_) if args.positional.len() == 1 && args.values.is_empty() => Ok(None),
        Err(err) => Err(err),
    }
}

fn scalar_of<'py>(
    num: TypeNum,
    cls: &Bound<'py, PyType>,
    args: &Args<'_, 'py>,
) -> PyResult<Obj<'py>> {
    let py = cls.py();
    if let Some(scalar) = from_superclass(num, cls, args)? {
        return Ok(scalar);
    }
    let complex;
    // Only these two were given a constructor for the parts.
    let value = if matches!(num, TypeNum::CFloat | TypeNum::CDouble) {
        let ([], [real, imag]) = args.parse_c("", [], ["", ""])?;
        match (real, imag) {
            (Some(real), Some(imag)) => {
                // SAFETY: a valid object.
                let is_number = |obj: &Obj<'py>| unsafe { ffi::PyNumber_Check(obj.as_ptr()) != 0 };
                let is_real = |obj: &Obj<'py>| is_number(obj) && !obj.is_instance_of::<PyComplex>();
                if !is_real(real) || !is_real(imag) {
                    return Err(PyTypeError::new_err(format!(
                        "Could not convert arguments into a complex scalar. '{}' given.",
                        args.positional_tuple()?.repr()?
                    )));
                }
                complex = py.get_type::<PyComplex>().call1((real, imag))?;
                Some(&complex)
            }
            (real, _) => real,
        }
    } else {
        let ([], [value]) = args.parse_c("", [], [""])?;
        value
    };
    let dtype = DType::builtin(num);
    let Some(value) = value else {
        let zero = Allocated::zeros(&[], dtype.clone(), Order::C).or_raise()?;
        // SAFETY: the array has one element.
        return unsafe { from_memory(zero.raw().data, &PyDescr::builtin(py, num), None) };
    };
    let array = converted(value, &dtype)?;
    if array.ndim() > 0 {
        return Ok(array.into_any());
    }
    let scalar = unwrap_0d(array)?;
    if scalar.get_type().is(cls) {
        Ok(scalar)
    } else {
        in_class(num, scalar, cls)
    }
}

/// Copies a scalar into an instance of a subclass.
fn in_class<'py>(num: TypeNum, scalar: Obj<'py>, cls: &Bound<'py, PyType>) -> PyResult<Obj<'py>> {
    let py = cls.py();
    if num == TypeNum::Unicode {
        let args = PyTuple::new(py, [scalar])?;
        return Ok(
            from_superclass(num, cls, &Args::from_slice(py, args.as_slice()))?
                .expect("str() of a string"),
        );
    }
    // SAFETY: both objects have the layout of the scalar type `num`.
    unsafe {
        let (items, size) = match num {
            TypeNum::String => (
                ffi::PyBytes_Size(scalar.as_ptr()),
                ffi::PyBytes_Size(scalar.as_ptr()) as usize,
            ),
            _ => (0, num.itemsize()),
        };
        let class = cls.as_type_ptr();
        let new = ((*class).tp_alloc.expect("types have tp_alloc"))(class, items);
        let new = Bound::from_owned_ptr_or_err(py, new)?;
        let (from, to) = (
            value_ptr(scalar.as_ptr(), num),
            value_ptr(new.as_ptr(), num),
        );
        std::ptr::copy_nonoverlapping(from, to, size);
        Ok(new)
    }
}

fn boolean<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = cls.py();
    let ([], [value]) = args.parse_c("bool_", [], [""])?;
    let Some(value) = value else {
        return Ok(bool_singleton(py, false));
    };
    if let Ok(value) = value.cast::<PyBool>() {
        return Ok(bool_singleton(py, value.is_true()));
    }
    unwrap_0d(converted(value, &DType::boolean())?)
}

/// There are no `object_` scalars: this returns the object itself.
fn object<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([], [value]) = args.parse_c("object_", [], [""])?;
    let none = cls.py().None().into_bound(cls.py());
    unwrap_0d(converted(
        value.unwrap_or(&none),
        &DType::builtin(TypeNum::Object),
    )?)
}

fn datetime64<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    time_scalar(TimeKind::Datetime, cls.py(), args)
}

fn timedelta64<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    time_scalar(TimeKind::Timedelta, cls.py(), args)
}

/// Creates a `datetime64` or `timedelta64`; the constructors never create
/// instances of subclasses.
fn time_scalar<'py>(kind: TimeKind, py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([], [value, meta]) = args.parse_c("", [], ["", ""])?;
    let meta = meta.map(time::meta_from_object).transpose()?;
    let (meta, value) = match value {
        Some(value) => time::from_object(value, kind, meta, Casting::SameKind)?,
        None => {
            let meta = meta.unwrap_or(DatetimeMeta::GENERIC);
            if meta.unit == DatetimeUnit::Generic {
                deprecated(
                    py,
                    "The 'generic' unit for NumPy timedelta is deprecated, and will raise an error in the future. \
                     Please use a specific unit instead.",
                )?;
            }
            (
                meta,
                if kind == TimeKind::Datetime {
                    i64::MIN
                } else {
                    0
                },
            )
        }
    };
    let num = if kind == TimeKind::Datetime {
        TypeNum::Datetime
    } else {
        TypeNum::Timedelta
    };
    // SAFETY: a new object with the layout of this type.
    unsafe {
        let class = super::type_for(num);
        let new = ((*class).tp_alloc.expect("types have tp_alloc"))(class, 0);
        let new = Bound::from_owned_ptr_or_err(py, new)?;
        let scalar = new.as_ptr().cast::<DatetimeScalarObject>();
        (*scalar).obval = value;
        (*scalar).obmeta = meta;
        Ok(new)
    }
}

/// `np.void(length)` or `np.void(value, dtype=None)`
fn void<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (value, dtype) = args.parse_c_with("void", [""], ["dtype"], |[value], [dtype]| {
        Ok((value?, optional_descr(dtype)?))
    })?;
    let dtype = match dtype {
        None if is_integer(value) => return zeroed_void(cls, value),
        // The value determines the size.
        None => DType::builtin(TypeNum::Void),
        Some(descr) if descr.dtype().num() != TypeNum::Void || descr.dtype().has_subarray() => {
            return Err(PyTypeError::new_err(format!(
                "void: descr must be a `void` dtype that is not a subarray dtype (structured or unstructured). Got \
                 '{:.100}'.",
                descr.repr()?.to_string()
            )));
        }
        Some(descr) => descr.dtype().clone(),
    };
    unwrap_0d(converted(value, &dtype)?)
}

fn is_integer(obj: &Obj<'_>) -> bool {
    if let Ok(array) = obj.cast::<PyArray>() {
        return array.ndim() == 0 && array.dtype().num().is_integer();
    }
    obj.is_instance_of::<PyInt>()
        || super::typenum_of(obj).is_some_and(|num| num.is_integer() || num == TypeNum::Timedelta)
}

fn zeroed_void<'py>(cls: &Bound<'py, PyType>, length: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = cls.py();
    let length = py.get_type::<PyInt>().call1((length,))?;
    let length = match length.extract::<u64>() {
        Ok(length) if length <= i32::MAX as u64 => length.max(1) as usize,
        _ => {
            return Err(PyOverflowError::new_err(format!(
                "size must be non-negative and not greater than {}",
                i32::MAX
            )));
        }
    };
    // SAFETY: all fields are set before anyone sees the object, which owns its
    // memory.
    unsafe {
        let class = cls.as_type_ptr();
        let new = ((*class).tp_alloc.expect("types have tp_alloc"))(class, 0);
        let new = Bound::from_owned_ptr_or_err(py, new)?;
        let scalar = new.as_ptr().cast::<VoidScalarObject>();
        (*scalar).ob_base.ob_size = length as isize;
        (*scalar).flags = (ArrayFlags::BEHAVED | ArrayFlags::OWNDATA).0 as _;
        (*scalar).descr = PyDescr::from_dtype(py, &DType::void(length)).into_ptr();
        (*scalar).obval = libc::calloc(length, 1).cast();
        if (*scalar).obval.is_null() {
            return Err(PyMemoryError::new_err(()));
        }
        Ok(new)
    }
}

/// `multiarray.scalar(dtype, obj)`, which recreates pickled scalars
/// (`array_scalar`).
pub fn scalar<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (descr, value) = args.parse_c_with("scalar", ["dtype"], ["obj"], |[descr], [value]| {
        let descr = descr?;
        let descr = descr
            .cast::<PyDescr>()
            .map_err(|_| wrong_argument("scalar", 1, full_name!(".dtype"), descr))?;
        Ok((descr, value))
    })?;
    let dtype = descr.dtype();
    if pickles_as_list(dtype) {
        if dtype.num() == TypeNum::Object {
            return Err(PyTypeError::new_err(
                "Cannot unpickle a scalar with object dtype.",
            ));
        }
        if dtype.num() == TypeNum::VString {
            return Err(PyTypeError::new_err("Cannot unpickle a StringDType scalar"));
        }
        // Structured scalars are pickled as arrays.
        let array = value
            .and_then(|value| value.cast::<PyArray>().ok())
            .filter(|array| array.is_base_class());
        let Some(array) = array else {
            return Err(PyRuntimeError::new_err(
                "Unpickling NPY_LIST_PICKLE (structured void) scalar requires an array.  The pickle file may be \
                 corrupted?",
            ));
        };
        if array.size() == 0 || !array.dtype().equiv(dtype) {
            return Err(PyRuntimeError::new_err(
                "Pickled array is not compatible with requested scalar dtype.  The pickle file may be corrupted?",
            ));
        }
        // SAFETY: the array has a first element, and the dtypes are equivalent.
        return unsafe { from_memory(array.data(), descr, Some(array.as_any())) };
    }
    let Some(value) = value else {
        // NumPy makes room for one byte, and even changes the dtype that it was given.
        let dtype = match (dtype.num(), dtype.fields()) {
            (_, Some(fields)) if dtype.itemsize() == 0 => {
                DType::from_layout(fields.to_vec(), 1, dtype.alignment(), dtype.flags())
                    .or_raise()?
            }
            _ if !dtype.is_unsized() => dtype.clone(),
            (TypeNum::Unicode, _) => dtype.with_itemsize(4),
            _ => dtype.with_itemsize(1),
        };
        // Nobody looks at the dtype of this memory.
        let zeros = Allocated::zeros(&[], DType::void(dtype.itemsize()), Order::C).or_raise()?;
        // SAFETY: there are enough zeros for an element, which has no references.
        return unsafe { from_memory(zeros.raw().data, &PyDescr::from_dtype(py, &dtype), None) };
    };
    // Python 2 pickles have strings.
    let encoded;
    let value = if let Ok(text) = value.cast::<PyString>() {
        encoded = text.call_method1("encode", ("latin1",)).map_err(|_| {
            PyValueError::new_err(
                "Failed to encode Numpy scalar data string to latin1,\npickle.load(a, encoding='latin1') is assumed if \
                 unpickling.",
            )
        })?;
        &encoded
    } else {
        value
    };
    let bytes = value
        .cast::<PyBytes>()
        .map_err(|_| PyTypeError::new_err("initializing object must be a bytes object"))?
        .as_bytes();
    if bytes.len() < dtype.itemsize() {
        return Err(PyValueError::new_err("initialization string is too small"));
    }
    // SAFETY: there are enough bytes, and they hold no references.
    unsafe { from_memory(bytes.as_ptr(), descr, None) }
}

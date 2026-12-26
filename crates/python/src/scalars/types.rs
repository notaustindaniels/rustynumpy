//! The types of NumPy's scalars (`_core/src/multiarray/scalartypes.c.src`): `numpy.generic`, the
//! abstract types below it, and one type for each builtin dtype.
//!
//! They have their names and places in the hierarchy, but no instances yet: calling them raises
//! `NotImplementedError`.

use std::ffi::CStr;

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyComplex, PyFloat, PyString, PyType};
use rustynumpy_core::dtype::TypeNum;

use crate::module::placeholder;
use crate::runtime::{StaticType, TypeBuilder, slot};

/// A type below `bases` for which the module name is part of `name`.
fn build<'py>(
    py: Python<'py>,
    name: &'static CStr,
    bases: &[Bound<'py, PyType>],
    subclassable: bool,
) -> PyResult<Bound<'py, PyType>> {
    let short = name.to_string_lossy().replace("numpy.", "numpy._core._multiarray_umath.");
    let mark = PyString::new(py, &short).into_any();
    let mut builder = TypeBuilder::new(name)
        .slots(&[slot::tp_new(placeholder::new_placeholder)])
        .attribute(placeholder::MARK, mark);
    if subclassable {
        builder = builder.subclassable();
    }
    for base in bases {
        builder = builder.base(base);
    }
    builder.build(py)
}

macro_rules! scalar_types {
    ($($(#[$doc:meta])* $name:ident = $full:literal, $subclassable:literal, [$($base:expr),*];)*) => {$(
        $(#[$doc])*
        #[doc = concat!("`", $full, "`")]
        pub static $name: StaticType = StaticType::new(|py| {
            type Get<'py> = fn(Python<'py>) -> PyResult<Bound<'py, PyType>>;
            const NAME: &CStr = match CStr::from_bytes_with_nul(concat!($full, "\0").as_bytes()) {
                Ok(name) => name,
                Err(_) => panic!("a name without zeros"),
            };
            let bases: &[Get<'_>] = &[$($base),*];
            let bases = bases.iter().map(|get| get(py)).collect::<PyResult<Vec<_>>>()?;
            build(py, NAME, &bases, $subclassable)
        });
    )*};
}

scalar_types! {
    GENERIC = "numpy.generic", true, [];
    NUMBER = "numpy.number", true, [|py| GENERIC.get(py)];
    INTEGER = "numpy.integer", true, [|py| NUMBER.get(py)];
    INEXACT = "numpy.inexact", true, [|py| NUMBER.get(py)];
    SIGNEDINTEGER = "numpy.signedinteger", true, [|py| INTEGER.get(py)];
    UNSIGNEDINTEGER = "numpy.unsignedinteger", true, [|py| INTEGER.get(py)];
    FLOATING = "numpy.floating", true, [|py| INEXACT.get(py)];
    COMPLEXFLOATING = "numpy.complexfloating", true, [|py| INEXACT.get(py)];
    FLEXIBLE = "numpy.flexible", false, [|py| GENERIC.get(py)];
    CHARACTER = "numpy.character", true, [|py| FLEXIBLE.get(py)];

    BOOL = "numpy.bool", true, [|py| GENERIC.get(py)];
    INT8 = "numpy.int8", true, [|py| SIGNEDINTEGER.get(py)];
    UINT8 = "numpy.uint8", true, [|py| UNSIGNEDINTEGER.get(py)];
    INT16 = "numpy.int16", true, [|py| SIGNEDINTEGER.get(py)];
    UINT16 = "numpy.uint16", true, [|py| UNSIGNEDINTEGER.get(py)];
    INT32 = "numpy.int32", true, [|py| SIGNEDINTEGER.get(py)];
    UINT32 = "numpy.uint32", true, [|py| UNSIGNEDINTEGER.get(py)];
    INT64 = "numpy.int64", true, [|py| SIGNEDINTEGER.get(py)];
    UINT64 = "numpy.uint64", true, [|py| UNSIGNEDINTEGER.get(py)];
    LONGLONG = "numpy.longlong", true, [|py| SIGNEDINTEGER.get(py)];
    ULONGLONG = "numpy.ulonglong", true, [|py| UNSIGNEDINTEGER.get(py)];
    FLOAT16 = "numpy.float16", true, [|py| FLOATING.get(py)];
    FLOAT32 = "numpy.float32", true, [|py| FLOATING.get(py)];
    FLOAT64 = "numpy.float64", true, [|py| FLOATING.get(py), |py| Ok(py.get_type::<PyFloat>())];
    LONGDOUBLE = "numpy.longdouble", true, [|py| FLOATING.get(py)];
    COMPLEX64 = "numpy.complex64", true, [|py| COMPLEXFLOATING.get(py)];
    COMPLEX128 = "numpy.complex128", true, [
        |py| COMPLEXFLOATING.get(py),
        |py| Ok(py.get_type::<PyComplex>())
    ];
    CLONGDOUBLE = "numpy.clongdouble", true, [|py| COMPLEXFLOATING.get(py)];
    OBJECT = "numpy.object_", true, [|py| GENERIC.get(py)];
    BYTES = "numpy.bytes_", true, [|py| Ok(py.get_type::<PyBytes>()), |py| CHARACTER.get(py)];
    STR = "numpy.str_", true, [|py| Ok(py.get_type::<PyString>()), |py| CHARACTER.get(py)];
    VOID = "numpy.void", true, [|py| FLEXIBLE.get(py)];
    DATETIME64 = "numpy.datetime64", true, [|py| GENERIC.get(py)];
    TIMEDELTA64 = "numpy.timedelta64", true, [|py| SIGNEDINTEGER.get(py)];
}

/// The types that have dtypes of their own, with the number of that dtype.
pub const CONCRETE: [(TypeNum, &StaticType); 24] = [
    (TypeNum::Bool, &BOOL),
    (TypeNum::Byte, &INT8),
    (TypeNum::UByte, &UINT8),
    (TypeNum::Short, &INT16),
    (TypeNum::UShort, &UINT16),
    (TypeNum::Int, &INT32),
    (TypeNum::UInt, &UINT32),
    (TypeNum::Long, &INT64),
    (TypeNum::ULong, &UINT64),
    (TypeNum::LongLong, &LONGLONG),
    (TypeNum::ULongLong, &ULONGLONG),
    (TypeNum::Float, &FLOAT32),
    (TypeNum::Double, &FLOAT64),
    (TypeNum::LongDouble, &LONGDOUBLE),
    (TypeNum::CFloat, &COMPLEX64),
    (TypeNum::CDouble, &COMPLEX128),
    (TypeNum::CLongDouble, &CLONGDOUBLE),
    (TypeNum::Object, &OBJECT),
    (TypeNum::String, &BYTES),
    (TypeNum::Unicode, &STR),
    (TypeNum::Void, &VOID),
    (TypeNum::DateTime, &DATETIME64),
    (TypeNum::TimeDelta, &TIMEDELTA64),
    (TypeNum::Half, &FLOAT16),
];

/// The type of the elements of a builtin dtype. Elements of a `StringDType` are plain strings, and
/// user-defined dtypes know their type themselves.
pub fn of_number<'py>(py: Python<'py>, num: TypeNum) -> PyResult<Option<Bound<'py, PyType>>> {
    if num == TypeNum::VString {
        return Ok(Some(py.get_type::<PyString>()));
    }
    match CONCRETE.iter().find(|(own, _)| *own == num) {
        Some((_, ty)) => ty.get(py).map(Some),
        None => Ok(None),
    }
}

/// The builtin dtype whose elements have exactly this type.
pub fn number_of(ty: &Bound<'_, PyType>) -> Option<TypeNum> {
    let ty = ty.as_type_ptr();
    CONCRETE.iter().find(|(_, own)| own.as_ptr() == ty).map(|(num, _)| *num)
}

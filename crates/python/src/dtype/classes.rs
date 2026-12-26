//! `numpy._DTypeMeta` and the classes of dtypes (`_core/src/multiarray/dtypemeta.c`,
//! `abstractdtypes.c`).

use std::ffi::CStr;

use pyo3::exceptions::{PyModuleNotFoundError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyFloat, PyInt, PyString, PyType};
use rustynumpy_core::dtype::{ClassPattern, DType, DTypeClass, TypeNum};

use super::{DTYPE, Descriptor, builtin, fresh, stringdtype, user};
use crate::parse_tuple;
use crate::runtime::args::{int_from_index, with};
use crate::runtime::{Object, Property, Slot, StaticType, TypeBuilder, imports, slot};
use crate::scalars::types as scalars;

/// `numpy._DTypeMeta`, the type of `numpy.dtype` and of all classes in `numpy.dtypes`.
pub static DTYPE_META: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy._DTypeMeta")
        .doc(c"Preliminary NumPy API: The Type of NumPy DTypes (metaclass)")
        .base(&py.get_type::<PyType>())
        .slots(&[
            slot::tp_new(|_, _, _| {
                Err(PyTypeError::new_err("Preliminary-API: Cannot subclass DType."))
            }),
            slot::tp_init(|_, _, _| {
                Err(PyTypeError::new_err("Preliminary-API: Cannot __init__ DType class."))
            }),
        ])
        .properties(&[
            Property::read_only(c"type", |slf| {
                let py = slf.py();
                let ty = match family(slf) {
                    Family::Is(class) => scalar_type(py, class)?.map(Bound::into_any),
                    _ => None,
                };
                Ok(ty.unwrap_or_else(|| py.None().into_bound(py)))
            })
            .doc(c"scalar type corresponding to the DType."),
            Property::read_only(c"_abstract", |slf| {
                truth(slf, !matches!(family(slf), Family::Is(_)))
            }),
            Property::read_only(c"_legacy", |slf| {
                truth(slf, class_of(slf).is_some_and(|c| c.is_legacy() && !c.is_weak()))
            }),
            Property::read_only(c"_parametric", |slf| {
                truth(slf, class_of(slf).is_some_and(DTypeClass::is_parametric))
            }),
            Property::read_only(c"_is_numeric", |slf| {
                truth(
                    slf,
                    match class_of(slf) {
                        Some(DTypeClass::User(class)) => class.get().is_numeric(),
                        class => class
                            .and_then(DTypeClass::type_num)
                            .is_some_and(|n| n.is_bool() || n.is_number()),
                    },
                )
            }),
        ])
        .build(py)
});

fn truth<'py>(slf: &Object<'py>, value: bool) -> PyResult<Object<'py>> {
    Ok(pyo3::types::PyBool::new(slf.py(), value).to_owned().into_any())
}

/// What a type below `numpy.dtype` stands for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Family {
    Is(DTypeClass),
    /// `numpy.dtype` and the abstract classes.
    Abstract(ClassPattern),
}

macro_rules! classes {
    ($($(#[$doc:meta])* $name:ident = $full:literal, $base:expr, $slots:expr;)*) => {$(
        $(#[$doc])*
        #[doc = concat!("`numpy.dtypes.", $full, "`")]
        pub static $name: StaticType = StaticType::new(|py| {
            const NAME: &CStr =
                match CStr::from_bytes_with_nul(concat!("numpy.dtypes.", $full, "\0").as_bytes()) {
                    Ok(name) => name,
                    Err(_) => panic!("a name without zeros"),
                };
            let slots: &[Slot] = $slots;
            TypeBuilder::new(NAME)
                .base(&$base.get(py)?)
                .instances_of::<Descriptor>()
                .slots(slots)
                .build(py)
        });
    )*};
}

/// `tp_new` of the classes whose dtypes have no parameters, or can only be made by `numpy.dtype`
/// (`legacy_dtype_default_new`).
pub(crate) const PLAIN: &[Slot] = &[slot::tp_new(|cls, args, kwargs| {
    let py = cls.py();
    let Some(class) = class_of(cls.as_any()) else { return Err(cannot_make(cls)) };
    if class.is_parametric() {
        return Err(PyTypeError::new_err(format!(
            "Preliminary-API: Flexible/Parametric legacy DType '{cls}' can only be instantiated \
             using `np.dtype(...)`"
        )));
    }
    let given = args.len()? != 0 || kwargs.is_some_and(|k| k.len().is_ok_and(|n| n != 0));
    if given {
        return Err(PyTypeError::new_err(
            "currently only the no-argument instantiation is supported; use `np.dtype` instead.",
        ));
    }
    match class.type_num() {
        Some(num) => builtin(py, num),
        None => super::object(py, &class.default_dtype()),
    }
})];

/// `BytesDType(size)` and `StrDType(size)` (`string_unicode_new`)
const SIZED: &[Slot] = &[slot::tp_new(|cls, args, kwargs| {
    parse_tuple!(args, kwargs, c"O&", [c""], size: with(int_from_index));
    let num = class_of(cls.as_any()).and_then(DTypeClass::type_num);
    let (Some(num), Some(size)) = (num, size) else { return Err(cannot_make(cls)) };
    if size < 0 {
        return Err(PyValueError::new_err(format!(
            "Strings cannot have a negative size but a size of {size} was given"
        )));
    }
    let unit = if num == TypeNum::Unicode { 4 } else { 1 };
    let size = size as usize;
    if size > i32::MAX as usize / unit {
        return Err(PyTypeError::new_err("Strings too large to store inside array."));
    }
    fresh(cls.py(), if unit == 4 { DType::str_(size) } else { DType::bytes(size) })
})];

fn cannot_make(cls: &Bound<'_, PyType>) -> PyErr {
    PyTypeError::new_err(format!("cannot create '{cls}' instances"))
}

classes! {
    INTEGER_ABSTRACT = "_IntegerAbstractDType", DTYPE, &[];
    FLOAT_ABSTRACT = "_FloatAbstractDType", DTYPE, &[];
    COMPLEX_ABSTRACT = "_ComplexAbstractDType", DTYPE, &[];
    /// Python's `int` as an operand:
    PY_LONG = "_PyLongDType", INTEGER_ABSTRACT, &[];
    /// Python's `float` as an operand:
    PY_FLOAT = "_PyFloatDType", FLOAT_ABSTRACT, &[];
    /// Python's `complex` as an operand:
    PY_COMPLEX = "_PyComplexDType", COMPLEX_ABSTRACT, &[];

    BOOL = "BoolDType", DTYPE, PLAIN;
    INT8 = "Int8DType", INTEGER_ABSTRACT, PLAIN;
    UINT8 = "UInt8DType", INTEGER_ABSTRACT, PLAIN;
    INT16 = "Int16DType", INTEGER_ABSTRACT, PLAIN;
    UINT16 = "UInt16DType", INTEGER_ABSTRACT, PLAIN;
    INT32 = "Int32DType", INTEGER_ABSTRACT, PLAIN;
    UINT32 = "UInt32DType", INTEGER_ABSTRACT, PLAIN;
    INT64 = "Int64DType", INTEGER_ABSTRACT, PLAIN;
    UINT64 = "UInt64DType", INTEGER_ABSTRACT, PLAIN;
    LONGLONG = "LongLongDType", INTEGER_ABSTRACT, PLAIN;
    ULONGLONG = "ULongLongDType", INTEGER_ABSTRACT, PLAIN;
    FLOAT32 = "Float32DType", FLOAT_ABSTRACT, PLAIN;
    FLOAT64 = "Float64DType", FLOAT_ABSTRACT, PLAIN;
    LONGDOUBLE = "LongDoubleDType", FLOAT_ABSTRACT, PLAIN;
    COMPLEX64 = "Complex64DType", COMPLEX_ABSTRACT, PLAIN;
    COMPLEX128 = "Complex128DType", COMPLEX_ABSTRACT, PLAIN;
    CLONGDOUBLE = "CLongDoubleDType", COMPLEX_ABSTRACT, PLAIN;
    OBJECT = "ObjectDType", DTYPE, PLAIN;
    BYTES = "BytesDType", DTYPE, SIZED;
    STR = "StrDType", DTYPE, SIZED;
    VOID = "VoidDType", DTYPE, PLAIN;
    DATETIME64 = "DateTime64DType", DTYPE, PLAIN;
    TIMEDELTA64 = "TimeDelta64DType", DTYPE, PLAIN;
    FLOAT16 = "Float16DType", FLOAT_ABSTRACT, PLAIN;
}

/// The builtin classes by type number, and the C name under which `numpy.dtypes` knows some of them
/// as well.
const BUILTIN: [(TypeNum, &StaticType, Option<&str>); 24] = [
    (TypeNum::Bool, &BOOL, None),
    (TypeNum::Byte, &INT8, Some("ByteDType")),
    (TypeNum::UByte, &UINT8, Some("UByteDType")),
    (TypeNum::Short, &INT16, Some("ShortDType")),
    (TypeNum::UShort, &UINT16, Some("UShortDType")),
    (TypeNum::Int, &INT32, Some("IntDType")),
    (TypeNum::UInt, &UINT32, Some("UIntDType")),
    (TypeNum::Long, &INT64, Some("LongDType")),
    (TypeNum::ULong, &UINT64, Some("ULongDType")),
    (TypeNum::LongLong, &LONGLONG, None),
    (TypeNum::ULongLong, &ULONGLONG, None),
    (TypeNum::Half, &FLOAT16, None),
    (TypeNum::Float, &FLOAT32, None),
    (TypeNum::Double, &FLOAT64, None),
    (TypeNum::LongDouble, &LONGDOUBLE, None),
    (TypeNum::CFloat, &COMPLEX64, None),
    (TypeNum::CDouble, &COMPLEX128, None),
    (TypeNum::CLongDouble, &CLONGDOUBLE, None),
    (TypeNum::Object, &OBJECT, None),
    (TypeNum::String, &BYTES, None),
    (TypeNum::Unicode, &STR, None),
    (TypeNum::Void, &VOID, None),
    (TypeNum::DateTime, &DATETIME64, None),
    (TypeNum::TimeDelta, &TIMEDELTA64, None),
];

const WEAK: [(DTypeClass, &StaticType); 3] = [
    (DTypeClass::PyInt, &PY_LONG),
    (DTypeClass::PyFloat, &PY_FLOAT),
    (DTypeClass::PyComplex, &PY_COMPLEX),
];

const ABSTRACT: [(ClassPattern, &StaticType); 3] = [
    (ClassPattern::AnyInteger, &INTEGER_ABSTRACT),
    (ClassPattern::AnyFloat, &FLOAT_ABSTRACT),
    (ClassPattern::AnyComplex, &COMPLEX_ABSTRACT),
];

/// The Python class of dtypes: `type(dtype)`.
pub fn class_object(py: Python<'_>, class: DTypeClass) -> PyResult<Bound<'_, PyType>> {
    let ty = match class {
        DTypeClass::Concrete(TypeNum::VString) => &stringdtype::STRING_DTYPE,
        DTypeClass::Concrete(num) => match BUILTIN.iter().find(|(own, ..)| *own == num) {
            Some((_, ty, _)) => ty,
            None => &DTYPE,
        },
        DTypeClass::User(class) => return user::class_object(py, class),
        _ => match WEAK.iter().find(|(own, _)| *own == class) {
            Some((_, ty)) => ty,
            None => &DTYPE,
        },
    };
    ty.get(py)
}

/// What an object is among the classes of dtypes; `None` if it is not one.
pub fn family_of(object: &Object<'_>) -> Option<Family> {
    let ty = object.cast::<PyType>().ok()?;
    let raw = ty.as_type_ptr();
    let is = |other: &StaticType| other.as_ptr() == raw;
    if let Some((num, ..)) = BUILTIN.iter().find(|(_, ty, _)| is(ty)) {
        return Some(Family::Is((*num).into()));
    }
    if is(&stringdtype::STRING_DTYPE) {
        return Some(Family::Is(TypeNum::VString.into()));
    }
    if let Some((class, _)) = WEAK.iter().find(|(_, ty)| is(ty)) {
        return Some(Family::Is(*class));
    }
    if is(&DTYPE) {
        return Some(Family::Abstract(ClassPattern::Any));
    }
    if let Some((pattern, _)) = ABSTRACT.iter().find(|(_, ty)| is(ty)) {
        return Some(Family::Abstract(*pattern));
    }
    user::class_of(ty).map(|class| Family::Is(DTypeClass::User(class)))
}

/// [`family_of`] for the first argument of the metaclass's properties.
fn family(slf: &Object<'_>) -> Family {
    family_of(slf).unwrap_or(Family::Abstract(ClassPattern::Any))
}

/// The DType class that an object is: `None` for abstract classes and everything else.
pub fn class_of(object: &Object<'_>) -> Option<DTypeClass> {
    match family_of(object)? {
        Family::Is(class) => Some(class),
        Family::Abstract(_) => None,
    }
}

/// `DType.type`: the type of the elements.
pub fn scalar_type(py: Python<'_>, class: DTypeClass) -> PyResult<Option<Bound<'_, PyType>>> {
    match class {
        DTypeClass::Concrete(TypeNum::VString) => Ok(Some(py.get_type::<PyString>())),
        DTypeClass::Concrete(num) => scalars::of_number(py, num),
        DTypeClass::User(class) => user::scalar_type(py, class),
        DTypeClass::PyInt => Ok(Some(py.get_type::<PyInt>())),
        DTypeClass::PyFloat => Ok(Some(py.get_type::<PyFloat>())),
        DTypeClass::PyComplex => Ok(Some(py.get_type::<PyComplex>())),
    }
}

/// Make all classes and put them into `numpy.dtypes`
/// (`dtypemeta_wrap_legacy_descriptor`, `initialize_abstract_dtypes`).
pub fn install(py: Python<'_>) -> PyResult<()> {
    let helper = match imports::ADD_DTYPE_HELPER.get(py) {
        Ok(helper) => Some(helper),
        // Somebody loaded the compiled module without the Python files of NumPy.
        Err(e) if e.is_instance_of::<PyModuleNotFoundError>(py) => None,
        Err(e) => return Err(e),
    };
    BOOL.get(py)?;
    for (_, ty) in ABSTRACT {
        ty.get(py)?;
    }
    for (_, ty, alias) in BUILTIN {
        let class = ty.get(py)?;
        if let Some(helper) = helper {
            helper.call1((class, alias))?;
        }
    }
    for (_, ty) in WEAK {
        ty.get(py)?;
    }
    let strings = stringdtype::STRING_DTYPE.get(py)?;
    if let Some(helper) = helper {
        helper.call1((strings, py.None()))?;
    }
    Ok(())
}

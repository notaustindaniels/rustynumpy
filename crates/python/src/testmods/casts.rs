//! `get_all_cast_information`, and `create_custom_field_dtype` for dtypes whose elements have a type
//! that is not derived from `numpy.void` (`_core/src/multiarray/_multiarray_tests.c.src`).

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyType};
use rustynumpy_core::cast::{self, CastLevel};
use rustynumpy_core::dtype::{DTypeClass, TypeNum};

use crate::dtype::{self, DTYPE, casting};
use crate::parse_tuple;
use crate::runtime::args::{number, typed};
use crate::runtime::{Method, Object, OrRaise};

use TypeNum::*;

/// The numbers without `float16`, whose casts NumPy adds later than the others.
const NUMBERS: [TypeNum; 17] = [
    Bool,
    Byte,
    UByte,
    Short,
    UShort,
    Int,
    UInt,
    Long,
    ULong,
    LongLong,
    ULongLong,
    Float,
    Double,
    LongDouble,
    CFloat,
    CDouble,
    CLongDouble,
];

/// The classes with casts from `from` that exist without being asked for, in the order in which
/// NumPy adds them. The others are made when they are used first: those with objects and `void`, and
/// those within a class.
fn targets(from: TypeNum) -> Vec<TypeNum> {
    let numbers_then = |rest: &[TypeNum]| {
        NUMBERS.iter().chain(rest).copied().filter(|&to| to != from).collect::<Vec<_>>()
    };
    match from {
        Bool => numbers_then(&[Half, String, Unicode, DateTime, TimeDelta, VString]),
        String | Unicode => numbers_then(&[String, Unicode, Half, TimeDelta, DateTime, VString]),
        DateTime | TimeDelta => {
            let mut all = vec![if from == DateTime { TimeDelta } else { DateTime }];
            all.extend(numbers_then(&[Half, String, Unicode, VString]));
            all
        }
        VString => vec![
            Unicode,
            Bool,
            Byte,
            Short,
            Int,
            Long,
            UByte,
            UShort,
            UInt,
            ULong,
            LongLong,
            ULongLong,
            Half,
            Float,
            Double,
            LongDouble,
            CFloat,
            CDouble,
            CLongDouble,
            DateTime,
            TimeDelta,
            Void,
            String,
        ],
        Void => vec![VString],
        _ => Vec::new(),
    }
}

/// What `get_all_cast_information` says of a cast besides its name.
struct Info {
    /// `NPY_CASTING` of the class of casts: single ones can be safer.
    casting: i32,
    requires_python: bool,
    no_float_errors: bool,
}

fn builtin_info(from: TypeNum, to: TypeNum) -> PyResult<Info> {
    let text = |num: TypeNum| matches!(num, String | Unicode);
    let level = |level: CastLevel| casting::casting_number(level, false);
    // Those of `StringDType` that go to text, the memory of others and truth values.
    let from_strings = from == VString && (text(to) || matches!(to, Bool | Void));
    let casting = match (from, to) {
        (DateTime | TimeDelta, VString) => level(CastLevel::Safe),
        (_, VString) => level(CastLevel::SameKind),
        _ if from_strings => level(CastLevel::SameKind),
        (Bool, TimeDelta) => level(CastLevel::Safe),
        (VString, _) | (DateTime | TimeDelta, _) | (Unicode, String) => level(CastLevel::Unsafe),
        _ if text(to) => level(CastLevel::SameKind),
        _ if text(from) => level(CastLevel::Unsafe),
        _ => {
            let from = DTypeClass::Concrete(from).default_dtype();
            match cast::cast_info_to_class(&from, to.into()).or_raise()? {
                Some(info) => casting::casting_number(info.level, info.same_value),
                None => level(CastLevel::Unsafe),
            }
        }
    };
    let requires_python = match (from, to) {
        (_, VString) => from.is_datetime(),
        (VString, _) => !from_strings,
        (String, DateTime) => false,
        _ => !(from.is_bool() && to.is_number()),
    };
    let no_float_errors = to == VString
        || from_strings
        || (from == VString && (to == LongDouble || to.is_datetime()))
        || (text(to) && !from.is_datetime());
    Ok(Info { casting, requires_python, no_float_errors })
}

fn entry<'py>(
    py: Python<'py>,
    from: DTypeClass,
    to: DTypeClass,
    info: &Info,
) -> PyResult<Object<'py>> {
    let (name, unaligned) = casting::name_of(from, to);
    let entry = PyDict::new(py);
    entry.set_item("from", dtype::class_object(py, from)?)?;
    entry.set_item("to", dtype::class_object(py, to)?)?;
    entry.set_item("legacy", i32::from(name.starts_with("legacy_cast")))?;
    entry.set_item("casting", info.casting)?;
    // The values of the flags in C.
    entry.set_item("requires_pyapi", i32::from(info.requires_python))?;
    entry.set_item("supports_unaligned", if unaligned { 4 } else { 0 })?;
    entry.set_item("no_floatingpoint_errors", if info.no_float_errors { 2 } else { 0 })?;
    entry.set_item("name", name)?;
    Ok(entry.into_any())
}

/// The casts of a user dtype that exist from the beginning: within a class of the old style, and those
/// that a class of the new style adds for other classes. NumPy keeps its cast within the class
/// elsewhere.
fn user_casts(from: DTypeClass) -> PyResult<Vec<(DTypeClass, Info)>> {
    let DTypeClass::User(class) = from else { return Ok(Vec::new()) };
    if class.get().is_legacy() {
        // Classes with a type number can be made in the new way as well.
        if casting::name_of(from, from).0 != "legacy_cast" {
            return Ok(Vec::new());
        }
        let within = Info { casting: 0, requires_python: true, no_float_errors: false };
        return Ok(vec![(from, within)]);
    }
    let own = from.default_dtype();
    let mut all = Vec::new();
    for to in [Double, Bool] {
        if cast::cast_info_to_class(&own, to.into()).or_raise()?.is_some() {
            // Whether a single cast is safer is up to the parameters.
            let casting = casting::casting_number(CastLevel::SameKind, false);
            all.push((to.into(), Info { casting, requires_python: false, no_float_errors: true }));
        }
    }
    Ok(all)
}

/// `get_all_cast_information()`: like in NumPy only for classes directly below `numpy.dtype`.
pub const ALL_CASTS: Method = Method::no_args(c"get_all_cast_information", |slf| {
    let py = slf.py();
    let result = PyList::empty(py);
    for class in DTYPE.get(py)?.call_method0("__subclasses__")?.try_iter()? {
        let Some(from) = dtype::class_of(&class?) else { continue };
        let casts = match from.type_num() {
            Some(num) if num != User => {
                let info = |to: TypeNum| Ok((DTypeClass::from(to), builtin_info(num, to)?));
                targets(num).into_iter().map(info).collect::<PyResult<Vec<_>>>()?
            }
            _ => user_casts(from)?,
        };
        for (to, info) in casts {
            result.append(entry(py, from, to, &info)?)?;
        }
    }
    Ok(result.into_any())
})
.doc(
    c"Return a list with info on all available casts. Some of the info may differ for an actual \
      cast if it uses value-based casting (flexible types).",
);

/// `create_custom_field_dtype(dtype, scalar_type, error)`: `dtype` with elements of another type.
///
/// In NumPy the result also has a type number and a class of its own, as `PyArray_RegisterDataType`
/// is what the function tests. `error` asks for the mistakes that it refuses.
pub const CUSTOM_FIELD_DTYPE: Method =
    Method::varargs(c"create_custom_field_dtype", |slf, args| {
        let py = slf.py();
        let (descr, class) = (DTYPE.get(py)?, py.get_type::<PyType>());
        parse_tuple!(args, c"O!O!i", dtype: typed(&descr), scalar_type: typed(&class),
            error: number(0i32));
        let (Some(object), Some(scalar_type)) = (dtype, scalar_type) else {
            unreachable!("required arguments")
        };
        let Some(blueprint) = dtype::of(&object) else { unreachable!("a dtype") };
        let fits = blueprint.names().is_some_and(|names| names.len() == 1)
            && blueprint.has_object()
            && blueprint.itemsize() == size_of::<usize>();
        if !fits {
            return Err(PyValueError::new_err(
                "Bad dtype passed to test function, must be an object containing void with a \
                 single field.",
            ));
        }
        match error {
            0 => {
                let scalar_type = dtype::convert::void_type(scalar_type.cast::<PyType>()?)?;
                let made = blueprint.clone().with_scalar_type(Some(scalar_type));
                dtype::fresh(py, made)
            }
            1 => Err(PyValueError::new_err(format!(
                "Failed to register dtype for {scalar_type}: Legacy user dtypes using \
                 `NPY_ITEM_IS_POINTER` or `NPY_ITEM_REFCOUNT` are unsupported.  It is possible to \
                 create such a dtype only if it is a structured dtype with names and fields \
                 hardcoded at registration time.\nPlease contact the NumPy developers if this \
                 used to work but now fails."
            ))),
            2 => Err(PyRuntimeError::new_err(format!(
                "During creation/wrapping of legacy DType, the original class was not of \
                 PyArrayDescr_Type (it is replaced in this step). The extension creating a custom \
                 DType for type {scalar_type} must be modified to ensure `Py_TYPE(descr) == \
                 &PyArrayDescr_Type` or that of an existing dtype (with the assumption it is just \
                 copied over and can be replaced)."
            ))),
            _ => Err(PyValueError::new_err("invalid error argument to test function.")),
        }
    });

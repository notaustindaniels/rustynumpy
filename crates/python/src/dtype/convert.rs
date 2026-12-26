//! `numpy.dtype(anything)` (`_core/src/multiarray/descriptor.c`, the type part of `scalarapi.c`).
//!
//! Texts and the layout of structures are read by the core crate. This file takes the Python objects
//! apart, in the order in which NumPy does: that decides which error is reported.

use std::cell::Cell;
use std::ffi::CStr;

use pyo3::exceptions::{
    PyModuleNotFoundError, PyRecursionError, PyRuntimeError, PySystemError, PyTypeError,
    PyUnicodeDecodeError, PyValueError,
};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::type_object::PyTypeInfo;
use pyo3::types::{
    PyBool, PyBytes, PyComplex, PyDict, PyFloat, PyInt, PyList, PyMappingProxy, PyMemoryView,
    PyString, PyTuple, PyType,
};
use rustynumpy_core::dtype::{
    DType, DTypeClass, DateTimeMeta, ScalarType, StructBuilder, Title, TupleArg, TypeArg, TypeNum,
};
use rustynumpy_core::error::Error;
use rustynumpy_core::pyint;
use rustynumpy_core::warnings::Category;

use super::classes::Family;
use super::{DTYPE, attach, attached, classes, fresh, has_attribute, object, of, user};
use crate::array::{self, make};
use crate::coerce::converters;
use crate::parse_tuple;
use crate::runtime::args::{index_or, optional, required, typed};
use crate::runtime::errors::to_python;
use crate::runtime::{Object, OrRaise, hooks, imports, pyint as python_int, text, warnings};
use crate::scalars::types as scalars;

/// The result of a conversion.
pub enum Converted<'py> {
    /// A dtype object that was there before. It keeps its identity.
    Object(Object<'py>),
    New(DType),
}

impl<'py> Converted<'py> {
    /// The core's value.
    pub fn dtype(&self) -> DType {
        match self {
            Converted::Object(object) => match of(object) {
                Some(dtype) => dtype.clone(),
                None => unreachable!("only made for dtype objects"),
            },
            Converted::New(dtype) => dtype.clone(),
        }
    }
    /// The `numpy.dtype`.
    pub fn into_object(self, py: Python<'py>) -> PyResult<Object<'py>> {
        match self {
            Converted::Object(object) => Ok(object),
            Converted::New(dtype) => object(py, &dtype),
        }
    }
}

/// The dtype for anything `numpy.dtype` accepts; `float64` for `None` (`PyArray_DescrConverter`).
pub fn from_object(object: &Object<'_>) -> PyResult<DType> {
    match of(object) {
        Some(dtype) => Ok(dtype.clone()),
        None => Ok(convert(object, false)?.dtype()),
    }
}

/// [`from_object`], but `None` for `None` (`PyArray_DescrConverter2`).
pub fn optional_from_object(object: &Object<'_>) -> PyResult<Option<DType>> {
    if object.is_none() { Ok(None) } else { from_object(object).map(Some) }
}

/// A DType class or anything that converts to a dtype, `None` for `None`: `dtype=` of functions that
/// also take classes (`PyArray_DTypeOrDescrConverterOptional`). Dtypes that lack a size or unit stand
/// for their class.
pub fn optional_type_arg(object: &Object<'_>) -> PyResult<Option<TypeArg>> {
    if object.is_none() { Ok(None) } else { type_arg_from_object(object).map(Some) }
}

/// [`optional_type_arg`] for a required argument (`PyArray_DTypeOrDescrConverterRequired`): `None`
/// stands for `float64`.
pub fn type_arg_from_object(object: &Object<'_>) -> PyResult<TypeArg> {
    if DTYPE.get(object.py())?.is(object) {
        return Err(PyTypeError::new_err("Cannot convert np.dtype into a dtype."));
    }
    match classes::family_of(object) {
        Some(Family::Is(class)) => Ok(TypeArg::Class(class)),
        Some(Family::Abstract(_)) => Err(PyTypeError::new_err(format!(
            "the abstract DType {} cannot be used here",
            text::lossy(&object.str()?)
        ))),
        None => Ok(from_object(object)?.to_type_arg()),
    }
}

/// The dtype for a new array, where a DType class stands for its instances. The core finds the size
/// of the strings if the dtype has none.
pub fn for_new_array(object: &Object<'_>) -> PyResult<DType> {
    match type_arg_from_object(object)? {
        TypeArg::Class(class) => Ok(class.default_dtype()),
        TypeArg::Instance(dtype) => Ok(dtype),
    }
}

/// [`for_new_array`], but `None` for `None`.
pub fn optional_for_new_array(object: &Object<'_>) -> PyResult<Option<DType>> {
    if object.is_none() { Ok(None) } else { for_new_array(object).map(Some) }
}

/// `numpy.dtype(dtype, align=False, copy=False, metadata=None)` (`arraydescr_new`)
pub(super) fn tp_new<'py>(
    cls: &Bound<'py, PyType>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = cls.py();
    if !cls.is(&DTYPE.get(py)?) {
        return Err(PySystemError::new_err(format!(
            "'{cls}' must not inherit np.dtype.__new__(). User DTypes should currently call \
             `PyArrayDescr_Type.tp_new` from their new."
        )));
    }
    // The usual call has nothing to parse.
    if kwargs.is_none()
        && let Ok(args) = args.cast_exact::<PyTuple>()
        && args.len() == 1
    {
        return convert(&args.get_borrowed_item(0)?.to_owned(), false)?.into_object(py);
    }
    let dict_type = py.get_type::<PyDict>();
    parse_tuple!(args, kwargs, c"O|OOO!:dtype", [c"dtype", c"align", c"copy", c"metadata"],
        given: required(), align: optional(), copy: optional(), metadata: typed(&dict_type));
    let make_copy = copy.as_ref().map_or(Ok(false), |copy| copy.is_truthy())?;
    let align = match &align {
        Some(align) => {
            check_align(align, copy.as_ref())?;
            align.is_truthy()?
        }
        None => false,
    };
    let made = convert(&given, align)?;
    let Some(metadata) = metadata else {
        // Only the objects of the builtin dtypes are copied.
        return match made.dtype() {
            dtype if make_copy && super::is_builtin(&dtype) => {
                let made = made.into_object(py)?;
                if super::builtin(py, dtype.num())?.is(&made) { fresh(py, dtype) } else { Ok(made) }
            }
            _ => made.into_object(py),
        };
    };
    let dtype = made.dtype();
    if !dtype.class().is_legacy() {
        return Err(PyTypeError::new_err("cannot attach metadata to new style DType"));
    }
    let metadata = metadata.cast::<PyDict>()?;
    let merged = match dtype.metadata().map(|known| attached(py, known)) {
        Some(known) => {
            let known = known.cast_into::<PyDict>()?.copy()?;
            merge(&known, metadata)?;
            known
        }
        None => metadata.copy()?,
    };
    fresh(py, dtype.with_metadata(Some(attach(merged.as_any()))))
}

/// Warn if `align=` is no boolean: `np.dtype(type, 3)` was meant to be `np.dtype((type, 3))`.
fn check_align(align: &Object<'_>, copy: Option<&Object<'_>>) -> PyResult<()> {
    let is_bool = align.is_instance_of::<PyBool>()
        || hooks::IS_BOOL_SCALAR.get().is_some_and(|is_bool| is_bool(align));
    let is_exactly = |object: &Object<'_>, value: i64| {
        object.is_exact_instance_of::<PyInt>() && object.extract::<i64>().is_ok_and(|n| n == value)
    };
    // Old pickles have the integers 0 and 1.
    if is_bool || (is_exactly(align, 0) && copy.is_some_and(|copy| is_exactly(copy, 1))) {
        return Ok(());
    }
    let message = format!(
        "dtype(): align should be passed as Python or NumPy boolean but got `align={}`. Did you \
         mean to pass a tuple to create a subarray type? (Deprecated NumPy 2.4)",
        text::short_repr(align, 100)?
    );
    warnings::warn(align.py(), Category::VisibleDeprecation, &message)
}

/// Add the entries of `new` whose keys are not in `dict` yet.
fn merge(dict: &Bound<'_, PyDict>, new: &Object<'_>) -> PyResult<()> {
    // SAFETY: valid objects.
    let result = unsafe { ffi::PyDict_Merge(dict.as_ptr(), new.as_ptr(), 0) };
    if result < 0 { Err(PyErr::fetch(dict.py())) } else { Ok(()) }
}

// ---------------------------------------------------------------------------------------------

/// Ends the count of nested calls that [`nested`] started.
struct Leave;
impl Drop for Leave {
    fn drop(&mut self) {
        DEPTH.set(DEPTH.get() - 1);
        // SAFETY: belongs to a successful `Py_EnterRecursiveCall`.
        unsafe { ffi::Py_LeaveRecursiveCall() }
    }
}

/// Run `convert` unless Python's limit for nested calls is reached.
fn nested<'py>(
    py: Python<'py>,
    place: &CStr,
    convert: impl FnOnce() -> PyResult<Converted<'py>>,
) -> PyResult<Converted<'py>> {
    // SAFETY: a valid text.
    if unsafe { ffi::Py_EnterRecursiveCall(place.as_ptr()) } != 0 {
        return Err(PyErr::fetch(py));
    }
    DEPTH.set(DEPTH.get() + 1);
    let _leave = Leave;
    if DEPTH.get() > MAX_DEPTH {
        return Err(PyRecursionError::new_err(format!(
            "maximum recursion depth exceeded{}",
            place.to_string_lossy()
        )));
    }
    convert()
}

/// Descriptions inside of each other. Python's own limit is meant for functions with smaller frames
/// than ours.
const MAX_DEPTH: u32 = 1000;
thread_local! {
    static DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// `numpy.dtype(object, align)` (`_convert_from_any`)
pub fn convert<'py>(object: &Object<'py>, align: bool) -> PyResult<Converted<'py>> {
    let py = object.py();
    if object.is_none() {
        return Ok(Converted::New(DType::F64));
    }
    if of(object).is_some() {
        return Ok(Converted::Object(object.clone()));
    }
    if let Ok(ty) = object.cast::<PyType>() {
        return from_type(ty);
    }
    if object.is_instance_of::<PyBytes>() {
        // SAFETY: a valid object; null stands for UTF-8 and "strict".
        let decoded = unsafe {
            let (encoding, errors) = (std::ptr::null(), std::ptr::null());
            let made = ffi::PyUnicode_FromEncodedObject(object.as_ptr(), encoding, errors);
            Bound::from_owned_ptr_or_err(py, made)
        };
        return match decoded {
            Ok(decoded) => from_text(decoded.cast::<PyString>()?, align),
            Err(e) if e.is_instance_of::<PyUnicodeDecodeError>(py) => {
                Err(PyTypeError::new_err("data type not understood"))
            }
            Err(e) => Err(e),
        };
    }
    if let Ok(name) = object.cast::<PyString>() {
        return from_text(name, align);
    }
    if let Ok(tuple) = object.cast::<PyTuple>() {
        let place = c" while trying to convert the given data type from a tuple object";
        return nested(py, place, || from_tuple(tuple, align));
    }
    if let Ok(list) = object.cast::<PyList>() {
        let place = c" while trying to convert the given data type from a list object";
        return nested(py, place, || from_fields(list, align));
    }
    if object.is_instance_of::<PyDict>() || object.is_instance_of::<PyMappingProxy>() {
        let place = c" while trying to convert the given data type from a dict object";
        return nested(py, place, || from_dict(object, align));
    }
    if array::is_array(object) {
        return Err(PyTypeError::new_err("Cannot construct a dtype from an array"));
    }
    if let Some(dtype) = from_attribute(object)? {
        return Ok(Converted::Object(dtype));
    }
    if let Some(dtype) = from_ctypes(&object.get_type())? {
        return Ok(Converted::Object(dtype));
    }
    let shown = text::lossy(&object.repr()?);
    Err(PyTypeError::new_err(format!("Cannot interpret '{shown}' as a data type")))
}

/// The dtype in the attribute `__numpy_dtype__` or `dtype` of an object or a type
/// (`_try_convert_from_dtype_attr`).
fn from_attribute<'py>(object: &Object<'py>) -> PyResult<Option<Object<'py>>> {
    let mut name = "__numpy_dtype__";
    let mut attribute = object.getattr_opt(pyo3::intern!(object.py(), "__numpy_dtype__"))?;
    if attribute.is_none() {
        name = "dtype";
        attribute = object.getattr_opt(pyo3::intern!(object.py(), "dtype"))?;
    }
    let Some(attribute) = attribute else { return Ok(None) };
    if of(&attribute).is_some() {
        return Ok(Some(attribute));
    }
    // The property of a class says nothing about its instances.
    if object.is_instance_of::<PyType>() && has_attribute(&attribute, c"__get__") {
        return Ok(None);
    }
    Err(PyValueError::new_err(format!(
        "Could not convert {} to a NumPy dtype (via `.{name}` value {}).",
        text::lossy(&object.repr()?),
        text::lossy(&attribute.repr()?)
    )))
}

/// The dtype for a type of `ctypes` (`_try_convert_from_ctypes_type`).
fn from_ctypes<'py>(ty: &Bound<'py, PyType>) -> PyResult<Option<Object<'py>>> {
    let py = ty.py();
    let is_ctypes = match imports::NPY_CTYPES_CHECK.get(py) {
        Ok(check) => check.call1((ty,)).and_then(|answer| answer.is_truthy())?,
        // The compiled module was loaded alone.
        Err(e) if e.is_instance_of::<PyModuleNotFoundError>(py) => false,
        Err(e) => return Err(e),
    };
    if !is_ctypes {
        return Ok(None);
    }
    let made = imports::DTYPE_FROM_CTYPES_TYPE.get(py)?.call1((ty,))?;
    if of(&made).is_none() {
        return Err(PySystemError::new_err("dtype_from_ctypes_type did not return a dtype"));
    }
    Ok(Some(made))
}

// --- types ------------------------------------------------------------------------------------

/// `issubclass(ty, base)` without asking `__subclasscheck__`.
fn is_subtype(ty: &Bound<'_, PyType>, base: &Bound<'_, PyType>) -> bool {
    // SAFETY: both are types.
    unsafe { ffi::PyType_IsSubtype(ty.as_type_ptr(), base.as_type_ptr()) != 0 }
}

/// `_convert_from_type`
fn from_type<'py>(ty: &Bound<'py, PyType>) -> PyResult<Converted<'py>> {
    let py = ty.py();
    let python_types = [
        (PyFloat::type_object_raw(py), TypeNum::Double),
        (PyInt::type_object_raw(py), TypeNum::Long),
        (PyBool::type_object_raw(py), TypeNum::Bool),
        (PyComplex::type_object_raw(py), TypeNum::CDouble),
        (PyBytes::type_object_raw(py), TypeNum::String),
        (PyString::type_object_raw(py), TypeNum::Unicode),
        (PyMemoryView::type_object_raw(py), TypeNum::Void),
        (PyAny::type_object_raw(py), TypeNum::Object),
    ];
    if let Some((_, num)) = python_types.iter().find(|(own, _)| ty.as_type_ptr() == *own) {
        return Ok(Converted::New(DType::builtin(*num)));
    }
    if is_subtype(ty, &scalars::GENERIC.get(py)?) {
        return from_scalar_type(ty).map(Converted::New);
    }
    if let Some(class) = user::class_of_scalar_type(ty) {
        return Ok(Converted::New(DTypeClass::User(class).default_dtype()));
    }
    if let Some(dtype) = from_attribute(ty.as_any())? {
        return Ok(Converted::Object(dtype));
    }
    // This is only reached for types that no object of `ctypes` was made from.
    if let Some(dtype) = from_ctypes(ty)? {
        return Ok(Converted::Object(dtype));
    }
    Ok(Converted::New(DType::OBJECT))
}

/// The dtype for `numpy.generic` or a type below it (`PyArray_DescrFromTypeObject`).
pub fn from_scalar_type(ty: &Bound<'_, PyType>) -> PyResult<DType> {
    let py = ty.py();
    if let Some(num) = scalars::number_of(ty) {
        return Ok(DType::builtin(num));
    }
    let not_allowed = [
        (
            [&scalars::NUMBER, &scalars::INEXACT, &scalars::FLOATING],
            "Converting `np.inexact` or `np.floating` to a dtype not allowed",
        ),
        ([&scalars::COMPLEXFLOATING; 3], "Converting `np.complex` to a dtype is not allowed."),
        (
            [&scalars::INTEGER, &scalars::SIGNEDINTEGER, &scalars::SIGNEDINTEGER],
            "Converting 'np.integer' or 'np.signedinteger' to a dtype is not allowed",
        ),
        (
            [&scalars::UNSIGNEDINTEGER; 3],
            "Converting `np.unsignedinteger` to a dtype is not allowed",
        ),
        ([&scalars::CHARACTER; 3], "Converting `np.character` to a dtype is not allowed"),
        (
            [&scalars::GENERIC, &scalars::FLEXIBLE, &scalars::FLEXIBLE],
            "Converting `np.generic` to a dtype is not allowed.",
        ),
    ];
    for (types, message) in not_allowed {
        if types.iter().any(|own| own.as_ptr() == ty.as_type_ptr()) {
            return Err(PyTypeError::new_err(message));
        }
    }
    if is_subtype(ty, &scalars::VOID.get(py)?) {
        // The attribute is checked, but its value is not used.
        if let Some(attribute) = ty.getattr_opt("dtype")?
            && of(&attribute).is_none()
            && !has_attribute(&attribute, c"__get__")
        {
            return Err(PyValueError::new_err(format!(
                "`.dtype` attribute {} is not a valid dtype instance",
                text::lossy(&attribute.repr()?)
            )));
        }
        return Ok(DType::VOID0.with_scalar_type(Some(void_type(ty)?)));
    }
    if let Some(class) = user::class_of_scalar_type(ty) {
        return Ok(DTypeClass::User(class).default_dtype());
    }
    // Other types have the dtype of what they are derived from (`_descr_from_subtype`).
    let mro = ty.mro();
    if mro.len() <= 1 {
        return Ok(DType::OBJECT);
    }
    let base = mro.get_item(1)?.cast_into::<PyType>()?;
    // The first base of a class need not be a scalar type itself.
    if is_subtype(&base, &scalars::GENERIC.get(py)?) {
        from_scalar_type(&base)
    } else {
        Ok(from_type(&base)?.dtype())
    }
}

/// The scalar type of a `void` dtype.
pub(crate) fn void_type(ty: &Bound<'_, PyType>) -> PyResult<ScalarType> {
    let py = ty.py();
    // A class can lack the name of its module, or have something else in its place.
    let module = ty.getattr("__module__").ok().and_then(|m| m.extract::<String>().ok());
    let module = module.unwrap_or_default();
    let name = ty.name()?.to_str()?.to_owned();
    if name == "record"
        && matches!(module.as_str(), "numpy" | "numpy.rec" | "numpy._core.records")
        && imports::RECORD.get(py).is_ok_and(|record| record.is(ty))
    {
        return Ok(ScalarType::Record);
    }
    Ok(ScalarType::Other { class: attach(ty.as_any()), module, name })
}

// --- texts ------------------------------------------------------------------------------------

/// `_convert_from_str`
fn from_text<'py>(name: &Bound<'py, PyString>, align: bool) -> PyResult<Converted<'py>> {
    let py = name.py();
    let text = name.to_str()?;
    let error = match DType::from_text(text, align) {
        // The object of the builtin type is only found by its letter, and `0S` is the tuple
        // `('S', 0)`.
        Ok(dtype)
            if (is_unitless(&dtype) && without_order(text).len() > 1)
                || (dtype.is_unsized() && is_comma_string(text) && !text.contains("()")) =>
        {
            return fresh(py, dtype).map(Converted::Object);
        }
        Ok(dtype) => return Ok(Converted::New(dtype)),
        Err(error) => error,
    };
    let known = make::type_dict(py);
    if is_comma_string(text) {
        // The core knows the builtin types only. The strings of this kind that it does not
        // understand are left to NumPy's own parser, which asks for the parts one by one.
        return match (known, imports::COMMASTRING.get(py)) {
            (Some(_), Ok(parse)) => from_comma_string(&parse.call1((name,))?, align),
            _ => Err(not_understood(name, error)),
        };
    }
    if let Some(known) = known
        && let Ok(dict) = known.cast::<PyDict>()
        && let Some(item) = dict.get_item(name)?
        && !item.is(name)
    {
        return convert(&item, align);
    }
    Err(not_understood(name, error))
}

/// The error of the core for the text of `name`, which can be a `np.str_` or something else with a
/// `repr` of its own.
fn not_understood(name: &Bound<'_, PyString>, error: Error) -> PyErr {
    if name.is_exact_instance_of::<PyString>() || !error.message().ends_with(" not understood") {
        return to_python(name.py(), error);
    }
    match name.repr() {
        Ok(shown) => {
            let shown = text::lossy(&shown);
            PyTypeError::new_err(format!("data type {shown} not understood"))
        }
        Err(error) => error,
    }
}

/// Is it `datetime64` or `timedelta64` without unit?
fn is_unitless(dtype: &DType) -> bool {
    matches!(dtype.num(), TypeNum::DateTime | TypeNum::TimeDelta)
        && dtype.datetime_meta() == DateTimeMeta::GENERIC
}

/// The result of `_internal._commastring` (`_convert_from_commastring`).
fn from_comma_string<'py>(parsed: &Object<'py>, align: bool) -> PyResult<Converted<'py>> {
    if parsed.cast::<PyTuple>().is_ok_and(|tuple| tuple.len() == 2) {
        return convert(parsed, align);
    }
    match parsed.cast::<PyList>() {
        Ok(list) if !list.is_empty() => from_formats(list, align),
        _ => Err(PyRuntimeError::new_err(
            "_commastring should return a tuple with len == 2, or a list with len >= 1",
        )),
    }
}

/// The text behind the byte order character, if it starts with one.
fn without_order(text: &str) -> &str {
    text.strip_prefix(['<', '>', '|', '=']).unwrap_or(text)
}

/// Is it a list of formats like `i4, (2,3)f8` (`_check_for_commastring`)?
fn is_comma_string(text: &str) -> bool {
    let rest = without_order(text).as_bytes();
    let text = text.as_bytes();
    if rest.first().is_some_and(u8::is_ascii_digit) || rest.starts_with(b"()") {
        return true;
    }
    // Commas in brackets belong to the parameters of a type.
    let mut depth = 0;
    text.iter().any(|c| {
        match c {
            b'[' => depth += 1,
            b']' => depth -= 1,
            b',' => return depth == 0,
            _ => {}
        }
        false
    })
}

/// A list of formats, whose fields get the names `f0`, `f1`, ... (`_convert_from_list`).
fn from_formats<'py>(list: &Bound<'py, PyList>, align: bool) -> PyResult<Converted<'py>> {
    let mut formats: Vec<_> = list.iter().collect();
    // The parser leaves an empty string at the end.
    if let Some(last) = formats.last().and_then(|last| last.cast::<PyString>().ok())
        && last.is_empty()?
    {
        formats.pop();
    }
    if formats.is_empty() {
        return Err(PyValueError::new_err("Expected at least one field name"));
    }
    let mut fields = StructBuilder::new(align);
    for format in formats {
        fields.push("", None, convert(&format, align)?.dtype()).or_raise()?;
    }
    fields.finish().or_raise().map(Converted::New)
}

// --- tuples -----------------------------------------------------------------------------------

/// Is it an `int` or an integer scalar (`PyArray_IsIntegerScalar`)?
fn is_integer(object: &Object<'_>) -> bool {
    object.is_instance_of::<PyInt>() || is_integer_scalar(object)
}
fn is_integer_scalar(object: &Object<'_>) -> bool {
    scalars::INTEGER.is_instance(object)
}

/// `_convert_from_tuple`
pub(super) fn from_tuple<'py>(
    tuple: &Bound<'py, PyTuple>,
    align: bool,
) -> PyResult<Converted<'py>> {
    let py = tuple.py();
    if tuple.len() != 2 {
        return Err(PyTypeError::new_err(format!(
            "Tuple must have size 2, but has size {}",
            tuple.len()
        )));
    }
    let given = convert(&tuple.get_item(0)?, align)?;
    let dtype = given.dtype();
    let item = tuple.get_item(1)?;
    // Another view of the same bytes. What cannot be converted to a dtype may still be something
    // else (`_try_convert_from_inherit_tuple`).
    let is_shape = is_integer_scalar(&item)
        || item.cast::<PyTuple>().is_ok_and(|shape| shape.iter().all(|n| is_integer(&n)));
    if !is_shape
        && let Ok(view) = convert(&item, false)
        && dtype.class().is_legacy()
        && view.dtype().class().is_legacy()
    {
        let made = DType::from_tuple(dtype, TupleArg::DType(&view.dtype())).or_raise()?;
        return fresh(py, made).map(Converted::Object);
    }
    if dtype.itemsize() == 0 && dtype.num().is_flexible() && !dtype.has_fields() {
        let size = converters::int(&item).map(pyint::PyInt::from);
        let size = size.as_ref().map_or(TupleArg::Invalid, TupleArg::Int);
        // A new object even for size zero, which is that of the builtin dtype.
        return fresh(py, DType::from_tuple(dtype, size).or_raise()?).map(Converted::Object);
    }
    let metadata = dtype.metadata().map(|known| attached(py, known));
    let is_dict = item.is_instance_of::<PyDict>() || item.is_instance_of::<PyMappingProxy>();
    if let Some(metadata) = metadata
        && is_dict
    {
        merge(metadata.cast::<PyDict>()?, &item)?;
        return Ok(given);
    }
    let shape = converters::shape(&item);
    let shape: Option<Vec<pyint::PyInt>> =
        shape.ok().map(|shape| shape.iter().map(|n| pyint::PyInt::from(*n as i64)).collect());
    match &shape {
        Some(shape) if shape.is_empty() && item.is_instance_of::<PyTuple>() => Ok(given),
        Some(shape) => {
            DType::from_tuple(dtype, TupleArg::Ints(shape)).or_raise().map(Converted::New)
        }
        None => DType::from_tuple(dtype, TupleArg::Invalid).or_raise().map(Converted::New),
    }
}

// --- lists ------------------------------------------------------------------------------------

/// A field's title, which can be any object. Only strings lead to the field.
fn title(object: &Object<'_>) -> PyResult<Title> {
    match object.cast::<PyString>() {
        Ok(title) => Ok(Title::Str(title.to_str()?.to_owned())),
        Err(_) => Ok(Title::Object(attach(object))),
    }
}

/// `[(name, format[, shape]), ...]` (`_convert_from_array_descr`)
fn from_fields<'py>(list: &Bound<'py, PyList>, align: bool) -> PyResult<Converted<'py>> {
    let py = list.py();
    let mut fields = StructBuilder::new(align);
    for (i, item) in list.iter().enumerate() {
        let entry = match item.cast::<PyTuple>() {
            Ok(entry) if entry.len() >= 2 => entry,
            _ => {
                let shown = text::lossy(&item.repr()?);
                return Err(PyTypeError::new_err(format!(
                    "Field elements must be 2- or 3-tuples, got '{shown}'"
                )));
            }
        };
        let first = entry.get_item(0)?;
        let (name, title) = if let Ok(both) = first.cast::<PyTuple>() {
            if both.len() != 2 {
                return Err(PyTypeError::new_err(format!(
                    "If a tuple, the first element of a field tuple must have two elements, not {}",
                    both.len()
                )));
            }
            let name = both.get_item(1)?;
            if !name.is_instance_of::<PyString>() {
                return Err(PyTypeError::new_err("Field name must be a str"));
            }
            (name, Some(title(&both.get_item(0)?)?))
        } else if first.is_instance_of::<PyString>() {
            (first, None)
        } else {
            return Err(PyTypeError::new_err(
                "First element of field tuple is neither a tuple nor str",
            ));
        };
        let name = name.cast::<PyString>()?.to_str()?;
        // The error for a field without any name comes before those of its format.
        let name = StructBuilder::field_name(name, title.as_ref(), i).or_raise()?;
        let dtype = match entry.len() {
            2 => convert(&entry.get_item(1)?, align)?,
            3 => {
                let both = PyTuple::new(py, [entry.get_item(1)?, entry.get_item(2)?])?;
                convert(both.as_any(), align)?
            }
            _ => {
                let shown = text::lossy(&item.repr()?);
                return Err(PyTypeError::new_err(format!(
                    "Field elements must be tuples with at most 3 elements, got '{shown}'"
                )));
            }
        };
        fields.push(&name, title, dtype.dtype()).or_raise()?;
    }
    fields.finish().or_raise().map(Converted::New)
}

// --- dictionaries -----------------------------------------------------------------------------

/// `{"names": ..., "formats": ..., ...}` or `{name: (format, offset[, title]), ...}`
/// (`_convert_from_dict`)
fn from_dict<'py>(dict: &Object<'py>, align: bool) -> PyResult<Converted<'py>> {
    let py = dict.py();
    let get = |key: &str| dict.get_item(key).ok();
    let (Some(names), Some(formats)) = (get("names"), get("formats")) else {
        let made = imports::USEFIELDS.get(py)?.call1((dict, align))?;
        if of(&made).is_none() {
            return Err(PySystemError::new_err("_usefields did not return a dtype"));
        }
        return Ok(Converted::Object(made));
    };
    let count = names.len()?;
    let (offsets, titles) = (get("offsets"), get("titles"));
    // Something without length is short, too.
    let is_short = |list: &Object<'py>| list.len().map_or(true, |len| count > len);
    if is_short(&formats)
        || offsets.as_ref().is_some_and(is_short)
        || titles.as_ref().is_some_and(is_short)
    {
        return Err(PyValueError::new_err(
            "'names', 'formats', 'offsets', and 'titles' dict entries must have the same length",
        ));
    }
    let align = match get("aligned") {
        None => align,
        Some(aligned) => match aligned.cast_exact::<PyBool>() {
            Ok(aligned) => align || aligned.is_true(),
            Err(_) => {
                return Err(PyValueError::new_err(
                    "NumPy dtype descriptor includes 'aligned' entry, but its value is neither \
                     True nor False",
                ));
            }
        },
    };
    let mut fields = StructBuilder::new(align);
    for i in 0..count {
        let title_object =
            titles.as_ref().and_then(|t| t.get_item(i).ok()).filter(|t| !t.is_none());
        let dtype = convert(&formats.get_item(i)?, align)?.dtype();
        let offset = match &offsets {
            Some(offsets) => Some(c_int(&offsets.get_item(i)?)?),
            None => None,
        };
        // The offset is checked before the name.
        if let Some(offset) = &offset {
            let mut alone = StructBuilder::new(align);
            alone.push_at("", None, dtype.clone(), Some(offset)).or_raise()?;
        }
        let name = names.get_item(i)?;
        let Ok(name) = name.cast::<PyString>() else {
            return Err(PyValueError::new_err("field names must be strings"));
        };
        let title = title_object.as_ref().map(title).transpose()?;
        fields.push_at(name.to_str()?, title, dtype, offset.as_ref()).or_raise()?;
    }
    let itemsize = match get("itemsize").map(|size| c_int(&size)).transpose() {
        Ok(itemsize) => itemsize,
        Err(error) => {
            // The fields are checked first.
            fields.finish_with(None).or_raise()?;
            return Err(error);
        }
    };
    let mut dtype = fields.finish_with(itemsize.as_ref()).or_raise()?;
    if let Some(metadata) = get("metadata") {
        dtype = dtype.with_metadata(Some(attach(&metadata)));
    }
    Ok(Converted::New(dtype))
}

/// `PyArray_PyIntAsInt` for the core, which checks the range.
fn c_int(object: &Object<'_>) -> PyResult<pyint::PyInt> {
    if object.is_exact_instance_of::<PyInt>() {
        return python_int::from_index(object);
    }
    index_or(object, "an integer is required").map(|n| pyint::PyInt::from(n as i64))
}

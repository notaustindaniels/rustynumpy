//! Attributes, texts, comparisons and items of `numpy.dtype` (`_core/src/multiarray/descriptor.c`,
//! `hashdescr.c`).

use std::ffi::CStr;

use pyo3::exceptions::{
    PyAttributeError, PyIndexError, PyKeyError, PyModuleNotFoundError, PyTypeError, PyValueError,
};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::pyclass::CompareOp;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PyMappingProxy, PyString, PyTuple, PyType};
use rustynumpy_core::args::Casting;
use rustynumpy_core::dtype::{
    ByteOrder, DType, DTypeClass, Descr, DescrField, ScalarType, Title, can_cast,
};

use super::{attached, builtin, cached, classes, convert, descriptor, object, pickle, this};
use crate::coerce::converters;
use crate::parse_tuple;
use crate::runtime::args::{index_or, with};
use crate::runtime::imports::{self, Import};
use crate::runtime::{Method, Object, OrRaise, Property, Slot, slot, text};

pub(super) static SLOTS: &[Slot] = &[
    slot::tp_repr(repr),
    slot::tp_str(str),
    slot::tp_hash(hash),
    slot::tp_richcompare(rich_compare),
    // Without it dtypes without fields would be false.
    slot::nb_bool(|_| Ok(true)),
    slot::sq_length(|slf| Ok(this(slf).len() as isize)),
    slot::mp_length(|slf| Ok(this(slf).len() as isize)),
    slot::sq_repeat(repeat),
    slot::mp_subscript(subscript),
];

pub(super) static METHODS: &[Method] = &[
    Method::varargs(c"newbyteorder", |slf, args| {
        parse_tuple!(args, c"|O&:newbyteorder", order: with(converters::byteorder));
        let order = order.unwrap_or('S').to_string();
        super::fresh(slf.py(), this(slf).newbyteorder(&order).or_raise()?)
    }),
    Method::one_arg(c"__class_getitem__", class_getitem).flags(ffi::METH_CLASS),
    Method::varargs(c"__reduce__", pickle::reduce),
    Method::varargs(c"__setstate__", pickle::setstate),
];

/// An attribute that is a member of the C structure in NumPy, with its own message for writes.
pub(super) const fn member<G>(name: &'static CStr, get: G) -> Property
where
    G: for<'a, 'py> Fn(&'a Object<'py>) -> PyResult<Object<'py>> + Copy,
{
    Property::new(name, get, |_, _| Err(PyAttributeError::new_err("readonly attribute")))
}
macro_rules! member {
    ($name:literal, |$py:ident, $dtype:ident| $value:expr) => {
        member($name, |slf| {
            let ($py, $dtype) = (slf.py(), this(slf));
            pyo3::IntoPyObjectExt::into_bound_py_any($value, $py)
        })
    };
}
macro_rules! property {
    ($name:literal, |$py:ident, $dtype:ident| $value:expr) => {
        Property::read_only($name, |slf| {
            let ($py, $dtype) = (slf.py(), this(slf));
            pyo3::IntoPyObjectExt::into_bound_py_any($value, $py)
        })
    };
}

pub(super) static PROPERTIES: &[Property] = &[
    member!(c"type", |py, d| scalar_type(py, d)?),
    member!(c"kind", |py, d| d.kind()),
    member!(c"char", |py, d| d.char()),
    member!(c"num", |py, d| d.type_number()),
    member!(c"byteorder", |py, d| d.byteorder_char()),
    member!(c"itemsize", |py, d| d.itemsize()),
    member!(c"alignment", |py, d| d.alignment()),
    member!(c"flags", |py, d| d.flags()),
    Property::read_only(c"subdtype", |slf| Ok(none_or(slf, subdtype(slf)?.cloned()))),
    Property::read_only(c"descr", descr),
    Property::read_only(c"str", |slf| {
        if this(slf).class().is_legacy() { string(slf, &this(slf).typestr()) } else { str(slf) }
    }),
    Property::read_only(c"name", |slf| match rich_text(slf, &imports::DTYPE_NAME)? {
        Some(name) => Ok(name),
        None => string(slf, &this(slf).name()),
    }),
    Property::read_only(c"base", |slf| match subdtype(slf)? {
        Some(both) => both.get_item(0),
        None => Ok(slf.clone()),
    }),
    Property::read_only(c"shape", |slf| match subdtype(slf)? {
        Some(both) => both.get_item(1),
        None => Ok(PyTuple::empty(slf.py()).into_any()),
    }),
    Property::read_only(c"isbuiltin", |slf| {
        let dtype = this(slf);
        int(
            slf,
            match dtype.class() {
                DTypeClass::User(class) => 2 * isize::from(class.get().is_legacy()),
                // Copies of a builtin dtype are not builtin.
                _ if super::is_builtin(dtype) => builtin(slf.py(), dtype.num())?.is(slf).into(),
                _ => 0,
            },
        )
    }),
    property!(c"isnative", |py, d| d.isnative()),
    property!(c"isalignedstruct", |py, d| d.is_aligned_struct()),
    Property::read_only(c"fields", |slf| {
        Ok(none_or(slf, fields(slf)?.map(|dict| PyMappingProxy::new(slf.py(), dict.as_mapping()))))
    }),
    Property::read_only(c"metadata", |slf| {
        let py = slf.py();
        let dict = this(slf).metadata().map(|m| attached(py, m));
        let Some(dict) = dict else { return Ok(py.None().into_bound(py)) };
        // SAFETY: a valid object.
        unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyDictProxy_New(dict.as_ptr())) }
    }),
    Property::new(c"names", |slf| Ok(none_or(slf, names(slf)?.cloned())), set_names),
    property!(c"ndim", |py, d| d.ndim()),
    property!(c"hasobject", |py, d| d.has_object()),
];

/// The value, or `None`.
fn none_or<'py, T>(slf: &Object<'py>, value: Option<Bound<'py, T>>) -> Object<'py> {
    let py = slf.py();
    value.map_or_else(|| py.None().into_bound(py), Bound::into_any)
}

fn string<'py>(slf: &Object<'py>, value: &str) -> PyResult<Object<'py>> {
    Ok(PyString::new(slf.py(), value).into_any())
}

// --- texts ------------------------------------------------------------------------------------

/// The text that a function of `numpy._core._dtype` makes, or `None` as long as the Python files of
/// NumPy that it needs are not there: the compiled module can be loaded alone.
fn rich_text<'py>(slf: &Object<'py>, function: &'static Import) -> PyResult<Option<Object<'py>>> {
    let py = slf.py();
    let modules = py.import("sys")?.getattr("modules")?;
    let ready = match modules.get_item("numpy") {
        Ok(numpy) => numpy.hasattr("generic")? && numpy.hasattr("issubdtype")?,
        Err(_) => false,
    };
    if !ready {
        return Ok(None);
    }
    match function.get(py) {
        Ok(function) => function.call1((slf,)).map(Some),
        Err(e) if e.is_instance_of::<PyModuleNotFoundError>(py) => Ok(None),
        Err(e) => Err(e),
    }
}

fn repr<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    if let DTypeClass::User(class) = this(slf).class()
        && let Some(own) = class.get().repr(this(slf))
    {
        return string(slf, &own);
    }
    match rich_text(slf, &imports::DTYPE_REPR)? {
        Some(shown) => Ok(shown),
        None => string(slf, &format!("{:?}", this(slf))),
    }
}

fn str<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    if !this(slf).class().is_legacy() {
        return Ok(slf.repr()?.into_any());
    }
    match rich_text(slf, &imports::DTYPE_STR)? {
        Some(shown) => Ok(shown),
        None => string(slf, &this(slf).to_string()),
    }
}

// --- parts ------------------------------------------------------------------------------------

/// `dtype.type`
pub fn scalar_type<'py>(py: Python<'py>, dtype: &DType) -> PyResult<Option<Bound<'py, PyType>>> {
    match dtype.scalar_type() {
        Some(ScalarType::Record) => Ok(Some(imports::RECORD.get(py)?.cast::<PyType>()?.clone())),
        Some(ScalarType::Other { class, .. }) => {
            Ok(Some(attached(py, class).cast_into::<PyType>()?))
        }
        None => classes::scalar_type(py, dtype.class()),
    }
}

/// `dtype.subdtype`: the base and the shape of a subarray.
fn subdtype<'a, 'py>(slf: &'a Object<'py>) -> PyResult<Option<&'a Bound<'py, PyTuple>>> {
    let py = slf.py();
    let state = descriptor(slf).state();
    let Some((base, shape)) = state.dtype.subarray_parts() else { return Ok(None) };
    let both = cached(&state.subdtype, || {
        Ok(PyTuple::new(py, [object(py, base)?, PyTuple::new(py, shape)?.into_any()])?.unbind())
    })?;
    Ok(Some(both.bind(py)))
}

/// `dtype.names`
pub(super) fn names<'a, 'py>(slf: &'a Object<'py>) -> PyResult<Option<&'a Bound<'py, PyTuple>>> {
    let py = slf.py();
    let state = descriptor(slf).state();
    let Some(names) = state.dtype.names() else { return Ok(None) };
    let tuple = cached(&state.names, || Ok(PyTuple::new(py, names)?.unbind()))?;
    Ok(Some(tuple.bind(py)))
}

/// The dictionary behind `dtype.fields`, which callers must not change: from names and titles to
/// tuples `(dtype, offset[, title])`.
pub(super) fn fields<'a, 'py>(slf: &'a Object<'py>) -> PyResult<Option<&'a Bound<'py, PyDict>>> {
    let py = slf.py();
    let state = descriptor(slf).state();
    let Some(fields) = state.dtype.fields() else { return Ok(None) };
    let dict = cached(&state.fields, || {
        let dict = PyDict::new(py);
        let by_title = !state.dtype.ext_flags().titles_dropped;
        for field in fields {
            let dtype = object(py, &field.dtype)?;
            let entry = match &field.title {
                None => (dtype, field.offset).into_pyobject(py)?,
                Some(title) => (dtype, field.offset, title_object(py, title)).into_pyobject(py)?,
            };
            dict.set_item(&field.name, &entry)?;
            if let Some(Title::Str(title)) = &field.title
                && by_title
            {
                dict.set_item(title, &entry)?;
            }
        }
        Ok(dict.unbind())
    })?;
    Ok(Some(dict.bind(py)))
}

fn title_object<'py>(py: Python<'py>, title: &Title) -> Object<'py> {
    match title {
        Title::Str(title) => PyString::new(py, title).into_any(),
        Title::Object(title) => attached(py, title),
    }
}

/// `dtype.names = names`. Arrays with this very dtype get the new names as well.
fn set_names(slf: &Object<'_>, value: Option<&Object<'_>>) -> PyResult<()> {
    let Some(value) = value else {
        return Err(PyAttributeError::new_err("Cannot delete dtype names attribute"));
    };
    let count = match this(slf).fields() {
        Some(fields) => fields.len(),
        None => return Err(PyValueError::new_err("there are no fields defined")),
    };
    // SAFETY: a valid object; the errors of both functions are replaced.
    let length = unsafe {
        let is_sequence = ffi::PySequence_Check(value.as_ptr()) != 0;
        let length = if is_sequence { ffi::PySequence_Size(value.as_ptr()) } else { -1 };
        ffi::PyErr_Clear();
        length
    };
    if usize::try_from(length) != Ok(count) {
        return Err(PyValueError::new_err(format!(
            "must replace all names at once with a sequence of length {count}"
        )));
    }
    let mut names = Vec::with_capacity(count);
    for i in 0..count {
        // SAFETY: a valid object with the sequence protocol.
        let name = unsafe {
            let item = ffi::PySequence_GetItem(value.as_ptr(), i as isize);
            Bound::from_owned_ptr_or_err(slf.py(), item)?
        };
        let Ok(name) = name.cast::<PyString>() else {
            return Err(PyValueError::new_err(format!(
                "item #{i} of names is of type {} and not string",
                crate::runtime::objects::type_name(&name)
            )));
        };
        names.push(name.to_str()?.to_owned());
    }
    let old = this(slf).clone();
    let new = old.with_names(&names).or_raise()?;
    super::renames::remember(&old, &new);
    descriptor(slf).replace(new);
    Ok(())
}

/// `dtype.descr`
fn descr<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let dtype = this(slf);
    if !dtype.has_fields() {
        return Ok(PyList::new(py, [("", slf.getattr("str")?)])?.into_any());
    }
    match imports::ARRAY_DESCR.get(py) {
        Ok(function) => function.call1((slf,)),
        Err(e) if e.is_instance_of::<PyModuleNotFoundError>(py) => {
            description(py, &dtype.descr().or_raise()?)
        }
        Err(e) => Err(e),
    }
}

/// The object for the description of a dtype in the array interface.
pub fn description<'py>(py: Python<'py>, fields: &[DescrField]) -> PyResult<Object<'py>> {
    let out = PyList::empty(py);
    for f in fields {
        let name = PyString::new(py, &f.name).into_any();
        let name = match &f.title {
            Some(title) => (title_object(py, title), name).into_pyobject(py)?.into_any(),
            None => name,
        };
        let entry = match &f.descr {
            Descr::SubArray(base, shape) => {
                (name, plain_description(py, base)?, PyTuple::new(py, shape)?)
                    .into_pyobject(py)?
                    .into_any()
            }
            other => (name, plain_description(py, other)?).into_pyobject(py)?.into_any(),
        };
        out.append(entry)?;
    }
    Ok(out.into_any())
}

fn plain_description<'py>(py: Python<'py>, descr: &Descr) -> PyResult<Object<'py>> {
    match descr {
        Descr::Type(name, _) => Ok(PyString::new(py, name).into_any()),
        Descr::Fields(inner) => description(py, inner),
        // `(base, shape)`, where the base is a subarray itself.
        Descr::SubArray(base, shape) => {
            let base = plain_description(py, base)?;
            Ok((base, PyTuple::new(py, shape)?).into_pyobject(py)?.into_any())
        }
    }
}

// --- comparisons ------------------------------------------------------------------------------

fn rich_compare<'py>(
    slf: &Object<'py>,
    other: &Object<'py>,
    op: std::ffi::c_int,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    let not_implemented = || Ok(py.NotImplemented().into_bound(py));
    let Ok(other) = convert::convert(other, false) else { return not_implemented() };
    let (own, other) = (this(slf), other.dtype());
    let safely = |from: &DType, to: &DType| can_cast(from, to, Casting::Safe).or_raise();
    let equal = || own.is_equivalent(&other);
    let result = match CompareOp::from_raw(op) {
        Some(CompareOp::Eq) => equal(),
        Some(CompareOp::Ne) => !equal(),
        Some(CompareOp::Lt) => !equal() && safely(own, &other)?,
        Some(CompareOp::Le) => safely(own, &other)?,
        Some(CompareOp::Gt) => !equal() && safely(&other, own)?,
        Some(CompareOp::Ge) => safely(&other, own)?,
        None => return not_implemented(),
    };
    Ok(PyBool::new(py, result).to_owned().into_any())
}

/// `hash(dtype)` (`PyArray_DescrHash`)
fn hash(slf: &Object<'_>) -> PyResult<isize> {
    let state = descriptor(slf).state();
    if state.hash.get() != -1 {
        return Ok(state.hash.get());
    }
    let parts = PyList::empty(slf.py());
    hash_parts(&state.dtype, &parts)?;
    let hash = parts.to_tuple().hash()?;
    state.hash.set(hash);
    Ok(hash)
}

/// Everything that equality looks at (`_PyArray_DescrHashImp`).
fn hash_parts(dtype: &DType, parts: &Bound<'_, PyList>) -> PyResult<()> {
    let py = parts.py();
    if let Some(fields) = dtype.fields() {
        for field in fields {
            parts.append(&field.name)?;
            hash_parts(&field.dtype, parts)?;
            parts.append(field.offset)?;
            if let Some(title) = &field.title {
                parts.append(title_object(py, title))?;
            }
        }
        return Ok(());
    }
    let mut dtype = dtype;
    while let Some((base, shape)) = dtype.subarray_parts() {
        for n in shape {
            parts.append(n)?;
        }
        dtype = base;
    }
    if dtype.has_fields() {
        return hash_parts(dtype, parts);
    }
    let order = match dtype.byteorder() {
        ByteOrder::Native => rustynumpy_core::dtype::NATIVE_ORDER_CHAR,
        order => order.char(),
    };
    parts.append(PyBytes::new(py, &[dtype.kind() as u8]))?;
    parts.append(PyBytes::new(py, &[order as u8]))?;
    parts.append(dtype.flags())?;
    parts.append(dtype.itemsize())?;
    parts.append(dtype.alignment())
}

// --- items ------------------------------------------------------------------------------------

/// `dtype * n` (`descr_repeat`)
fn repeat<'py>(slf: &Object<'py>, n: isize) -> PyResult<Object<'py>> {
    if n < 0 {
        return Err(PyValueError::new_err(format!("Array length must be >= 0, not {n}")));
    }
    convert::from_tuple(&PyTuple::new(slf.py(), [slf.clone(), int(slf, n)?])?, false)?
        .into_object(slf.py())
}

fn int<'py>(slf: &Object<'py>, n: isize) -> PyResult<Object<'py>> {
    Ok(n.into_pyobject(slf.py())?.into_any())
}

/// `dtype[key]` for a name, an index or a list of names (`descr_subscript`)
fn subscript<'py>(slf: &Object<'py>, key: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let (Some(fields), Some(names)) = (fields(slf)?, names(slf)?) else {
        let shown = text::lossy(&slf.str()?);
        return Err(PyKeyError::new_err(format!("There are no fields in dtype {shown}.")));
    };
    let by_name = |name: &Object<'py>| match fields.get_item(name)? {
        Some(entry) => entry.cast::<PyTuple>()?.get_item(0),
        None => {
            let shown = text::lossy(&name.repr()?);
            Err(PyKeyError::new_err(format!("Field named {shown} not found.")))
        }
    };
    if key.is_instance_of::<PyString>() {
        return by_name(key);
    }
    if let Ok(list) = key.cast_exact::<PyList>()
        && list.iter().all(|name| name.is_instance_of::<PyString>())
    {
        return object(py, &select(this(slf), fields, list)?);
    }
    let index = index_or(key, "an integer is required").map_err(|e| {
        match e.is_instance_of::<PyTypeError>(py) {
            true => PyTypeError::new_err(
                "Field key must be an integer field offset, single field name, or list of field \
                 names.",
            ),
            false => e,
        }
    })?;
    let count = names.len() as isize;
    let position = if index < 0 { index + count } else { index };
    if !(0..count).contains(&position) {
        return Err(PyIndexError::new_err(format!("Field index {index} out of range.")));
    }
    by_name(&names.get_item(position as usize)?)
}

/// The dtype for some of the fields (`arraydescr_field_subset_view`).
pub fn select(
    dtype: &DType,
    fields: &Bound<'_, PyDict>,
    names: &Bound<'_, PyList>,
) -> PyResult<DType> {
    let mut known = Vec::with_capacity(names.len());
    for name in names.iter() {
        // Unknown names are reported as they are, which also works for those that are not valid
        // Unicode.
        if !fields.contains(&name)? {
            // The checks of the names in front of this one come first.
            dtype.select_fields(&known).or_raise()?;
            return Err(PyKeyError::new_err(name.unbind()));
        }
        known.push(name.cast::<PyString>()?.to_str()?.to_owned());
    }
    dtype.select_fields(&known).or_raise()
}

/// `numpy.dtype[scalar_type]`
fn class_getitem<'py>(cls: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let count = args.cast::<PyTuple>().map_or(1, |args| args.len());
    if count != 1 {
        let what = if count > 1 { "many" } else { "few" };
        return Err(PyTypeError::new_err(format!("Too {what} arguments for numpy.dtype")));
    }
    // SAFETY: valid objects.
    unsafe {
        Bound::from_owned_ptr_or_err(cls.py(), ffi::Py_GenericAlias(cls.as_ptr(), args.as_ptr()))
    }
}

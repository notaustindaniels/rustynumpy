//! Methods and attributes of `dtype` objects (`descriptor.c`, `hashdescr.c`).

use super::construct::{from_object, title_from_object};
use super::{HostData, PyDescr};
use crate::array::element::na_object as na_object_of;
use crate::prelude::*;
use crate::support::convert::{byteorder_arg, int_arg};
use crate::support::{py_type_name, type_name_of};
use pyo3::basic::CompareOp;
use pyo3::exceptions::*;
use pyo3::types::{PyInt, PyMappingProxy};
use rustynumpy_core::dtype::{
    ByteOrder, ByteOrderChange, Detail, Field, ItemFlags, Title, can_cast_types,
};
use std::hash::{BuildHasher, Hash, Hasher};

fn none(py: Python<'_>) -> PyResult<Obj<'_>> {
    Ok(py.None().into_bound(py))
}

fn boolean(py: Python<'_>, value: bool) -> PyResult<Obj<'_>> {
    Ok(PyBool::new(py, value).to_owned().into_any())
}

fn integer(py: Python<'_>, value: i64) -> PyResult<Obj<'_>> {
    Ok(PyInt::new(py, value).into_any())
}

/// One of the characters stored in the object as a `str`.
fn character(py: Python<'_>, c: u8) -> PyResult<Obj<'_>> {
    Ok(PyString::new(py, (c as char).encode_utf8(&mut [0; 4])).into_any())
}

pub fn type_<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    // SAFETY: a type that the object owns, or null.
    let ty = unsafe {
        let ptr = (*slf.as_descr_ptr()).typeobj.cast();
        Bound::from_borrowed_ptr_or_opt(slf.py(), ptr)
    };
    ty.map_or_else(|| none(slf.py()), Ok)
}

pub fn kind<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    character(slf.py(), slf.dtype().kind())
}

pub fn char<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    // SAFETY: a live dtype object.
    character(slf.py(), unsafe { (*slf.as_descr_ptr()).type_char })
}

pub fn num<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    integer(slf.py(), slf.dtype().num().number().into())
}

pub fn byteorder<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    character(slf.py(), slf.dtype().byteorder().char())
}

pub fn itemsize<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    integer(slf.py(), slf.dtype().itemsize() as i64)
}

pub fn alignment<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    integer(slf.py(), slf.dtype().alignment() as i64)
}

pub fn flags<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    // SAFETY: a live dtype object.
    integer(slf.py(), unsafe { (*slf.as_descr_ptr()).flags } as i64)
}

pub fn subdtype<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    match slf.dtype().subarray_info() {
        None => none(slf.py()),
        Some((base, shape)) => {
            let base = PyDescr::from_dtype(slf.py(), base);
            Ok((base, PyTuple::new(slf.py(), shape.iter())?)
                .into_pyobject(slf.py())?
                .into_any())
        }
    }
}

pub fn base<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    Ok(match slf.dtype().subarray_info() {
        None => slf.clone().into_any(),
        Some((base, _)) => PyDescr::from_dtype(slf.py(), base).into_any(),
    })
}

pub fn shape<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let shape = slf
        .dtype()
        .subarray_info()
        .map(|(_, shape)| shape.as_slice())
        .unwrap_or_default();
    Ok(PyTuple::new(slf.py(), shape)?.into_any())
}

pub fn ndim<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    integer(
        slf.py(),
        slf.dtype()
            .subarray_info()
            .map_or(0, |(_, shape)| shape.len() as i64),
    )
}

/// `dtype.str` as Rust text (`arraydescr_protocol_typestr_get`).
pub fn typestr_text(slf: &Descr<'_>) -> String {
    slf.dtype().typestr()
}

pub fn typestr<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    Ok(PyString::new(slf.py(), &typestr_text(slf)).into_any())
}

pub fn name<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    imported!(slf.py(), "._core._dtype", "_name_get")?.call1((slf,))
}

/// `dtype.descr`, the description used by the array interface.
pub fn descr<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    if super::fields(slf.dtype()).is_some() {
        return imported!(py, "._core._internal", "_array_descr")?.call1((slf,));
    }
    Ok(PyList::new(py, [("", typestr_text(slf))])?.into_any())
}

/// 1 for the shared instances of the built-in types, and 2 for user-defined types of the old kind.
pub fn isbuiltin<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let num = slf.dtype().num();
    let value = match num.is_user() {
        true if num.is_legacy() => 2,
        true => 0,
        false => is_singleton(slf.dtype()) as i64,
    };
    integer(slf.py(), value)
}

/// Whether this is the shared instance of its type.
fn is_singleton(dtype: &DType) -> bool {
    dtype.num() != TypeNum::VString && DType::builtin_ref(dtype.num()).ptr_eq(dtype)
}

pub fn isnative<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let dtype = slf.dtype();
    // Sub-arrays always count as native.
    let native =
        dtype.has_subarray() || super::fields(dtype).map_or(dtype.is_native(), fields_native);
    boolean(slf.py(), native)
}

fn fields_native(fields: &[Field]) -> bool {
    fields.iter().all(|f| {
        f.dtype.has_subarray() || super::fields(&f.dtype).map_or(f.dtype.is_native(), fields_native)
    })
}

pub fn isalignedstruct<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    boolean(
        slf.py(),
        slf.dtype().flags().contains(ItemFlags::ALIGNED_STRUCT),
    )
}

pub fn hasobject<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    boolean(slf.py(), slf.dtype().flags().contains(ItemFlags::REFCOUNT))
}

pub fn metadata<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    match HostData::of(slf.dtype()).and_then(|host| host.metadata.as_ref()) {
        None => none(py),
        // SAFETY: returns a new reference or fails if this is no mapping.
        Some(dict) => unsafe {
            Bound::from_owned_ptr_or_err(py, ffi::PyDictProxy_New(dict.as_ptr()))
        },
    }
}

/// The `(dtype, offset[, title])` tuple of one field.
fn field_tuple<'py>(py: Python<'py>, field: &Field) -> PyResult<Bound<'py, PyTuple>> {
    let descr = PyDescr::from_dtype(py, &field.dtype).into_any();
    let offset = PyInt::new(py, field.offset).into_any();
    match &field.title {
        None => PyTuple::new(py, [descr, offset]),
        Some(title) => PyTuple::new(py, [descr, offset, title_object(py, title)]),
    }
}

pub fn title_object<'py>(py: Python<'py>, title: &Title) -> Obj<'py> {
    match title {
        Title::Str(text) => PyString::new(py, text).into_any(),
        // SAFETY: the title owns a reference.
        Title::Foreign(obj) => unsafe { Bound::from_borrowed_ptr(py, obj.as_ptr().cast()) },
    }
}

/// The dict behind `dtype.fields`, keyed by names and titles. `None` without
/// fields.
pub fn fields_dict<'py>(slf: &Descr<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
    let py = slf.py();
    let cache = &raw mut slf_cache(slf).fields;
    // SAFETY: the cache is null or owns a dict.
    unsafe {
        if !(*cache).is_null() {
            return Ok(Some(
                Bound::from_borrowed_ptr(py, *cache).cast_into_unchecked(),
            ));
        }
    }
    let Some(fields) = super::fields(slf.dtype()) else {
        return Ok(None);
    };
    let dict = PyDict::new(py);
    for field in fields {
        let tuple = field_tuple(py, field)?;
        dict.set_item(&*field.name, &tuple)?;
        if let Some(Title::Str(title)) = &field.title {
            dict.set_item(&**title, &tuple)?;
        }
    }
    // SAFETY: fills the empty cache, which takes over a reference.
    unsafe { *cache = dict.clone().into_ptr() };
    Ok(Some(dict))
}

/// `dtype.names`, or `None` without fields.
pub fn names_tuple<'py>(slf: &Descr<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
    let py = slf.py();
    let cache = &raw mut slf_cache(slf).names;
    // SAFETY: the cache is null or owns a tuple.
    unsafe {
        if !(*cache).is_null() {
            return Ok(Some(
                Bound::from_borrowed_ptr(py, *cache).cast_into_unchecked(),
            ));
        }
    }
    let Some(fields) = super::fields(slf.dtype()) else {
        return Ok(None);
    };
    // Interned like names in source code, so that lookups are quick.
    let names = PyTuple::new(py, fields.iter().map(|f| PyString::intern(py, &f.name)))?;
    // SAFETY: fills the empty cache, which takes over a reference.
    unsafe { *cache = names.clone().into_ptr() };
    Ok(Some(names))
}

#[allow(clippy::mut_from_ref)]
fn slf_cache<'a>(slf: &'a Descr<'_>) -> &'a mut super::DescrObject {
    // SAFETY: we hold the interpreter lock; callers only touch the two cache
    // fields and do not keep the reference across calls into Python.
    unsafe { &mut *slf.as_descr_ptr() }
}

pub fn fields<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    match fields_dict(slf)? {
        None => none(slf.py()),
        Some(dict) => Ok(PyMappingProxy::new(slf.py(), dict.as_mapping()).into_any()),
    }
}

pub fn names<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    match names_tuple(slf)? {
        None => none(slf.py()),
        Some(names) => Ok(names.into_any()),
    }
}

/// `dtype.names = (...)` renames the fields in place.
pub fn set_names<'py>(slf: &Descr<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let py = slf.py();
    let Some(value) = value else {
        return Err(PyAttributeError::new_err(
            "Cannot delete dtype names attribute",
        ));
    };
    let Some(fields) = super::fields(slf.dtype()) else {
        return Err(PyValueError::new_err("there are no fields defined"));
    };
    let mut fields = fields.to_vec();
    // SAFETY: a protocol check on a live object.
    let is_sequence = unsafe { ffi::PySequence_Check(value.as_ptr()) } != 0;
    if !is_sequence || value.len().ok() != Some(fields.len()) {
        // As in C, an error from `len()` itself is replaced.
        return Err(PyValueError::new_err(format!(
            "must replace all names at once with a sequence of length {}",
            fields.len()
        )));
    }
    let mut seen = std::collections::HashSet::new();
    let mut names = Vec::with_capacity(fields.len());
    for i in 0..fields.len() {
        let item = value.get_item(i)?;
        let Ok(name) = item.cast::<PyString>() else {
            return Err(PyValueError::new_err(format!(
                "item #{i} of names is of type {} and not string",
                type_name_of(&item)
            )));
        };
        names.push(name.to_str()?.to_owned());
    }
    for (field, name) in fields.iter_mut().zip(names) {
        if !seen.insert(name.clone()) {
            return Err(PyValueError::new_err("Duplicate field names given."));
        }
        field.name = name.into();
    }
    let dtype = slf.dtype();
    let renamed = match dtype.detail() {
        Detail::Struct { .. } => {
            let aligned = dtype.flags().contains(ItemFlags::ALIGNED_STRUCT);
            DType::structured_unchecked(fields, dtype.itemsize(), dtype.alignment(), aligned)
                .with_flags(dtype.flags())
                .with_ext(dtype.ext().cloned())
        }
        _ => {
            let mut host = HostData::of(dtype)
                .map(|host| host.duplicate(py))
                .unwrap_or_default();
            let old = host
                .union_fields
                .take()
                .expect("the fields came from there");
            let new = DType::structured_unchecked(fields, old.itemsize(), old.alignment(), false);
            host.union_fields = Some(new.with_flags(old.flags()));
            host.attach(dtype)
        }
    };
    slf.replace_dtype(renamed);
    Ok(())
}

pub fn repr<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    if slf.dtype().num() == TypeNum::VString {
        return typestr(slf);
    }
    imported!(slf.py(), "._core._dtype", "__repr__")?.call1((slf,))
}

pub fn str<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    if slf.dtype().num() == TypeNum::VString {
        return typestr(slf);
    }
    imported!(slf.py(), "._core._dtype", "__str__")?.call1((slf,))
}

/// Equal dtypes have equal hashes; type numbers, titles and metadata are not
/// taken into account.
pub fn hash(slf: &Descr<'_>) -> PyResult<isize> {
    let obj = slf.as_descr_ptr();
    // SAFETY: a live object; the field caches the result until the dtype is
    // changed.
    unsafe {
        if (*obj).hash == -1
            && let Some(info) = slf.dtype().vstring_info()
        {
            let py = slf.py();
            let coerce = i32::from(info.coerce());
            (*obj).hash = match na_object_of(py, info) {
                None => (coerce,).into_pyobject(py)?.hash()?,
                Some(missing) => (coerce, missing).into_pyobject(py)?.hash()?,
            };
        } else if (*obj).hash == -1 {
            let state = std::hash::BuildHasherDefault::<std::hash::DefaultHasher>::default();
            let mut hasher = state.build_hasher();
            slf.dtype().hash(&mut hasher);
            let hash = hasher.finish() as isize;
            (*obj).hash = if hash == -1 { -2 } else { hash };
        }
        Ok((*obj).hash)
    }
}

pub fn richcompare<'py>(slf: &Descr<'py>, other: &Obj<'py>, op: CompareOp) -> PyResult<Obj<'py>> {
    let py = slf.py();
    if slf.dtype().num() == TypeNum::VString
        && (!matches!(op, CompareOp::Eq | CompareOp::Ne) || !other.get_type().is(slf.get_type()))
    {
        return Ok(py.NotImplemented().into_bound(py));
    }
    let Ok(other) = from_object(other, false) else {
        return Ok(py.NotImplemented().into_bound(py));
    };
    let (a, b) = (slf.dtype(), other.dtype());
    let castable = |from, to| can_cast_types(from, to, Casting::Safe);
    boolean(
        py,
        match op {
            CompareOp::Eq => a == b,
            CompareOp::Ne => a != b,
            CompareOp::Lt => !a.equiv(b) && castable(a, b),
            CompareOp::Le => castable(a, b),
            CompareOp::Gt => !a.equiv(b) && castable(b, a),
            CompareOp::Ge => castable(b, a),
        },
    )
}

/// Always true, even for a `dtype` of length 0.
pub fn truth(_slf: &Descr<'_>) -> PyResult<bool> {
    Ok(true)
}

/// Number of fields.
pub fn len(slf: &Descr<'_>) -> PyResult<usize> {
    Ok(super::fields(slf.dtype()).map_or(0, <[_]>::len))
}

/// `dtype * n`
pub fn repeat<'py>(slf: &Descr<'py>, n: isize) -> PyResult<Obj<'py>> {
    if n < 0 {
        return Err(PyValueError::new_err(format!(
            "Array length must be >= 0, not {n}"
        )));
    }
    Ok(from_object((slf, n).into_pyobject(slf.py())?.as_any(), false)?.into_any())
}

/// `dtype["field"]`, `dtype[0]`, `dtype[["a", "b"]]`
pub fn subscript<'py>(slf: &Descr<'py>, key: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let (Some(dict), Some(names)) = (fields_dict(slf)?, names_tuple(slf)?) else {
        return Err(PyKeyError::new_err(format!(
            "There are no fields in dtype {}.",
            slf.as_any().str()?.to_string_lossy()
        )));
    };
    let by_name = |name: &Obj<'py>| match dict.get_item(name)? {
        Some(field) => field.get_item(0),
        None => Err(PyKeyError::new_err(format!(
            "Field named {} not found.",
            name.repr()?.to_string_lossy()
        ))),
    };
    if key.is_instance_of::<PyString>() {
        return by_name(key);
    }
    if let Some(names) = list_of_strings(key) {
        return Ok(PyDescr::from_dtype(py, &field_subset(slf, &names)?).into_any());
    }
    let index = int_arg(key).map_err(|err| {
        if err.is_instance_of::<PyTypeError>(py) {
            PyTypeError::new_err(
                "Field key must be an integer field offset, single field name, or list of field names.",
            )
        } else {
            err
        }
    })?;
    let n = names.len() as isize;
    let position = if index < 0 { index + n } else { index };
    if !(0..n).contains(&position) {
        return Err(PyIndexError::new_err(format!(
            "Field index {index} out of range."
        )));
    }
    by_name(&names.get_item(position as usize)?)
}

/// The items of an exact `list` that has only strings in it.
pub fn list_of_strings<'py>(obj: &Obj<'py>) -> Option<Vec<Bound<'py, PyString>>> {
    obj.cast_exact::<PyList>()
        .ok()?
        .iter()
        .map(|item| item.cast_into().ok())
        .collect()
}

/// The dtype of `arr[["a", "b"]]`: some of the fields at their old offsets
/// (`arraydescr_field_subset_view`).
pub fn field_subset(slf: &Descr<'_>, names: &[Bound<'_, PyString>]) -> PyResult<DType> {
    let dtype = slf.dtype();
    let all = super::fields(dtype).unwrap_or_default();
    let mut fields: Vec<Field> = Vec::with_capacity(names.len());
    for name in names {
        let text = name.to_str()?;
        let is_title = |f: &Field| matches!(&f.title, Some(Title::Str(title)) if &**title == text);
        if all.iter().any(is_title) {
            return Err(PyKeyError::new_err(
                "cannot use field titles in multi-field index",
            ));
        }
        let Some(field) = all.iter().find(|f| &*f.name == text) else {
            return Err(PyKeyError::new_err(name.clone().unbind()));
        };
        if fields.iter().any(|f| f.name == field.name) {
            return Err(PyValueError::new_err(format!(
                "duplicate field of name {}",
                name.repr()?.to_string_lossy()
            )));
        }
        fields.push(field.clone());
    }
    let subset = DType::structured_unchecked(fields, dtype.itemsize(), 1, false);
    let flags = dtype.flags() | (subset.flags() & ItemFlags::NOT_TRIVIALLY_COPYABLE);
    Ok(subset.with_flags(flags))
}

/// `PyArray_DescrNewByteorder`
pub fn with_byteorder(slf: &Descr<'_>, change: ByteOrderChange) -> PyResult<DType> {
    let dtype = slf.dtype();
    if !dtype.num().is_legacy() {
        return Err(PyTypeError::new_err(
            "Cannot use DescrNewByteOrder for this new style DTypes.",
        ));
    }
    let swapped = dtype.new_byteorder(change);
    match HostData::of(dtype) {
        Some(host) if host.union_fields.is_some() => {
            let mut host = host.duplicate(slf.py());
            host.union_fields = host.union_fields.map(|fields| fields.new_byteorder(change));
            Ok(host.attach(&swapped))
        }
        _ => Ok(swapped),
    }
}

pub fn newbyteorder<'py>(slf: &Descr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.between("newbyteorder", 0, 1)?;
    let change = args
        .positional
        .first()
        .map_or(Ok(ByteOrderChange::Swap), byteorder_arg)?;
    Ok(PyDescr::from_dtype(slf.py(), &with_byteorder(slf, change)?).into_any())
}

pub fn class_getitem<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let args = args.one("__class_getitem__")?;
    let count = args.cast::<PyTuple>().map_or(1, |t| t.len());
    if count != 1 {
        let what = if count > 1 { "many" } else { "few" };
        return Err(PyTypeError::new_err(format!(
            "Too {what} arguments for {}",
            py_type_name(cls)
        )));
    }
    // SAFETY: returns a new reference or fails.
    unsafe {
        Bound::from_owned_ptr_or_err(cls.py(), ffi::Py_GenericAlias(cls.as_ptr(), args.as_ptr()))
    }
}

/// The byte order as `dtype.str` shows it: `<`, `>` or `|`.
fn explicit_byteorder(dtype: &DType) -> u8 {
    match dtype.byteorder() {
        ByteOrder::Native | ByteOrder::Explicit => ByteOrder::NATIVE_CHAR,
        ByteOrder::Swapped => ByteOrder::SWAPPED_CHAR,
        ByteOrder::NotApplicable => b'|',
    }
}

pub fn reduce<'py>(slf: &Descr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none("__reduce__")?;
    let py = slf.py();
    let dtype = slf.dtype();
    let num = dtype.num();
    if let Some(info) = dtype.vstring_info() {
        let build = imported!(py, "._core._internal", "_convert_to_stringdtype_kwargs")?;
        let coerce = info.coerce() as i32;
        return Ok(match na_object_of(py, info) {
            Some(na) => (build, (coerce, na)).into_pyobject(py)?.into_any(),
            None => (build, (coerce,)).into_pyobject(py)?.into_any(),
        });
    }
    let own_type = type_(slf)?;
    let class = super::DESCR_TYPE.bind(py);
    if num.is_user() && is_singleton(dtype) {
        // NumPy gives a state as well, which it sets on the shared instance. Without one, copies
        // are that instance here, too.
        return Ok((class, (own_type,)).into_pyobject(py)?.into_any());
    }
    let what = if num.is_user()
        || num == TypeNum::Void && !own_type.is(crate::scalar::builtin_type(num).bind(py))
    {
        own_type
    } else {
        let size = if num == TypeNum::Unicode {
            dtype.itemsize() / 4
        } else {
            dtype.itemsize()
        };
        PyString::new(py, &format!("{}{size}", dtype.kind() as char)).into_any()
    };
    let metadata = HostData::of(dtype)
        .and_then(|host| host.metadata.as_ref())
        .map(|m| m.bind(py).clone());
    let (version, extra) = match dtype.datetime_meta() {
        Some(meta) => {
            let unit = PyBytes::new(py, meta.unit.name().as_bytes());
            let extra =
                (metadata.unwrap_or(none(py)?), (unit, meta.num, 1, 1)).into_pyobject(py)?;
            (4, Some(extra.into_any()))
        }
        None => (if metadata.is_some() { 4 } else { 3 }, metadata),
    };
    let (size, alignment) = match num {
        TypeNum::String | TypeNum::Unicode | TypeNum::Void | TypeNum::User(_) => {
            (dtype.itemsize() as i64, dtype.alignment() as i64)
        }
        _ => (-1, -1),
    };
    // SAFETY: a live dtype object.
    let flags = unsafe { (*slf.as_descr_ptr()).flags } & !ItemFlags::NOT_TRIVIALLY_COPYABLE.0;
    let mut state = vec![
        integer(py, version)?,
        character(py, explicit_byteorder(dtype))?,
        subdtype(slf)?,
        names(slf)?,
        match fields_dict(slf)? {
            Some(dict) => dict.into_any(),
            None => none(py)?,
        },
        integer(py, size)?,
        integer(py, alignment)?,
        integer(py, flags as i64)?,
    ];
    state.extend(extra);
    Ok((class, (what, false, true), PyTuple::new(py, state)?)
        .into_pyobject(py)?
        .into_any())
}

fn bad_state(message: &str) -> PyErr {
    PyValueError::new_err(message.to_owned())
}

pub fn setstate<'py>(slf: &Descr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    args.no_keywords("__setstate__")?;
    if !slf.dtype().num().is_legacy() {
        return Err(PyRuntimeError::new_err(
            "Cannot unpickle new style DType without custom methods.",
        ));
    }
    if is_singleton(slf.dtype()) {
        return none(py);
    }
    let [state] = args.positional else {
        return Err(PySystemError::new_err("bad argument to internal function"));
    };
    let state = state
        .cast::<PyTuple>()
        .map_err(|_| PySystemError::new_err("bad argument to internal function"))?;
    let item = |i: usize| state.get_item(i);
    let nothing = none(py)?;
    // Older versions left out some of the entries.
    let (mut version, endian, subarray, mut names, fields, size, alignment, flags, metadata) =
        match state.len() {
            n @ 7..=9 => (
                item(0)?.extract::<i32>()?,
                item(1)?,
                item(2)?,
                item(3)?,
                item(4)?,
                item(5)?,
                item(6)?,
                if n > 7 { item(7)?.extract::<i64>()? } else { 0 },
                if n > 8 { item(8)? } else { nothing.clone() },
            ),
            6 => (
                item(0)?.extract::<i32>()?,
                item(1)?,
                item(2)?,
                nothing.clone(),
                item(3)?,
                item(4)?,
                item(5)?,
                0,
                nothing.clone(),
            ),
            5 => (
                0,
                item(0)?,
                item(1)?,
                nothing.clone(),
                item(2)?,
                item(3)?,
                item(4)?,
                0,
                nothing.clone(),
            ),
            _ => {
                return Err(bad_state(
                    "Invalid state while unpickling. Is the pickle corrupted or created with a newer NumPy version?",
                ));
            }
        };
    let (size, alignment) = (size.extract::<isize>()?, alignment.extract::<isize>()?);
    if !(0..=4).contains(&version) {
        return Err(bad_state(&format!(
            "can't handle version {version} of numpy.dtype pickle"
        )));
    }
    if version < 2 {
        // The names were stored in the dict under the key -1.
        names = match fields.cast::<PyDict>() {
            Ok(dict) => {
                let names = dict
                    .get_item(-1)?
                    .ok_or_else(|| PySystemError::new_err("names are missing"))?;
                dict.del_item(-1)?;
                names
            }
            Err(_) => nothing.clone(),
        };
        version = 1;
    }
    let endian = match (endian.cast::<PyString>(), endian.cast::<PyBytes>()) {
        (Ok(text), _) => text.to_str()?.as_bytes().to_vec(),
        (_, Ok(bytes)) => bytes.as_bytes().to_vec(),
        _ => {
            return Err(bad_state(
                "endian is not a string in Numpy dtype unpickling",
            ));
        }
    };
    let [endian] = endian[..] else {
        return Err(bad_state(
            "endian is not 1-char string in Numpy dtype unpickling",
        ));
    };
    if fields.is_none() != names.is_none() {
        return Err(bad_state(
            "inconsistent fields and names in Numpy dtype unpickling",
        ));
    }
    if !names.is_none() && !names.is_instance_of::<PyTuple>() {
        return Err(bad_state("non-tuple names in Numpy dtype unpickling"));
    }
    if !fields.is_none() && !fields.is_instance_of::<PyDict>() {
        return Err(bad_state("non-dict fields in Numpy dtype unpickling"));
    }
    // The order of this machine always becomes `=`, unlike in `newbyteorder`.
    let order = match endian {
        b'<' if cfg!(target_endian = "big") => ByteOrderChange::Little,
        b'>' if cfg!(target_endian = "little") => ByteOrderChange::Big,
        b'|' => ByteOrderChange::Ignore,
        _ => ByteOrderChange::Native,
    };

    let old = slf.dtype().clone();
    let num = old.num();
    let extended = matches!(num, TypeNum::String | TypeNum::Unicode | TypeNum::Void);
    // User-defined types only have functions for one size.
    let own_layout = (old.itemsize() as isize, old.alignment() as isize);
    if extended && (size < 0 || alignment < 0) || num.is_user() && (size, alignment) != own_layout {
        return Err(bad_state(
            "invalid size or alignment in Numpy dtype unpickling",
        ));
    }
    let (size, alignment) = if extended {
        (size as usize, alignment as usize)
    } else {
        (old.itemsize(), old.alignment())
    };
    // `signed char` flags of very old versions.
    let flags = if (-128..0).contains(&flags) {
        flags + 128
    } else {
        flags
    };
    let Ok(flags) = u64::try_from(flags) else {
        return Err(bad_state("incorrect value for flags variable (overflow)"));
    };
    let mut host = HostData::of(&old)
        .map(|host| host.duplicate(py))
        .unwrap_or_default();
    let mut dtype = old.clone();
    if !subarray.is_none() {
        dtype = unpickle_subarray(&subarray)?;
    } else if !fields.is_none() {
        let fields = unpickle_fields(names.cast::<PyTuple>()?, fields.cast::<PyDict>()?)?;
        if fields.iter().any(|f| f.offset + f.dtype.itemsize() > size) {
            return Err(bad_state(
                "field does not fit into the dtype in Numpy dtype unpickling",
            ));
        }
        let structured = DType::structured_unchecked(fields, size, alignment, false);
        if num == TypeNum::Void {
            dtype = structured;
        } else {
            host.union_fields = Some(structured);
        }
    } else {
        if extended {
            dtype = dtype.with_itemsize(size).with_alignment(alignment);
        }
        dtype = dtype.new_byteorder(order);
    }
    // Object flags are recomputed rather than trusted, because the memory
    // management depends on them.
    let mut new_flags = if version < 3 {
        dtype.flags()
    } else {
        ItemFlags(flags)
    };
    let object_flags = ItemFlags::REFCOUNT | ItemFlags::IS_POINTER | ItemFlags::NEEDS_INIT;
    new_flags = new_flags.without(object_flags) | (dtype.flags() & object_flags);
    new_flags |= dtype.flags() & ItemFlags::NOT_TRIVIALLY_COPYABLE;
    if matches!(dtype.detail(), Detail::Struct { .. }) && !dtype.needs_api() {
        new_flags = new_flags.without(ItemFlags::NEEDS_PYAPI);
    }
    dtype = dtype.with_flags(new_flags);

    let mut metadata = metadata;
    if num.is_datetime() {
        let parts = metadata
            .cast::<PyTuple>()
            .ok()
            .filter(|t| t.len() == 2)
            .cloned();
        let Some(parts) = parts else {
            return Err(bad_state(&format!(
                "Invalid datetime dtype (metadata, c_metadata): {}",
                metadata.repr()?.to_string_lossy()
            )));
        };
        dtype = dtype.with_datetime_meta(crate::datetime::convert::meta_from_tuple(
            &parts.get_item(1)?,
            true,
        )?);
        metadata = parts.get_item(0)?;
    }
    host.metadata = (!metadata.is_none()).then(|| metadata.unbind());
    // A dtype of its own, even if nothing changed.
    let dtype = host.attach(&dtype.with_flags(dtype.flags()));
    slf.replace_dtype(dtype);
    none(py)
}

fn unpickle_subarray(subarray: &Obj<'_>) -> PyResult<DType> {
    let parts = subarray.cast::<PyTuple>().ok().filter(|t| t.len() == 2);
    let Some((base, shape)) = parts.and_then(|t| Some((t.get_item(0).ok()?, t.get_item(1).ok()?)))
    else {
        return Err(bad_state("incorrect subarray in __setstate__"));
    };
    let base = base
        .cast::<PyDescr>()
        .map_err(|_| bad_state("incorrect subarray in __setstate__"))?;
    let shape: Dims = if let Ok(n) = shape.extract::<isize>() {
        Dims::from_slice(&[n])
    } else if let Ok(shape) = shape.extract::<Vec<isize>>() {
        Dims::from_vec(shape)
    } else {
        return Err(bad_state("incorrect subarray shape in __setstate__"));
    };
    DType::block(base.dtype().clone(), &shape).or_raise()
}

fn unpickle_fields(names: &Bound<'_, PyTuple>, fields: &Bound<'_, PyDict>) -> PyResult<Vec<Field>> {
    names
        .iter()
        .map(|name| {
            let field = fields
                .get_item(&name)?
                .and_then(|f| f.cast_into::<PyTuple>().ok())
                .filter(|f| matches!(f.len(), 2 | 3))
                .ok_or_else(|| PySystemError::new_err("bad argument to internal function"))?;
            // Python 2 pickled names as bytes.
            let text = match name.cast::<PyBytes>() {
                Ok(bytes) => String::from_utf8(bytes.as_bytes().to_vec())?,
                Err(_) => name.extract::<String>()?,
            };
            let descr = field.get_item(0)?;
            let descr = descr.cast::<PyDescr>()?;
            let title = match field.len() {
                3 => Some(title_from_object(&field.get_item(2)?)?),
                _ => None,
            };
            Ok(Field {
                name: text.into(),
                dtype: descr.dtype().clone(),
                offset: field.get_item(1)?.extract::<usize>()?,
                title,
            })
        })
        .collect()
}

/// `StringDType().na_object`
pub fn na_object<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let info = slf.dtype().vstring_info().expect("only on StringDType");
    na_object_of(slf.py(), info).ok_or_else(|| {
        PyAttributeError::new_err(format!(
            "'{}' object has no attribute 'na_object'",
            type_name_of(slf.as_any())
        ))
    })
}

/// `StringDType().coerce`
pub fn coerce<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    boolean(
        slf.py(),
        slf.dtype().vstring_info().is_some_and(|info| info.coerce()),
    )
}

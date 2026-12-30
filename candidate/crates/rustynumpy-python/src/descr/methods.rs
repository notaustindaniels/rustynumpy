//! Methods and attributes of `dtype` objects (`descriptor.c`, `hashdescr.c`).

use super::construct::{from_object, is_tuple_of_integers, title_from_object};
use super::{HostData, PyDescr};
use crate::array::element::na_object as na_object_of;
use crate::prelude::*;
use crate::support::convert::{byteorder_arg, int_arg, is_sequence};
use crate::support::{py_type_name, to_pyerr, type_name_of};
use pyo3::basic::CompareOp;
use pyo3::exceptions::*;
use pyo3::types::{PyInt, PyMappingProxy};
use rustynumpy_core::ErrorKind;
use rustynumpy_core::dtype::{
    ByteOrder, ByteOrderChange, Detail, Field, ItemFlags, Title, TitleKey, can_cast_types,
};
use std::ffi::{CStr, c_int, c_ulong};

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

/// `dtype.str` (`arraydescr_protocol_typestr_get`). It is the repr of a `StringDType`, which
/// asks the missing value for its own one each time (`stringdtype_repr`).
pub fn typestr<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let (py, dtype) = (slf.py(), slf.dtype());
    if let Some(info) = dtype.vstring_info()
        && let Some(missing) = na_object_of(py, info)
    {
        let end = match info.coerce() {
            true => ")",
            false => ", coerce=False)",
        };
        let start = PyString::new(py, "StringDType(na_object=");
        return start.add(missing.repr()?)?.add(end);
    }
    Ok(PyString::new(py, &dtype.typestr()).into_any())
}

pub fn name<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    imported!(slf.py(), "._core._dtype", "_name_get")?.call1((slf,))
}

/// `dtype.descr`, the description used by the array interface.
pub fn descr<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    if slf.dtype().any_fields().is_some() {
        return imported!(py, "._core._internal", "_array_descr")?.call1((slf,));
    }
    Ok(PyList::new(py, [("", typestr(slf)?)])?.into_any())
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
        dtype.has_subarray() || dtype.any_fields().map_or(dtype.is_native(), fields_native);
    boolean(slf.py(), native)
}

fn fields_native(fields: &[Field]) -> bool {
    fields.iter().all(|f| {
        let native = || {
            f.dtype
                .any_fields()
                .map_or(f.dtype.is_native(), fields_native)
        };
        f.dtype.has_subarray() || native()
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

/// The dict behind `dtype.fields`, keyed by names and titles (see [`TitleKey`]). `None`
/// without fields.
pub fn fields_dict<'py>(slf: &Descr<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
    let py = slf.py();
    if crate::capi::modern::external(slf.get_type_ptr()) || slf.dtype().num() == TypeNum::VString {
        return Ok(None);
    }
    // SAFETY: all other built-in descriptors have the legacy cache.
    let cache = unsafe { &raw mut (&mut (*slf.as_descr_ptr()).details.legacy).fields };
    // SAFETY: the cache is null or owns a dict.
    unsafe {
        if !(*cache).is_null() {
            return Ok(Some(
                Bound::from_borrowed_ptr(py, *cache).cast_into_unchecked(),
            ));
        }
    }
    // The titles can be any objects, which have a chance to change the dtype here.
    let dtype = slf.dtype().clone();
    let Some(fields) = dtype.any_fields() else {
        return Ok(None);
    };
    let dict = PyDict::new(py);
    for field in fields {
        let tuple = field_tuple(py, field)?;
        if field.title_key == TitleKey::First {
            dict.set_item(tuple.get_item(2)?, &tuple)?;
        }
        // The object that is also in the tuple of names, which makes pickles smaller.
        dict.set_item(PyString::intern(py, &field.name), &tuple)?;
        if field.title_key == TitleKey::Last {
            dict.set_item(tuple.get_item(2)?, &tuple)?;
        }
    }
    // SAFETY: fills the cache if it is still empty. It takes over a reference.
    unsafe {
        if (*cache).is_null() && dtype.ptr_eq(slf.dtype()) {
            *cache = dict.clone().into_ptr();
        }
    }
    Ok(Some(dict))
}

/// `dtype.names`, or `None` without fields.
pub fn names_tuple<'py>(slf: &Descr<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
    let py = slf.py();
    if crate::capi::modern::external(slf.get_type_ptr()) || slf.dtype().num() == TypeNum::VString {
        return Ok(None);
    }
    // SAFETY: all other built-in descriptors have the legacy cache.
    let cache = unsafe { &raw mut (&mut (*slf.as_descr_ptr()).details.legacy).names };
    // SAFETY: the cache is null or owns a tuple.
    unsafe {
        if !(*cache).is_null() {
            return Ok(Some(
                Bound::from_borrowed_ptr(py, *cache).cast_into_unchecked(),
            ));
        }
    }
    let Some(fields) = slf.dtype().any_fields() else {
        return Ok(None);
    };
    // Interned like names in source code, so that lookups are quick.
    let names = PyTuple::new(py, fields.iter().map(|f| PyString::intern(py, &f.name)))?;
    // SAFETY: fills the empty cache, which takes over a reference.
    unsafe { *cache = names.clone().into_ptr() };
    Ok(Some(names))
}

#[allow(clippy::mut_from_ref)]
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
    let Some(value) = value else {
        return Err(PyAttributeError::new_err(
            "Cannot delete dtype names attribute",
        ));
    };
    let Some(fields) = slf.dtype().any_fields() else {
        return Err(PyValueError::new_err("there are no fields defined"));
    };
    let len = fields.len();
    if !is_sequence(value) || value.len().ok() != Some(len) {
        // As in C, an error from `len()` itself is replaced.
        return Err(PyValueError::new_err(format!(
            "must replace all names at once with a sequence of length {len}"
        )));
    }
    let mut names = Vec::with_capacity(len);
    for i in 0..len {
        let item = value.get_item(i)?;
        let Ok(name) = item.cast::<PyString>() else {
            return Err(PyValueError::new_err(format!(
                "item #{i} of names is of type {} and not string",
                type_name_of(&item)
            )));
        };
        names.push(name.to_str()?.into());
    }
    slf.replace_dtype(slf.dtype().with_field_names(&names).or_raise()?);
    Ok(())
}

pub fn repr<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    if crate::capi::modern::external(slf.get_type_ptr()) || slf.dtype().num() == TypeNum::VString {
        return typestr(slf);
    }
    imported!(slf.py(), "._core._dtype", "__repr__")?.call1((slf,))
}

pub fn str<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    if crate::capi::modern::external(slf.get_type_ptr()) || slf.dtype().num() == TypeNum::VString {
        return typestr(slf);
    }
    imported!(slf.py(), "._core._dtype", "__str__")?.call1((slf,))
}

/// The hash of a tuple with everything that counts, which is kept until the dtype is changed.
/// Type numbers, units and metadata do not.
pub fn hash(slf: &Descr<'_>) -> PyResult<isize> {
    let py = slf.py();
    let obj = slf.as_descr_ptr();
    // SAFETY: a live object.
    let known = unsafe { (*obj).hash };
    if known != -1 {
        return Ok(known);
    }
    let items = PyList::empty(py);
    match slf.dtype().vstring_info() {
        Some(info) => {
            items.append(i32::from(info.coerce()))?;
            if let Some(missing) = na_object_of(py, info) {
                items.append(missing)?;
            }
        }
        None => add_hashed_items(slf.dtype(), &items)?,
    }
    let hash = items.to_tuple().hash()?;
    // SAFETY: as above.
    unsafe { (*obj).hash = hash };
    Ok(hash)
}

/// `_array_descr_walk`: one flat list for the dtype and all its parts.
fn add_hashed_items<'py>(dtype: &DType, items: &Bound<'py, PyList>) -> PyResult<()> {
    let py = items.py();
    let mut dtype = dtype;
    while let Some((base, shape)) = dtype.subarray_info()
        && dtype.any_fields().is_none()
    {
        for len in shape {
            items.append(len)?;
        }
        dtype = base;
    }
    if let Some(fields) = dtype.any_fields() {
        for field in fields {
            items.append(&*field.name)?;
            add_hashed_items(&field.dtype, items)?;
            items.append(field.offset)?;
            if let Some(title) = &field.title {
                items.append(title_object(py, title))?;
            }
        }
    } else {
        items.append(PyBytes::new(py, &[dtype.kind()]))?;
        items.append(PyBytes::new(py, &[explicit_byteorder(dtype)]))?;
        items.append(super::visible_flags(dtype).0)?;
        items.append(dtype.itemsize())?;
        items.append(dtype.alignment())?;
    }
    Ok(())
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
    Ok(slf.dtype().any_fields().map_or(0, <[_]>::len))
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

/// The dtype of `arr[["a", "b"]]`: some of the fields at their old offsets.
pub fn field_subset(slf: &Descr<'_>, names: &[Bound<'_, PyString>]) -> PyResult<DType> {
    let texts = names.iter().map(|name| name.to_str());
    let texts = texts.collect::<PyResult<Vec<_>>>()?;
    let subset = |n: usize| slf.dtype().select_fields(&texts[..n]);
    subset(names.len()).map_err(|error| {
        // NumPy shows the first wrong name like it is given, for example as `np.str_('a')`.
        let wrong = (0..names.len()).find(|&i| subset(i + 1).is_err());
        match (error.kind(), wrong) {
            (ErrorKind::Key, Some(i)) if error.message() == texts[i] => {
                PyKeyError::new_err(names[i].clone().unbind())
            }
            (ErrorKind::Value, Some(i)) => match names[i].repr() {
                Ok(name) => PyValueError::new_err(format!("duplicate field of name {name}")),
                Err(error) => error,
            },
            _ => to_pyerr(error),
        }
    })
}

/// Whether a dtype and all its parts are of the old style.
fn is_legacy(mut dtype: &DType) -> bool {
    while let Some((base, _)) = dtype.subarray_info() {
        dtype = base;
    }
    match dtype.detail() {
        Detail::Struct { fields } => fields.iter().all(|field| is_legacy(&field.dtype)),
        _ => dtype.num().is_legacy(),
    }
}

/// `PyArray_DescrNewByteorder`
pub fn with_byteorder(slf: &Descr<'_>, change: ByteOrderChange) -> PyResult<DType> {
    let dtype = slf.dtype();
    if !is_legacy(dtype) {
        return Err(PyTypeError::new_err(
            "Cannot use DescrNewByteOrder for this new style DTypes.",
        ));
    }
    Ok(dtype.new_byteorder(change))
}

pub fn newbyteorder<'py>(slf: &Descr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.between("newbyteorder", 0, 1)?;
    let change = args
        .positional
        .first()
        .map_or(Ok(ByteOrderChange::Swap), byteorder_arg)?;
    Ok(PyDescr::from_dtype(slf.py(), &with_byteorder(slf, change)?).into_any())
}

pub fn class_getitem<'py>(cls: &Bound<'py, PyType>, item: &Obj<'py>) -> PyResult<Obj<'py>> {
    let count = item.cast::<PyTuple>().map_or(1, |items| items.len());
    if count != 1 {
        let what = if count > 1 { "many" } else { "few" };
        return Err(PyTypeError::new_err(format!(
            "Too {what} arguments for {}",
            py_type_name(cls)
        )));
    }
    // SAFETY: returns a new reference or fails.
    unsafe {
        Bound::from_owned_ptr_or_err(cls.py(), ffi::Py_GenericAlias(cls.as_ptr(), item.as_ptr()))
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

pub fn reduce<'py>(slf: &Descr<'py>, _args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let dtype = slf.dtype();
    let num = dtype.num();
    if !num.is_legacy() {
        return Err(PyRuntimeError::new_err(
            "Custom dtypes cannot use the default pickle implementation for NumPy dtypes. Add a custom pickle \
             implementation to the DType to avoid this error",
        ));
    }
    let own_type = slf.getattr(intern!(py, "type"))?;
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
    args.no_keywords("dtype.__setstate__")?;
    let old = &slf.dtype().clone();
    let num = old.num();
    if !num.is_legacy() {
        return Err(PyRuntimeError::new_err(
            "Cannot unpickle new style DType without custom methods.",
        ));
    }
    if is_singleton(old) {
        return none(py);
    }
    let state = match args.positional {
        [state] => state.cast::<PyTuple>().ok(),
        _ => None,
    };
    let state =
        state.ok_or_else(|| PyTypeError::new_err("the state of a dtype must be a tuple"))?;
    // An instance of a derived class could make up its items when it is asked for them, and then
    // nobody has them any more. In a tuple of our own they stay alive until the end.
    let state = state.get_slice(0, state.len());
    let non_dict_fields = || bad_state("non-dict fields in Numpy dtype unpickling");
    // Older versions left out some of the entries.
    let tuple = PyTuple::new(py, [&state])?;
    let nothing = none(py)?;
    let [
        mut endian,
        mut subarray,
        mut names,
        mut fields,
        mut metadata,
    ] = [nothing.as_ptr(); 5];
    // The compiler cannot check that these types fit to the formats.
    let (mut version, mut flags): (c_int, c_ulong) = (0, 0);
    let (mut size, mut alignment): (isize, isize) = (-1, -1);
    // SAFETY: the pointers fit to the formats. The objects are borrowed from the state.
    let parsed = unsafe {
        let mut parse = |format: &CStr| {
            ffi::PyArg_ParseTuple(
                tuple.as_ptr(),
                format.as_ptr(),
                &raw mut version,
                &raw mut endian,
                &raw mut subarray,
                &raw mut names,
                &raw mut fields,
                &raw mut size,
                &raw mut alignment,
                &raw mut flags,
                &raw mut metadata,
            )
        };
        match state.len() {
            9 => parse(c"(iOOOOnnkO):__setstate__"),
            8 => parse(c"(iOOOOnnk):__setstate__"),
            7 => parse(c"(iOOOOnn):__setstate__"),
            6 => ffi::PyArg_ParseTuple(
                tuple.as_ptr(),
                c"(iOOOnn):__setstate__".as_ptr(),
                &raw mut version,
                &raw mut endian,
                &raw mut subarray,
                &raw mut fields,
                &raw mut size,
                &raw mut alignment,
            ),
            5 => ffi::PyArg_ParseTuple(
                tuple.as_ptr(),
                c"(OOOnn):__setstate__".as_ptr(),
                &raw mut endian,
                &raw mut subarray,
                &raw mut fields,
                &raw mut size,
                &raw mut alignment,
            ),
            _ => {
                return Err(bad_state(
                    "Invalid state while unpickling. Is the pickle corrupted or created with a newer NumPy version?",
                ));
            }
        }
    };
    if parsed == 0 {
        return Err(PyErr::fetch(py));
    }
    // SAFETY: borrowed references to live objects.
    let [endian, subarray, mut names, fields, metadata] =
        [endian, subarray, names, fields, metadata]
            .map(|obj| unsafe { Bound::from_borrowed_ptr(py, obj) });
    if !(0..=4).contains(&version) {
        return Err(bad_state(&format!(
            "can't handle version {version} of numpy.dtype pickle"
        )));
    }
    if version < 2 {
        // The names were stored in the dict under the key -1.
        names = match fields.is_none() {
            true => none(py)?,
            false => {
                let dict = fields.cast::<PyDict>().map_err(|_| non_dict_fields())?;
                let missing = || bad_state("missing names in Numpy dtype unpickling");
                let names = dict.get_item(-1)?.ok_or_else(missing)?;
                dict.del_item(-1)?;
                names
            }
        };
    }
    let endian = if endian.is_instance_of::<PyString>() {
        endian.call_method1(intern!(py, "encode"), ("ascii",))?
    } else {
        endian
    };
    let Ok(endian) = endian.cast::<PyBytes>() else {
        return Err(bad_state(
            "endian is not a string in Numpy dtype unpickling",
        ));
    };
    let &[endian] = endian.as_bytes() else {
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
        return Err(non_dict_fields());
    }

    let subarray = (!subarray.is_none())
        .then(|| unpickle_subarray(&subarray))
        .transpose()?;
    let own_layout = (old.itemsize() as isize, old.alignment() as isize);
    if !num.is_flexible() && !num.is_user() {
        (size, alignment) = own_layout;
    }
    let invalid_layout = || bad_state("invalid size or alignment in Numpy dtype unpickling");
    let is_alignment = alignment == 0 || alignment > 0 && alignment.count_ones() == 1;
    // User-defined types only have functions for one size.
    if !(0..=c_int::MAX as isize).contains(&size)
        || !is_alignment
        || alignment > 1 << 16
        || num.is_user() && (size, alignment) != own_layout
    {
        return Err(invalid_layout());
    }
    let (size, alignment) = (size as usize, alignment as usize);
    let structured = match fields.cast::<PyDict>() {
        Ok(fields) => Some(unpickle_fields(names.cast::<PyTuple>()?, fields)?),
        // Without fields in the state, those from before stay.
        Err(_) => old.any_fields().map(<[_]>::to_vec),
    }
    .map(|fields| DType::from_layout(fields, size, alignment, ItemFlags::default()))
    .transpose()
    .or_raise()?;
    let mut host = HostData::of(old)
        .map(|host| host.duplicate(py))
        .unwrap_or_default();
    let is_packed = structured.as_ref().is_none_or(DType::is_packed);
    let mut dtype = match structured {
        Some(structured) if num == TypeNum::Void && subarray.is_none() => structured,
        structured => {
            let byteorder = match endian {
                _ if DType::builtin_ref(num).byteorder() == ByteOrder::NotApplicable => {
                    ByteOrder::NotApplicable
                }
                b'|' => ByteOrder::NotApplicable,
                ByteOrder::SWAPPED_CHAR => ByteOrder::Swapped,
                _ => ByteOrder::Native,
            };
            let plain = if let Some(block) = subarray {
                if block.itemsize() != size {
                    return Err(invalid_layout());
                }
                block.with_alignment(alignment)
            } else {
                if num == TypeNum::Unicode && !size.is_multiple_of(4) {
                    return Err(invalid_layout());
                }
                DType::builtin(num)
                    .with_itemsize(size)
                    .with_byteorder(byteorder)
            };
            match structured.as_ref().and_then(DType::fields) {
                Some(fields) => plain.with_union_fields(fields).or_raise()?,
                None => plain,
            }
        }
    };
    let mut flags = match flags as i64 {
        // They were not stored.
        _ if version < 3 && dtype.has_refs() => ItemFlags::OBJECT,
        _ if version < 3 => ItemFlags::NONE,
        // Very old versions stored a `signed char`.
        flags @ -128..0 => ItemFlags((flags + 128) as u64),
        flags => ItemFlags(flags as u64),
    };
    if !is_packed {
        flags |= ItemFlags::NOT_TRIVIALLY_COPYABLE;
    }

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
    if slf.is_used() {
        // NumPy takes the memory of the arrays for something else from now on.
        return Err(bad_state(
            "cannot set the state of a dtype that arrays use already",
        ));
    }
    slf.replace_dtype(host.attach(&dtype.with_flags(flags)));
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
    // SAFETY: a protocol check on a live object.
    let shape: Dims = if unsafe { ffi::PyNumber_Check(shape.as_ptr()) } != 0 {
        let n = shape.py().get_type::<PyInt>().call1((shape,))?;
        Dims::from_slice(&[n.extract()?])
    } else if is_tuple_of_integers(&shape) {
        Dims::from_vec(shape.extract()?)
    } else {
        return Err(bad_state("incorrect subarray shape in __setstate__"));
    };
    DType::block_descriptor(base.dtype().clone(), &shape).or_raise()
}

fn unpickle_fields(names: &Bound<'_, PyTuple>, fields: &Bound<'_, PyDict>) -> PyResult<Vec<Field>> {
    let keys = fields.keys();
    // Python 2 pickled names as bytes. NumPy makes a new dict in this case.
    let is_new = !names.iter().all(|name| name.is_instance_of::<PyString>());
    names
        .iter()
        .map(|name| {
            let missing = || bad_state("missing field in Numpy dtype unpickling");
            let field = fields.get_item(&name)?.ok_or_else(missing)?;
            let invalid = || bad_state("invalid field in Numpy dtype unpickling");
            let field = field.cast::<PyTuple>().map_err(|_| invalid())?;
            let position = |key: &Obj<'_>| {
                let is_key = fields.contains(key).unwrap_or(false);
                is_key.then(|| keys.index(key).ok()).flatten()
            };
            let (title, title_key) = match field.len() {
                2 => (None, TitleKey::None),
                3 => {
                    let title = field.get_item(2)?;
                    let title_key = match position(&title) {
                        Some(_) if is_new => TitleKey::None,
                        Some(first) if Some(first) < position(&name) => TitleKey::First,
                        Some(_) => TitleKey::Last,
                        None => TitleKey::None,
                    };
                    (Some(title_from_object(&title)?), title_key)
                }
                _ => return Err(invalid()),
            };
            let name = match name.is_instance_of::<PyBytes>() {
                true => name.call_method1(intern!(name.py(), "decode"), ("ascii",))?,
                false => name,
            };
            Ok(Field {
                name: name.extract::<String>()?.into(),
                dtype: field.get_item(0)?.cast::<PyDescr>()?.dtype().clone(),
                offset: field.get_item(1)?.extract::<usize>()?,
                title,
                title_key,
            })
        })
        .collect()
}

/// `StringDType().__reduce__()`
pub fn reduce_string_dtype<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let info = slf.dtype().vstring_info().expect("only on StringDType");
    let build = imported!(py, "._core._internal", "_convert_to_stringdtype_kwargs")?;
    let coerce = info.coerce() as i32;
    Ok(match na_object_of(py, info) {
        Some(na) => (build, (coerce, na)).into_pyobject(py)?.into_any(),
        None => (build, (coerce,)).into_pyobject(py)?.into_any(),
    })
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

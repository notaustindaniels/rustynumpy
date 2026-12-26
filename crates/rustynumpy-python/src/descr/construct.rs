//! Creating dtypes from Python objects (`descriptor.c`).

use super::{AbstractClass, DT_LEGACY, HostData, class_of_object, class_storage};
use crate::datetime::convert::from_kernel;
use crate::prelude::*;
use crate::scalar;
use crate::support::convert::{c_int_arg, int_arg, shape_arg, short_repr, visible_deprecation};
use crate::support::{Recursion, foreign, type_name_of};
use pyo3::exceptions::{
    PyRuntimeError, PySystemError, PyTypeError, PyUnicodeDecodeError, PyValueError,
};
use pyo3::types::{PyFloat, PyInt};
use rustynumpy_core::datetime::meta::parse_dtype_from_datetime_typestr;
use rustynumpy_core::dtype::{
    ByteOrder, ByteOrderChange, DTypeClass, Detail, ItemFlags, StructBuilder, Title,
    requested_class,
};
use rustynumpy_core::object::HostObject;
use rustynumpy_core::vstring::{Missing, Nan, VStringInfo};
use std::sync::{Arc, Mutex};

/// `np.dtype(obj)` (`_convert_from_any`). With `align`, structured dtypes are
/// laid out like C structs.
pub fn from_object<'py>(obj: &Obj<'py>, align: bool) -> PyResult<Descr<'py>> {
    let py = obj.py();
    if let Ok(descr) = obj.cast::<PyDescr>() {
        return Ok(descr.clone());
    }
    if obj.is_none() {
        return Ok(PyDescr::builtin(py, TypeNum::Double));
    }
    if let Ok(ty) = obj.cast::<PyType>() {
        return from_type(ty);
    }
    if let Ok(text) = obj.cast::<PyString>() {
        return from_str(text, align);
    }
    if obj.is_instance_of::<PyBytes>() {
        // SAFETY: decodes as UTF-8, returning a new `str` or failing.
        let text = unsafe {
            Bound::from_owned_ptr_or_err(
                py,
                ffi::PyUnicode_FromEncodedObject(obj.as_ptr(), std::ptr::null(), std::ptr::null()),
            )
        };
        let text = text.map_err(|err| {
            if err.is_instance_of::<PyUnicodeDecodeError>(py) {
                PyTypeError::new_err("data type not understood")
            } else {
                err
            }
        })?;
        return from_str(text.cast::<PyString>()?, align);
    }
    if let Ok(tuple) = obj.cast::<PyTuple>() {
        let _guard = Recursion::enter(
            py,
            c" while trying to convert the given data type from a tuple object",
        )?;
        return from_tuple(tuple, align);
    }
    if let Ok(list) = obj.cast::<PyList>() {
        let _guard = Recursion::enter(
            py,
            c" while trying to convert the given data type from a list object",
        )?;
        return from_field_list(list, align);
    }
    if is_dict(obj) {
        let _guard = Recursion::enter(
            py,
            c" while trying to convert the given data type from a dict object",
        )?;
        return from_dict(obj, align);
    }
    if obj.is_instance_of::<PyArray>() {
        return Err(PyTypeError::new_err(
            "Cannot construct a dtype from an array",
        ));
    }
    if let Some(descr) = from_dtype_attr(obj)? {
        return Ok(descr);
    }
    if let Some(descr) = from_ctypes_type(&obj.get_type())? {
        return Ok(descr);
    }
    Err(PyTypeError::new_err(format!(
        "Cannot interpret '{}' as a data type",
        obj.repr()?.to_string_lossy()
    )))
}

/// A dict or a `mappingproxy`.
fn is_dict(obj: &Obj<'_>) -> bool {
    // SAFETY: only compares addresses.
    obj.is_instance_of::<PyDict>()
        || unsafe { ffi::Py_TYPE(obj.as_ptr()) == &raw mut ffi::PyDictProxy_Type }
}

/// The dtype of an object that has one (`_try_convert_from_dtype_attr`).
fn from_dtype_attr<'py>(obj: &Obj<'py>) -> PyResult<Option<Descr<'py>>> {
    let py = obj.py();
    let (name, attr) = match obj.getattr_opt(intern!(py, "__numpy_dtype__"))? {
        Some(attr) => ("__numpy_dtype__", attr),
        None => match obj.getattr_opt(intern!(py, "dtype"))? {
            Some(attr) => ("dtype", attr),
            None => return Ok(None),
        },
    };
    if let Ok(descr) = attr.cast::<PyDescr>() {
        return Ok(Some(descr.clone()));
    }
    // A property of a class rather than a dtype.
    if obj.is_instance_of::<PyType>() && attr.hasattr("__get__")? {
        return Ok(None);
    }
    Err(PyValueError::new_err(format!(
        "Could not convert {} to a NumPy dtype (via `.{name}` value {}).",
        obj.repr()?.to_string_lossy(),
        attr.repr()?.to_string_lossy()
    )))
}

/// `_try_convert_from_ctypes_type`
fn from_ctypes_type<'py>(ty: &Bound<'py, PyType>) -> PyResult<Option<Descr<'py>>> {
    let py = ty.py();
    let check = || {
        imported!(py, "._core._internal", "npy_ctypes_check")?
            .call1((ty,))?
            .is_truthy()
    };
    // Without a working `ctypes` nothing can be one of its types.
    if !check().unwrap_or(false) {
        return Ok(None);
    }
    let descr = imported!(py, "._core._dtype_ctypes", "dtype_from_ctypes_type")?.call1((ty,))?;
    match descr.cast_into::<PyDescr>() {
        Ok(descr) => Ok(Some(descr)),
        Err(_) => Err(PySystemError::new_err("bad argument to internal function")),
    }
}

/// `_convert_from_type`
fn from_type<'py>(ty: &Bound<'py, PyType>) -> PyResult<Descr<'py>> {
    let py = ty.py();
    let ptr = ty.as_type_ptr();
    // SAFETY: a comparison and a subclass check on valid types.
    let num = unsafe {
        if ffi::PyType_IsSubtype(ptr, scalar::GENERIC.as_ptr()) != 0 {
            return from_scalar_type(ty);
        }
        if ptr == &raw mut ffi::PyLong_Type {
            TypeNum::INTP
        } else if ptr == &raw mut ffi::PyFloat_Type {
            TypeNum::Double
        } else if ptr == &raw mut ffi::PyComplex_Type {
            TypeNum::CDouble
        } else if ptr == &raw mut ffi::PyBool_Type {
            TypeNum::Bool
        } else if ptr == &raw mut ffi::PyBytes_Type {
            TypeNum::String
        } else if ptr == &raw mut ffi::PyUnicode_Type {
            TypeNum::Unicode
        } else if ptr == &raw mut ffi::PyMemoryView_Type {
            TypeNum::Void
        } else {
            if ptr != &raw mut ffi::PyBaseObject_Type {
                if let Some(descr) = from_dtype_attr(ty.as_any())? {
                    return Ok(descr);
                }
                if let Some(descr) = from_ctypes_type(ty)? {
                    return Ok(descr);
                }
            }
            TypeNum::Object
        }
    };
    Ok(PyDescr::builtin(py, num))
}

/// The dtype of an array scalar type or a subclass of one
/// (`PyArray_DescrFromTypeObject`).
pub fn from_scalar_type<'py>(ty: &Bound<'py, PyType>) -> PyResult<Descr<'py>> {
    let py = ty.py();
    let ptr = ty.as_type_ptr();
    if let Some(num) = scalar::exact_typenum(ptr) {
        return Ok(PyDescr::builtin(py, num));
    }
    let is = |types: &[&crate::support::StaticType]| types.iter().any(|t| t.as_ptr() == ptr);
    let abstract_type = if is(&[&scalar::NUMBER, &scalar::INEXACT, &scalar::FLOATING]) {
        "Converting `np.inexact` or `np.floating` to a dtype not allowed"
    } else if is(&[&scalar::COMPLEX_FLOATING]) {
        "Converting `np.complex` to a dtype is not allowed."
    } else if is(&[&scalar::INTEGER, &scalar::SIGNED_INTEGER]) {
        "Converting 'np.integer' or 'np.signedinteger' to a dtype is not allowed"
    } else if is(&[&scalar::UNSIGNED_INTEGER]) {
        "Converting `np.unsignedinteger` to a dtype is not allowed"
    } else if is(&[&scalar::CHARACTER]) {
        "Converting `np.character` to a dtype is not allowed"
    } else if is(&[&scalar::GENERIC, &scalar::FLEXIBLE]) {
        "Converting `np.generic` to a dtype is not allowed."
    } else {
        ""
    };
    if !abstract_type.is_empty() {
        return Err(PyTypeError::new_err(abstract_type));
    }
    // SAFETY: valid types.
    if unsafe { ffi::PyType_IsSubtype(ptr, scalar::builtin_type(TypeNum::Void).as_ptr()) } != 0 {
        if let Some(attr) = ty.getattr_opt(intern!(py, "dtype"))?
            && !attr.is_instance_of::<PyDescr>()
            && !attr.hasattr("__get__")?
        {
            return Err(PyValueError::new_err(format!(
                "`.dtype` attribute {} is not a valid dtype instance",
                attr.repr()?.to_string_lossy()
            )));
        }
        let host = HostData {
            typeobj: Some(ty.clone().unbind()),
            ..HostData::default()
        };
        return Ok(PyDescr::from_dtype(
            py,
            &host.attach(DType::builtin_ref(TypeNum::Void)),
        ));
    }
    // Other subclasses are treated like the class they derive from.
    let mro = ty.mro();
    if mro.len() < 2 {
        return Ok(PyDescr::builtin(py, TypeNum::Object));
    }
    let parent = mro.get_item(1)?.cast_into::<PyType>()?;
    // SAFETY: valid types.
    if unsafe { ffi::PyType_IsSubtype(parent.as_type_ptr(), scalar::GENERIC.as_ptr()) } == 0 {
        return Ok(PyDescr::builtin(py, TypeNum::Object));
    }
    from_scalar_type(&parent)
}

/// Names of types that `np.dtype` accepts, set by `_core.numerictypes`.
static TYPE_DICT: Mutex<Option<Py<PyDict>>> = Mutex::new(None);

/// `set_typeDict(dict)`
pub fn set_type_dict<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let dict = args.one("set_typeDict")?.cast::<PyDict>()?.clone().unbind();
    *TYPE_DICT.lock().expect("not poisoned") = Some(dict);
    Ok(py.None().into_bound(py))
}

/// Whether a string describes several fields or a repetition, which Python code
/// parses (`_check_for_commastring`).
fn is_comma_string(text: &[u8]) -> bool {
    let body = match text {
        [b'<' | b'>' | b'|' | b'=', rest @ ..] => rest,
        text => text,
    };
    if body.first().is_some_and(u8::is_ascii_digit) || body.starts_with(b"()") {
        return true;
    }
    let mut depth = 0;
    for byte in text {
        match byte {
            b',' if depth == 0 => return true,
            b'[' => depth += 1,
            b']' => depth -= 1,
            _ => {}
        }
    }
    false
}

/// What `strtol` makes of the digits in "S10": spaces and a sign are allowed.
fn parse_size(text: &str) -> Option<i64> {
    let text = text.trim_start_matches([' ', '\t', '\n', '\r', '\x0b', '\x0c']);
    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let magnitude = digits.parse::<i64>().unwrap_or(i64::MAX);
    Some(if text.starts_with('-') {
        -magnitude
    } else {
        magnitude
    })
}

/// `_convert_from_str`
fn from_str<'py>(obj: &Bound<'py, PyString>, align: bool) -> PyResult<Descr<'py>> {
    let py = obj.py();
    let text = obj.to_str()?;
    let not_understood = || -> PyResult<Descr<'py>> {
        Err(PyTypeError::new_err(format!(
            "data type {} not understood",
            obj.repr()?.to_string_lossy()
        )))
    };
    if text.is_empty() {
        return not_understood();
    }
    if is_comma_string(text.as_bytes()) {
        let parsed = imported!(py, "._core._internal", "_commastring")?.call1((obj,))?;
        return if parsed.cast::<PyTuple>().is_ok_and(|t| t.len() == 2) {
            from_object(&parsed, align)
        } else if let Ok(list) = parsed.cast::<PyList>()
            && !list.is_empty()
        {
            from_dtype_list(list, align)
        } else {
            Err(PyRuntimeError::new_err(
                "_commastring should return a tuple with len == 2, or a list with len >= 1",
            ))
        };
    }
    let (order, body) = match text.as_bytes()[0] {
        ByteOrder::NATIVE_CHAR | b'=' | b'|' => (ByteOrderChange::Native, &text[1..]),
        b'<' => (ByteOrderChange::Little, &text[1..]),
        b'>' => (ByteOrderChange::Big, &text[1..]),
        _ => (ByteOrderChange::Native, text),
    };
    let ordered = |dtype: &DType| {
        let dtype = match order {
            ByteOrderChange::Native => dtype.clone(),
            order => dtype.new_byteorder(order),
        };
        Ok(PyDescr::from_dtype(py, &dtype))
    };
    if body.is_empty() {
        return not_understood();
    }
    if is_datetime_string(body) {
        let parsed = parse_dtype_from_datetime_typestr(body.as_bytes())
            .map_err(crate::datetime::convert::to_pyerr)?;
        let meta = from_kernel(parsed.meta);
        return ordered(&match parsed.kind {
            crate::datetime::convert::TimeKind::Datetime => DType::datetime64(meta),
            crate::datetime::convert::TimeKind::Timedelta => DType::timedelta64(meta),
        });
    }
    if let Some(dtype) = match body.len() {
        1 => match body.as_bytes()[0] {
            b'c' => Some(char_dtype()),
            // The C code cannot tell a type number from a character.
            num @ 0..25 => TypeNum::from_number(num.into()).map(DType::builtin),
            code => TypeNum::from_char(code).map(DType::builtin),
        },
        _ => match body
            .is_char_boundary(1)
            .then(|| parse_size(&body[1..]))
            .flatten()
        {
            Some(size) if !(0..=i32::MAX as i64).contains(&size) => return not_understood(),
            Some(size) => match (body.as_bytes()[0], size as usize) {
                (b'S', n) => Some(DType::bytes(n)),
                (b'U', n) if n > i32::MAX as usize / 4 => return not_understood(),
                (b'U', n) => Some(DType::unicode(n)),
                (b'V', n) => Some(DType::void(n)),
                (kind, n) => from_kind_and_size(kind, n).map(DType::builtin),
            },
            None => None,
        },
    } {
        return ordered(&dtype);
    }
    // Everything else is looked up by name.
    let dict = TYPE_DICT
        .lock()
        .expect("not poisoned")
        .as_ref()
        .map(|dict| dict.clone_ref(py).into_bound(py));
    let Some(dict) = dict else {
        return not_understood();
    };
    if let Some(item) = dict.get_item(obj)? {
        return from_object(&item, align);
    }
    if matches!(
        body,
        "int0" | "uint0" | "void0" | "object0" | "str0" | "bytes0" | "bool8"
    ) {
        return Err(PyTypeError::new_err(format!(
            "Alias {} was removed in NumPy 2.0. Use a name without a digit at the end.",
            obj.repr()?.to_string_lossy()
        )));
    }
    not_understood()
}

/// `is_datetime_typestr`
fn is_datetime_string(text: &str) -> bool {
    ["M8", "m8", "datetime64", "timedelta64"]
        .iter()
        .any(|prefix| text.starts_with(prefix))
}

/// The type of a kind character with a size in bytes (`PyArray_TypestrConvert`).
pub fn from_kind_and_size(kind: u8, size: usize) -> Option<TypeNum> {
    match (kind, size) {
        (b'b', 1) => Some(TypeNum::Bool),
        (b'i', n) => TypeNum::integer(n, true),
        (b'u', n) => TypeNum::integer(n, false),
        (b'f', 2) => Some(TypeNum::Half),
        (b'f', 4) => Some(TypeNum::Float),
        (b'f', 8) => Some(TypeNum::Double),
        (b'c', 8) => Some(TypeNum::CFloat),
        (b'c', 16) => Some(TypeNum::CDouble),
        (b'O', 4 | 8) => Some(TypeNum::Object),
        (b'M', 8) => Some(TypeNum::Datetime),
        (b'm', 8) => Some(TypeNum::Timedelta),
        _ => None,
    }
}

/// `np.dtype('c')`: single characters, which arrays take from strings as if they
/// were sequences.
fn char_dtype() -> DType {
    static CHAR: std::sync::LazyLock<DType> = std::sync::LazyLock::new(|| {
        HostData {
            is_char: true,
            ..HostData::default()
        }
        .attach(&DType::bytes(1))
    });
    CHAR.clone()
}

/// Whether an argument is an integer in the sense of `PyArray_IsScalar(Integer)`.
fn is_integer_scalar(obj: &Obj<'_>) -> bool {
    // SAFETY: a type check on a live object.
    unsafe { ffi::PyObject_TypeCheck(obj.as_ptr(), scalar::INTEGER.as_ptr()) != 0 }
}

/// `_convert_from_tuple`
fn from_tuple<'py>(tuple: &Bound<'py, PyTuple>, align: bool) -> PyResult<Descr<'py>> {
    let py = tuple.py();
    if tuple.len() != 2 {
        return Err(PyTypeError::new_err(format!(
            "Tuple must have size 2, but has size {}",
            tuple.len()
        )));
    }
    let descr = from_object(&tuple.get_item(0)?, align)?;
    let value = tuple.get_item(1)?;
    if let Some(descr) = from_inherit_tuple(&descr, &value)? {
        return Ok(descr);
    }
    let dtype = descr.dtype();
    if dtype.is_unsized() {
        let size = c_int_arg(&value).map_or(-1, i64::from)
            * if dtype.num() == TypeNum::Unicode {
                4
            } else {
                1
            };
        if !(0..=i32::MAX as i64).contains(&size) {
            return Err(PyValueError::new_err(
                "invalid itemsize in generic type tuple",
            ));
        }
        return Ok(PyDescr::from_dtype(py, &dtype.with_itemsize(size as usize)));
    }
    if is_dict(&value)
        && let Some(metadata) = HostData::of(dtype).and_then(|host| host.metadata.as_ref())
    {
        merge_metadata(metadata.bind(py), &value)?;
        return Ok(descr);
    }
    let shape = shape_arg(&value)
        .map_err(|_| PyValueError::new_err("invalid shape in fixed-type tuple."))?;
    if shape.is_empty() && value.is_instance_of::<PyTuple>() {
        return Ok(descr);
    }
    let invalid =
        |what: &str| PyValueError::new_err(format!("invalid shape in fixed-type tuple: {what}"));
    for &len in &shape {
        if len < 0 {
            return Err(invalid("dimension smaller then zero."));
        }
        if len > i32::MAX as isize {
            return Err(invalid("dimension does not fit into a C int."));
        }
    }
    let items = shape
        .iter()
        .try_fold(1i64, |n, &len| n.checked_mul(len as i64))
        .filter(|&n| n <= i32::MAX as i64);
    let bytes = items
        .map(|n| n * dtype.itemsize() as i64)
        .filter(|&n| n <= i32::MAX as i64);
    if bytes.is_none() {
        return Err(invalid("dtype size in bytes must fit into a C int."));
    }
    Ok(PyDescr::from_dtype(
        py,
        &DType::subarray(dtype.clone(), &shape).or_raise()?,
    ))
}

/// `PyDict_Merge(metadata, new, 0)`: existing entries win.
fn merge_metadata(metadata: &Obj<'_>, new: &Obj<'_>) -> PyResult<()> {
    // SAFETY: both are live objects.
    if unsafe { ffi::PyDict_Merge(metadata.as_ptr(), new.as_ptr(), 0) } < 0 {
        return Err(PyErr::fetch(metadata.py()));
    }
    Ok(())
}

/// `(base_dtype, new_dtype)`: the first with the fields of the second
/// (`_try_convert_from_inherit_tuple`). `None` if the second item is a shape.
fn from_inherit_tuple<'py>(base: &Descr<'py>, value: &Obj<'py>) -> PyResult<Option<Descr<'py>>> {
    let py = base.py();
    let is_integer = |obj: &Obj<'_>| obj.is_instance_of::<PyInt>() || is_integer_scalar(obj);
    if is_integer(value)
        || value
            .cast::<PyTuple>()
            .is_ok_and(|t| t.iter().all(|item| is_integer(&item)))
    {
        return Ok(None);
    }
    let Ok(other) = from_object(value, false) else {
        return Ok(None);
    };
    let (dtype, other) = (base.dtype(), other.dtype());
    if !dtype.num().is_legacy() || !other.num().is_legacy() {
        return Ok(None);
    }
    let mut host = HostData::of(dtype)
        .map(|host| host.duplicate(py))
        .unwrap_or_default();
    if let Some(metadata) = HostData::of(other).and_then(|host| host.metadata.as_ref()) {
        host.metadata = Some(metadata.clone_ref(py));
    }
    let union_fields = super::fields(other).is_some();
    if !dtype.is_unsized() {
        if dtype.itemsize() != other.itemsize() {
            return Err(PyValueError::new_err(
                "mismatch in size of old and new data-descriptor",
            ));
        }
        if dtype.flags().contains(ItemFlags::REFCOUNT)
            || other.flags().contains(ItemFlags::REFCOUNT)
        {
            // An object with a single field that is an object too is harmless.
            let harmless = dtype.num() == TypeNum::Object
                && super::fields(dtype).is_none()
                && super::fields(other)
                    .is_some_and(|f| f.len() == 1 && f[0].dtype.num() == TypeNum::Object);
            if !harmless {
                return Err(PyValueError::new_err(
                    "dtypes of the form (old_dtype, new_dtype) containing the object dtype are not supported",
                ));
            }
        }
    }
    let result = if dtype.num() == TypeNum::Void {
        host.union_fields = None;
        match other.detail() {
            Detail::Struct { fields } => DType::structured_unchecked(
                fields.to_vec(),
                other.itemsize(),
                dtype.alignment(),
                false,
            )
            .with_flags(other.flags()),
            _ => match super::fields(other) {
                Some(fields) => DType::structured_unchecked(
                    fields.to_vec(),
                    other.itemsize(),
                    dtype.alignment(),
                    false,
                ),
                None => dtype
                    .with_ext(None)
                    .with_itemsize(other.itemsize())
                    .with_flags(other.flags()),
            },
        }
    } else {
        if union_fields {
            host.union_fields = Some(other.clone());
        }
        let size = if dtype.is_unsized() {
            other.itemsize()
        } else {
            dtype.itemsize()
        };
        dtype.with_itemsize(size)
    };
    Ok(Some(PyDescr::from_dtype(py, &host.attach(&result))))
}

/// A field title: any object, but only strings can be used to look fields up.
pub fn title_from_object(obj: &Obj<'_>) -> PyResult<Title> {
    Ok(match obj.cast::<PyString>() {
        Ok(text) => Title::Str(text.to_str()?.into()),
        // SAFETY: hands over a new reference; the hooks are installed first
        // thing when the module is imported.
        Err(_) => Title::Foreign(unsafe { HostObject::from_owned(obj.clone().into_ptr().cast()) }),
    })
}

/// `[(name, dtype), (name, dtype, shape), ((title, name), ...), ...]`
/// (`_convert_from_array_descr`)
fn from_field_list<'py>(list: &Bound<'py, PyList>, align: bool) -> PyResult<Descr<'py>> {
    let py = list.py();
    let mut builder = StructBuilder::new(align);
    for item in list.iter() {
        let Some(tuple) = item.cast::<PyTuple>().ok().filter(|t| t.len() >= 2) else {
            return Err(PyTypeError::new_err(format!(
                "Field elements must be 2- or 3-tuples, got '{}'",
                item.repr()?.to_string_lossy()
            )));
        };
        let first = tuple.get_item(0)?;
        let (name, title) = if let Ok(name) = first.cast::<PyString>() {
            (name.clone(), None)
        } else if let Ok(pair) = first.cast::<PyTuple>() {
            if pair.len() != 2 {
                return Err(PyTypeError::new_err(format!(
                    "If a tuple, the first element of a field tuple must have two elements, not {}",
                    pair.len()
                )));
            }
            let name = pair
                .get_item(1)?
                .cast_into::<PyString>()
                .map_err(|_| PyTypeError::new_err("Field name must be a str"))?;
            (name, Some(title_from_object(&pair.get_item(0)?)?))
        } else {
            return Err(PyTypeError::new_err(
                "First element of field tuple is neither a tuple nor str",
            ));
        };
        let name = builder
            .next_name(name.to_str()?, title.as_ref())
            .or_raise()?;
        let descr = match tuple.len() {
            2 => from_object(&tuple.get_item(1)?, align)?,
            3 => from_object(tuple.get_slice(1, 3).as_any(), align)?,
            _ => {
                return Err(PyTypeError::new_err(format!(
                    "Field elements must be tuples with at most 3 elements, got '{}'",
                    item.repr()?.to_string_lossy()
                )));
            }
        };
        builder
            .push(name, title, descr.dtype().clone())
            .or_raise()?;
    }
    Ok(PyDescr::from_dtype(py, &builder.finish(None).or_raise()?))
}

/// A list of dtypes, from strings such as `"i4, f8"` (`_convert_from_list`).
fn from_dtype_list<'py>(list: &Bound<'py, PyList>, align: bool) -> PyResult<Descr<'py>> {
    let mut n = list.len();
    if list
        .get_item(n - 1)?
        .cast::<PyString>()
        .is_ok_and(|s| s.is_empty().unwrap_or(false))
    {
        n -= 1;
    }
    if n == 0 {
        return Err(PyValueError::new_err("Expected at least one field name"));
    }
    let mut builder = StructBuilder::new(align);
    for item in list.iter().take(n) {
        let descr = from_object(&item, align)?;
        builder.push_unnamed(descr.dtype().clone()).or_raise()?;
    }
    let dtype = builder.finish(None).or_raise()?;
    Ok(PyDescr::from_dtype(list.py(), &dtype))
}

/// `{'names': ..., 'formats': ..., ...}` (`_convert_from_dict`)
fn from_dict<'py>(dict: &Obj<'py>, align: bool) -> PyResult<Descr<'py>> {
    let py = dict.py();
    // Any failure to look an entry up counts as its absence.
    let entry = |name: &str| dict.get_item(name).ok();
    let (Some(names), Some(formats)) = (entry("names"), entry("formats")) else {
        // `{'field': (dtype, offset, title), ...}`
        let descr = imported!(py, "._core._internal", "_usefields")?.call1((dict, align))?;
        return Ok(descr.cast_into::<PyDescr>()?);
    };
    let (offsets, titles) = (entry("offsets"), entry("titles"));
    let n = names.len()?;
    let long_enough = |list: &Option<Obj<'py>>| {
        list.as_ref()
            .is_none_or(|list| list.len().is_ok_and(|len| len >= n))
    };
    if formats.len()? < n || !long_enough(&offsets) || !long_enough(&titles) {
        return Err(PyValueError::new_err(
            "'names', 'formats', 'offsets', and 'titles' dict entries must have the same length",
        ));
    }
    let mut align = align;
    if let Some(aligned) = entry("aligned") {
        if aligned.is(PyBool::new(py, true)) {
            align = true;
        } else if !aligned.is(PyBool::new(py, false)) {
            return Err(PyValueError::new_err(
                "NumPy dtype descriptor includes 'aligned' entry, but its value is neither True nor False",
            ));
        }
    }
    let mut builder = StructBuilder::new(align);
    for i in 0..n {
        let title = titles
            .as_ref()
            .and_then(|titles| titles.get_item(i).ok())
            .filter(|title| !title.is_none());
        let descr = from_object(&formats.get_item(i)?, align)?;
        let offset = match &offsets {
            None => None,
            Some(offsets) => Some(c_int_arg(&offsets.get_item(i)?)? as isize),
        };
        let title = title.map(|t| title_from_object(&t)).transpose()?;
        let name = || -> PyResult<Arc<str>> {
            let name = names
                .get_item(i)?
                .cast_into::<PyString>()
                .map_err(|_| PyValueError::new_err("field names must be strings"))?;
            Ok(name.to_str()?.into())
        };
        builder
            .place(title, descr.dtype().clone(), offset, || {
                name().map_err(foreign)
            })
            .or_raise()?;
    }
    let itemsize = match entry("itemsize") {
        Some(itemsize) => Some(c_int_arg(&itemsize)? as isize),
        None => None,
    };
    let dtype = builder.finish(itemsize).or_raise()?;
    let host = HostData {
        metadata: entry("metadata").map(Bound::unbind),
        ..HostData::default()
    };
    Ok(PyDescr::from_dtype(py, &host.attach(&dtype)))
}

/// What a `dtype=` argument asks for (`npy_dtype_info`).
#[derive(Clone, Default)]
pub struct DTypeArg<'py> {
    /// `None` if the argument was not given, or is an abstract class.
    pub class: Option<DTypeClass>,
    /// `None` if only a class was given, or an instance that stands for its
    /// class, such as `np.dtype('S')`.
    pub descr: Option<Descr<'py>>,
    /// Set if the argument is an abstract class. Only arrays can be cast to one, all other uses
    /// have to refuse them: see [`for_object`](Self::for_object) and [`concrete`](Self::concrete).
    pub abstract_class: Option<AbstractClass>,
}

impl<'py> DTypeArg<'py> {
    pub fn is_none(&self) -> bool {
        self.class.is_none() && self.abstract_class.is_none()
    }

    /// The argument, unless it is an abstract class. NumPy crashes in these cases.
    pub fn concrete(self) -> PyResult<DTypeArg<'py>> {
        match self.abstract_class {
            None => Ok(self),
            // SAFETY: arguments are only looked at while handling a Python call.
            Some(class) => Err(no_instance(class, unsafe { Python::assume_attached() })),
        }
    }

    /// What the argument means for an array that is made from `obj`. That can only be an abstract
    /// class if `obj` is an array already.
    pub fn for_object(self, obj: &Obj<'py>) -> PyResult<DTypeArg<'py>> {
        match (self.abstract_class, obj.cast::<PyArray>()) {
            (Some(class), Ok(array)) => {
                let dtype = class.adapt(obj.py(), array.dtype())?;
                Ok(DTypeArg::from_descr(PyDescr::from_dtype(obj.py(), &dtype)))
            }
            _ => self.concrete(),
        }
    }

    /// `PyArray_ExtractDTypeAndDescriptor`
    pub fn from_descr(descr: Descr<'py>) -> DTypeArg<'py> {
        let class = Some(DTypeClass::Num(descr.dtype().num()));
        let is_class = requested_class(descr.dtype()).is_some();
        DTypeArg {
            class,
            descr: (!is_class).then_some(descr),
            abstract_class: None,
        }
    }

    /// `PyArray_DTypeOrDescrConverterOptional`: `None` means unspecified.
    pub fn optional(obj: Option<&Obj<'py>>) -> PyResult<DTypeArg<'py>> {
        match obj {
            Some(obj) if !obj.is_none() => DTypeArg::required(obj),
            _ => Ok(DTypeArg::default()),
        }
    }

    /// `PyArray_DTypeOrDescrConverterRequired`: a dtype class or anything
    /// `np.dtype` accepts.
    pub fn required(obj: &Obj<'py>) -> PyResult<DTypeArg<'py>> {
        if super::is_dtype_class(obj) {
            if obj.is(super::DESCR_TYPE.bind(obj.py())) {
                return Err(PyTypeError::new_err(
                    "Cannot convert np.dtype into a dtype.",
                ));
            }
            return Ok(DTypeArg {
                class: class_of_object(obj),
                descr: None,
                abstract_class: AbstractClass::from_object(obj),
            });
        }
        from_object(obj, false).map(DTypeArg::from_descr)
    }

    /// The instance to use when nothing but the argument is known
    /// (`PyArray_GetDefaultDescr`).
    pub fn default_descr(&self, py: Python<'py>) -> Descr<'py> {
        match (&self.descr, self.class) {
            (Some(descr), _) => descr.clone(),
            (None, Some(DTypeClass::Num(num))) if num != TypeNum::VString => {
                PyDescr::builtin(py, num)
            }
            (None, Some(class)) => PyDescr::from_dtype(py, &class.default_dtype()),
            (None, None) => PyDescr::builtin(py, TypeNum::Double),
        }
    }
}

#[cold]
fn no_instance(class: AbstractClass, py: Python<'_>) -> PyErr {
    let name = class.object(py).str();
    match name {
        Ok(name) => PyTypeError::new_err(format!(
            "The DType {} is abstract, so that only arrays can be cast to it.",
            name.to_string_lossy()
        )),
        Err(err) => err,
    }
}

/// `PyArray_DescrConverter2`: `None` means unspecified.
pub fn optional_descr<'py>(obj: Option<&Obj<'py>>) -> PyResult<Option<Descr<'py>>> {
    obj.filter(|obj| !obj.is_none())
        .map(|obj| from_object(obj, false))
        .transpose()
}

/// `np.dtype(dtype, align=False, copy=False, [metadata])` (`arraydescr_new`)
pub fn dtype_new<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = cls.py();
    if !cls.is(super::DESCR_TYPE.bind(py)) {
        return Err(PySystemError::new_err(format!(
            "'{}' must not inherit np.dtype.__new__(). User DTypes should currently call `PyArrayDescr_Type.tp_new` \
             from their new.",
            cls.str()?.to_string_lossy()
        )));
    }
    let [obj, align_arg, copy_arg, metadata] =
        args.parse("dtype", ["dtype", "|align", "|copy", "|metadata"])?;
    let obj = obj.expect("required");
    if let Some(metadata) = metadata
        && !metadata.is_instance_of::<PyDict>()
    {
        return Err(PyTypeError::new_err(format!(
            "dtype() argument 4 must be dict, not {}",
            type_name_of(metadata)
        )));
    }
    let copy = copy_arg.map_or(Ok(false), |copy| copy.is_truthy())?;
    let mut align = false;
    if let Some(arg) = align_arg {
        let is_int = |obj: &Obj<'py>, value: i32| {
            obj.is_exact_instance_of::<PyInt>() && obj.extract::<i32>().is_ok_and(|v| v == value)
        };
        // `align=0, copy=1` is how old pickles spell it.
        let pickled = is_int(arg, 0) && copy_arg.is_some_and(|copy| is_int(copy, 1));
        let is_bool =
            arg.is_instance_of::<PyBool>() || scalar::typenum_of(arg) == Some(TypeNum::Bool);
        if !is_bool && !pickled {
            visible_deprecation(
                py,
                &format!(
                    "dtype(): align should be passed as Python or NumPy boolean but got `align={}`. Did you mean \
                     to pass a tuple to create a subarray type? (Deprecated NumPy 2.4)",
                    short_repr(arg)?
                ),
            )?;
        }
        align = arg.is_truthy()?;
    }
    let mut descr = from_object(obj, align)?;
    if copy
        && descr.dtype().num().is_legacy()
        && DType::builtin_ref(descr.dtype().num()).ptr_eq(descr.dtype())
    {
        // Only the default instances are shared. Unpickling changes the copy.
        let dtype = descr.dtype();
        descr = PyDescr::from_dtype(py, &dtype.with_flags(dtype.flags()));
    }
    if let Some(metadata) = metadata {
        let dtype = descr.dtype();
        if !dtype.num().is_legacy() {
            return Err(PyTypeError::new_err(
                "cannot attach metadata to new style DType",
            ));
        }
        let mut host = HostData::of(dtype)
            .map(|host| host.duplicate(py))
            .unwrap_or_default();
        let merged = match &host.metadata {
            Some(old) => {
                let copy = old.bind(py).cast::<PyDict>()?.copy()?;
                merge_metadata(copy.as_any(), metadata)?;
                copy
            }
            None => metadata.cast::<PyDict>()?.copy()?,
        };
        host.metadata = Some(merged.into_any().unbind());
        descr = PyDescr::from_dtype(py, &host.attach(dtype));
    }
    Ok(descr.into_any())
}

/// Calling a dtype class such as `np.dtypes.Float64DType`.
pub fn class_new<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = cls.py();
    match class_of_object(cls.as_any()) {
        Some(DTypeClass::Num(TypeNum::VString)) => string_dtype_new(py, args),
        Some(DTypeClass::Num(num @ (TypeNum::String | TypeNum::Unicode))) => {
            let ([size], []) = (args.positional, args.values) else {
                return Err(PyTypeError::new_err(format!(
                    "function takes exactly 1 positional argument ({} given)",
                    args.positional.len()
                )));
            };
            let size = int_arg(size)?;
            if size < 0 {
                return Err(PyValueError::new_err(format!(
                    "Strings cannot have a negative size but a size of {size} was given"
                )));
            }
            let bytes = (size as usize).checked_mul(if num == TypeNum::Unicode { 4 } else { 1 });
            match bytes.filter(|&n| n <= i32::MAX as usize) {
                Some(n) => {
                    Ok(PyDescr::from_dtype(py, &DType::builtin(num).with_itemsize(n)).into_any())
                }
                None => Err(PyTypeError::new_err(
                    "Strings too large to store inside array.",
                )),
            }
        }
        Some(class @ DTypeClass::Num(num)) => {
            // SAFETY: the class was initialised when the module was imported.
            let flags = unsafe { (*class_storage(class).as_struct_ptr()).flags };
            debug_assert!(flags & DT_LEGACY != 0);
            if flags & super::DT_PARAMETRIC != 0 {
                return Err(PyTypeError::new_err(format!(
                    "Preliminary-API: Flexible/Parametric legacy DType '{}' can only be instantiated using \
                     `np.dtype(...)`",
                    cls.str()?.to_string_lossy()
                )));
            }
            if !args.is_empty() {
                return Err(PyTypeError::new_err(
                    "currently only the no-argument instantiation is supported; use `np.dtype` instead.",
                ));
            }
            Ok(PyDescr::builtin(py, num).into_any())
        }
        // Classes of Python numbers and abstract classes inherit `np.dtype`'s.
        _ => dtype_new(cls, args),
    }
}

/// `StringDType(*, na_object=np._NoValue, coerce=True)`
fn string_dtype_new<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    if !args.positional.is_empty() {
        return Err(PyTypeError::new_err(
            "StringDType() takes no positional arguments",
        ));
    }
    let [coerce, na_object] = args.parse("StringDType", ["$coerce", "$na_object"])?;
    let coerce = coerce.map_or(Ok(true), |c| c.is_truthy())?;
    let na_object = crate::support::convert::not_no_value(na_object)?;
    Ok(PyDescr::from_dtype(py, &string_dtype(na_object, coerce)?).into_any())
}

/// A `StringDType` with the given missing value (`new_stringdtype_instance`).
pub fn string_dtype(na_object: Option<&Obj<'_>>, coerce: bool) -> PyResult<DType> {
    let Some(na) = na_object else {
        return Ok(DType::vstring(VStringInfo::new(Missing::None, coerce, "")));
    };
    // SAFETY: hands over a new reference; the hooks are installed first thing
    // when the module is imported.
    let object = unsafe { HostObject::from_owned(na.clone().into_ptr().cast()) };
    let missing = if let Ok(text) = na.cast::<PyString>() {
        Missing::Str {
            value: text.to_str()?.into(),
            object: Some(object),
        }
    } else if na.cast::<PyFloat>().is_ok_and(|x| x.value().is_nan()) {
        Missing::NanLike(Nan::Float(Some(object)))
    } else {
        Missing::from_object(object).or_raise()?
    };
    let repr = na.repr()?.to_string_lossy().into_owned();
    let info =
        VStringInfo::new(missing, coerce, &repr).with_missing_name(&na.str()?.to_string_lossy());
    Ok(DType::vstring(info))
}

//! Creating dtypes from Python objects (`descriptor.c`).

use super::{AbstractClass, DT_LEGACY, HostData, class_of_object, class_storage};
use crate::array::coercion::class_of_type;
use crate::prelude::*;
use crate::scalar;
use crate::support::attr::is_unbound;
use crate::support::convert::{
    c_int_arg, int_arg, shape_arg, short_repr, visible_deprecation, wrong_argument,
};
use crate::support::{Recursion, foreign};
use pyo3::exceptions::{
    PyRuntimeError, PySystemError, PyTypeError, PyUnicodeDecodeError, PyValueError,
};
use pyo3::types::{PyFloat, PyInt};
use rustynumpy_core::dtype::{
    DTypeClass, StructBuilder, Title, TypeCode, is_removed, requested_class,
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
    if is_unbound(obj, &attr) {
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
            && !is_unbound(ty, &attr)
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
    // Other subclasses are treated like the class they derive from. If they have several bases,
    // this can be one of Python's types.
    if let Some(Some(class)) = class_of_type(ptr) {
        return Ok(PyDescr::builtin(py, class.default_num()));
    }
    // A metaclass can put anything there, even the class itself once more.
    let _guard = Recursion::enter(py, c" while looking for the dtype of a class")?;
    match ty.mro().iter().nth(1) {
        Some(parent) => from_scalar_type(parent.cast::<PyType>()?),
        None => Ok(PyDescr::builtin(py, TypeNum::Object)),
    }
}

/// Names of types that `np.dtype` accepts, set by `_core.numerictypes`.
static TYPE_DICT: Mutex<Option<Py<PyDict>>> = Mutex::new(None);

/// `set_typeDict(dict)`
pub fn set_type_dict<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [dict] = args.exactly("set_typeDict")?;
    let dict = dict.cast::<PyDict>()?.clone().unbind();
    let old = TYPE_DICT.lock().expect("not poisoned").replace(dict);
    // What it contains can run code when it is released, which might need the lock.
    drop(old);
    Ok(py.None().into_bound(py))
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
    if DType::is_comma_string(text) {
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
    if text.strip_prefix(['<', '>', '=', '|']).unwrap_or(text) == "c" {
        return Ok(PyDescr::from_dtype(py, &char_dtype()));
    }
    match DType::parse_code(text).or_raise()? {
        TypeCode::DType(dtype) => return Ok(PyDescr::from_dtype(py, &dtype)),
        TypeCode::Invalid => return not_understood(),
        TypeCode::Name => {}
    }
    let dict = TYPE_DICT
        .lock()
        .expect("not poisoned")
        .as_ref()
        .map(|dict| dict.clone_ref(py).into_bound(py));
    let Some(dict) = dict else {
        return not_understood();
    };
    if let Some(item) = dict.get_item(obj)? {
        // Two names can stand for each other. NumPy crashes then.
        let context = c" while trying to convert the given data type from a string";
        let _guard = Recursion::enter(py, context)?;
        return from_object(&item, align);
    }
    if is_removed(text) {
        return Err(PyTypeError::new_err(format!(
            "Alias {} was removed in NumPy 2.0. Use a name without a digit at the end.",
            obj.repr()?.to_string_lossy()
        )));
    }
    not_understood()
}

/// `np.dtype('c')`: single characters, which arrays take from strings as if they
/// were sequences.
pub(crate) fn char_dtype() -> DType {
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
    scalar::INTEGER.is_type_of(obj)
}

/// `PyArray_IsIntegerScalar`
fn is_integer(obj: &Obj<'_>) -> bool {
    obj.is_instance_of::<PyInt>() || is_integer_scalar(obj)
}

/// `_is_tuple_of_integers`
pub fn is_tuple_of_integers(obj: &Obj<'_>) -> bool {
    obj.cast::<PyTuple>()
        .is_ok_and(|tuple| tuple.iter().all(|item| is_integer(&item)))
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
    if dtype.looks_unsized() {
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
        // Always a new instance.
        let sized = dtype.sized_from_tuple(size as usize).or_raise()?;
        return Ok(PyDescr::from_dtype(py, &sized));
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
        &DType::block_descriptor(dtype.clone(), &shape).or_raise()?,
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
    if is_integer(value) || is_tuple_of_integers(value) {
        return Ok(None);
    }
    let Ok(other) = from_object(value, false) else {
        return Ok(None);
    };
    let (dtype, other) = (base.dtype(), other.dtype());
    if !dtype.num().is_legacy() || !other.num().is_legacy() {
        return Ok(None);
    }
    let mut result = if dtype.num() == TypeNum::Void
        && dtype.is_unsized()
        && other.has_refs()
        && other.any_fields().is_none()
    {
        // (np.record, object) inherits the size and flags, but has no
        // object field. Its elements are opaque bytes, even when nonempty.
        dtype
            .sized_from_tuple(other.itemsize())
            .or_raise()?
            .with_flags(other.flags())
    } else {
        dtype.with_fields_of(other).or_raise()?
    };
    if let Some(metadata) = HostData::of(other).and_then(|host| host.metadata.as_ref()) {
        let mut host = HostData::of(dtype)
            .map(|host| host.duplicate(py))
            .unwrap_or_default();
        host.metadata = Some(metadata.clone_ref(py));
        result = host.attach(&result);
    }
    Ok(Some(PyDescr::from_dtype(py, &result)))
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
    Ok(PyDescr::from_dtype(py, &builder.finish().or_raise()?))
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
    let dtype = builder.finish().or_raise()?;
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
    let n = names.len();
    let is_short = |list: &Obj<'py>| match (list.len(), &n) {
        (Ok(len), Ok(n)) => len < *n,
        (Err(_), Ok(_)) => true,
        (_, Err(_)) => false,
    };
    if [Some(&formats), offsets.as_ref(), titles.as_ref()]
        .into_iter()
        .flatten()
        .any(is_short)
    {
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
    for i in 0..n.as_ref().map_or(0, |n| *n) {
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
    // Finally the names become a tuple. If they have no length, there are no fields for them.
    let first = names.try_iter()?.next().transpose()?;
    if let (Err(no_len), Some(_)) = (n, first) {
        return Err(no_len);
    }
    let itemsize = || {
        entry("itemsize")
            .map(|size| Ok(c_int_arg(&size)? as isize))
            .transpose()
    };
    let dtype = builder
        .finish_with(|| itemsize().map_err(foreign))
        .or_raise()?;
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
            let abstract_class = AbstractClass::from_object(obj);
            if abstract_class == Some(AbstractClass::Any) {
                return Err(PyTypeError::new_err(
                    "Cannot convert np.dtype into a dtype.",
                ));
            }
            return Ok(DTypeArg {
                class: class_of_object(obj),
                descr: None,
                abstract_class,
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
    let (obj, align_arg, copy_arg, metadata) = args.parse_c_with(
        "dtype",
        ["dtype"],
        ["align", "copy", "metadata"],
        |[obj], [align, copy, metadata]| {
            let obj = obj?;
            match metadata {
                Some(metadata) if !metadata.is_instance_of::<PyDict>() => {
                    Err(wrong_argument("dtype", 4, "dict", metadata))
                }
                metadata => Ok((obj, align, copy, metadata)),
            }
        },
    )?;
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
        descr = PyDescr::from_dtype(py, &descr.dtype().duplicate());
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
            let size = args.parse_c_with("", [""], [], |[size], []| int_arg(size?))?;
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
    let (coerce, na_object) = args.parse_c_with(
        "StringDType",
        [],
        ["$coerce", "$na_object"],
        |[], [coerce, na_object]| {
            let coerce = coerce.map_or(Ok(true), |c| c.is_truthy())?;
            Ok((coerce, crate::support::convert::not_no_value(na_object)?))
        },
    )?;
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
    // Casts to other types write this text for missing values.
    let text = na.str()?;
    let name = text.to_str()?;
    // Only error messages of the engine show this one, so it does not matter if there is none.
    let repr = na.repr().map(|repr| repr.to_string_lossy().into_owned());
    let info = VStringInfo::new(missing, coerce, repr.as_deref().unwrap_or(name));
    Ok(DType::vstring(info.with_missing_name(name)))
}

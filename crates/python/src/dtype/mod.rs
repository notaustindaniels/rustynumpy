//! The type `numpy.dtype`, its metaclass and the DType classes.
//!
//! [`object`] and [`from_object`] convert between descriptors and Python objects. `numpy.dtype` is
//! so far one class for all descriptors, made from type strings, Python types, lists of fields and
//! dictionaries.

use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pyclass::CompareOp;
use pyo3::sync::PyOnceLock;
use pyo3::types as py_types;
use pyo3::types::{PyDict, PyList, PyTuple, PyType};
use rustynumpy_core::dtype::{DType, Descr, DescrField, FieldSpec, TypeArg, TypeNum};

use crate::parse_tuple;
use crate::runtime::args::{optional, required, truth};
use crate::runtime::{
    Method, Object, OrRaise, Payload, Property, Slot, StaticType, TypeBuilder, slot, text, types,
};

/// `numpy._DTypeMeta`, the type of `numpy.dtype` and of all classes in `numpy.dtypes`.
pub static DTYPE_META: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy._DTypeMeta")
        .base(&py.get_type::<PyType>())
        .slots(&[slot::tp_new(|_, _, _| {
            Err(PyTypeError::new_err("Preliminary-API: Cannot subclass DType."))
        })])
        .build(py)
});

/// An instance of `numpy.dtype`.
struct Descriptor(DType);

// SAFETY: the type is made with `instances_of`.
unsafe impl Payload for Descriptor {
    type Head = pyo3::ffi::PyObject;
    const CLASS: &'static StaticType = &DTYPE;
}

/// `numpy.dtype`
pub static DTYPE: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy.dtype")
        .metaclass(&DTYPE_META.get(py)?)
        .instances_of::<Descriptor>()
        .subclassable()
        .slots(SLOTS)
        .methods(METHODS)
        .properties(PROPERTIES)
        .build(py)
});

/// The `numpy.dtype` for a descriptor. Plain types have one object each.
pub fn object<'py>(py: Python<'py>, dtype: &DType) -> PyResult<Object<'py>> {
    const PLAIN: usize = 32;
    static KNOWN: [PyOnceLock<Py<PyAny>>; PLAIN] = [const { PyOnceLock::new() }; PLAIN];
    let slot = match KNOWN.get(dtype.num() as usize) {
        Some(slot) if dtype.is_same(&DType::builtin(dtype.num())) => slot,
        _ => return types::new_instance(py, None, Descriptor(dtype.clone())),
    };
    let known = slot.get_or_try_init(py, || {
        types::new_instance(py, None, Descriptor(dtype.clone())).map(Bound::unbind)
    })?;
    Ok(known.bind(py).clone())
}

/// What the errors of ufuncs show for an operand type: a dtype or a DType class.
pub fn type_arg<'py>(py: Python<'py>, arg: &TypeArg) -> PyResult<Object<'py>> {
    match arg {
        TypeArg::Instance(dtype) => object(py, dtype),
        // The classes in `numpy.dtypes` are not there yet. One of the same name reads the same.
        TypeArg::Class(_) => {
            let shown = arg.to_string();
            let name = shown.split('\'').nth(1).unwrap_or(&shown);
            let (module, name) = name.rsplit_once('.').unwrap_or(("builtins", name));
            let members = PyDict::new(py);
            members.set_item("__module__", module)?;
            py.get_type::<PyType>().call1((name, PyTuple::empty(py), members))
        }
    }
}

/// The descriptor if the object is a `numpy.dtype`.
#[inline]
pub fn of<'a>(object: &'a Object<'_>) -> Option<&'a DType> {
    types::data::<Descriptor>(object).map(|d| &d.0)
}

/// The dtype for anything `numpy.dtype` accepts; `float64` for `None` (`PyArray_DescrConverter`).
pub fn from_object(object: &Object<'_>) -> PyResult<DType> {
    Ok(optional_from_object(object)?.unwrap_or(DType::F64))
}

/// [`from_object`], but `None` for `None` (`PyArray_DescrConverter2`).
pub fn optional_from_object(object: &Object<'_>) -> PyResult<Option<DType>> {
    if object.is_none() {
        return Ok(None);
    }
    if let Some(dtype) = of(object) {
        return Ok(Some(dtype.clone()));
    }
    convert(object, false).map(Some)
}

fn convert(object: &Object<'_>, align: bool) -> PyResult<DType> {
    let not_understood = || {
        let shown = object.repr().map_or_else(|_| String::new(), |r| text::lossy(&r));
        PyTypeError::new_err(format!("Cannot interpret '{shown}' as a data type"))
    };
    if let Ok(name) = object.cast::<py_types::PyString>() {
        return DType::from_text(&text::lossy(name), align).or_raise();
    }
    if let Ok(name) = object.cast::<py_types::PyBytes>() {
        return DType::from_text(&String::from_utf8_lossy(name.as_bytes()), align).or_raise();
    }
    if let Ok(ty) = object.cast::<PyType>() {
        let py = object.py();
        return Ok(if ty.is(py.get_type::<py_types::PyFloat>()) {
            DType::F64
        } else if ty.is(py.get_type::<py_types::PyInt>()) {
            DType::I64
        } else if ty.is(py.get_type::<py_types::PyBool>()) {
            DType::BOOL
        } else if ty.is(py.get_type::<py_types::PyComplex>()) {
            DType::C128
        } else if ty.is(py.get_type::<py_types::PyBytes>()) {
            DType::BYTES0
        } else if ty.is(py.get_type::<py_types::PyString>()) {
            DType::STR0
        } else {
            DType::OBJECT
        });
    }
    if let Ok(list) = object.cast::<PyList>() {
        let fields = list.iter().map(|f| field(&f)).collect::<PyResult<Vec<_>>>()?;
        return DType::from_list(&fields, align).or_raise();
    }
    if let Ok(tuple) = object.cast::<PyTuple>()
        && tuple.len() == 2
    {
        let shape = shape(&tuple.get_item(1)?)?;
        return DType::subarray(from_object(&tuple.get_item(0)?)?, &shape).or_raise();
    }
    let Ok(dict) = object.cast::<PyDict>() else { return Err(not_understood()) };
    let get = |key: &str| dict.get_item(key);
    let missing = || PyValueError::new_err("Invalid dtype dictionary");
    let names = get("names")?.ok_or_else(missing)?.extract::<Vec<String>>()?;
    let formats = get("formats")?.ok_or_else(missing)?.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let offsets = get("offsets")?.map(|o| o.extract::<Vec<usize>>()).transpose()?;
    let titles = get("titles")?.map(|t| t.extract::<Vec<Option<String>>>()).transpose()?;
    let itemsize = get("itemsize")?.map(|i| i.extract::<usize>()).transpose()?;
    let mut fields = Vec::new();
    for (i, (name, format)) in names.into_iter().zip(&formats).enumerate() {
        let mut spec = FieldSpec::new(name, from_object(format)?);
        if let Some(offsets) = &offsets {
            spec = spec.at(*offsets.get(i).ok_or_else(missing)?);
        }
        if let Some(Some(title)) = titles.as_ref().and_then(|t| t.get(i)) {
            spec = spec.titled(title.clone());
        }
        fields.push(spec);
    }
    DType::from_dict(&fields, itemsize, align).or_raise()
}

fn shape(object: &Object<'_>) -> PyResult<Vec<usize>> {
    object.extract::<usize>().map(|n| vec![n]).or_else(|_| object.extract())
}

fn field(item: &Object<'_>) -> PyResult<FieldSpec> {
    let item = item.cast::<PyTuple>()?;
    let name = item.get_item(0)?;
    let dtype = from_object(&item.get_item(1)?)?;
    let mut spec = match name.cast::<PyTuple>() {
        Ok(both) => FieldSpec::new(both.get_item(1)?.extract::<String>()?, dtype)
            .titled(both.get_item(0)?.extract::<String>()?),
        Err(_) => FieldSpec::new(name.extract::<String>()?, dtype),
    };
    if item.len() == 3 {
        spec = spec.shaped(&shape(&item.get_item(2)?)?);
    }
    Ok(spec)
}

static SLOTS: &[Slot] = &[
    slot::tp_new(|_, args, kwargs| {
        parse_tuple!(args, kwargs, c"O|ppO:dtype", [c"dtype", c"align", c"copy", c"metadata"],
            spec: required(), align: truth(false), _copy: truth(false), _metadata: optional());
        let py = args.py();
        match of(&spec) {
            Some(_) => Ok(spec),
            None if spec.is_none() => object(py, &DType::F64),
            None => object(py, &convert(&spec, align)?),
        }
    }),
    slot::tp_repr(|slf| string(slf.py(), &this(slf).legacy_repr())),
    slot::tp_str(|slf| string(slf.py(), &this(slf).legacy_str())),
    slot::tp_richcompare(|slf, other, op| {
        let py = slf.py();
        let Ok(other) = from_object(other) else { return Ok(py.NotImplemented().into_bound(py)) };
        let same = this(slf).is_equivalent(&other);
        let result = match CompareOp::from_raw(op) {
            Some(CompareOp::Eq) => same,
            Some(CompareOp::Ne) => !same,
            _ => return Ok(py.NotImplemented().into_bound(py)),
        };
        Ok(py_types::PyBool::new(py, result).to_owned().into_any())
    }),
    slot::tp_hash(|slf| string(slf.py(), &this(slf).legacy_repr())?.hash()),
    slot::mp_length(|slf| Ok(this(slf).len() as isize)),
    slot::mp_subscript(|slf, key| {
        let name = key.extract::<String>()?;
        match this(slf).field(&name) {
            Some(field) => object(slf.py(), &field.dtype),
            None => Err(PyKeyError::new_err(format!("Field named '{name}' not found."))),
        }
    }),
];

static METHODS: &[Method] = &[
    Method::varargs(c"newbyteorder", |slf, args| {
        let order = args.get_item(0).and_then(|o| o.extract()).unwrap_or_else(|_| "S".to_owned());
        object(slf.py(), &this(slf).newbyteorder(&order).or_raise()?)
    }),
    Method::no_args(c"__reduce__", |slf| {
        let py = slf.py();
        let dtype = this(slf);
        let spec = match dtype.has_fields() {
            true => string(py, &dtype.legacy_repr())?,
            false => string(py, &dtype.typestr())?,
        };
        let spec = if dtype.has_fields() { descr(slf)? } else { spec };
        Ok((DTYPE.get(py)?, (spec,)).into_pyobject(py)?.into_any())
    }),
];

macro_rules! property {
    ($name:literal, |$py:ident, $dtype:ident| $value:expr) => {
        Property::read_only($name, |slf| {
            let ($py, $dtype) = (slf.py(), this(slf));
            pyo3::IntoPyObjectExt::into_bound_py_any($value, $py)
        })
    };
}

static PROPERTIES: &[Property] = &[
    property!(c"alignment", |py, d| d.alignment()),
    property!(c"byteorder", |py, d| d.byteorder_char()),
    property!(c"char", |py, d| d.char()),
    property!(c"hasobject", |py, d| d.has_object()),
    property!(c"isalignedstruct", |py, d| d.is_aligned_struct()),
    property!(c"isbuiltin", |py, d| d.isbuiltin()),
    property!(c"isnative", |py, d| d.isnative()),
    property!(c"itemsize", |py, d| d.itemsize()),
    property!(c"kind", |py, d| d.kind()),
    property!(c"name", |py, d| d.name()),
    property!(c"ndim", |py, d| d.ndim()),
    property!(c"num", |py, d| d.type_number()),
    property!(c"str", |py, d| d.typestr()),
    property!(c"shape", |py, d| PyTuple::new(py, d.shape())?),
    Property::read_only(c"base", |slf| object(slf.py(), this(slf).base())),
    Property::read_only(c"descr", descr),
    Property::read_only(c"names", |slf| {
        Ok(match this(slf).names() {
            Some(names) => PyTuple::new(slf.py(), names)?.into_any(),
            None => slf.py().None().into_bound(slf.py()),
        })
    }),
    Property::read_only(c"fields", |slf| {
        let py = slf.py();
        let Some(fields) = this(slf).fields() else { return Ok(py.None().into_bound(py)) };
        let dict = PyDict::new(py);
        for f in fields {
            dict.set_item(&f.name, (object(py, &f.dtype)?, f.offset))?;
        }
        Ok(dict.into_any())
    }),
];

fn this<'a>(slf: &'a Object<'_>) -> &'a DType {
    match of(slf) {
        Some(dtype) => dtype,
        None => unreachable!("Python checks the type of `self`"),
    }
}

fn string<'py>(py: Python<'py>, value: &str) -> PyResult<Object<'py>> {
    Ok(py_types::PyString::new(py, value).into_any())
}

/// `dtype.descr`
fn descr<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    description(slf.py(), &this(slf).descr().or_raise()?)
}

/// The object for the description of a dtype in the array interface.
pub fn description<'py>(py: Python<'py>, fields: &[DescrField]) -> PyResult<Object<'py>> {
    let out = PyList::empty(py);
    for f in fields {
        let name = match f.title.as_ref().and_then(|t| t.as_str()) {
            Some(title) => (title, &f.name).into_pyobject(py)?.into_any(),
            None => string(py, &f.name)?,
        };
        out.append(match &f.descr {
            Descr::Type(name_only, _) => (name, name_only).into_pyobject(py)?,
            Descr::Fields(inner) => (name, description(py, inner)?)
                .into_pyobject(py)?
                .into_any()
                .cast_into::<PyTuple>()?,
            Descr::SubArray(base, shape) => {
                let base = match &**base {
                    Descr::Type(base, _) => string(py, base)?,
                    Descr::Fields(inner) => description(py, inner)?,
                    Descr::SubArray(..) => {
                        return Err(PyValueError::new_err("a subarray of subarrays"));
                    }
                };
                (name, base, PyTuple::new(py, shape)?)
                    .into_pyobject(py)?
                    .into_any()
                    .cast_into::<PyTuple>()?
            }
        })?;
    }
    Ok(out.into_any())
}

/// Is it a type whose descriptor has no parameters?
pub fn is_plain(num: TypeNum) -> bool {
    num.is_bool() || num.is_number() || matches!(num, TypeNum::Object)
}

//! `numpy.dtypes.StringDType` (`_core/src/multiarray/stringdtype/dtype.c`).

use std::sync::Arc;

use pyo3::exceptions::{PyAttributeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pyclass::CompareOp;
use pyo3::types::{PyBool, PyBytes, PyString, PyType};
use rustynumpy_core::dtype::{DType, NaKind, NaObject, VStringParams};

use super::attributes::member;
use super::{DTYPE, Descriptor, attach, attached, fresh, this};
use crate::parse_tuple;
use crate::runtime::args::{not_no_value, truth, with};
use crate::runtime::{Method, Object, StaticType, TypeBuilder, imports, slot};

/// `numpy.dtypes.StringDType`
pub static STRING_DTYPE: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy.dtypes.StringDType")
        .base(&DTYPE.get(py)?)
        .instances_of::<Descriptor>()
        .slots(&[
            slot::tp_new(|cls, args, kwargs| {
                parse_tuple!(args, kwargs, c"|$pO&:StringDType", [c"coerce", c"na_object"],
                    coerce: truth(true), na: with(|o| Ok(not_no_value(o)?.cloned())));
                make(cls, na.flatten(), coerce)
            }),
            slot::tp_repr(repr),
            slot::tp_str(repr),
            slot::tp_hash(|slf| {
                let py = slf.py();
                let coerce = !params(slf).no_coerce as i32;
                match na_object(slf) {
                    Some(na) => (coerce, na).into_pyobject(py)?.hash(),
                    None => (coerce,).into_pyobject(py)?.hash(),
                }
            }),
            slot::tp_richcompare(|slf, other, op| {
                let py = slf.py();
                let equal = CompareOp::from_raw(op).and_then(|op| match op {
                    CompareOp::Eq => Some(true),
                    CompareOp::Ne => Some(false),
                    _ => None,
                });
                match equal {
                    Some(equal) if STRING_DTYPE.is_exact(other) => {
                        let same = params(slf) == params(other);
                        Ok(PyBool::new(py, same == equal).to_owned().into_any())
                    }
                    _ => Ok(py.NotImplemented().into_bound(py)),
                }
            }),
        ])
        .methods(&[Method::no_args(c"__reduce__", |slf| {
            let py = slf.py();
            let make = imports::CONVERT_TO_STRINGDTYPE_KWARGS.get(py)?;
            let coerce = !params(slf).no_coerce as i32;
            let args = match na_object(slf) {
                Some(na) => (coerce, na).into_pyobject(py)?,
                None => (coerce,).into_pyobject(py)?.into_any().cast_into()?,
            };
            Ok((make, args).into_pyobject(py)?.into_any())
        })
        .doc(c"Reduction method for a StringDType object")])
        .properties(&[
            member(c"na_object", |slf| {
                na_object(slf).ok_or_else(|| {
                    PyAttributeError::new_err(
                        "'numpy.dtypes.StringDType' object has no attribute 'na_object'",
                    )
                })
            })
            .doc(c"The missing value object associated with the dtype instance"),
            member(c"coerce", |slf| {
                Ok(PyBool::new(slf.py(), !params(slf).no_coerce).to_owned().into_any())
            })
            .doc(c"Controls hether non-string values should be coerced to string"),
        ])
        .build(py)
});

fn params<'a>(slf: &'a Object<'_>) -> &'a VStringParams {
    this(slf).vstring_params()
}

fn na_object<'py>(slf: &Object<'py>) -> Option<Object<'py>> {
    params(slf).na.as_ref().map(|na| attached(slf.py(), &na.object))
}

fn repr<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let na = na_object(slf).map(|na| na.repr()).transpose()?;
    let py = slf.py();
    // Through Python's `str`, for texts that Rust strings cannot hold.
    let part = |text: &str| PyString::new(py, text).into_any();
    let end = if params(slf).no_coerce { "coerce=False)" } else { ")" };
    match na {
        Some(na) => part("StringDType(na_object=")
            .add(na)?
            .add(part(if params(slf).no_coerce { ", " } else { "" }))?
            .add(part(end)),
        None => part("StringDType(").add(part(end)),
    }
}

/// `StringDType(na_object=na, coerce=coerce)` (`new_stringdtype_instance`)
fn make<'py>(
    cls: &Bound<'py, PyType>,
    na: Option<Object<'py>>,
    coerce: bool,
) -> PyResult<Object<'py>> {
    let na = na.map(|na| missing_value(&na)).transpose()?.map(Arc::new);
    fresh(cls.py(), DType::vstring(VStringParams { na, no_coerce: !coerce }))
}

/// How an object behaves as the missing value.
pub fn missing_value(object: &Object<'_>) -> PyResult<NaObject> {
    let kind = if let Ok(text) = object.cast::<PyString>() {
        NaKind::Str(text.to_str()?.to_owned())
    } else {
        // NaN differs from itself, and `pandas.NA` cannot tell.
        let differs = object.rich_compare(object, CompareOp::Ne)?;
        if differs.is_truthy().unwrap_or(true) { NaKind::Nan } else { NaKind::Other }
    };
    let name = object.str()?.to_str()?.to_owned();
    Ok(NaObject { object: attach(object), kind, name })
}

/// The text to store for an object (`as_pystring`).
pub(super) fn text_of<'py>(object: &Object<'py>, coerce: bool) -> PyResult<Bound<'py, PyString>> {
    let py = object.py();
    if let Ok(text) = object.cast_exact::<PyString>() {
        return Ok(text.clone());
    }
    if object.is_instance_of::<PyString>() {
        // SAFETY: a valid object; the call returns a new reference or fails.
        let exact = unsafe {
            Bound::from_owned_ptr_or_err(py, pyo3::ffi::PyUnicode_FromObject(object.as_ptr()))?
        };
        return Ok(exact.cast_into()?);
    }
    if !coerce {
        return Err(PyValueError::new_err(
            "StringDType only allows string data when string coercion is disabled.",
        ));
    }
    if let Ok(bytes) = object.cast_exact::<PyBytes>() {
        return PyString::from_encoded_object(bytes, Some(c"utf-8"), None);
    }
    object.str()
}

//! Stand-ins for functions, ufuncs and types that are not ported yet. They have the right names, and
//! say what is missing when they are used.

use std::ffi::CStr;
use std::mem::offset_of;

use pyo3::exceptions::PyNotImplementedError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyModule, PyString, PyType};

use super::table::new_function;
use crate::runtime::types::{Payload, StaticType, TypeBuilder, data_unchecked, new_instance};
use crate::runtime::{Method, Object, Property, imports, slot};

/// Attribute of placeholder types with the full name of what is missing.
pub const MARK: &str = "_not_ported";

/// The error of everything in this file.
pub fn not_ported(qualified_name: &str) -> PyErr {
    PyNotImplementedError::new_err(format!("{qualified_name} is not ported yet"))
}

pub(super) fn function<'py>(
    name: &'static CStr,
    qualified: Bound<'py, PyString>,
    module: &Bound<'py, PyString>,
) -> PyResult<Object<'py>> {
    // One function serves all: `self` is the name.
    fn call<'py>(
        name: &Object<'py>,
        _: &Object<'py>,
        _: Option<&Object<'py>>,
    ) -> PyResult<Object<'py>> {
        Err(not_ported(&name.str()?.to_string_lossy()))
    }
    new_function(&Method::varargs_keywords(name, call), qualified.as_any(), module)
}

/// What a missing ufunc knows.
struct Ufunc {
    /// NumPy's Python files set `__module__`, `__doc__` and more.
    dict: *mut ffi::PyObject,
    name: &'static CStr,
    qualified: Py<PyString>,
    nin: usize,
    nout: usize,
}

/// `numpy.ufunc` as long as it is not ported.
pub static UFUNC: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy.ufunc")
        .instances_of::<Ufunc>()
        .slots(&[
            slot::tp_new(new_placeholder),
            slot::tp_call(|slf, _, _| Err(missing(slf))),
            slot::tp_repr(|slf| {
                let name = ufunc_data(slf).name.to_string_lossy();
                Ok(PyString::new(slf.py(), &format!("<ufunc '{name}'>")).into_any())
            }),
        ])
        .methods(&[
            Method::varargs_keywords(c"reduce", |slf, _, _| Err(missing(slf))),
            Method::varargs_keywords(c"accumulate", |slf, _, _| Err(missing(slf))),
            Method::varargs_keywords(c"reduceat", |slf, _, _| Err(missing(slf))),
            Method::varargs_keywords(c"outer", |slf, _, _| Err(missing(slf))),
            Method::varargs_keywords(c"at", |slf, _, _| Err(missing(slf))),
        ])
        .properties(&[
            Property::read_only(c"__name__", |slf| {
                let name = ufunc_data(slf).name.to_string_lossy();
                Ok(PyString::new(slf.py(), &name).into_any())
            }),
            Property::read_only(c"nin", |slf| int(slf, |u| u.nin)),
            Property::read_only(c"nout", |slf| int(slf, |u| u.nout)),
            Property::read_only(c"nargs", |slf| int(slf, |u| u.nin + u.nout)),
        ])
        .attribute(MARK, PyString::new(py, "numpy.ufunc").into_any())
        .build(py)
});

// SAFETY: `UFUNC` is built with `instances_of::<Ufunc>()`.
unsafe impl Payload for Ufunc {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &UFUNC;
    const DICT: Option<usize> = Some(offset_of!(Ufunc, dict));
}

fn ufunc_data<'a>(slf: &'a Object<'_>) -> &'a Ufunc {
    // SAFETY: only called with `self`.
    unsafe { data_unchecked::<Ufunc>(slf) }
}
fn missing(slf: &Object<'_>) -> PyErr {
    not_ported(&ufunc_data(slf).qualified.bind(slf.py()).to_string_lossy())
}
fn int<'py>(slf: &Object<'py>, get: impl Fn(&Ufunc) -> usize) -> PyResult<Object<'py>> {
    Ok(get(ufunc_data(slf)).into_pyobject(slf.py())?.into_any())
}

pub(super) fn ufunc<'py>(
    name: &'static CStr,
    qualified: Bound<'py, PyString>,
    nin: usize,
    nout: usize,
) -> PyResult<Object<'py>> {
    let py = qualified.py();
    let dict = std::ptr::null_mut();
    let data = Ufunc { dict, name, qualified: qualified.unbind(), nin, nout };
    new_instance(py, None, data)
}

/// A type that is not ported.
pub struct Class {
    full_name: &'static CStr,
    pub(super) base: Option<&'static str>,
    pub(super) metaclass: Option<&'static StaticType>,
    pub(super) subclassable: bool,
}

impl Class {
    pub(super) const fn new(full_name: &'static CStr) -> Class {
        Class { full_name, base: None, metaclass: None, subclassable: false }
    }

    pub(super) fn make<'py>(
        &self,
        module: &Bound<'py, PyModule>,
        qualified: Bound<'py, PyString>,
    ) -> PyResult<Object<'py>> {
        let py = module.py();
        let mut builder = TypeBuilder::new(self.full_name)
            .slots(&[slot::tp_new(new_placeholder)])
            .attribute(MARK, qualified.into_any());
        if self.subclassable {
            builder = builder.subclassable();
        }
        if let Some(base) = self.base {
            let base = match base.contains(':') {
                true => imports::entry_point(py, base)?,
                false => module.getattr(base)?,
            };
            builder = builder.base(base.cast::<PyType>()?);
        }
        if let Some(metaclass) = self.metaclass {
            builder = builder.metaclass(&metaclass.get(py)?);
        }
        Ok(builder.build(py)?.into_any())
    }
}

/// `tp_new` of missing types and their subclasses.
pub fn new_placeholder<'py>(
    cls: &Bound<'py, PyType>,
    _: &Object<'py>,
    _: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    Err(not_ported(&cls.getattr(MARK)?.str()?.to_string_lossy()))
}

/// Something that is neither function nor type.
struct Missing(Py<PyString>);

static MISSING: StaticType = StaticType::new(|py| {
    fn fail(slf: &Object<'_>) -> PyErr {
        // SAFETY: only called with `self`.
        not_ported(&unsafe { data_unchecked::<Missing>(slf) }.0.bind(slf.py()).to_string_lossy())
    }
    TypeBuilder::new(c"numpy._core._multiarray_umath._NotPorted")
        .instances_of::<Missing>()
        .slots(&[
            slot::tp_new(new_placeholder),
            slot::tp_call(|slf, _: &Object<'_>, _| Err(fail(slf))),
            slot::tp_iter(|slf| Err(fail(slf))),
            slot::mp_subscript(|slf, _| Err(fail(slf))),
            slot::mp_length(|slf| Err(fail(slf))),
            slot::nb_bool(|slf| Err(fail(slf))),
            slot::tp_getattro(|slf, name| {
                let text = name.str()?.to_string_lossy().into_owned();
                // `repr`, `isinstance` and the import machinery look at names like these.
                if text.starts_with("__") {
                    return generic_getattr(slf, name);
                }
                Err(fail(slf))
            }),
        ])
        .attribute(MARK, PyString::new(py, "this object").into_any())
        .build(py)
});

// SAFETY: `MISSING` is built with `instances_of::<Missing>()`.
unsafe impl Payload for Missing {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &MISSING;
}

fn generic_getattr<'py>(slf: &Object<'py>, name: &Object<'py>) -> PyResult<Object<'py>> {
    // SAFETY: valid objects.
    unsafe {
        let value = ffi::PyObject_GenericGetAttr(slf.as_ptr(), name.as_ptr());
        Bound::from_owned_ptr_or_err(slf.py(), value)
    }
}

pub(super) fn object(qualified: Bound<'_, PyString>) -> PyResult<Object<'_>> {
    new_instance(qualified.py(), None, Missing(qualified.unbind()))
}

//! `numpy.ufunc` objects (`ufunc_object.c`).

pub mod call;
pub mod extobj;
pub mod frompyfunc;
pub mod overrides;

use crate::prelude::*;
use crate::support::{StaticType, slots};
use pyo3::exceptions::{PyKeyError, PyRuntimeError};
use pyo3::types::PyInt;
use rustynumpy_core::ufunc::{Identity, Ufunc, registry};
use std::collections::HashMap;
use std::ptr::null_mut;
use std::sync::{Arc, LazyLock};

/// An instance of `ufunc`.
#[repr(C)]
pub struct UfuncObject {
    ob_base: ffi::PyObject,
    vectorcall: Option<ffi::vectorcallfunc>,
    dict: *mut ffi::PyObject,
    /// Owned; set for the whole life of the object.
    ufunc: *const Ufunc,
    /// What `__doc__` says after the signature.
    doc: Option<&'static str>,
}

pub static UFUNC_TYPE: StaticType = StaticType::new();

/// Rust's view of a `ufunc`.
#[repr(transparent)]
pub struct PyUfunc(PyAny);

impl pyo3::types::DerefToPyAny for PyUfunc {}
// SAFETY: the type object is initialised before any ufunc can exist.
unsafe impl PyTypeInfo for PyUfunc {
    #[inline]
    fn type_object_raw(_py: Python<'_>) -> *mut ffi::PyTypeObject {
        UFUNC_TYPE.as_ptr()
    }
}

pub trait UfuncMethods {
    /// The engine's side of the ufunc.
    fn ufunc(&self) -> &Ufunc;
}

impl UfuncMethods for Bound<'_, PyUfunc> {
    #[inline]
    fn ufunc(&self) -> &Ufunc {
        // SAFETY: valid as long as the object.
        unsafe { &*(*self.as_ptr().cast::<UfuncObject>()).ufunc }
    }
}

/// Creates the Python object for a ufunc without documentation.
pub fn new(py: Python<'_>, ufunc: Arc<Ufunc>) -> PyResult<Bound<'_, PyUfunc>> {
    with_doc(py, ufunc, None)
}

/// Creates the Python object for a ufunc.
pub fn with_doc<'py>(
    py: Python<'py>,
    ufunc: Arc<Ufunc>,
    doc: Option<&'static str>,
) -> PyResult<Bound<'py, PyUfunc>> {
    // SAFETY: the fields are set before anything can fail.
    unsafe {
        let ty = UFUNC_TYPE.as_ptr();
        let alloc = (*ty).tp_alloc.expect("types have tp_alloc");
        let obj = Bound::from_owned_ptr_or_err(py, alloc(ty, 0))?;
        let this = obj.as_ptr().cast::<UfuncObject>();
        (*this).vectorcall = Some(slot!(vectorcall PyUfunc, call::call));
        (*this).ufunc = Arc::into_raw(ufunc);
        (*this).doc = doc;
        // The dict must exist from the start.
        (*this).dict = PyDict::new(py).into_ptr();
        Ok(obj.cast_into_unchecked())
    }
}

unsafe fn dealloc(_py: Python<'_>, slf: *mut ffi::PyObject) {
    // SAFETY: the last reference is gone.
    unsafe {
        ffi::PyObject_GC_UnTrack(slf.cast());
        let this = &mut *slf.cast::<UfuncObject>();
        ffi::Py_XDECREF(std::mem::replace(&mut this.dict, null_mut()));
        if !this.ufunc.is_null() {
            drop(Arc::from_raw(this.ufunc));
        }
        ffi::PyObject_GC_Del(slf.cast());
    }
}

unsafe extern "C" fn traverse(
    slf: *mut ffi::PyObject,
    visit: ffi::visitproc,
    arg: *mut std::ffi::c_void,
) -> std::ffi::c_int {
    // SAFETY: called by the garbage collector on a valid object.
    unsafe {
        let this = &*slf.cast::<UfuncObject>();
        if !this.dict.is_null() {
            let result = visit(this.dict, arg);
            if result != 0 {
                return result;
            }
        }
        if this.ufunc.is_null() {
            0
        } else {
            frompyfunc::traverse(&*this.ufunc, visit, arg)
        }
    }
}

/// The documentation of the built-in ufuncs.
static DOCS: LazyLock<HashMap<&str, &str>> = LazyLock::new(|| {
    include_str!("docs.txt")
        .split('\x1e')
        .filter_map(|entry| entry.split_once('\x1f'))
        .collect()
});

fn repr<'py>(slf: &Bound<'py, PyUfunc>) -> PyResult<Obj<'py>> {
    Ok(PyString::new(slf.py(), &format!("<ufunc '{}'>", slf.ufunc().name)).into_any())
}

fn dict_of<'py>(slf: &Bound<'py, PyUfunc>) -> Bound<'py, PyDict> {
    // SAFETY: every ufunc has a dict.
    unsafe {
        let dict = (*slf.as_ptr().cast::<UfuncObject>()).dict;
        Bound::from_borrowed_ptr(slf.py(), dict).cast_into_unchecked()
    }
}

fn get_dict<'py>(slf: &Bound<'py, PyUfunc>) -> PyResult<Obj<'py>> {
    Ok(dict_of(slf).into_any())
}

fn doc<'py>(slf: &Bound<'py, PyUfunc>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    if let Some(doc) = dict_of(slf).get_item(intern!(py, "__doc__"))? {
        return Ok(doc);
    }
    let signature =
        imported!(py, "._core._internal", "_ufunc_doc_signature_formatter")?.call1((slf,))?;
    // SAFETY: `slf` is a ufunc.
    match unsafe { (*slf.as_ptr().cast::<UfuncObject>()).doc } {
        None => Ok(signature),
        Some(doc) => Ok(PyString::new(py, &format!("{}\n\n{doc}", signature.str()?)).into_any()),
    }
}

fn set_doc<'py>(slf: &Bound<'py, PyUfunc>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let key = intern!(slf.py(), "__doc__");
    match value {
        Some(value) => dict_of(slf).set_item(key, value),
        None => dict_of(slf).del_item(key),
    }
}

fn name<'py>(slf: &Bound<'py, PyUfunc>) -> PyResult<Obj<'py>> {
    Ok(PyString::new(slf.py(), &slf.ufunc().name).into_any())
}

fn int<'py>(py: Python<'py>, value: usize) -> PyResult<Obj<'py>> {
    Ok(value.into_pyobject(py)?.into_any())
}

fn nin<'py>(slf: &Bound<'py, PyUfunc>) -> PyResult<Obj<'py>> {
    int(slf.py(), slf.ufunc().nin)
}

fn nout<'py>(slf: &Bound<'py, PyUfunc>) -> PyResult<Obj<'py>> {
    int(slf.py(), slf.ufunc().nout)
}

fn nargs<'py>(slf: &Bound<'py, PyUfunc>) -> PyResult<Obj<'py>> {
    int(slf.py(), slf.ufunc().nargs())
}

fn ntypes<'py>(slf: &Bound<'py, PyUfunc>) -> PyResult<Obj<'py>> {
    int(slf.py(), slf.ufunc().types.len())
}

/// The loops as text, such as `"dd->d"`.
fn types<'py>(slf: &Bound<'py, PyUfunc>) -> PyResult<Obj<'py>> {
    let ufunc = slf.ufunc();
    let loops = ufunc.types.iter().map(|types| {
        let (inputs, outputs) = types.split_at(ufunc.nin);
        let text = |types: &[TypeNum]| {
            types
                .iter()
                .map(|num| num.char() as char)
                .collect::<String>()
        };
        format!("{}->{}", text(inputs), text(outputs))
    });
    Ok(PyList::new(slf.py(), loops.collect::<Vec<_>>())?.into_any())
}

/// The Python object for an identity (`PyUFunc_GetDefaultIdentity`).
pub fn identity_object<'py>(py: Python<'py>, identity: &Identity) -> PyResult<Obj<'py>> {
    Ok(match identity {
        Identity::Zero => PyInt::new(py, 0).into_any(),
        Identity::One => PyInt::new(py, 1).into_any(),
        Identity::MinusOne => PyInt::new(py, -1).into_any(),
        Identity::True => PyBool::new(py, true).to_owned().into_any(),
        Identity::False => PyBool::new(py, false).to_owned().into_any(),
        Identity::MinusInfinity => f64::NEG_INFINITY.into_pyobject(py)?.into_any(),
        Identity::None | Identity::ReorderableNone => py.None().into_bound(py),
        // SAFETY: a live object that the ufunc owns.
        Identity::Object(object) => unsafe { Bound::from_borrowed_ptr(py, object.as_ptr().cast()) },
    })
}

fn identity<'py>(slf: &Bound<'py, PyUfunc>) -> PyResult<Obj<'py>> {
    identity_object(slf.py(), &slf.ufunc().identity)
}

fn signature<'py>(slf: &Bound<'py, PyUfunc>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    Ok(match &slf.ufunc().signature {
        Some(signature) => PyString::new(py, &signature.text).into_any(),
        None => py.None().into_bound(py),
    })
}

/// Creates the type and the objects of all built-in ufuncs.
pub fn init(py: Python<'_>) -> PyResult<()> {
    extobj::init(py)?;
    // SAFETY: runs once; the slots match the struct layout.
    unsafe {
        UFUNC_TYPE.ready(py, qualified!(".ufunc"), size_of::<UfuncObject>(), |t| {
            t.tp_flags =
                ffi::Py_TPFLAGS_DEFAULT | ffi::Py_TPFLAGS_HAVE_VECTORCALL | ffi::Py_TPFLAGS_HAVE_GC;
            t.tp_dictoffset = std::mem::offset_of!(UfuncObject, dict) as isize;
            t.tp_vectorcall_offset = std::mem::offset_of!(UfuncObject, vectorcall) as isize;
            t.tp_dealloc = Some(slot!(dealloc dealloc));
            t.tp_traverse = Some(traverse);
            t.tp_call = Some(ffi::PyVectorcall_Call);
            t.tp_repr = Some(slot!(unary PyUfunc, repr));
            t.tp_str = Some(slot!(unary PyUfunc, repr));
            t.tp_methods = methods!(PyUfunc {
                "reduce" => call::reduce,
                "accumulate" => call::accumulate,
                "reduceat" => call::reduceat,
                "outer" => call::outer,
                "resolve_dtypes" => call::resolve_dtypes,
                "_resolve_dtypes_and_context" => call::resolve_dtypes_and_context,
                "_get_strided_loop" => call::get_strided_loop,
            } positional { "at" => call::at });
            t.tp_getset = getset!(PyUfunc {
                "__doc__" => doc, set set_doc;
                "__name__" => name;
                "__dict__" => get_dict, set slots::readonly;
                "nin" => nin;
                "nout" => nout;
                "nargs" => nargs;
                "ntypes" => ntypes;
                "types" => types;
                "identity" => identity;
                "signature" => signature;
            });
            // Lets `inspect.signature` describe ufuncs.
            let dict = PyDict::new(py);
            if let Ok(descriptor) = imported!(py, "._globals", "_signature_descriptor") {
                let _ = dict.set_item("__signature__", descriptor);
            }
            t.tp_dict = dict.into_ptr();
        })?;
    }
    let table = PyDict::new(py);
    for (name, ufunc) in registry::all() {
        table.set_item(name, with_doc(py, ufunc.clone(), DOCS.get(name).copied())?)?;
    }
    TABLE
        .set(py, table.unbind())
        .map_err(|_| PyRuntimeError::new_err("ufuncs were already initialised"))
}

/// The built-in ufuncs by name.
static TABLE: pyo3::sync::PyOnceLock<Py<PyDict>> = pyo3::sync::PyOnceLock::new();

/// A built-in ufunc.
pub fn lookup<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyUfunc>> {
    TABLE
        .get(py)
        .and_then(|table| table.bind(py).get_item(name).ok().flatten())
        .map(|ufunc| ufunc.cast_into().expect("the table only has ufuncs"))
        .ok_or_else(|| PyKeyError::new_err(name.to_owned()))
}

/// Publishes the ufuncs and the variable that holds the error state.
pub fn add_to_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.setattr("_extobj_contextvar", extobj::context_var(py))?;
    for (name, ufunc) in TABLE.get(py).expect("ufuncs are initialised").bind(py) {
        m.setattr(name.cast_into::<PyString>()?, ufunc)?;
    }
    for (alias, name) in [
        ("true_divide", "divide"),
        ("conj", "conjugate"),
        ("mod", "remainder"),
    ] {
        m.setattr(alias, lookup(py, name)?)?;
    }
    Ok(())
}

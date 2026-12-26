//! `numpy.ufunc`: the type and its attributes (`_core/src/umath/ufunc_object.c`; which ufuncs there
//! are and `_core/src/umath/umathmodule.c`).
//!
//! * [`new`] makes a ufunc object for any [`UFunc`]; [`object`] gives the only one there is for a
//!   ufunc of NumPy's table.
//! * [`ops`] has the ufuncs behind the operators and methods of arrays: `ops::ADD.call(py, &[a, b])`.
//! * Calls: [`call`], `reduce`, `accumulate` and `reduceat`: [`reduce`], `at`: [`at`].
//! * Protocols: [`overrides`] (`__array_ufunc__`) and [`array_function`] (`__array_function__`,
//!   `like=`).

pub mod array_function;
mod at;
mod call;
mod docs;
pub mod ops;
pub mod overrides;
pub mod pyfunc;
mod reduce;
mod resolve;
mod signature;

use std::borrow::Cow;
use std::cell::RefCell;
use std::mem::offset_of;
use std::sync::{Arc, LazyLock};

use pyo3::exceptions::PyKeyError;
use pyo3::ffi;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyFloat, PyList, PyString};
use rustynumpy_core::error::Error;
use rustynumpy_core::ufunc::{Identity, UFunc, table};

use crate::module::placeholder::not_ported;
use crate::runtime::call::vectorcall_of;
use crate::runtime::objects::from_element;
use crate::runtime::types::{
    Instance, Payload, StaticType, TypeBuilder, Visit, data, data_unchecked, new_instance,
    vectorcall_call,
};
use crate::runtime::{Args, Member, Method, Object, Property, errors, imports, slot};

/// What an instance of `numpy.ufunc` holds.
pub struct Ufunc {
    dict: *mut ffi::PyObject,
    vectorcall: Option<ffi::vectorcallfunc>,
    core: Core,
    doc: Option<Cow<'static, str>>,
    /// The Python objects that a ufunc made by `frompyfunc` refers to.
    function: Option<Arc<pyfunc::Function>>,
    /// The full name, for a ufunc that has no loops yet: every use of it fails.
    missing: Option<String>,
}

/// The ufunc itself.
pub enum Core {
    /// One that lives as long as the process.
    Static(&'static UFunc),
    /// One that belongs to the object.
    Own(Box<UFunc>),
}

impl From<UFunc> for Core {
    fn from(ufunc: UFunc) -> Core {
        Core::Own(Box::new(ufunc))
    }
}
impl From<&'static UFunc> for Core {
    fn from(ufunc: &'static UFunc) -> Core {
        Core::Static(ufunc)
    }
}

impl Ufunc {
    #[inline]
    fn core(&self) -> &UFunc {
        match &self.core {
            Core::Static(ufunc) => ufunc,
            Core::Own(ufunc) => ufunc,
        }
    }
}

/// `numpy.ufunc`
pub static UFUNC: StaticType = StaticType::new(|py| {
    let mut builder = TypeBuilder::new(c"numpy.ufunc")
        .instances_of::<Ufunc>()
        .not_instantiable()
        .slots(&[vectorcall_call(), slot::tp_repr(repr), slot::tp_str(repr)])
        .methods(METHODS)
        .properties(PROPERTIES)
        .members(&[DICT]);
    // Computes `__signature__` when it is asked for. A compiled module that is loaded without
    // NumPy's Python files has to do without: importing the package from here would run all of it.
    let package = py.import("sys")?.getattr("modules")?.contains("numpy")?;
    if package && let Ok(descriptor) = imports::SIGNATURE_DESCRIPTOR.get(py) {
        builder = builder.attribute("__signature__", descriptor.clone());
    }
    builder.build(py)
});

// SAFETY: `UFUNC` is built with `instances_of::<Ufunc>()`, and the fields have these types.
unsafe impl Payload for Ufunc {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &UFUNC;
    const DICT: Option<usize> = Some(offset_of!(Ufunc, dict));
    const VECTORCALL: Option<usize> = Some(offset_of!(Ufunc, vectorcall));
    const GC: bool = true;

    fn traverse(&self, visit: &mut Visit) {
        if let Some(function) = &self.function {
            function.traverse(visit);
        }
    }
}

// SAFETY: `new` puts a dictionary there.
const DICT: Member = unsafe {
    Member::read_only(
        c"__dict__",
        ffi::Py_T_OBJECT_EX,
        Instance::<Ufunc>::DATA + offset_of!(Ufunc, dict),
    )
};

static METHODS: &[Method] = &[
    Method::fastcall_keywords(c"reduce", |slf, args| reduce::reduce(ready(slf)?, args)),
    Method::fastcall_keywords(c"accumulate", |slf, args| reduce::accumulate(ready(slf)?, args)),
    Method::fastcall_keywords(c"reduceat", |slf, args| reduce::reduceat(ready(slf)?, args)),
    Method::fastcall_keywords(c"outer", |slf, args| call::outer(ready(slf)?, args)),
    Method::varargs(c"at", |slf, args| at::at(ready(slf)?, args)),
    Method::fastcall_keywords(c"resolve_dtypes", |slf, args| {
        resolve::resolve_dtypes(ready(slf)?, args)
    }),
    Method::fastcall_keywords(c"_resolve_dtypes_and_context", |slf, args| {
        resolve::resolve_dtypes_and_context(ready(slf)?, args)
    }),
    Method::fastcall_keywords(c"_get_strided_loop", |slf, args| {
        resolve::get_strided_loop(ready(slf)?, args)
    }),
];

static PROPERTIES: &[Property] = &[
    Property::new(c"__doc__", get_doc, set_doc),
    Property::read_only(c"__name__", |slf| {
        Ok(PyString::new(slf.py(), this(slf).core().name()).into_any())
    }),
    Property::read_only(c"nin", |slf| number(slf, UFunc::nin)),
    Property::read_only(c"nout", |slf| number(slf, UFunc::nout)),
    Property::read_only(c"nargs", |slf| number(slf, UFunc::nargs)),
    Property::read_only(c"ntypes", |slf| number(slf, |u| u.types().len())),
    Property::read_only(c"types", |slf| {
        Ok(PyList::new(slf.py(), this(slf).core().types())?.into_any())
    }),
    Property::read_only(c"identity", identity),
    Property::read_only(c"signature", |slf| {
        let signature = this(slf).core().signature().map(|s| s.to_string());
        Ok(signature.into_pyobject(slf.py())?.into_any())
    }),
];

/// The payload of `self`.
#[inline]
fn this<'a>(slf: &'a Object<'_>) -> &'a Ufunc {
    // SAFETY: only called with the `self` of methods and with objects made by `new`.
    unsafe { data_unchecked::<Ufunc>(slf) }
}

/// `self`, unless the ufunc is only a placeholder.
fn ready<'a, 'py>(slf: &'a Object<'py>) -> PyResult<&'a Object<'py>> {
    match &this(slf).missing {
        None => Ok(slf),
        Some(name) => Err(not_ported(name)),
    }
}

/// The ufunc inside of an instance of `numpy.ufunc`.
pub fn core_of<'a>(object: &'a Object<'_>) -> Option<&'a UFunc> {
    data::<Ufunc>(object).map(Ufunc::core)
}

fn repr<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    Ok(PyString::new(slf.py(), &format!("<ufunc '{}'>", this(slf).core().name())).into_any())
}

fn number<'py>(slf: &Object<'py>, get: impl Fn(&UFunc) -> usize) -> PyResult<Object<'py>> {
    Ok(get(this(slf).core()).into_pyobject(slf.py())?.into_any())
}

fn identity<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let core = this(slf).core();
    let int = |value: i32| Ok(value.into_pyobject(py)?.into_any());
    match core.identity() {
        Identity::None | Identity::Reorderable => Ok(py.None().into_bound(py)),
        Identity::Zero => int(0),
        Identity::One => int(1),
        Identity::MinusOne => int(-1),
        Identity::MinusInfinity => Ok(PyFloat::new(py, f64::NEG_INFINITY).into_any()),
        Identity::True => Ok(PyBool::new(py, true).to_owned().into_any()),
        Identity::False => Ok(PyBool::new(py, false).to_owned().into_any()),
        Identity::Object => Ok(core
            .object_identity()
            .map_or_else(|| py.None().into_bound(py), |value| from_element(py, value))),
    }
}

/// The dictionary of an instance.
fn dict<'a, 'py>(slf: &'a Object<'py>) -> Option<&'a Bound<'py, PyDict>> {
    // SAFETY: null, or a dictionary: `__dict__` cannot be replaced from Python.
    unsafe { crate::runtime::call::borrow_opt(slf.py(), &this(slf).dict) }
        .and_then(|dict| dict.cast::<PyDict>().ok())
}

/// The docstring that Python code has set, or a line with the arguments and the own one.
fn get_doc<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    if let Some(dict) = dict(slf)
        && let Some(set) = dict.get_item(intern!(py, "__doc__"))?
    {
        return Ok(set);
    }
    let doc = imports::UFUNC_DOC_SIGNATURE_FORMATTER.get(py)?.call1((slf,))?;
    let ufunc = this(slf);
    let own = match (&ufunc.doc, &ufunc.core) {
        (Some(doc), _) => Some(&**doc),
        (None, Core::Static(core)) => docs::find(core),
        (None, Core::Own(_)) => None,
    };
    match own {
        Some(own) => doc.add("\n\n")?.add(own),
        None => Ok(doc),
    }
}

fn set_doc(slf: &Object<'_>, value: Option<&Object<'_>>) -> PyResult<()> {
    let name = intern!(slf.py(), "__doc__");
    match (dict(slf), value) {
        (Some(dict), Some(value)) => dict.set_item(name, value),
        (Some(dict), None) => dict.del_item(name),
        // Only the collector takes the dictionary away.
        (None, _) => Err(PyKeyError::new_err("__doc__")),
    }
}

/// An instance of `numpy.ufunc`. `doc` is the docstring without the line with the arguments, which
/// Python code adds.
pub fn new<'py>(
    py: Python<'py>,
    core: impl Into<Core>,
    doc: Option<impl Into<Cow<'static, str>>>,
) -> PyResult<Object<'py>> {
    make(py, core.into(), doc.map(Into::into), None)
}

fn make<'py>(
    py: Python<'py>,
    core: Core,
    doc: Option<Cow<'static, str>>,
    function: Option<Arc<pyfunc::Function>>,
) -> PyResult<Object<'py>> {
    let data = Ufunc {
        dict: PyDict::new(py).into_ptr(),
        vectorcall: Some(vectorcall_of(call::call)),
        core,
        doc,
        function,
        missing: None,
    };
    new_instance(py, None, data)
}

/// A ufunc without loops: calls raise `NotImplementedError` with its full name.
pub(crate) fn placeholder<'py>(
    py: Python<'py>,
    name: &str,
    qualified: &str,
    nin: usize,
    nout: usize,
) -> PyResult<Object<'py>> {
    use crate::runtime::OrRaise;
    fn fail<'py>(slf: &Object<'py>, _: Args<'_, 'py>) -> PyResult<Object<'py>> {
        ready(slf).cloned()
    }
    let core = UFunc::new(name, nin, nout, Identity::None, None, Vec::new()).or_raise()?;
    let data = Ufunc {
        dict: PyDict::new(py).into_ptr(),
        vectorcall: Some(vectorcall_of(fail)),
        core: core.into(),
        doc: None,
        function: None,
        missing: Some(qualified.into()),
    };
    new_instance(py, None, data)
}

/// The Python object of a ufunc of NumPy's table. There is one for each, whoever asks for it.
pub fn object<'py>(py: Python<'py>, ufunc: &'static LazyLock<UFunc>) -> PyResult<&'py Object<'py>> {
    static OBJECTS: [PyOnceLock<Py<PyAny>>; table::ALL.len()] =
        [const { PyOnceLock::new() }; table::ALL.len()];
    match table::ALL.iter().position(|&u| std::ptr::eq(u, ufunc)) {
        Some(i) => OBJECTS[i]
            .get_or_try_init(py, || Ok(make(py, Core::Static(ufunc), None, None)?.unbind()))
            .map(|made| made.bind(py)),
        None => Ok(Box::leak(Box::new(make(py, Core::Static(ufunc), None, None)?))),
    }
}

thread_local! {
    /// The ufunc whose error is being made into an exception.
    static FAILED: RefCell<Option<Py<PyAny>>> = const { RefCell::new(None) };
}

/// The ufunc of that name, for exceptions that have the ufunc as an attribute.
pub fn by_name<'py>(py: Python<'py>, name: &str) -> PyResult<Object<'py>> {
    let failed = FAILED.with_borrow(|failed| failed.as_ref().map(|u| u.bind(py).clone()));
    if let Some(ufunc) = failed
        && core_of(&ufunc).is_some_and(|u| u.name() == name)
    {
        return Ok(ufunc);
    }
    match table::ALL.iter().find(|u| u.name() == name) {
        Some(ufunc) => object(py, ufunc).cloned(),
        None => py.import("numpy._core._multiarray_umath")?.getattr(name),
    }
}

/// Raise errors of a ufunc so that they refer to this object. Several ufuncs can have one name.
trait OrRaiseFor<T> {
    fn or_raise_for(self, ufunc: &Object<'_>) -> PyResult<T>;
}

impl<T> OrRaiseFor<T> for Result<T, Error> {
    #[inline]
    fn or_raise_for(self, ufunc: &Object<'_>) -> PyResult<T> {
        self.map_err(|error| raise_for(ufunc, error))
    }
}

#[cold]
fn raise_for(ufunc: &Object<'_>, error: Error) -> PyErr {
    let outer = FAILED.replace(Some(ufunc.clone().unbind()));
    let raised = errors::to_python(ufunc.py(), error);
    // The reference is dropped when the cell is no longer borrowed.
    let own = FAILED.replace(outer);
    drop(own);
    raised
}

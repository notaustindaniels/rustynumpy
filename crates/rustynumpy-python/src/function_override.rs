//! `__array_function__` dispatch (`arrayfunction_override.c`).

use crate::array::ARRAY_TYPE;
use crate::docs;
use crate::prelude::*;
use crate::support::docs::document;
use crate::support::{StaticType, attr, check_exact};
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::sync::PyOnceLock;
use std::ptr::null_mut;

/// The most types that may take part in one call (`NPY_MAXARGS`).
const MAX_TYPES: usize = 64;

/// `ndarray.__array_function__`, which stands for "no override".
fn default_method(py: Python<'_>) -> PyResult<&Obj<'_>> {
    static METHOD: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    METHOD
        .get_or_try_init(py, || {
            ARRAY_TYPE
                .bind(py)
                .getattr(intern!(py, "__array_function__"))
                .map(Bound::unbind)
        })
        .map(|method| method.bind(py))
}

/// The `__array_function__` method of an argument's type.
fn method_of<'py>(obj: &Obj<'py>) -> PyResult<Option<Obj<'py>>> {
    let py = obj.py();
    if check_exact(obj, &ARRAY_TYPE) {
        return default_method(py).cloned().map(Some);
    }
    // Failing lookups count as missing.
    Ok(attr::special(obj, intern!(py, "__array_function__")).unwrap_or(None))
}

/// Whether an argument certainly has no method of its own that would have to be tried.
fn has_no_override(obj: &Obj<'_>) -> bool {
    check_exact(obj, &ARRAY_TYPE) || attr::is_basic(obj.get_type_ptr())
}

/// An argument that takes part in the dispatch with its method.
type Implementation<'py> = (Obj<'py>, Obj<'py>);

/// The arguments whose methods are to be tried, subclasses before their base
/// classes and otherwise from left to right.
fn implementations<'py>(
    relevant: impl Iterator<Item = Obj<'py>>,
) -> PyResult<SmallVec<[Implementation<'py>; 4]>> {
    let mut found: SmallVec<[Implementation<'py>; 4]> = SmallVec::new();
    for argument in relevant {
        let ty = argument.get_type();
        if found.iter().any(|(other, _)| other.get_type().is(&ty)) {
            continue;
        }
        let Some(method) = method_of(&argument)? else {
            continue;
        };
        if found.len() >= MAX_TYPES {
            return Err(PyTypeError::new_err(format!(
                "maximum number ({MAX_TYPES}) of distinct argument types implementing __array_function__ exceeded"
            )));
        }
        let mut index = found.len();
        for (j, (other, _)) in found.iter().enumerate() {
            if argument.is_instance(&other.get_type())? {
                index = j;
                break;
            }
        }
        found.insert(index, (argument, method));
    }
    Ok(found)
}

fn as_iterable<'py>(relevant: Obj<'py>) -> PyResult<Bound<'py, PyAny>> {
    let message = c"dispatcher for __array_function__ did not return an iterable";
    // SAFETY: returns a new reference to a list or tuple, or fails.
    unsafe {
        Bound::from_owned_ptr_or_err(
            relevant.py(),
            ffi::PySequence_Fast(relevant.as_ptr(), message.as_ptr()),
        )
    }
}

fn items<'a, 'py>(fast: &'a Obj<'py>) -> Box<dyn Iterator<Item = Obj<'py>> + 'a> {
    match (fast.cast::<PyTuple>(), fast.cast::<PyList>()) {
        (Ok(tuple), _) => Box::new(tuple.iter()),
        (_, Ok(list)) => Box::new(list.iter()),
        _ => unreachable!("PySequence_Fast returns lists and tuples"),
    }
}

/// `_get_implementing_args(relevant_args)`
pub fn get_implementing_args<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.no_keywords("_get_implementing_args")?;
    let [relevant] = args.exactly("array__get_implementing_args")?;
    let relevant = as_iterable(relevant.clone())?;
    let found = implementations(items(&relevant))?;
    Ok(PyList::new(py, found.iter().map(|(argument, _)| argument))?.into_any())
}

/// `ndarray.__array_function__(func, types, args, kwargs)`
pub fn default_array_function<'py>(
    func: &Obj<'py>,
    types: &Obj<'py>,
    args: &Obj<'py>,
    kwargs: Option<&Obj<'py>>,
) -> PyResult<Obj<'py>> {
    let py = func.py();
    let base = ARRAY_TYPE.bind(py);
    for ty in types.try_iter()? {
        // SAFETY: a type check that may run Python code.
        match unsafe { ffi::PyObject_IsSubclass(ty?.as_ptr(), base.as_ptr()) } {
            1 => {}
            0 => return Ok(py.NotImplemented().into_bound(py)),
            _ => return Err(PyErr::fetch(py)),
        }
    }
    let implementation = func.getattr_opt(intern!(py, "_implementation"))?;
    let callable = implementation.as_ref().unwrap_or(func);
    let kwargs = kwargs.map_or(null_mut(), |kwargs| kwargs.as_ptr());
    // SAFETY: a tuple and an optional dict, which the callers have checked.
    unsafe {
        Bound::from_owned_ptr_or_err(
            py,
            ffi::PyObject_Call(callable.as_ptr(), args.as_ptr(), kwargs),
        )
    }
}

fn call_method<'py>(
    (argument, method): &Implementation<'py>,
    public_api: &Obj<'py>,
    types: &Bound<'py, PyTuple>,
    args: &Bound<'py, PyTuple>,
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<Obj<'py>> {
    if method.is(default_method(argument.py())?) {
        return default_array_function(
            public_api,
            types.as_any(),
            args.as_any(),
            Some(kwargs.as_any()),
        );
    }
    method.call1((argument, public_api, types, args, kwargs))
}

fn no_matching_types<'py>(public_api: &Obj<'py>, types: &Bound<'py, PyTuple>) -> PyErr {
    let format = || {
        imported!(
            types.py(),
            "._core._internal",
            "array_function_errmsg_formatter"
        )?
        .call1((public_api, types))
    };
    match format() {
        Ok(message) => PyTypeError::new_err(message.unbind()),
        Err(err) => err,
    }
}

/// Returns early if `like` is an object whose class creates the array.
macro_rules! honour_like {
    ($name:literal, $like:expr, $args:expr) => {
        if let Some(like) = $like.filter(|like| !like.is_none())
            && let Some(result) = $crate::function_override::dispatch_like($name, like, $args)?
        {
            return Ok(result);
        }
    };
}
pub(crate) use honour_like;

/// Hands a function with a `like=` argument over to the type of `like`
/// (`array_implement_c_array_function_creation`). `None` means that NumPy's own
/// implementation should run.
pub fn dispatch_like<'py>(
    name: &str,
    like: &Obj<'py>,
    args: &Args<'_, 'py>,
) -> PyResult<Option<Obj<'py>>> {
    let py = like.py();
    let Some(method) = method_of(like)? else {
        return Err(PyTypeError::new_err(
            "The `like` argument must be an array-like that implements the `__array_function__` protocol.",
        ));
    };
    if method.is(default_method(py)?) {
        return Ok(None);
    }
    let positional = args.positional_tuple()?;
    let keywords = args.keyword_dict()?.unwrap_or_else(|| PyDict::new(py));
    keywords.del_item(intern!(py, "like"))?;
    let types = PyTuple::new(py, [like.get_type()])?;
    let public_api = py.import(package!())?.getattr(name)?;
    if !public_api.is_callable() {
        return Err(PyRuntimeError::new_err(format!(
            "{}.{name} is not callable.",
            package!()
        )));
    }
    let result = call_method(
        &(like.clone(), method),
        &public_api,
        &types,
        &positional,
        &keywords,
    )?;
    if result.is(py.NotImplemented()) {
        return Err(no_matching_types(&public_api, &types));
    }
    Ok(Some(result))
}

/// An instance of `_ArrayFunctionDispatcher`, which all public functions are
/// wrapped in.
#[repr(C)]
struct DispatcherObject {
    ob_base: ffi::PyObject,
    vectorcall: Option<ffi::vectorcallfunc>,
    dict: *mut ffi::PyObject,
    /// Returns the arguments to dispatch on; null for functions with `like=`,
    /// which dispatch on their first argument.
    relevant_arg_func: *mut ffi::PyObject,
    default_impl: *mut ffi::PyObject,
    /// Names that are exchanged in the messages of `TypeError`s.
    dispatcher_name: *mut ffi::PyObject,
    public_name: *mut ffi::PyObject,
}

static DISPATCHER_TYPE: StaticType = StaticType::new();

unsafe extern "C" fn dispatcher_vectorcall(
    slf: *mut ffi::PyObject,
    args: *const *mut ffi::PyObject,
    nargsf: usize,
    names: *mut ffi::PyObject,
) -> *mut ffi::PyObject {
    let call: ffi::PyCFunctionFastWithKeywords = trampoline_vectorcall();
    // SAFETY: forwards the interpreter's call; the count keeps its flag bit.
    unsafe { call(slf, args, nargsf as isize, names) }
}

fn trampoline_vectorcall() -> ffi::PyCFunctionFastWithKeywords {
    crate::support::slots::uncounted_trampoline!(
        fastcall_cfunction_with_keywords,
        |py,
         slf: *mut ffi::PyObject,
         args: *const *mut ffi::PyObject,
         nargsf: isize,
         names: *mut ffi::PyObject|
         -> *mut ffi::PyObject {
            // SAFETY: called with the vectorcall convention on a dispatcher.
            unsafe { dispatch(py, slf, args, nargsf as usize, names) }.map(Bound::into_ptr)
        }
    )
}

unsafe fn dispatch<'py>(
    py: Python<'py>,
    slf: *mut ffi::PyObject,
    mut args: *const *mut ffi::PyObject,
    mut nargsf: usize,
    names: *mut ffi::PyObject,
) -> PyResult<Obj<'py>> {
    // SAFETY: the fields never change after creation, and the caller keeps the
    // dispatcher and the arguments alive.
    unsafe {
        let this = &*slf.cast::<DispatcherObject>();
        let call = |func: *mut ffi::PyObject, args, nargsf| {
            Bound::from_owned_ptr_or_err(py, ffi::PyObject_Vectorcall(func, args, nargsf, names))
        };
        let default_impl = Borrowed::from_ptr(py, this.default_impl);
        let (public_api, found) = if this.relevant_arg_func.is_null() {
            if ffi::PyVectorcall_NARGS(nargsf) == 0 {
                return Err(PyTypeError::new_err(format!(
                    "`like` argument dispatching, but first argument is not positional in call to {}.",
                    default_impl.str()?
                )));
            }
            let like = Bound::from_borrowed_ptr(py, *args);
            let Some(method) = method_of(&like)? else {
                return Err(PyTypeError::new_err(
                    "The `like` argument must be an array-like that implements the `__array_function__` protocol.",
                ));
            };
            // The argument is not passed on.
            nargsf = (ffi::PyVectorcall_NARGS(nargsf) as usize - 1)
                | ffi::PY_VECTORCALL_ARGUMENTS_OFFSET;
            args = args.add(1);
            (default_impl, SmallVec::from_iter([(like, method)]))
        } else {
            let relevant = call(this.relevant_arg_func, args, nargsf)
                .map_err(|err| fix_name(py, this, err))?;
            if let Ok(relevant) = relevant.cast_exact::<PyTuple>()
                && relevant.as_slice().iter().all(has_no_override)
            {
                return call(this.default_impl, args, nargsf);
            }
            let relevant = as_iterable(relevant)?;
            (
                Borrowed::from_ptr(py, slf),
                implementations(items(&relevant))?,
            )
        };
        let default = default_method(py)?;
        if found.iter().all(|(_, method)| method.is(default)) {
            return call(this.default_impl, args, nargsf);
        }
        let packed = Args::from_fastcall(py, args, ffi::PyVectorcall_NARGS(nargsf), names);
        let positional = packed.positional_tuple()?;
        let keywords = packed.keyword_dict()?.unwrap_or_else(|| PyDict::new(py));
        let types = PyTuple::new(py, found.iter().map(|(argument, _)| argument.get_type()))?;
        for implementation in &found {
            let result = call_method(implementation, &public_api, &types, &positional, &keywords)?;
            if !result.is(py.NotImplemented()) {
                return Ok(result);
            }
        }
        Err(no_matching_types(&public_api, &types))
    }
}

/// Errors about wrong arguments come from the dispatcher function, whose name
/// means nothing to users.
unsafe fn fix_name(py: Python<'_>, this: &DispatcherObject, err: PyErr) -> PyErr {
    if !err.is_instance_of::<PyTypeError>(py) {
        return err;
    }
    let renamed = || -> PyResult<Option<PyErr>> {
        let args = err
            .value(py)
            .getattr(intern!(py, "args"))?
            .cast_into::<PyTuple>()?;
        if args.len() != 1 {
            return Ok(None);
        }
        let message = args.get_item(0)?.cast_into_exact::<PyString>()?;
        // SAFETY: strings that live as long as the dispatcher.
        let (from, to) = unsafe {
            (
                Borrowed::from_ptr(py, this.dispatcher_name),
                Borrowed::from_ptr(py, this.public_name),
            )
        };
        if !message
            .call_method1(intern!(py, "startswith"), (from,))?
            .is_truthy()?
        {
            return Ok(None);
        }
        let message = message.call_method1(intern!(py, "replace"), (from, to, 1))?;
        Ok(Some(PyTypeError::new_err(message.unbind())))
    };
    renamed().ok().flatten().unwrap_or(err)
}

fn dispatcher_new<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = cls.py();
    let ([relevant, implementation], []) =
        args.parse_c("_ArrayFunctionDispatcher", ["", ""], [])?;
    // SAFETY: the fields are set before anything can fail.
    let (obj, this) = unsafe {
        let ty = DISPATCHER_TYPE.as_ptr();
        let alloc = (*ty).tp_alloc.expect("types have tp_alloc");
        let obj = Bound::from_owned_ptr_or_err(py, alloc(ty, 0))?;
        let this = &mut *obj.as_ptr().cast::<DispatcherObject>();
        this.vectorcall = Some(dispatcher_vectorcall);
        this.default_impl = implementation.clone().into_ptr();
        this.dict = PyDict::new(py).into_ptr();
        (obj, this)
    };
    if !relevant.is_none() {
        this.dispatcher_name = relevant.getattr(intern!(py, "__qualname__"))?.into_ptr();
        this.public_name = implementation
            .getattr(intern!(py, "__qualname__"))?
            .into_ptr();
        this.relevant_arg_func = relevant.clone().into_ptr();
    }
    Ok(obj)
}

unsafe fn dispatcher_dealloc(_py: Python<'_>, slf: *mut ffi::PyObject) {
    // SAFETY: the last reference is gone.
    unsafe {
        let this = &mut *slf.cast::<DispatcherObject>();
        for field in [
            &mut this.relevant_arg_func,
            &mut this.default_impl,
            &mut this.dict,
            &mut this.dispatcher_name,
            &mut this.public_name,
        ] {
            ffi::Py_XDECREF(std::mem::replace(field, null_mut()));
        }
        ffi::PyObject_Free(slf.cast());
    }
}

fn implementation<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    // SAFETY: a dispatcher owns a reference to its implementation.
    Ok(unsafe {
        Bound::from_borrowed_ptr(
            slf.py(),
            (*slf.as_ptr().cast::<DispatcherObject>()).default_impl,
        )
    })
}

fn dispatcher_str<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    implementation(slf)?.str().map(Bound::into_any)
}

fn dispatcher_repr<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let name = slf.getattr(intern!(slf.py(), "__name__"))?.str()?;
    Ok(PyString::new(
        slf.py(),
        &format!("<function {name} at {:p}>", slf.as_ptr()),
    )
    .into_any())
}

fn dispatcher_reduce<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    slf.getattr(intern!(slf.py(), "__qualname__"))
}

fn dispatcher_dict<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    // SAFETY: a new reference or an error.
    unsafe {
        Bound::from_owned_ptr_or_err(
            slf.py(),
            ffi::PyObject_GenericGetDict(slf.as_ptr(), null_mut()),
        )
    }
}

unsafe extern "C" fn dispatcher_get(
    slf: *mut ffi::PyObject,
    obj: *mut ffi::PyObject,
    _cls: *mut ffi::PyObject,
) -> *mut ffi::PyObject {
    unsafe extern "C" {
        fn PyMethod_New(func: *mut ffi::PyObject, slf: *mut ffi::PyObject) -> *mut ffi::PyObject;
    }
    // SAFETY: live objects; binding works as for Python functions.
    unsafe {
        if obj.is_null() {
            ffi::Py_INCREF(slf);
            return slf;
        }
        PyMethod_New(slf, obj)
    }
}

pub fn type_object(py: Python<'_>) -> PyResult<Bound<'_, PyType>> {
    Ok(DISPATCHER_TYPE.bind(py))
}

pub fn init(py: Python<'_>) -> PyResult<()> {
    // SAFETY: runs once; the slots match the struct layout.
    unsafe {
        DISPATCHER_TYPE.ready(py, qualified!("._ArrayFunctionDispatcher"), size_of::<DispatcherObject>(), |t| {
            t.tp_flags = ffi::Py_TPFLAGS_DEFAULT
                | ffi::Py_TPFLAGS_HAVE_VECTORCALL
                | ffi::Py_TPFLAGS_METHOD_DESCRIPTOR;
            t.tp_dictoffset = std::mem::offset_of!(DispatcherObject, dict) as isize;
            t.tp_vectorcall_offset = std::mem::offset_of!(DispatcherObject, vectorcall) as isize;
            t.tp_dealloc = Some(slot!(dealloc dispatcher_dealloc));
            t.tp_new = Some(slot!(new dispatcher_new));
            t.tp_call = Some(ffi::PyVectorcall_Call);
            t.tp_str = Some(slot!(unary PyAny, dispatcher_str));
            t.tp_repr = Some(slot!(unary PyAny, dispatcher_repr));
            t.tp_descr_get = Some(dispatcher_get);
            let methods = methods!(PyAny {} none { "__reduce__" => dispatcher_reduce });
            t.tp_methods = document(methods, docs::DISPATCHER);
            t.tp_getset = getset!(PyAny { "__dict__" => dispatcher_dict; "_implementation" => implementation; });
        })
    }
}

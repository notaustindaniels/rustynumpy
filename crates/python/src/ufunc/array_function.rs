//! `__array_function__`: functions of NumPy that arguments can take over, and `like=`
//! (`_core/src/multiarray/arrayfunction_override.c`, `array_function` in `methods.c`).

use std::mem::offset_of;

use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::ffi;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyNotImplemented, PyString, PyTuple, PyType};
use smallvec::SmallVec;

use crate::array::{NDARRAY, is_exact, lookup};
use crate::parse_tuple;
use crate::runtime::args::required;
use crate::runtime::call::vectorcall_of;
use crate::runtime::types::{
    Payload, StaticType, TypeBuilder, data_unchecked, new_instance, vectorcall_call,
};
use crate::runtime::{Args, Method, Object, Property, imports, slot};

/// The number of types that can take part in one call (`NPY_MAXARGS`).
const MAXARGS: usize = 64;

/// The arguments with a method `__array_function__`, each with the method of its type.
type Implementing<'py> = SmallVec<[(Object<'py>, Object<'py>); 4]>;

/// `ndarray.__array_function__`
fn default_method(py: Python<'_>) -> PyResult<&Object<'_>> {
    static METHOD: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let find = || Ok(NDARRAY.get(py)?.getattr("__array_function__")?.unbind());
    METHOD.get_or_try_init(py, find).map(|method| method.bind(py))
}

fn is_default(method: &Object<'_>) -> PyResult<bool> {
    Ok(method.is(default_method(method.py())?))
}

/// The method of the type of `object`. Errors of the lookup are ignored (`get_array_function`).
fn method_of<'py>(object: &Object<'py>) -> Option<Object<'py>> {
    let py = object.py();
    if is_exact(object) {
        return default_method(py).ok().cloned();
    }
    lookup::on_type(object, intern!(py, "__array_function__")).ok().flatten()
}

/// One argument of each type that has the method, from left to right, but subclasses before their
/// bases (`get_implementing_args_and_methods`).
fn implementing<'py>(relevant: &[Object<'py>]) -> PyResult<Implementing<'py>> {
    let mut found = Implementing::new();
    for argument in relevant {
        let seen = |(other, _): &(Object<'py>, _)| other.get_type_ptr() == argument.get_type_ptr();
        if found.iter().any(seen) {
            continue;
        }
        let Some(method) = method_of(argument) else { continue };
        if found.len() >= MAXARGS {
            return Err(PyTypeError::new_err(format!(
                "maximum number ({MAXARGS}) of distinct argument types implementing \
                 __array_function__ exceeded"
            )));
        }
        let mut place = found.len();
        for (i, (other, _)) in found.iter().enumerate() {
            // An error in `__instancecheck__` counts as yes, and is not reported.
            if argument.is_instance(&other.get_type()).unwrap_or(true) {
                place = i;
                break;
            }
        }
        found.insert(place, (argument.clone(), method));
    }
    Ok(found)
}

/// The items of a list or tuple, or of what is made of another iterable (`PySequence_Fast`).
fn items<'py>(iterable: &Object<'py>, message: &'static str) -> PyResult<Vec<Object<'py>>> {
    if let Ok(tuple) = iterable.cast::<PyTuple>() {
        return Ok(tuple.iter().collect());
    }
    if let Ok(list) = iterable.cast::<PyList>() {
        return Ok(list.iter().collect());
    }
    let py = iterable.py();
    let iterator = iterable.try_iter().map_err(|error| {
        if error.is_instance_of::<PyTypeError>(py) { PyTypeError::new_err(message) } else { error }
    })?;
    iterator.collect()
}

const NOT_ITERABLE: &str = "dispatcher for __array_function__ did not return an iterable";

/// `_get_implementing_args(relevant_args)`, for tests
pub fn get_implementing_args<'py>(
    module: &Object<'py>,
    args: &Object<'py>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"O:array__get_implementing_args", relevant: required());
    let found = implementing(&items(&relevant, NOT_ITERABLE)?)?;
    Ok(PyList::new(module.py(), found.into_iter().map(|(argument, _)| argument))?.into_any())
}

/// What `ndarray.__array_function__` does (`array_function_method_impl`).
fn run_default<'py>(
    function: &Object<'py>,
    types: &[Object<'py>],
    args: &Bound<'py, PyTuple>,
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<Object<'py>> {
    let py = function.py();
    let ndarray = NDARRAY.get(py)?;
    for ty in types {
        // SAFETY: valid objects.
        match unsafe { ffi::PyObject_IsSubclass(ty.as_ptr(), ndarray.as_ptr()) } {
            -1 => return Err(PyErr::fetch(py)),
            0 => return Ok(PyNotImplemented::get(py).to_owned().into_any()),
            _ => {}
        }
    }
    // The implementation instead of the function itself, which would look for overrides again.
    // Functions with `like=` have none, but that argument is gone by now.
    match function.getattr_opt(intern!(py, "_implementation"))? {
        Some(implementation) => implementation.call(args, Some(kwargs)),
        None => function.call(args, Some(kwargs)),
    }
}

/// `ndarray.__array_function__(func, types, args, kwargs)`
pub(crate) fn array_function<'py>(
    _slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"OOOO:__array_function__", [c"func", c"types", c"args", c"kwargs"],
        function: required(), types: required(), args: required(), kwargs: required());
    let Ok(args) = args.cast_exact::<PyTuple>() else {
        return Err(PyTypeError::new_err("args must be a tuple."));
    };
    let Ok(kwargs) = kwargs.cast_exact::<PyDict>() else {
        return Err(PyTypeError::new_err("kwargs must be a dict."));
    };
    let message = "types argument to ndarray.__array_function__ must be iterable";
    run_default(&function, &items(&types, message)?, args, kwargs)
}

/// Let the arguments try, one after the other. `None` if all of them return `NotImplemented`.
fn try_all<'py>(
    found: &[(Object<'py>, Object<'py>)],
    function: &Object<'py>,
    types: &Bound<'py, PyTuple>,
    args: &Bound<'py, PyTuple>,
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<Option<Object<'py>>> {
    for (argument, method) in found {
        let result = match is_default(method)? {
            true => run_default(function, types.as_slice(), args, kwargs)?,
            false => method.call1((argument, function, types, args, kwargs))?,
        };
        if !result.is(PyNotImplemented::get(function.py())) {
            return Ok(Some(result));
        }
    }
    Ok(None)
}

/// `set_no_matching_types_error`
fn no_match(function: &Object<'_>, types: &Bound<'_, PyTuple>) -> PyErr {
    let message = imports::ARRAY_FUNCTION_ERRMSG_FORMATTER
        .get(function.py())
        .and_then(|format| format.call1((function, types)));
    match message {
        Ok(message) => PyTypeError::new_err(message.unbind()),
        Err(error) => error,
    }
}

const NO_PROTOCOL: &str = "The `like` argument must be an array-like that implements the \
                           `__array_function__` protocol.";

/// Leave the call of a function that makes arrays to the argument `like=`
/// (`array_implement_c_array_function_creation`).
///
/// `name` is that of the function in the module `numpy`, and `args` are its arguments with `like`
/// among the keywords. `None` means that the function shall go on as if there were no `like`:
///
/// ```ignore
/// if let Some(like) = like.filter(|like| !like.is_none())
///     && let Some(result) = array_function::creation("array", like, args)?
/// {
///     return Ok(result);
/// }
/// ```
pub fn creation<'py>(
    name: &str,
    like: &Object<'py>,
    args: Args<'_, 'py>,
) -> PyResult<Option<Object<'py>>> {
    let kwargs = PyDict::new(like.py());
    for (key, value) in args.keywords() {
        kwargs.set_item(key, value)?;
    }
    creation_with(name, like, || PyTuple::new(like.py(), args.positional()), &kwargs)
}

/// [`creation`] for functions that receive a tuple and a dictionary, which stays unchanged.
pub fn creation_from_tuple<'py>(
    name: &str,
    like: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Option<Object<'py>>> {
    let kwargs = match kwargs {
        Some(kwargs) => kwargs.cast::<PyDict>()?.copy()?,
        None => PyDict::new(like.py()),
    };
    creation_with(name, like, || Ok(args.cast::<PyTuple>()?.clone()), &kwargs)
}

fn creation_with<'py>(
    name: &str,
    like: &Object<'py>,
    args: impl FnOnce() -> PyResult<Bound<'py, PyTuple>>,
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<Option<Object<'py>>> {
    let py = like.py();
    let method = method_of(like).ok_or_else(|| PyTypeError::new_err(NO_PROTOCOL))?;
    if is_default(&method)? {
        return Ok(None);
    }
    let args = args()?;
    let types = PyTuple::new(py, [like.get_type()])?;
    kwargs.del_item(intern!(py, "like"))?;
    let function = py.import(intern!(py, "numpy"))?.getattr(name)?;
    if !function.is_callable() {
        return Err(PyRuntimeError::new_err(format!("numpy.{name} is not callable.")));
    }
    match try_all(&[(like.clone(), method)], &function, &types, &args, kwargs)? {
        Some(result) => Ok(Some(result)),
        None => Err(no_match(&function, &types)),
    }
}

// ---------------------------------------------------------------------------------------------
// the functions of NumPy that are written in Python

/// What stands in front of a function written in Python.
struct Dispatcher {
    dict: *mut ffi::PyObject,
    vectorcall: Option<ffi::vectorcallfunc>,
    /// Returns the arguments that can take over the call. `None` if the first argument is that of
    /// `like=`.
    relevant: Option<Relevant>,
    implementation: Py<PyAny>,
}

struct Relevant {
    function: Py<PyAny>,
    /// The `__qualname__` of `function` and that of the implementation, for errors about wrong
    /// arguments: Python names the first, but users know the second.
    own_name: Py<PyAny>,
    public_name: Py<PyAny>,
}

/// `numpy._core._multiarray_umath._ArrayFunctionDispatcher`
pub static DISPATCHER: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy._ArrayFunctionDispatcher")
        .instances_of::<Dispatcher>()
        .flags(ffi::Py_TPFLAGS_METHOD_DESCRIPTOR)
        .slots(&[
            slot::tp_new(new),
            vectorcall_call(),
            slot::tp_str(|slf| Ok(this(slf).implementation.bind(slf.py()).str()?.into_any())),
            slot::tp_repr(|slf| {
                let name = slf.getattr(intern!(slf.py(), "__name__"))?;
                // SAFETY: a format string with its arguments.
                unsafe {
                    let format = c"<function %S at %p>".as_ptr();
                    let text = ffi::PyUnicode_FromFormat(format, name.as_ptr(), slf.as_ptr());
                    Bound::from_owned_ptr_or_err(slf.py(), text)
                }
            }),
            slot::tp_descr_get(|slf, object, _class| match object {
                None => Ok(slf.clone()),
                Some(object) => imports::METHOD_TYPE.get(slf.py())?.call1((slf, object)),
            }),
        ])
        .methods(&[Method::no_args(c"__reduce__", |slf| {
            slf.getattr(intern!(slf.py(), "__qualname__"))
        })])
        .properties(&[
            Property::DICT,
            Property::read_only(c"_implementation", |slf| {
                Ok(this(slf).implementation.bind(slf.py()).clone())
            }),
        ])
        .build(py)
});

// SAFETY: `DISPATCHER` is built with `instances_of::<Dispatcher>()`, and the fields have these
// types. As in NumPy the collector does not look into the instances: they live as long as their
// module.
unsafe impl Payload for Dispatcher {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &DISPATCHER;
    const DICT: Option<usize> = Some(offset_of!(Dispatcher, dict));
    const VECTORCALL: Option<usize> = Some(offset_of!(Dispatcher, vectorcall));
}

#[inline]
fn this<'a>(slf: &'a Object<'_>) -> &'a Dispatcher {
    // SAFETY: only called with the `self` of methods.
    unsafe { data_unchecked::<Dispatcher>(slf) }
}

/// `_ArrayFunctionDispatcher(dispatcher, implementation)`
fn new<'py>(
    cls: &Bound<'py, PyType>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = cls.py();
    parse_tuple!(args, kwargs, c"OO:_ArrayFunctionDispatcher", [c"", c""],
        function: required(), implementation: required());
    let relevant = if function.is_none() {
        None
    } else {
        let name = intern!(py, "__qualname__");
        Some(Relevant {
            own_name: function.getattr(name)?.unbind(),
            public_name: implementation.getattr(name)?.unbind(),
            function: function.unbind(),
        })
    };
    let data = Dispatcher {
        dict: PyDict::new(py).into_ptr(),
        vectorcall: Some(vectorcall_of(call)),
        relevant,
        implementation: implementation.unbind(),
    };
    new_instance(py, None, data)
}

/// Call `function` with the same arguments, without those in front of `skip`.
fn forward<'py>(function: &Py<PyAny>, args: &Args<'_, 'py>, skip: usize) -> PyResult<Object<'py>> {
    let (values, positional, names) = args.as_raw();
    // SAFETY: the arguments are alive, and there are at least `skip` positional ones. With one
    // skipped, the place in front of the others belongs to the caller, who does not mind if it
    // changes for a moment.
    unsafe {
        let offset = if skip > 0 { ffi::PY_VECTORCALL_ARGUMENTS_OFFSET } else { 0 };
        let count = (positional - skip) | offset;
        let values = if skip > 0 { values.add(skip) } else { values };
        let result = ffi::PyObject_Vectorcall(function.as_ptr(), values, count, names);
        Bound::from_owned_ptr_or_err(args.py(), result)
    }
}

/// `dispatcher_vectorcall`
fn call<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let own = this(slf);
    let implementation = own.implementation.bind(py);
    let (public, found, skip) = match &own.relevant {
        Some(relevant) => {
            let arguments = forward(&relevant.function, &args, 0)
                .map_err(|error| with_public_name(py, relevant, error))?;
            let found = match arguments.cast::<PyTuple>() {
                Ok(tuple) => implementing(tuple.as_slice())?,
                Err(_) => implementing(&items(&arguments, NOT_ITERABLE)?)?,
            };
            (slf, found, 0)
        }
        None => {
            let Some(like) = args.positional().first() else {
                return Err(PyTypeError::new_err(format!(
                    "`like` argument dispatching, but first argument is not positional in call to \
                     {}.",
                    crate::runtime::text::lossy(&implementation.str()?)
                )));
            };
            let method = method_of(like).ok_or_else(|| PyTypeError::new_err(NO_PROTOCOL))?;
            (implementation, Implementing::from_iter([(like.clone(), method)]), 1)
        }
    };
    // Only arrays, or nothing that knows the protocol.
    let mut taken_over = false;
    for (argument, method) in &found {
        if !is_exact(argument) && !is_default(method)? {
            taken_over = true;
            break;
        }
    }
    if !taken_over {
        return forward(&own.implementation, &args, skip);
    }

    let positional = PyTuple::new(py, &args.positional()[skip..])?;
    let kwargs = PyDict::new(py);
    for (name, value) in args.keywords() {
        kwargs.set_item(name, value)?;
    }
    let types = PyTuple::new(py, found.iter().map(|(argument, _)| argument.get_type()))?;
    match try_all(&found, public, &types, &positional, &kwargs)? {
        Some(result) => Ok(result),
        None => Err(no_match(public, &types)),
    }
}

/// Replace the name of the dispatcher at the start of a `TypeError` (`fix_name_if_typeerror`).
#[cold]
fn with_public_name(py: Python<'_>, relevant: &Relevant, error: PyErr) -> PyErr {
    if !error.is_instance_of::<PyTypeError>(py) {
        return error;
    }
    let renamed = || -> PyResult<Option<Py<PyAny>>> {
        let args = error.value(py).getattr("args")?;
        let Ok(args) = args.cast_exact::<PyTuple>() else { return Ok(None) };
        if args.len() != 1 {
            return Ok(None);
        }
        let message = args.get_item(0)?;
        let Ok(message) = message.cast_exact::<PyString>() else { return Ok(None) };
        let (own, public) = (relevant.own_name.bind(py), relevant.public_name.bind(py));
        if !message.call_method1("startswith", (own,))?.is_truthy()? {
            return Ok(None);
        }
        Ok(Some(message.call_method1("replace", (own, public, 1))?.unbind()))
    };
    match renamed() {
        Ok(Some(message)) => PyTypeError::new_err(message),
        _ => error,
    }
}

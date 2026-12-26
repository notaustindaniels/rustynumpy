//! `__array_ufunc__`: arguments that take over the call of a ufunc (`_core/src/umath/override.c`,
//! `_core/src/common/ufunc_override.c`, `array_ufunc` in `_core/src/multiarray/methods.c`).

use pyo3::exceptions::PyTypeError;
use pyo3::ffi;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyNotImplemented, PyString, PyTuple};
use smallvec::SmallVec;

use crate::array::{NDARRAY, is_exact, lookup};
use crate::runtime::{Args, Object, imports};

/// What `__array_ufunc__` hears about a call.
pub(super) struct Call<'a, 'py> {
    pub ufunc: &'a Object<'py>,
    /// `__call__`, `reduce` and so on.
    pub method: &'static str,
    pub inputs: &'a [Object<'py>],
    /// One entry for each output, unless all of them are `None`.
    pub out: Option<&'a Bound<'py, PyTuple>>,
    pub mask: Option<&'a Object<'py>>,
    /// The arguments as they were given.
    pub args: Args<'a, 'py>,
    /// The names of the positional arguments that methods like `reduce` also take as keywords;
    /// `None` for inputs and outputs.
    pub names: &'static [Option<&'static str>],
}

/// The `__array_ufunc__` of the type of `object`, unless it is that of `ndarray`
/// (`PyUFuncOverride_GetNonDefaultArrayUfunc`).
#[inline]
fn override_of<'py>(object: &Object<'py>) -> Option<Object<'py>> {
    if is_exact(object) || lookup::is_any_scalar(object) {
        return None;
    }
    let py = object.py();
    let name = intern!(py, "__array_ufunc__");
    // Errors of the lookup are ignored: the object has no override then.
    let method = lookup::on_type(object, name).ok().flatten()?;
    static DEFAULT: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let find = || PyResult::Ok(NDARRAY.get(py)?.getattr(name)?.unbind());
    let default = DEFAULT.get_or_try_init(py, find).ok()?;
    (!method.is(default)).then_some(method)
}

/// Does the type of `object` have an `__array_ufunc__` of its own (`PyUFunc_HasOverride`)?
pub fn has_override(object: &Object<'_>) -> bool {
    override_of(object).is_some()
}

/// The result of the first argument that takes over the call, if there is one
/// (`PyUFunc_CheckOverride`).
pub(super) fn check<'py>(call: &Call<'_, 'py>) -> PyResult<Option<Object<'py>>> {
    let py = call.ufunc.py();
    let mut found: SmallVec<[(Object<'py>, Object<'py>); 2]> = SmallVec::new();
    let arguments =
        (call.inputs.iter()).chain(call.out.map_or(&[][..], |out| out.as_slice())).chain(call.mask);
    for object in arguments {
        let seen = |(other, _): &(Object<'py>, _)| other.get_type_ptr() == object.get_type_ptr();
        if !found.is_empty() && found.iter().any(seen) {
            continue;
        }
        let Some(method) = override_of(object) else { continue };
        if method.is_none() {
            return Err(PyTypeError::new_err(format!(
                "operand '{}' does not support ufuncs (__array_ufunc__=None)",
                type_name(object)
            )));
        }
        found.push((object.clone(), method));
    }
    if found.is_empty() { Ok(None) } else { dispatch(py, call, found) }
}

/// `type(object)->tp_name`, cut off like in NumPy's message.
pub(super) fn type_name(object: &Object<'_>) -> String {
    // SAFETY: the name of a type is a C string.
    let name = unsafe { std::ffi::CStr::from_ptr((*object.get_type_ptr()).tp_name) };
    String::from_utf8_lossy(&name.to_bytes()[..name.count_bytes().min(200)]).into_owned()
}

#[cold]
fn dispatch<'py>(
    py: Python<'py>,
    call: &Call<'_, 'py>,
    mut found: SmallVec<[(Object<'py>, Object<'py>); 2]>,
) -> PyResult<Option<Object<'py>>> {
    let kwargs = keywords(py, call)?;
    let method = PyString::intern(py, call.method).into_any();
    let arguments = |first: Object<'py>| {
        let rest =
            [call.ufunc.clone(), method.clone()].into_iter().chain(call.inputs.iter().cloned());
        PyTuple::new(py, std::iter::once(first).chain(rest).collect::<Vec<_>>())
    };
    while !found.is_empty() {
        // The leftmost one, but subclasses come before their base.
        let mut chosen = None;
        for (i, (object, _)) in found.iter().enumerate() {
            let class = object.get_type();
            let mut hidden = false;
            for (other, _) in &found[i + 1..] {
                if !other.get_type().is(&class) && other.is_instance(&class)? {
                    hidden = true;
                    break;
                }
            }
            if !hidden {
                chosen = Some(i);
                break;
            }
        }
        let Some(i) = chosen else { break };
        let (object, function) = found.remove(i);
        let result = function.call(arguments(object)?, Some(&kwargs))?;
        if !result.is(PyNotImplemented::get(py)) {
            return Ok(Some(result));
        }
    }
    let format = imports::ARRAY_UFUNC_ERRMSG_FORMATTER.get(py)?;
    let message = format.call(arguments(py.None().into_bound(py))?, Some(&kwargs))?;
    Err(PyTypeError::new_err(message.unbind()))
}

/// The keyword arguments in the form that is always the same: `out` is a tuple, `sig` is called
/// `signature`, and what a method took by position has a name.
fn keywords<'py>(py: Python<'py>, call: &Call<'_, 'py>) -> PyResult<Bound<'py, PyDict>> {
    let kwargs = PyDict::new(py);
    for (name, value) in call.args.keywords() {
        kwargs.set_item(name, value)?;
    }
    let out = intern!(py, "out");
    match call.out {
        Some(tuple) => kwargs.set_item(out, tuple)?,
        None if kwargs.contains(out)? => kwargs.del_item(out)?,
        None => {}
    }
    for (name, value) in call.names.iter().zip(call.args.positional()) {
        let Some(name) = name else { continue };
        if *name == "initial" && value.is(imports::NO_VALUE.get(py)?) {
            continue;
        }
        kwargs.set_item(PyString::intern(py, name), value)?;
    }
    if call.names.is_empty()
        && let Some(signature) = kwargs.get_item("sig")?
    {
        kwargs.set_item("signature", signature)?;
        kwargs.del_item("sig")?;
    }
    Ok(kwargs)
}

/// `ndarray.__array_ufunc__(ufunc, method, *inputs, **kwargs)`: run the method, unless one of the
/// arguments has an override.
pub(crate) fn array_ufunc<'py>(
    _slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = args.py();
    let args = args.cast::<PyTuple>()?;
    let kwargs = kwargs.map(|k| k.cast::<PyDict>()).transpose()?;
    if args.len() < 2 {
        return Err(PyTypeError::new_err("__array_ufunc__ requires at least 2 arguments"));
    }
    if any_override(&args.as_slice()[2..], kwargs)? {
        return Ok(PyNotImplemented::get(py).to_owned().into_any());
    }
    let (ufunc, method) = (args.get_item(0)?, args.get_item(1)?);
    // SAFETY: valid objects. The name can be any object, and what is wrong with it is up to
    // `getattr`.
    let method = unsafe {
        Bound::from_owned_ptr_or_err(py, ffi::PyObject_GetAttr(ufunc.as_ptr(), method.as_ptr()))?
    };
    method.call(args.get_slice(2, args.len()), kwargs)
}

/// `PyUFunc_HasOverride` for the inputs, `out` and `where`.
fn any_override(inputs: &[Object<'_>], kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<bool> {
    if inputs.iter().any(has_override) {
        return Ok(true);
    }
    let Some(kwargs) = kwargs else { return Ok(false) };
    let py = kwargs.py();
    if let Some(out) = kwargs.get_item(intern!(py, "out"))? {
        let found = match out.cast_exact::<PyTuple>() {
            Ok(tuple) => tuple.as_slice().iter().any(has_override),
            Err(_) => has_override(&out),
        };
        if found {
            return Ok(true);
        }
    }
    Ok(kwargs.get_item(intern!(py, "where"))?.is_some_and(|mask| has_override(&mask)))
}

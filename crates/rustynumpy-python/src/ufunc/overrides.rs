//! `__array_ufunc__`: handing ufunc calls over to other classes (`override.c`,
//! `ufunc_override.c`).

use super::PyUfunc;
use crate::array::ARRAY_TYPE;
use crate::prelude::*;
use crate::scalar;
use crate::support::attr::special;
use crate::support::{check_exact, type_name_of};
use pyo3::exceptions::PyTypeError;

/// The `__array_ufunc__` of a class, unless it is the one of `ndarray`
/// (`PyUFuncOverride_GetNonDefaultArrayUfunc`).
#[inline]
pub fn non_default_array_ufunc<'py>(obj: &Obj<'py>) -> Option<Obj<'py>> {
    if check_exact(obj, &ARRAY_TYPE) || scalar::builtin_typenum(obj.get_type_ptr()).is_some() {
        return None;
    }
    let py = obj.py();
    let method = special(obj, intern!(py, "__array_ufunc__"))
        .ok()
        .flatten()?;
    static DEFAULT: pyo3::sync::PyOnceLock<Py<PyAny>> = pyo3::sync::PyOnceLock::new();
    let default = DEFAULT
        .get_or_try_init(py, || {
            ARRAY_TYPE
                .bind(py)
                .getattr("__array_ufunc__")
                .map(Bound::unbind)
        })
        .expect("ndarray has the method");
    (!method.is(default)).then_some(method)
}

/// `PyUFunc_HasOverride`
pub fn has_override(obj: &Obj<'_>) -> bool {
    non_default_array_ufunc(obj).is_some()
}

/// Names under which `__array_ufunc__` receives arguments that were given by
/// position. Unnamed ones are inputs or outputs.
fn keyword_names(method: &str) -> &'static [Option<&'static str>] {
    match method {
        "reduce" => &[
            None,
            Some("axis"),
            Some("dtype"),
            None,
            Some("keepdims"),
            Some("initial"),
            Some("where"),
        ],
        "accumulate" => &[None, Some("axis"), Some("dtype"), None],
        "reduceat" => &[None, None, Some("axis"), Some("dtype"), None],
        _ => &[],
    }
}

/// Calls the `__array_ufunc__` of an input, output or mask that has its own
/// (`PyUFunc_CheckOverride`). Returns `None` if there is none, in which case the
/// ufunc goes on by itself.
///
/// `args` are the arguments of the method as they were given, `outputs` the
/// normalised `out` argument.
pub fn check<'py>(
    ufunc: &Bound<'py, PyUfunc>,
    method: &str,
    inputs: &[Obj<'py>],
    outputs: Option<&Bound<'py, PyTuple>>,
    mask: Option<&Obj<'py>>,
    args: &Args<'_, 'py>,
) -> PyResult<Option<Obj<'py>>> {
    let py = ufunc.py();
    // One object of each class, in order.
    let mut overrides: SmallVec<[(Obj<'py>, Obj<'py>); 4]> = SmallVec::new();
    let outs = outputs.into_iter().flat_map(|outputs| outputs.iter());
    for obj in inputs.iter().cloned().chain(outs).chain(mask.cloned()) {
        if overrides
            .iter()
            .any(|(seen, _)| seen.get_type_ptr() == obj.get_type_ptr())
        {
            continue;
        }
        let Some(func) = non_default_array_ufunc(&obj) else {
            continue;
        };
        if func.is_none() {
            return Err(PyTypeError::new_err(format!(
                "operand '{:.200}' does not support ufuncs (__array_ufunc__=None)",
                type_name_of(&obj)
            )));
        }
        overrides.push((obj, func));
    }
    if overrides.is_empty() {
        return Ok(None);
    }
    let kwargs = PyDict::new(py);
    for (name, value) in args.keywords() {
        kwargs.set_item(name, value)?;
    }
    let out = intern!(py, "out");
    match outputs {
        Some(outputs) => kwargs.set_item(out, outputs)?,
        None if kwargs.contains(out)? => kwargs.del_item(out)?,
        None => {}
    }
    if matches!(method, "__call__" | "outer")
        && let Some(signature) = kwargs.get_item(intern!(py, "sig"))?
    {
        kwargs.set_item(intern!(py, "signature"), signature)?;
        kwargs.del_item(intern!(py, "sig"))?;
    }
    for (value, name) in args.positional.iter().zip(keyword_names(method)) {
        let Some(name) = name else { continue };
        if *name == "initial" && value.is(imported!(py, "._globals", "_NoValue")?) {
            continue;
        }
        kwargs.set_item(name, value)?;
    }
    let method = PyString::new(py, method).into_any();
    let mut all: SmallVec<[Obj<'py>; 8]> = SmallVec::new();
    all.push(py.None().into_bound(py));
    all.push(ufunc.clone().into_any());
    all.push(method);
    all.extend(inputs.iter().cloned());
    loop {
        // The first one goes first, but subclasses before their base classes.
        let mut chosen = None;
        for i in 0..overrides.len() {
            let ty = overrides[i].0.get_type();
            let mut has_subclass = false;
            for (other, _) in &overrides[i + 1..] {
                if !other.get_type().is(&ty) && other.is_instance(&ty)? {
                    has_subclass = true;
                    break;
                }
            }
            if !has_subclass {
                chosen = Some(i);
                break;
            }
        }
        let Some(chosen) = chosen else {
            all[0] = py.None().into_bound(py);
            let message = imported!(py, "._core._internal", "array_ufunc_errmsg_formatter")?
                .call(PyTuple::new(py, &all)?, Some(&kwargs))?;
            return Err(PyTypeError::new_err(message.unbind()));
        };
        let (obj, func) = overrides.remove(chosen);
        all[0] = obj;
        let result = func.call(PyTuple::new(py, &all)?, Some(&kwargs))?;
        if !result.is(py.NotImplemented()) {
            return Ok(Some(result));
        }
    }
}

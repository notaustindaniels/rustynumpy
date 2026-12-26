//! `__array_wrap__`: returning results as the class of an input (`arraywrap.c`).

use super::ctors::as_any_array;
use crate::prelude::*;
use crate::scalar::{self, api::unwrap_0d};
use crate::support::attr::special_on_instance;
use crate::support::binop::{PRIORITY, SCALAR_PRIORITY, priority};
use crate::support::{check_exact, deprecated};
use crate::ufunc::PyUfunc;
use pyo3::exceptions::PyTypeError;
use pyo3::types::{PyComplex, PyFloat, PyInt};

/// How results are wrapped.
#[derive(Clone)]
pub struct Wrap<'py> {
    /// The bound `__array_wrap__`; `None` for plain arrays.
    pub method: Option<Obj<'py>>,
    /// The class it belongs to; `None` for `ndarray`.
    pub class: Option<Bound<'py, PyType>>,
}

impl Wrap<'_> {
    pub const PLAIN: Wrap<'static> = Wrap {
        method: None,
        class: None,
    };
}

/// What the ufunc machinery tells `__array_wrap__` about the call.
pub struct Context<'a, 'py> {
    pub ufunc: &'a Bound<'py, PyUfunc>,
    /// The inputs as they were passed.
    pub inputs: &'a [Obj<'py>],
    pub outputs: Option<&'a Bound<'py, PyTuple>>,
    /// Which output is being wrapped.
    pub index: usize,
}

/// `PyArray_IsAnyScalar`
fn is_any_scalar(obj: &Obj<'_>) -> bool {
    scalar::is_scalar(obj)
        || obj.is_instance_of::<PyFloat>()
        || obj.is_instance_of::<PyInt>()
        || obj.is_instance_of::<PyComplex>()
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyString>()
}

/// Picks the input with the highest `__array_priority__`
/// (`npy_find_array_wrap`).
pub fn find<'py>(inputs: &[Obj<'py>]) -> PyResult<Wrap<'py>> {
    let mut found: Option<Wrap<'py>> = None;
    let mut best = f64::NEG_INFINITY;
    for obj in inputs {
        let builtin = if check_exact(obj, &super::ARRAY_TYPE) {
            Some(PRIORITY)
        } else if is_any_scalar(obj) {
            Some(SCALAR_PRIORITY)
        } else {
            None
        };
        if let Some(own) = builtin {
            if best < own {
                // The class of an earlier wrap stays, as in NumPy.
                let class = found.and_then(|wrap| wrap.class);
                found = Some(Wrap {
                    method: None,
                    class,
                });
                best = own;
            }
            continue;
        }
        let Some(method) = special_on_instance(obj, intern!(obj.py(), "__array_wrap__"))? else {
            continue;
        };
        let own = priority(obj, PRIORITY);
        let replace = match &found {
            None => true,
            Some(wrap) => best < own || own == PRIORITY && wrap.method.is_none(),
        };
        if replace {
            found = Some(Wrap {
                method: Some(method),
                class: Some(obj.get_type()),
            });
            best = own;
        }
    }
    Ok(found.unwrap_or(Wrap::PLAIN))
}

/// Wraps one result (`npy_apply_wrap`).
///
/// `out` is the array that was given for it, whose class wins. With `force`,
/// results that already have the right class are wrapped, too.
pub fn apply<'py>(
    result: &Obj<'py>,
    out: Option<&Obj<'py>>,
    wrap: &Wrap<'py>,
    context: Option<&Context<'_, 'py>>,
    mut return_scalar: bool,
    force: bool,
) -> PyResult<Obj<'py>> {
    let py = result.py();
    let of_out;
    let mut wrap = wrap;
    if let Some(out) = out.filter(|out| !out.is_none()) {
        return_scalar = false;
        if check_exact(out, &super::ARRAY_TYPE) {
            wrap = &Wrap::PLAIN;
        } else if let Some(method) = special_on_instance(out, intern!(py, "__array_wrap__"))? {
            of_out = Wrap {
                method: Some(method),
                class: Some(out.get_type()),
            };
            wrap = &of_out;
        }
    }
    let has_class = match &wrap.class {
        Some(class) => class.is(result.get_type()),
        None => check_exact(result, &super::ARRAY_TYPE),
    };
    if !return_scalar && !force && has_class {
        return Ok(result.clone());
    }
    let Some(method) = &wrap.method else {
        return match result.cast::<PyArray>() {
            Ok(array) if return_scalar => unwrap_0d(array.clone()),
            _ => Ok(result.clone()),
        };
    };
    let array = match result.cast::<PyArray>() {
        Ok(array) => array.clone(),
        Err(_) => as_any_array(result)?,
    };
    let context = match context {
        None => py.None().into_bound(py),
        Some(context) => {
            let mut all: SmallVec<[Obj<'py>; 4]> = context.inputs.iter().cloned().collect();
            all.extend(
                context
                    .outputs
                    .into_iter()
                    .flat_map(|outputs| outputs.iter()),
            );
            (context.ufunc, PyTuple::new(py, all)?, context.index)
                .into_pyobject(py)?
                .into_any()
        }
    };
    let scalar = return_scalar && array.ndim() == 0;
    let first = match method.call1((&array, &context, scalar)) {
        Err(err) if err.is_instance_of::<PyTypeError>(py) => err,
        done => return done,
    };
    // The signature had fewer arguments before NumPy 2.
    let mut result = Err(first.clone_ref(py));
    if !context.is_none() {
        result = method.call1((&array, &context));
    }
    if result
        .as_ref()
        .is_err_and(|err| err.is_instance_of::<PyTypeError>(py))
    {
        result = method.call1((&array,));
    }
    let result = result?;
    deprecated(
        py,
        "__array_wrap__ must accept context and return_scalar arguments (positionally) in the future. (Deprecated \
         NumPy 2.0)",
    )
    .map_err(|err| {
        err.set_cause(py, Some(first));
        err
    })?;
    Ok(result)
}

/// Gives a result the class of an array (`npy_apply_wrap_simple`).
pub fn apply_like<'py>(result: &Arr<'py>, like: &Arr<'py>) -> PyResult<Obj<'py>> {
    apply(
        result.as_any(),
        Some(like.as_any()),
        &Wrap::PLAIN,
        None,
        false,
        true,
    )
}

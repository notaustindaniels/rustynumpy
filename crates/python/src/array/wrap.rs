//! `__array_wrap__`: giving results the type of the arguments
//! (`_core/src/multiarray/arraywrap.c`, `array_wraparray` in `methods.c`).

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyComplex, PyFloat, PyInt, PySequence, PyString, PyTuple, PyType,
};
use rustynumpy_core::warnings::Category;

use super::lookup::{self, PRIORITY, SCALAR_PRIORITY};
use super::{NDARRAY, create, is_array, is_exact, scalar_or_array, this};
use crate::runtime::args::{optional, optional_boolean, typed, with};
use crate::runtime::{Object, caused_by, warnings};
use crate::{coerce, parse_tuple, scalars};

/// The `__array_wrap__` that results go through.
pub struct Wrap<'py> {
    /// `None` leaves results as they are.
    method: Option<Object<'py>>,
    /// The class `method` comes from.
    class: Bound<'py, PyType>,
}

/// What `__array_wrap__` hears about the call of a ufunc.
pub struct Context<'a, 'py> {
    pub ufunc: &'a Object<'py>,
    /// The arguments as they were given.
    pub inputs: &'a Bound<'py, PyTuple>,
    /// The tuple `out=`, if any.
    pub outputs: Option<&'a Bound<'py, PyTuple>>,
    /// Which output is wrapped.
    pub output: usize,
}

/// `PyArray_IsAnyScalar`: subclasses count too.
fn is_any_scalar(object: &Object<'_>) -> bool {
    scalars::is_scalar(object)
        || object.is_instance_of::<PyInt>()
        || object.is_instance_of::<PyBool>()
        || object.is_instance_of::<PyFloat>()
        || object.is_instance_of::<PyComplex>()
        || object.is_instance_of::<PyString>()
        || object.is_instance_of::<PyBytes>()
}

impl<'py> Wrap<'py> {
    /// The method of the input with the highest `__array_priority__` (`npy_find_array_wrap`).
    pub fn find(py: Python<'py>, inputs: &[Object<'py>]) -> PyResult<Wrap<'py>> {
        let mut highest = f64::NEG_INFINITY;
        // The outer `Option` is empty until an input was considered.
        let mut method: Option<Option<Object<'py>>> = None;
        let mut class = None;
        for input in inputs {
            if is_exact(input) {
                if highest < PRIORITY {
                    (method, highest) = (Some(None), PRIORITY);
                }
            } else if is_any_scalar(input) {
                if highest < SCALAR_PRIORITY {
                    (method, highest) = (Some(None), SCALAR_PRIORITY);
                }
            } else if let Some(new) =
                lookup::on_instance(input, pyo3::intern!(py, "__array_wrap__"))?
            {
                let priority = lookup::priority(input, PRIORITY);
                // Methods of subclasses are preferred to that of `ndarray`.
                let same = priority == PRIORITY && matches!(method, Some(None));
                if method.is_none() || highest < priority || same {
                    // `__array_wrap__ = None` leaves results as they are.
                    (method, highest) = (Some((!new.is_none()).then_some(new)), priority);
                    class = Some(input.get_type());
                }
            }
        }
        let class = class.map_or_else(|| NDARRAY.get(py), Ok)?;
        Ok(Wrap { method: method.flatten(), class })
    }

    /// Results become plain arrays.
    pub fn none(py: Python<'py>) -> PyResult<Wrap<'py>> {
        Ok(Wrap { method: None, class: NDARRAY.get(py)? })
    }

    /// Wrap the result `object` (`npy_apply_wrap`).
    ///
    /// If it was written to an argument `out=`, that decides alone. Scalars are only returned
    /// if `return_scalar` is set, and for other types up to the method. The method of the class the
    /// result has already is not called, unless `force` is set because the contents changed.
    pub fn apply(
        &self,
        object: &Object<'py>,
        out: Option<&Object<'py>>,
        context: Option<&Context<'_, 'py>>,
        mut return_scalar: bool,
        force: bool,
    ) -> PyResult<Object<'py>> {
        let py = object.py();
        let mut method = self.method.clone();
        let mut class = self.class.clone();
        if let Some(out) = out.filter(|out| !out.is_none()) {
            return_scalar = false;
            if is_exact(out) {
                (method, class) = (None, NDARRAY.get(py)?);
            } else if let Some(own) = lookup::on_instance(out, pyo3::intern!(py, "__array_wrap__"))?
            {
                (method, class) = ((!own.is_none()).then_some(own), out.get_type());
            }
        }
        if !return_scalar && !force && object.get_type().is(&class) {
            return Ok(object.clone());
        }
        let Some(method) = method else {
            return if return_scalar {
                scalar_or_array(object.clone())
            } else {
                Ok(object.clone())
            };
        };
        let context = match context {
            Some(context) => context.to_python()?,
            None => py.None().into_bound(py),
        };
        let array = match is_array(object) {
            true => object.clone(),
            false => coerce::from_any(object, None)?,
        };
        let scalar = return_scalar && this(&array).borrow().ndim() == 0;
        call(&method, &array, &context, scalar)
    }
}

impl<'py> Context<'_, 'py> {
    /// `(ufunc, args, output)`
    fn to_python(&self) -> PyResult<Object<'py>> {
        let args = match self.outputs {
            Some(outputs) => {
                let inputs = self.inputs.as_any().cast::<PySequence>()?;
                inputs.concat(outputs.as_any().cast::<PySequence>()?)?.into_any()
            }
            None => self.inputs.clone().into_any(),
        };
        Ok((self.ufunc, args, self.output).into_pyobject(self.ufunc.py())?.into_any())
    }
}

/// Call the method. Those that take fewer arguments work too, with a warning.
fn call<'py>(
    method: &Object<'py>,
    array: &Object<'py>,
    context: &Object<'py>,
    return_scalar: bool,
) -> PyResult<Object<'py>> {
    let py = method.py();
    let is_type_error = |e: &PyErr| e.is_instance_of::<PyTypeError>(py);
    let first = match method.call1((array, context, return_scalar)) {
        Err(error) if is_type_error(&error) => error,
        result => return result,
    };
    let deprecated = |result: Object<'py>, cause: PyErr| {
        let message = "__array_wrap__ must accept context and return_scalar arguments \
                       (positionally) in the future. (Deprecated NumPy 2.0)";
        match warnings::warn(py, Category::Deprecation, message) {
            Ok(()) => Ok(result),
            Err(error) => Err(caused_by(py, error, cause)),
        }
    };
    let mut cause = first;
    if !context.is_none() {
        match method.call1((array, context)) {
            Ok(result) => return deprecated(result, cause),
            Err(error) if is_type_error(&error) => cause = error,
            Err(error) => return Err(error),
        }
    }
    let result = method.call1((array,))?;
    deprecated(result, cause)
}

/// `result` with the type of `like`, an instance of a subclass (`npy_apply_wrap_simple`).
pub fn wrap_result<'py>(result: &Object<'py>, like: &Object<'py>) -> PyResult<Object<'py>> {
    Wrap::none(result.py())?.apply(result, Some(like), None, false, true)
}

/// `ndarray.__array_wrap__(array, context=None, return_scalar=False)`
pub(super) fn array_wrap<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    parse_tuple!(args, c"O!|OO&:__array_wrap__",
        array: typed(&NDARRAY.get(py)?),
        _context: optional(),
        return_scalar: with(optional_boolean),
    );
    let Some(array) = array else {
        return Err(PyTypeError::new_err("__array_wrap__ needs an array"));
    };
    let handle = this(&array).handle();
    if return_scalar.flatten() == Some(true) && is_exact(slf) && handle.ndim() == 0 {
        return scalar_or_array(array);
    }
    if slf.get_type().is(array.get_type()) {
        return Ok(array);
    }
    create(py, &slf.get_type(), handle, Some(slf), Some(array))
}

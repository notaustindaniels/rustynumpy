//! `ufunc.reduce`, `ufunc.accumulate` and `ufunc.reduceat` (`PyUFunc_GenericReduction` in
//! `_core/src/umath/ufunc_object.c`).

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyFloat, PyInt, PyList, PyTuple};
use rustynumpy_core::args::{Axis, MAXDIMS, normalize_axis_index};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::{DType, TypeArg};
use rustynumpy_core::error::Result as CoreResult;
use rustynumpy_core::operand::Operand;
use rustynumpy_core::ufunc::{self, AccumulateOpts, Initial, ReduceOpts, UFunc};

use super::call::{ELLIPSIS_BY_POSITION, is_ellipsis, mask, output, outputs};
use super::{OrRaiseFor, overrides, signature, this};
use crate::array::{self, wrap::Wrap};
use crate::coerce::{self, converters};
use crate::parse_args;
use crate::runtime::args::{any, int, not_no_value};
use crate::runtime::{Args, Object, OrRaise};
use crate::scalars;

/// The arguments that all three methods have, as they were given.
struct Given<'a, 'py> {
    method: &'static str,
    /// The array, and the indices of `reduceat`.
    inputs: &'a [Object<'py>],
    axis: Option<&'a Object<'py>>,
    dtype: Option<&'a Object<'py>>,
    out: Option<&'a Object<'py>>,
    keepdims: Option<&'a Object<'py>>,
    mask: Option<&'a Object<'py>>,
    args: Args<'a, 'py>,
    /// See [`overrides::Call::names`].
    names: &'static [Option<&'static str>],
}

/// The arguments after their conversion.
struct Converted {
    array: NdArray,
    indices: Option<NdArray>,
    axis: Axis,
    dtype: Option<TypeArg>,
    out: Option<NdArray>,
    keepdims: bool,
    mask: Option<NdArray>,
}

/// Is this a ufunc that the methods work for?
fn check(core: &UFunc, method: &str) -> PyResult<()> {
    if core.signature().is_some() {
        return Err(PyRuntimeError::new_err("Reduction not defined on ufunc with signature"));
    }
    if core.nin() != 2 {
        let message = format!("{method} only supported for binary functions");
        return Err(PyValueError::new_err(message));
    }
    if core.nout() != 1 {
        let message = format!("{method} only supported for functions returning a single value");
        return Err(PyValueError::new_err(message));
    }
    Ok(())
}

/// `ufunc.reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no value>, where=True)`
pub(super) fn reduce<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    check(this(slf).core(), "reduce")?;
    parse_args!(args, "reduce",
        array: "array" => any,
        axis: "|axis" ? any,
        dtype: "|dtype" ? any,
        out: "|out" ? any,
        keepdims: "|keepdims" ? any,
        initial: "|initial" => not_no_value; None,
        mask: "|where" ? any,
    );
    let given = Given {
        method: "reduce",
        inputs: std::slice::from_ref(array),
        axis,
        dtype,
        out,
        keepdims,
        mask,
        args,
        names: &[
            None,
            Some("axis"),
            Some("dtype"),
            None,
            Some("keepdims"),
            Some("initial"),
            Some("where"),
        ],
    };
    run(slf, &given, |core, given| {
        let opts = ReduceOpts {
            axis: given.axis,
            dtype: given.dtype,
            out: given.out,
            keepdims: given.keepdims,
            initial: initial.map_or(Ok(Initial::Default), start)?,
            where_: given.mask,
            ..Default::default()
        };
        Ok(core.reduce_with(&given.array, &opts))
    })
}

/// `ufunc.accumulate(array, axis=0, dtype=None, out=None)`
pub(super) fn accumulate<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    check(this(slf).core(), "accumulate")?;
    parse_args!(args, "accumulate",
        array: "array" => any,
        axis: "|axis" ? any,
        dtype: "|dtype" ? any,
        out: "|out" ? any,
    );
    let given = Given {
        method: "accumulate",
        inputs: std::slice::from_ref(array),
        axis,
        dtype,
        out,
        keepdims: None,
        mask: None,
        args,
        names: &[None, Some("axis"), Some("dtype"), None],
    };
    run(slf, &given, |core, given| {
        let opts = AccumulateOpts {
            axis: given.axis,
            dtype: given.dtype,
            out: given.out,
            ..<_>::default()
        };
        Ok(core.accumulate_with(&given.array, &opts))
    })
}

/// `ufunc.reduceat(array, indices, axis=0, dtype=None, out=None)`
pub(super) fn reduceat<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    check(this(slf).core(), "reduceat")?;
    parse_args!(args, "reduceat",
        array: "array" => any,
        indices: "indices" => any,
        axis: "|axis" ? any,
        dtype: "|dtype" ? any,
        out: "|out" ? any,
    );
    let given = Given {
        method: "reduceat",
        inputs: &[array.clone(), indices.clone()],
        axis,
        dtype,
        out,
        keepdims: None,
        mask: None,
        args,
        names: &[None, None, Some("axis"), Some("dtype"), None],
    };
    run(slf, &given, |core, given| {
        let opts = AccumulateOpts {
            axis: given.axis,
            dtype: given.dtype,
            out: given.out,
            ..<_>::default()
        };
        let Some(indices) = &given.indices else { unreachable!("there are two inputs") };
        Ok(core.reduceat_with(&given.array, indices, &opts))
    })
}

/// What the methods have in common: overrides, conversions and wrapping around `body`.
fn run<'py>(
    slf: &Object<'py>,
    given: &Given<'_, 'py>,
    body: impl FnOnce(&UFunc, Converted) -> PyResult<CoreResult<NdArray>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    // The position of `out` among the arguments.
    let place = given.inputs.len() + 2;
    let mut return_scalar = true;
    let out = match given.out {
        Some(out) if given.args.positional().len() > place => {
            if is_ellipsis(out) {
                return Err(PyTypeError::new_err(ELLIPSIS_BY_POSITION));
            }
            if out.is_none() { None } else { Some(PyTuple::new(py, [out])?) }
        }
        Some(out) if is_ellipsis(out) => {
            return_scalar = false;
            None
        }
        Some(out) => outputs(out, 1)?,
        None => None,
    };
    let taken_over = overrides::check(&overrides::Call {
        ufunc: slf,
        method: given.method,
        inputs: given.inputs,
        out: out.as_ref(),
        mask: given.mask,
        args: given.args,
        names: given.names,
    })?;
    if let Some(result) = taken_over {
        return Ok(result);
    }

    // A tuple with nothing but `None` counts as no output for overrides, but is refused later on.
    let out = match out {
        Some(tuple) => Some(tuple.get_item(0)?),
        None => given.out.filter(|out| !out.is_none() && !is_ellipsis(out)).cloned(),
    };
    let input = &given.inputs[0];
    let converted = convert(slf, given, out.as_ref())?;
    let result = body(this(slf).core(), converted)?.or_raise_for(slf)?;
    let scalar = result.ndim() == 0 && return_scalar;
    let result = match &out {
        Some(out) => out.clone(),
        None => array::new(py, result)?,
    };
    Wrap::find(py, std::slice::from_ref(input))?.apply(&result, out.as_ref(), None, scalar, false)
}

fn convert<'py>(
    slf: &Object<'py>,
    given: &Given<'_, 'py>,
    out: Option<&Object<'py>>,
) -> PyResult<Converted> {
    let indices = given.inputs.get(1).map(indices).transpose()?;
    let (dtype, no_loop) = signature::of_reduction(given.dtype)?;
    let out = out.map(output).transpose()?.flatten();
    let keepdims = given.keepdims.map(int).transpose()?.is_some_and(|keep| keep != 0);
    let mask = given.mask.map(mask).transpose()?.flatten();
    let array = match array::extract(&given.inputs[0]) {
        Some(array) => array,
        None => coerce::to_array(&given.inputs[0], None)?,
    };
    let axis = axes(given.axis, array.ndim())?;
    if let Some(no_loop) = no_loop {
        return Err(no_loop.error(slf, [None, Some(array.dtype().class())])?);
    }
    Ok(Converted { array, indices, axis, dtype, out, keepdims, mask })
}

/// The indices of `reduceat`: one-dimensional, converted only if nothing gets lost.
fn indices(object: &Object<'_>) -> PyResult<NdArray> {
    if let Some(array) = array::extract(object) {
        return ufunc::reduceat_indices(&array).or_raise();
    }
    // Other objects are searched for a single dimension only.
    let nested = |item: &Object<'_>| {
        item.is_instance_of::<PyList>()
            || item.is_instance_of::<PyTuple>()
            || array::extract(item).is_some_and(|array| array.ndim() > 0)
    };
    let too_deep = match (object.cast::<PyList>(), object.cast::<PyTuple>()) {
        (Ok(list), _) => list.iter().any(|item| nested(&item)),
        (_, Ok(tuple)) => tuple.iter().any(|item| nested(&item)),
        _ => false,
    };
    if too_deep {
        return Err(PyValueError::new_err(
            "setting an array element with a sequence. The requested array would exceed the \
             maximum number of dimension of 1.",
        ));
    }
    let array = coerce::to_array(object, None)?;
    if array.ndim() == 0 || array.dtype().is_equivalent(&DType::I64) {
        // Without dimensions it is not converted: the error is about the shape.
        return ufunc::reduceat_indices(&array).or_raise();
    }
    coerce::to_array(object, Some(&DType::I64))
}

/// `axis=` (`_parse_axis`). Each entry of a tuple is checked before the next one is converted.
fn axes(axis: Option<&Object<'_>>, ndim: usize) -> PyResult<Axis> {
    let Some(axis) = axis else { return Ok(Axis::One(0)) };
    if axis.is_none() {
        return Ok(Axis::None);
    }
    let Ok(tuple) = axis.cast::<PyTuple>() else {
        return Ok(Axis::One(converters::int(axis)? as isize));
    };
    if tuple.len() > MAXDIMS {
        return Err(PyValueError::new_err("too many values for 'axis'"));
    }
    let axis = |axis: &Object<'_>| -> PyResult<isize> {
        let axis = converters::int(axis)? as isize;
        Ok(normalize_axis_index(axis, ndim, None).or_raise()? as isize)
    };
    Ok(Axis::Many(tuple.as_slice().iter().map(axis).collect::<PyResult<_>>()?))
}

/// `initial=`
fn start(object: &Object<'_>) -> PyResult<Initial> {
    if object.is_none() {
        return Ok(Initial::None);
    }
    let number = object.is_exact_instance_of::<PyInt>()
        || object.is_exact_instance_of::<PyFloat>()
        || object.is_exact_instance_of::<PyComplex>();
    if number || array::extract(object).is_some_and(|array| array.ndim() == 0) {
        return coerce::operand(object).map(Initial::Value);
    }
    if scalars::is_scalar(object)
        && let Operand::Array(value) = coerce::operand(object)?
    {
        return Ok(Initial::Scalar(value));
    }
    // The value is one element, whatever it looks like.
    coerce::element(&DType::OBJECT, object).map(|value| Initial::Value(value.into()))
}

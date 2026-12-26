//! `numpy.ufunc` (`_core/src/umath/ufunc_object.c`).
//!
//! [`call`] runs a ufunc by name, for the operators and methods of arrays.

use pyo3::exceptions::{PyNotImplementedError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use rustynumpy_core::args::Axis;
use rustynumpy_core::ufunc::{UFunc, UFuncOpts, table};

use crate::array::wrap::Wrap;
use crate::runtime::{Object, OrRaise};
use crate::{array, coerce};

fn find(name: &str) -> PyResult<&'static UFunc> {
    let found = table::ALL.iter().find(|u| u.name() == name);
    found.map(|u| &***u).ok_or_else(|| {
        PyNotImplementedError::new_err(format!("the ufunc {name} is not ported yet"))
    })
}

/// `np.name(*args, **kwargs)` with `out`, `where`, `casting` and `axes`.
///
/// Arguments after the inputs are places for the outputs, or `None`. Everything in the
/// extension that calls a ufunc comes through here.
pub fn call<'py>(
    py: Python<'py>,
    name: &'static str,
    args: &[&Object<'py>],
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Object<'py>> {
    let ufunc = find(name)?;
    let (args, places) = args.split_at(ufunc.nin().min(args.len()));
    let inputs = args.iter().map(|a| coerce::operand(a)).collect::<PyResult<Vec<_>>>()?;
    let mut opts = UFuncOpts::default();
    let mut out = None;
    let mut write_to = |given: Object<'py>, opts: &mut UFuncOpts| -> PyResult<()> {
        if given.is_none() {
            opts.out.push(None);
            return Ok(());
        }
        if !array::is_array(&given) {
            return Err(PyTypeError::new_err("return arrays must be of ArrayType"));
        }
        array::require_writeable(&given, "output array")?;
        opts.out.push(array::extract(&given));
        out = Some(given);
        Ok(())
    };
    for place in places {
        write_to((*place).clone(), &mut opts)?;
    }
    if let Some(kwargs) = kwargs {
        for (key, value) in kwargs.iter() {
            match &*key.extract::<String>()? {
                "out" => match value.cast::<PyTuple>() {
                    Ok(tuple) => write_to(tuple.get_item(0)?, &mut opts)?,
                    Err(_) => write_to(value, &mut opts)?,
                },
                "where" => opts.mask = Some(coerce::to_array(&value, None)?),
                "casting" => opts.casting = coerce::converters::casting(&value)?,
                "axes" => {
                    let axes = value.cast::<PyList>()?.iter();
                    let axes = axes.map(|a| a.extract::<Vec<isize>>().map(Axis::from));
                    opts.axes = Some(axes.collect::<PyResult<_>>()?);
                }
                other => {
                    return Err(PyTypeError::new_err(format!(
                        "{name}() got an unexpected keyword argument '{other}'"
                    )));
                }
            }
        }
    }
    if opts.out.iter().all(Option::is_none) {
        opts.out.clear();
    }
    let outputs = ufunc.call_with(&inputs, &opts).or_raise()?;
    drop(inputs);
    if let Some(out) = out {
        return Ok(out);
    }
    let args: Vec<_> = args.iter().map(|&a| a.clone()).collect();
    let wrap = Wrap::find(py, &args)?;
    let mut results = outputs
        .into_iter()
        .map(|result| wrap.apply(&array::new(py, result)?, None, None, true, false))
        .collect::<PyResult<Vec<_>>>()?;
    match (results.pop(), results.is_empty()) {
        (Some(single), true) => Ok(single),
        (last, _) => {
            results.extend(last);
            Ok(PyTuple::new(py, results)?.into_any())
        }
    }
}

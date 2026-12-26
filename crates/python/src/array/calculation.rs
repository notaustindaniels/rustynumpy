//! Methods that calculate (`_core/src/multiarray/calculation.c`, their arguments in `methods.c`).
//! Most reductions are written in Python, in `numpy._core._methods`.

use std::ptr;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use rustynumpy_core::args::Order;
use rustynumpy_core::create;
use rustynumpy_core::dtype::{DType, TypeNum};
use smallvec::SmallVec;

use super::shape::new_copy;
use super::{is_array, new, require_writeable, scalar_or_array, this};
use crate::coerce::{self, converters};
use crate::runtime::args::{any, boolean, int, number, with};
use crate::runtime::imports::Import;
use crate::runtime::{Args, Object, OrRaise};
use crate::{dtype, parse_args, parse_tuple, ufunc};

/// Call `function(slf, *args, **kwargs)` (`NPY_FORWARD_NDARRAY_METHOD`).
pub(super) fn forward<'py>(
    slf: &Object<'py>,
    args: Args<'_, 'py>,
    function: &'static Import,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    let function = function.get(py)?;
    let (values, positional, names) = args.as_raw();
    let total = args.positional().len() + args.keyword_values().len();
    let mut all: SmallVec<[*mut ffi::PyObject; 16]> = SmallVec::with_capacity(total + 2);
    // The first place is for the function to write to.
    all.extend([ptr::null_mut(), slf.as_ptr()]);
    // SAFETY: `values` are the values of all arguments, which live as long as this call.
    unsafe {
        if total > 0 {
            all.extend_from_slice(std::slice::from_raw_parts(values, total));
        }
        let count = (positional + 1) | ffi::PY_VECTORCALL_ARGUMENTS_OFFSET;
        let result = ffi::PyObject_Vectorcall(function.as_ptr(), all[1..].as_ptr(), count, names);
        Bound::from_owned_ptr_or_err(py, result)
    }
}

/// The result of a function with an argument `out`: only without it, arrays without dimensions become
/// scalars.
pub(super) fn returned<'py>(result: Object<'py>, has_out: bool) -> PyResult<Object<'py>> {
    if has_out { Ok(result) } else { scalar_or_array(result) }
}

/// The error for functions of the core crate that are not there yet.
fn not_ported<T>(function: &str) -> PyResult<T> {
    Err(pyo3::exceptions::PyNotImplementedError::new_err(format!("{function} is not ported yet")))
}

// ---------------------------------------------------------------------------------------------
// reductions

macro_rules! arg_extremum {
    ($function:ident, $name:literal) => {
        #[doc = concat!("`", $name, "(axis=None, out=None, *, keepdims=False)`")]
        pub(super) fn $function<'py>(
            _slf: &Object<'py>,
            args: Args<'_, 'py>,
        ) -> PyResult<Object<'py>> {
            parse_args!(args, $name,
                _axis: "|axis" => converters::axis; None,
                _out: "|out" => converters::output; None,
                _keepdims: "$keepdims" => boolean; false,
            );
            not_ported($name)
        }
    };
}
arg_extremum!(argmax, "argmax");
arg_extremum!(argmin, "argmin");

/// `cumsum(axis=None, dtype=None, out=None)`
pub(super) fn cumsum<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"|O&O&O&:cumsum", [c"axis", c"dtype", c"out"],
        axis: with(converters::axis), dtype: with(dtype::optional_from_object),
        out: with(converters::output));
    accumulate(slf, "add", axis.flatten(), dtype.flatten(), out.flatten())
}

/// `cumprod(axis=None, dtype=None, out=None)`
pub(super) fn cumprod<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"|O&O&O&:cumprod", [c"axis", c"dtype", c"out"],
        axis: with(converters::axis), dtype: with(dtype::optional_from_object),
        out: with(converters::output));
    accumulate(slf, "multiply", axis.flatten(), dtype.flatten(), out.flatten())
}

/// `PyArray_GenericAccumulateFunction`
fn accumulate<'py>(
    _slf: &Object<'py>,
    name: &'static str,
    _axis: Option<isize>,
    _dtype: Option<DType>,
    _out: Option<Object<'py>>,
) -> PyResult<Object<'py>> {
    not_ported(&format!("{name}.accumulate"))
}

/// `trace(offset=0, axis1=0, axis2=1, dtype=None, out=None)`
pub(super) fn trace<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "trace",
        offset: "|offset" => int; 0,
        axis1: "|axis1" => int; 0,
        axis2: "|axis2" => int; 1,
        _dtype: "|dtype" => dtype::optional_from_object; None,
        _out: "|out" => converters::output; None,
    );
    let _diagonal = super::select::diagonal_of(slf, offset, axis1, axis2)?;
    not_ported("add.reduce")
}

/// `dot(b, out=None)`
pub(super) fn dot<'py>(_slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "dot", _b: "b" => any, out: "|out" ? any);
    if let Some(out) = out
        && !out.is_none()
        && !is_array(out)
    {
        return Err(PyTypeError::new_err("'out' must be an array"));
    }
    not_ported("dot")
}

// ---------------------------------------------------------------------------------------------
// elementwise

/// `conj(out=None, /)` and `conjugate(out=None, /)`
pub(super) fn conjugate<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"|O&:conjugate", out: with(converters::output));
    let out = out.flatten();
    let num = this(slf).borrow().dtype().num();
    if num.is_complex() || num == TypeNum::Object {
        let mut arguments = vec![slf];
        arguments.extend(&out);
        return ufunc::call(slf.py(), "conjugate", &arguments, None);
    }
    if !(num.is_number() || num.is_bool()) {
        return Err(PyTypeError::new_err("cannot conjugate non-numeric dtype"));
    }
    match out {
        Some(out) => assign_same_kind(&out, slf).map(|()| out),
        None => Ok(slf.clone()),
    }
}

/// `out[...] = source` with `casting='same_kind'` (`PyArray_AssignArray`)
fn assign_same_kind(out: &Object<'_>, source: &Object<'_>) -> PyResult<()> {
    require_writeable(out, "assignment destination")?;
    let opts = create::CopytoOpts::default();
    let source = this(source).handle();
    create::copyto_with(&this(out).handle(), &source, &opts).or_raise()
}

/// `round(decimals=0, out=None)`
pub(super) fn round<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"|iO&:round", [c"decimals", c"out"],
        decimals: number(0i32), out: with(converters::output));
    let out = out.flatten();
    returned(rounded(slf, decimals, out.as_ref())?, out.is_some())
}

/// `10**n` as NumPy calculates it: not always the closest number.
fn power_of_ten(n: i32) -> f64 {
    const SMALL: [f64; 9] = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8];
    match SMALL.get(n as usize) {
        Some(&power) => power,
        // From here on it stays infinite.
        None => (9..n.min(400)).fold(1e9, |power, _| power * 10.0),
    }
}

/// `PyArray_Round`
fn rounded<'py>(
    slf: &Object<'py>,
    decimals: i32,
    out: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    let handle = this(slf).handle();
    let num = handle.dtype().num();
    if let Some(out) = out
        && this(out).borrow().size() != handle.size()
    {
        return Err(PyValueError::new_err("invalid output shape"));
    }
    let copy_or_out = || match out {
        Some(out) => Ok(out.clone()),
        None => new_copy(slf, Order::K),
    };
    if num.is_complex() {
        let result = copy_or_out()?;
        for part in ["real", "imag"] {
            let value = coerce::from_any(&slf.getattr(part)?, None)?;
            result.setattr(part, rounded(&value, decimals, None)?)?;
        }
        return Ok(result);
    }
    if decimals >= 0 {
        if num.is_integer() {
            return match out {
                Some(out) => assign_same_kind(out, slf).map(|()| out.clone()),
                None => new_copy(slf, Order::K),
            };
        }
        if decimals == 0 {
            let mut arguments = vec![slf];
            arguments.extend(out);
            return ufunc::call(py, "rint", &arguments, None);
        }
    }
    let (first, second) = match decimals {
        0.. => ("multiply", "divide"),
        _ => ("divide", "multiply"),
    };
    let integers = num.is_integer() && out.is_none();
    let order = if handle.flags().fnc() { Order::F } else { Order::C };
    let result = match out {
        Some(out) => out.clone(),
        None => {
            let dtype = if integers { DType::F64 } else { handle.dtype().clone() };
            new(py, create::empty_order(handle.shape(), dtype, order).or_raise()?)?
        }
    };
    let factor = power_of_ten(decimals.checked_abs().unwrap_or(i32::MAX));
    let factor = factor.into_pyobject(py)?.into_any();
    let result = ufunc::call(py, first, &[slf, &factor, &result], None)?;
    ufunc::call(py, "rint", &[&result, &result], None)?;
    ufunc::call(py, second, &[&result, &factor, &result], None)?;
    if !integers {
        return Ok(result);
    }
    let opts = rustynumpy_core::array::AstypeOpts { order, ..Default::default() };
    let rounded = this(&result).handle().astype_with(handle.dtype(), &opts);
    new(py, rounded.or_raise()?)
}

//! Methods that calculate (`_core/src/multiarray/calculation.c`, their arguments in `methods.c`).
//! Most reductions are written in Python, in `numpy._core._methods`.

use std::ptr;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rustynumpy_core::args::{Order, normalize_axis_index};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::create;
use rustynumpy_core::dtype::{DType, DTypeClass, TypeNum};
use rustynumpy_math::blas::{BlasScalar, dot as dot_vectors};
use smallvec::SmallVec;

use super::shape::new_copy;
use super::{
    create as new_array, is_array, new, require_writeable, scalar_or_array, this, view_of,
};
use crate::coerce::{self, converters};
use crate::runtime::args::{any, boolean, int, number, with};
use crate::runtime::imports::Import;
use crate::runtime::{Args, Object, OrRaise};
use crate::scalars::layout::{self, Kind};
use crate::ufunc::ops::{self, Op};
use crate::{dtype, parse_args, parse_tuple};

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
    accumulate(slf, &ops::ADD, axis.flatten(), dtype.flatten(), out.flatten())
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
    accumulate(slf, &ops::MULTIPLY, axis.flatten(), dtype.flatten(), out.flatten())
}

/// `ufunc.accumulate(slf, axis, dtype, out)` (`PyArray_CumSum`, `PyArray_GenericAccumulateFunction`)
fn accumulate<'py>(
    slf: &Object<'py>,
    ufunc: &'static Op,
    axis: Option<isize>,
    dtype: Option<DType>,
    out: Option<Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    let ndim = this(slf).borrow().ndim();
    let array = match (axis, ndim) {
        (_, 0) | (None, 2..) => {
            let flat = this(slf).handle().ravel_order(Order::C).or_raise()?;
            match flat.storage().ptr_eq(this(slf).borrow().storage()) {
                true => view_of(slf, flat)?,
                false => new_array(py, &slf.get_type(), flat, Some(slf), None)?,
            }
        }
        _ => slf.clone(),
    };
    let axis = normalize_axis_index(axis.unwrap_or(0), ndim.max(1), None).or_raise()?;
    let method = ufunc.object(py)?.getattr(intern!(py, "accumulate"))?;
    method.call((array, axis), keywords(py, dtype, out.as_ref())?.as_ref())
}

/// `dtype=` and `out=` where they are given (`_get_keywords`). NumPy only passes the number of the
/// dtype on.
fn keywords<'py>(
    py: Python<'py>,
    dtype: Option<DType>,
    out: Option<&Object<'py>>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    if dtype.is_none() && out.is_none() {
        return Ok(None);
    }
    let kwargs = PyDict::new(py);
    if let Some(dtype) = dtype {
        if matches!(dtype.class(), DTypeClass::User(user) if !user.get().is_legacy()) {
            // Only registered dtypes have a number.
            return Err(PyValueError::new_err("Invalid data-type for array"));
        }
        let plain = dtype.class().default_dtype();
        kwargs.set_item(intern!(py, "dtype"), dtype::object(py, &plain)?)?;
    }
    if let Some(out) = out {
        kwargs.set_item(intern!(py, "out"), out)?;
    }
    Ok(Some(kwargs))
}

/// `trace(offset=0, axis1=0, axis2=1, dtype=None, out=None)`
pub(super) fn trace<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "trace",
        offset: "|offset" => int; 0,
        axis1: "|axis1" => int; 0,
        axis2: "|axis2" => int; 1,
        dtype: "|dtype" => dtype::optional_from_object; None,
        out: "|out" => converters::output; None,
    );
    let py = slf.py();
    let diagonal = super::select::diagonal_of(slf, offset, axis1, axis2)?;
    let method = ops::ADD.object(py)?.getattr(intern!(py, "reduce"))?;
    let result = method.call((diagonal, -1), keywords(py, dtype, out.as_ref())?.as_ref())?;
    returned(result, out.is_some())
}

/// `dot(b, out=None)`
pub(super) fn dot<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "dot", b: "b" => any, out: "|out" ? any);
    if let Some(out) = out
        && !out.is_none()
        && !is_array(out)
    {
        return Err(PyTypeError::new_err("'out' must be an array"));
    }
    if out.is_none_or(|out| out.is_none())
        && let (Some(a), Some(b)) =
            (super::extract(slf), super::extract(&coerce::from_any(b, None)?))
        && a.ndim() == 1
        && a.shape() == b.shape()
    {
        fn product<'py, K: Kind<Value: BlasScalar>>(
            py: Python<'py>,
            a: &NdArray,
            b: &NdArray,
        ) -> PyResult<Object<'py>> {
            let (a, b) = (a.to_vec::<K::Value>().or_raise()?, b.to_vec::<K::Value>().or_raise()?);
            // SAFETY: both vectors have the same length.
            let sum = unsafe { dot_vectors(a.len(), a.as_ptr(), 1, false, b.as_ptr(), 1) };
            layout::make::<K>(py, sum)
        }
        match (a.dtype().num(), b.dtype().num()) {
            (TypeNum::Float, TypeNum::Float) => return product::<layout::Float>(slf.py(), &a, &b),
            (TypeNum::Double, TypeNum::Double) => {
                return product::<layout::Double>(slf.py(), &a, &b);
            }
            _ => {}
        }
    }
    not_ported("dot")
}

// ---------------------------------------------------------------------------------------------
// elementwise

/// `conj(out=None, /)` and `conjugate(out=None, /)`
pub(super) fn conjugate<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"|O&:conjugate", out: with(converters::output));
    let out = out.flatten();
    let (num, class) = {
        let array = this(slf).borrow();
        (array.dtype().num(), array.dtype().class())
    };
    // Old user dtypes may have a loop for it. All others say whether they are numbers.
    let (old, numeric) = match class {
        DTypeClass::User(user) => (user.get().is_legacy(), user.get().is_numeric()),
        _ => (false, num.is_number() || num.is_bool()),
    };
    if num.is_complex() || num == TypeNum::Object || old && !numeric {
        let mut arguments = vec![slf];
        arguments.extend(&out);
        return ops::CONJUGATE.call(slf.py(), &arguments);
    }
    if !numeric {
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
            return ops::RINT.call(py, &arguments);
        }
    }
    let (first, second) = match decimals {
        0.. => (&ops::MULTIPLY, &ops::DIVIDE),
        _ => (&ops::DIVIDE, &ops::MULTIPLY),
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
    let result = first.call(py, &[slf, &factor, &result])?;
    ops::RINT.call(py, &[&result, &result])?;
    second.call(py, &[&result, &factor, &result])?;
    if !integers {
        return Ok(result);
    }
    let opts = rustynumpy_core::array::AstypeOpts { order, ..Default::default() };
    let rounded = this(&result).handle().astype_with(handle.dtype(), &opts);
    new(py, rounded.or_raise()?)
}

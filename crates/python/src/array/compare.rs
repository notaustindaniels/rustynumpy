//! `==`, `<` and the other comparisons (`array_richcompare` in
//! `_core/src/multiarray/arrayobject.c`).

use std::ffi::c_int;

use pyo3::exceptions::PyNotImplementedError;
use pyo3::ffi;
use pyo3::prelude::*;
use rustynumpy_core::args::Strides;
use rustynumpy_core::array::{NdArray, broadcast_operands};
use rustynumpy_core::dtype::{DType, TypeNum};
use rustynumpy_core::error::Result;
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::warnings::Category;

use super::lookup::should_defer;
use super::wrap::Wrap;
use super::{is_exact, new, scalar_or_array, this, wrap_result};
use crate::coerce;
use crate::runtime::{Object, OrRaise, caused_by, imports, warnings};
use crate::ufunc::ops;

fn not_implemented(py: Python<'_>) -> Object<'_> {
    py.NotImplemented().into_bound(py)
}

pub(super) fn rich_compare<'py>(
    slf: &Object<'py>,
    other: &Object<'py>,
    op: c_int,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    let ufunc = match op {
        ffi::Py_LT => &ops::LESS,
        ffi::Py_LE => &ops::LESS_EQUAL,
        ffi::Py_EQ => &ops::EQUAL,
        ffi::Py_NE => &ops::NOT_EQUAL,
        ffi::Py_GT => &ops::GREATER,
        ffi::Py_GE => &ops::GREATER_EQUAL,
        _ => return Ok(not_implemented(py)),
    };
    // Python does not tell whether this is `slf < other` or a reflected `other > slf`. Both sides
    // cannot leave it to the other, so always asking does no harm.
    if should_defer(slf, other, false) {
        return Ok(not_implemented(py));
    }
    let equality = matches!(op, ffi::Py_EQ | ffi::Py_NE);
    if equality && this(slf).borrow().dtype().num() == TypeNum::Void {
        return match coerce::to_array(other, None) {
            Ok(array) => compare_void(slf, other, &array, op),
            Err(error) => incomparable(py, op, error),
        };
    }
    let error = match ufunc.call(py, &[slf, other]) {
        Err(error) if equality => error,
        result => return result,
    };
    let no_loop = imports::UFUNC_NO_LOOP_ERROR.get(py)?;
    if !error.matches(py, no_loop)? {
        return Err(error);
    }

    // The dtypes say that their values are never equal.
    let handle = this(slf).handle();
    let other = coerce::to_array(other, None)?;
    if other.dtype().num() == TypeNum::Void {
        return Ok(not_implemented(py));
    }
    // Registered dtypes need not have a loop.
    if handle.dtype().num() == other.dtype().num() && other.dtype().num() != TypeNum::User {
        // Every type can be compared with itself, so a missing loop says nothing about the values.
        return Err(PyNotImplementedError::new_err(format!(
            "comparisons of {} are not ported yet",
            handle.dtype()
        )));
    }
    let result = never_equal(&handle, &other, op == ffi::Py_NE).or_raise()?;
    let is_element = result.ndim() == 0;
    let result = new(py, result)?;
    if is_element {
        return scalar_or_array(result);
    }
    if is_exact(slf) { Ok(result) } else { wrap_result(&result, slf) }
}

/// An array full of `value` for each pair of elements, with its axes in the order that the operands
/// have them in memory.
fn never_equal(a: &NdArray, b: &NdArray, value: bool) -> Result<NdArray> {
    let shape = broadcast_operands(&[a.shape(), b.shape()])?;
    let strides = |x: &NdArray| {
        x.broadcast_strides(&shape).unwrap_or_else(|| Strides::from_elem(0, shape.len()))
    };
    let like = [&strides(a)[..], &strides(b)[..]];
    // SAFETY: every element is written before the array is used. There is a stride for each axis.
    unsafe {
        let result = NdArray::uninit_k_order(&shape, DType::BOOL, &like)?;
        result.data_ptr().write_bytes(value.into(), result.size());
        Ok(result)
    }
}

/// The other operand cannot be an array (`DEPRECATE_silence_error`).
fn incomparable(py: Python<'_>, op: c_int, cause: PyErr) -> PyResult<Object<'_>> {
    let op = if op == ffi::Py_EQ { "==" } else { "!=" };
    let warned = warnings::warn(
        py,
        Category::Deprecation,
        &format!(
            "elementwise {op} comparison failed and returning scalar instead; this will raise an \
             error in the future."
        ),
    );
    match warned {
        Ok(()) => Ok(not_implemented(py)),
        Err(error) => Err(caused_by(py, error, cause)),
    }
}

/// `==` and `!=` for structured and raw elements (`_void_compare`).
fn compare_void<'py>(
    a: &Object<'py>,
    b: &Object<'py>,
    handle: &NdArray,
    op: c_int,
) -> PyResult<Object<'py>> {
    let py = a.py();
    let left = this(a).handle();
    let op = if op == ffi::Py_EQ { CmpOp::Eq } else { CmpOp::Ne };
    let result = new(py, left.rich_compare(&handle.into(), op).or_raise()?)?;
    if left.dtype().names().is_none_or(|mut names| names.next().is_none()) {
        return Ok(result);
    }
    // The results for the fields come from ufuncs, which return scalars and wrap arrays.
    Wrap::find(py, &[a.clone(), b.clone()])?.apply(&result, None, None, true, false)
}

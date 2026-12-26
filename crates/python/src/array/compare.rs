//! `==`, `<` and the other comparisons (`array_richcompare` in
//! `_core/src/multiarray/arrayobject.c`).

use std::ffi::c_int;

use pyo3::exceptions::{PyNotImplementedError, PyTypeError};
use pyo3::ffi;
use pyo3::prelude::*;
use rustynumpy_core::args::Strides;
use rustynumpy_core::array::{NdArray, broadcast_operands};
use rustynumpy_core::dtype::{DType, TypeNum};
use rustynumpy_core::error::Result;
use rustynumpy_core::warnings::Category;

use super::lookup::should_defer;
use super::{is_exact, new, scalar_or_array, this, wrap_result};
use crate::runtime::{Object, OrRaise, caused_by, imports, warnings};
use crate::{coerce, ufunc};

fn not_implemented(py: Python<'_>) -> Object<'_> {
    py.NotImplemented().into_bound(py)
}

pub(super) fn rich_compare<'py>(
    slf: &Object<'py>,
    other: &Object<'py>,
    op: c_int,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    let name = match op {
        ffi::Py_LT => "less",
        ffi::Py_LE => "less_equal",
        ffi::Py_EQ => "equal",
        ffi::Py_NE => "not_equal",
        ffi::Py_GT => "greater",
        ffi::Py_GE => "greater_equal",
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
            Ok(other) => compare_void(&this(slf).handle(), &other, op),
            Err(error) => incomparable(py, op, error),
        };
    }
    let error = match ufunc::call(py, name, &[slf, other], None) {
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
    if handle.dtype().num() == other.dtype().num() {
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
fn compare_void<'py>(a: &NdArray, b: &NdArray, _: c_int) -> PyResult<Object<'py>> {
    let (a, b) = (a.dtype(), b.dtype());
    if b.num() != TypeNum::Void {
        return Err(PyTypeError::new_err("Cannot compare structured or void to non-void arrays."));
    }
    if a.has_fields() != b.has_fields() {
        return Err(PyTypeError::new_err(
            "Cannot compare structured with unstructured void arrays. (unreachable error, please \
             report to NumPy devs.)",
        ));
    }
    if !a.has_fields() && a.itemsize() != b.itemsize() {
        return Err(PyTypeError::new_err(
            "cannot compare unstructured voids of different length. Use bytes to compare. (This \
             may return array of False in the future.)",
        ));
    }
    Err(PyNotImplementedError::new_err("comparisons of structured arrays are not ported yet"))
}

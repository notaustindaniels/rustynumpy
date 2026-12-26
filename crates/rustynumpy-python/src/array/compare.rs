//! Comparison operators of arrays (`array_richcompare`).

use super::ctors::{Layout, Options, allocate, as_any_array};
use super::number::{Op, apply, ufunc_of};
use super::shape::reshape_to_dims;
use super::wrap;
use crate::prelude::*;
use crate::scalar::types::bool_singleton;
use crate::support::binop::should_defer;
use crate::support::deprecated;
use pyo3::basic::CompareOp;
use pyo3::exceptions::PyTypeError;
use rustynumpy_core::dims::broadcast_shapes;
use rustynumpy_core::dtype::{Field, promote_types};
use rustynumpy_core::raw::StridedLoop;

/// `a == b` and the other comparisons
pub fn richcompare<'py>(slf: &Arr<'py>, other: &Obj<'py>, op: CompareOp) -> PyResult<Obj<'py>> {
    let py = slf.py();
    if should_defer(slf.as_any(), other, false) {
        return Ok(py.NotImplemented().into_bound(py));
    }
    let (ufunc, equality) = match op {
        CompareOp::Lt => (Op::less, false),
        CompareOp::Le => (Op::less_equal, false),
        CompareOp::Gt => (Op::greater, false),
        CompareOp::Ge => (Op::greater_equal, false),
        CompareOp::Eq => (Op::equal, true),
        CompareOp::Ne => (Op::not_equal, true),
    };
    let is_eq = matches!(op, CompareOp::Eq);
    if equality && slf.dtype().num() == TypeNum::Void {
        let Ok(other) = as_any_array(other) else {
            let sign = if is_eq { "==" } else { "!=" };
            deprecated(
                py,
                &format!(
                    "elementwise {sign} comparison failed and returning scalar instead; this will raise an error in \
                     the future."
                ),
            )?;
            return Ok(py.NotImplemented().into_bound(py));
        };
        return compare_void(slf, &other, is_eq);
    }
    let err = match apply(ufunc, &[slf.as_any(), other]) {
        Err(err) if equality => err,
        done => return done,
    };
    if !err.is_instance(
        py,
        imported!(py, "._core._exceptions", "_UFuncNoLoopError")?,
    ) {
        return Err(err);
    }
    // Things that cannot be compared are not equal.
    let other = as_any_array(other)?;
    if other.dtype().num() == TypeNum::Void {
        // This gives the other operand, with its own rules, a chance.
        return Ok(py.NotImplemented().into_bound(py));
    }
    if slf.ndim() == 0 && other.ndim() == 0 {
        return Ok(bool_singleton(py, !is_eq));
    }
    let result = filled(py, slf, &other, !is_eq)?;
    if slf.is_base_class() {
        Ok(result.into_any())
    } else {
        wrap::apply_like(&result, slf)
    }
}

/// A bool array of the shape of both arrays together, full of one value.
fn filled<'py>(py: Python<'py>, a: &Arr<'py>, b: &Arr<'py>, value: bool) -> PyResult<Arr<'py>> {
    let shape = broadcast_shapes(&[a.dims(), b.dims()]).or_raise()?;
    let result = PyArray::empty(py, &shape, &DType::boolean(), Order::C)?;
    // SAFETY: a new contiguous array of bytes.
    unsafe { std::ptr::write_bytes(result.data(), value as u8, result.size()) };
    Ok(result)
}

/// Compares structured and unstructured voids (`_void_compare`).
fn compare_void<'py>(a: &Arr<'py>, b: &Arr<'py>, is_eq: bool) -> PyResult<Obj<'py>> {
    let py = a.py();
    if b.dtype().num() != TypeNum::Void {
        return Err(PyTypeError::new_err(
            "Cannot compare structured or void to non-void arrays.",
        ));
    }
    match (a.dtype().fields(), b.dtype().fields()) {
        (Some(_), Some(_)) => {}
        (None, None) => {
            if a.itemsize() != b.itemsize() {
                return Err(PyTypeError::new_err(
                    "cannot compare unstructured voids of different length. Use bytes to compare. (This may return \
                     array of False in the future.)",
                ));
            }
            return compare_bytes(a, b, is_eq);
        }
        _ => {
            return Err(PyTypeError::new_err(
                "Cannot compare structured with unstructured void arrays. (unreachable error, please report to NumPy \
                 devs.)",
            ));
        }
    }
    if promote_types(a.dtype(), b.dtype()).is_err() {
        return Err(PyTypeError::new_err(
            "Cannot compare structured arrays unless they have a common dtype.  I.e. `np.result_type(arr1, arr2)` \
             must be defined.",
        ));
    }
    let (a_dtype, b_dtype) = (a.dtype().clone(), b.dtype().clone());
    let fields = a_dtype
        .fields()
        .unwrap_or(&[])
        .iter()
        .zip(b_dtype.fields().unwrap_or(&[]));
    let ndim = a.ndim().max(b.ndim());
    let combine = if is_eq {
        Op::logical_and
    } else {
        Op::logical_or
    };
    let op = if is_eq { CompareOp::Eq } else { CompareOp::Ne };
    let mut result: Option<Obj<'py>> = None;
    for (field_a, field_b) in fields {
        let equal = richcompare(
            &field_view(a, field_a)?,
            field_view(b, field_b)?.as_any(),
            op,
        )?;
        let equal = match equal.cast::<PyArray>() {
            // Every element of a subarray has to agree.
            Ok(array) if array.ndim() > ndim => {
                let mut shape = Dims::from_slice(&array.dims()[..ndim]);
                shape.push(array.dims()[ndim..].iter().product());
                let flat = reshape_to_dims(array, &shape)?;
                let kwargs = PyDict::new(py);
                kwargs.set_item("dtype", PyDescr::builtin(py, TypeNum::Bool))?;
                ufunc_of(py, combine).call_method("reduce", (flat, ndim), Some(&kwargs))?
            }
            _ => equal,
        };
        result = Some(match result {
            Some(so_far) => apply(combine, &[&so_far, &equal])?,
            None => equal,
        });
    }
    match result {
        Some(result) => Ok(result),
        // Without fields everything is equal.
        None => Ok(filled(py, a, b, is_eq)?.into_any()),
    }
}

/// `arr[name]`
fn field_view<'py>(array: &Arr<'py>, field: &Field) -> PyResult<Arr<'py>> {
    let class = array.get_type();
    let (shape, strides) = (
        Dims::from_slice(array.dims()),
        Dims::from_slice(array.strides()),
    );
    let memory = super::ctors::Memory {
        data: array.data().wrapping_add(field.offset),
        strides: Some(&strides),
        flags: array.flags(),
        base: Some(array.clone().into_any()),
        subtype: Some(&class),
        finalize: Some(array.as_any()),
    };
    // SAFETY: part of each element.
    unsafe {
        super::ctors::view_memory(
            &PyDescr::from_dtype(array.py(), &field.dtype),
            &shape,
            memory,
        )
    }
}

/// Compares elements of the same size byte by byte. The result is always an array.
fn compare_bytes<'py>(a: &Arr<'py>, b: &Arr<'py>, is_eq: bool) -> PyResult<Obj<'py>> {
    let py = a.py();
    let shape = broadcast_shapes(&[a.dims(), b.dims()]).or_raise()?;
    let (a, b) = (a.raw(), b.raw());
    let result = allocate(py, &DType::boolean(), &shape, Layout::C, Options::default())?;
    let (a_strides, b_strides) = (
        a.broadcast_strides(&shape).or_raise()?,
        b.broadcast_strides(&shape).or_raise()?,
    );
    let size = a.itemsize();
    let ops = [
        (result.data(), result.strides()),
        (a.data, &a_strides[..]),
        (b.data, &b_strides[..]),
    ];
    StridedLoop::new(&shape, ops)
        .for_each(|[out, a, b], [step, a_step, b_step], n| {
            for i in 0..n as isize {
                // SAFETY: the loop stays within all three arrays.
                unsafe {
                    let a = std::slice::from_raw_parts(a.offset(i * a_step), size);
                    let b = std::slice::from_raw_parts(b.offset(i * b_step), size);
                    *out.offset(i * step) = ((a == b) == is_eq) as u8;
                }
            }
            Ok(())
        })
        .or_raise()?;
    Ok(result.into_any())
}

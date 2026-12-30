//! Comparison operators of arrays (`array_richcompare`).

use super::ctors::as_any_array;
use super::number::{Op, apply, ufunc_of};
use super::shape::reshape_to_dims;
use super::wrap;
use crate::iter::nditer;
use crate::prelude::*;
use crate::scalar::types::bool_singleton;
use crate::support::binop::should_defer;
use crate::support::deprecated;
use pyo3::basic::CompareOp;
use pyo3::exceptions::PyTypeError;
use rustynumpy_core::dtype::{Field, promote_types};
use rustynumpy_core::index::broadcast;
use rustynumpy_core::nditer::{IterFlags, IterOperand, IterOptions, NdIter, OpFlags};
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
    let result = new_result(slf, &other)?;
    fill(&result, !is_eq);
    if slf.is_base_class() {
        Ok(result.into_any())
    } else {
        wrap::apply_like(&result, slf)
    }
}

/// A bool array for both arrays with the class and the order of the axes that an iterator
/// chooses for its output.
fn new_result<'py>(a: &Arr<'py>, b: &Arr<'py>) -> PyResult<Arr<'py>> {
    let input = |array: &Arr<'py>| IterOperand {
        array: Some(array.raw().clone()),
        flags: OpFlags::READONLY,
        dtype: None,
    };
    let output = IterOperand {
        array: None,
        flags: OpFlags::WRITEONLY | OpFlags::ALLOCATE,
        dtype: Some(DType::boolean()),
    };
    let ops = [input(a), input(b), output];
    let flags = IterFlags::ZEROSIZE_OK | IterFlags::REFS_OK;
    let options = IterOptions::default();
    // SAFETY: the iterator only decides about the layout. It accesses no elements.
    let mut iter =
        unsafe { NdIter::new(&ops, flags, Order::Keep, Casting::No, options).or_raise()? };
    let result = iter.take_allocated(2).expect("an allocated operand");
    nditer::output_for(a.py(), result, [a, b])
}

/// Fills a new bool array, which has no gaps.
fn fill(array: &Arr<'_>, value: bool) {
    // SAFETY: as many bytes as there are elements.
    unsafe { std::ptr::write_bytes(array.data(), value as u8, array.size()) };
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
    // Comparing the elements of one field can run Python code that changes the arrays.
    let (raw_a, raw_b) = (a.raw(), b.raw());
    let fields = raw_a
        .dtype
        .fields()
        .unwrap_or(&[])
        .iter()
        .zip(raw_b.dtype.fields().unwrap_or(&[]));
    let ndim = raw_a.ndim().max(raw_b.ndim());
    let combine = if is_eq {
        Op::logical_and
    } else {
        Op::logical_or
    };
    let op = if is_eq { CompareOp::Eq } else { CompareOp::Ne };
    let mut result: Option<Obj<'py>> = None;
    for (field_a, field_b) in fields {
        let x = field_view(a, &raw_a, field_a)?;
        let y = field_view(b, &raw_b, field_b)?;
        // The dtypes agree about the shapes of subarrays, but `np.matrix` gives views of more
        // than two dimensions another shape.
        let subarray_x = x.dims().iter().skip(raw_a.ndim());
        let subarray_y = y.dims().iter().skip(raw_b.ndim());
        if x.ndim() + raw_b.ndim() != y.ndim() + raw_a.ndim() || subarray_x.ne(subarray_y) {
            return Err(PyTypeError::new_err(
                "Cannot compare subarrays with different shapes. (unreachable error, please report to NumPy devs.)",
            ));
        }
        let equal = richcompare(&x, y.as_any(), op)?;
        let equal = match equal.cast::<PyArray>() {
            // Every element of a subarray has to agree.
            Ok(array) if array.ndim() > ndim => {
                let mut shape = Dims::from_slice(&array.dims()[..ndim]);
                shape.push(array.dims()[ndim..].iter().product());
                let flat = match array.ndim() == shape.len() {
                    true => array.clone(),
                    false => reshape_to_dims(array, &shape)?,
                };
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
        // Without fields everything is equal. NumPy finds the shape like `np.broadcast`.
        None => {
            let shape = broadcast(&[&raw_a, &raw_b]).or_raise()?;
            let result = PyArray::empty(py, &shape, &DType::boolean(), Order::C)?;
            fill(&result, is_eq);
            Ok(result.into_any())
        }
    }
}

/// `arr[name]` for an array and its layout.
fn field_view<'py>(array: &Arr<'py>, layout: &RawArray, field: &Field) -> PyResult<Arr<'py>> {
    let class = array.get_type();
    let memory = super::ctors::Memory {
        data: layout.data.wrapping_add(field.offset),
        strides: Some(&layout.strides),
        flags: layout.flags,
        base: Some(array.clone().into_any()),
        subtype: Some(&class),
        finalize: Some(array.as_any()),
    };
    // SAFETY: part of each element.
    unsafe {
        super::ctors::view_memory(
            &PyDescr::from_dtype(array.py(), &field.dtype),
            &layout.shape,
            memory,
        )
    }
}

/// Compares elements of the same size byte by byte. The result is always an array.
fn compare_bytes<'py>(a: &Arr<'py>, b: &Arr<'py>, is_eq: bool) -> PyResult<Obj<'py>> {
    // Like _umath_strings_richcompare, let NpyIter choose a layout
    // compatible with the input strides. Capture both operands before
    // output construction can invoke an array subclass's finalizer.
    let (raw_a, raw_b) = (a.raw(), b.raw());
    let result = new_result(a, b)?;
    let (a, b) = (raw_a, raw_b);
    let shape = result.dims();
    let (a_strides, b_strides) = (
        a.broadcast_strides(shape).or_raise()?,
        b.broadcast_strides(shape).or_raise()?,
    );
    let size = a.itemsize();
    let ops = [
        (result.data(), result.strides()),
        (a.data, &a_strides[..]),
        (b.data, &b_strides[..]),
    ];
    StridedLoop::new(shape, ops)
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

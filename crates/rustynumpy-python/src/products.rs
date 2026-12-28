//! Dot products and correlation (`multiarraymodule.c`, `vdot.c`).

use crate::array::coercion::common_dtype;
use crate::array::ctors::*;
use crate::array::number::{Op, apply};
use crate::array::object::{resolve_writeback, set_writeback_base};
use crate::array::shape::{matrix_transposed, reshape_to_dims};
use crate::array::storage::Checked;
use crate::prelude::*;
use crate::scalar::api::unwrap_0d;
use crate::support::binop::priority;
use crate::support::convert::correlate_mode_arg;
use crate::support::detach_unless;
use crate::ufunc::lookup;
use pyo3::exceptions::{PyTypeError, PyValueError};
use rustynumpy_core::dims::c_strides;
use rustynumpy_core::flags::CorrelateMode;
use rustynumpy_core::overlap::{Overlap, solve_may_share_memory};
use rustynumpy_core::products::{self, Correlation};

/// The operands of a product as arrays of a common dtype, which is also returned. With a
/// `depth`, they must have that many dimensions.
fn operands<'py>(
    a: &Obj<'py>,
    b: &Obj<'py>,
    depth: usize,
    flags: ArrayFlags,
) -> PyResult<(Checked<'py>, Checked<'py>, DType)> {
    let dtype = common_dtype(&[a, b])?;
    let a = operand(a, &dtype, depth, flags)?;
    let b = operand(b, &dtype, depth, flags)?;
    Ok((a, b, dtype))
}

fn operand<'py>(
    obj: &Obj<'py>,
    dtype: &DType,
    depth: usize,
    flags: ArrayFlags,
) -> PyResult<Checked<'py>> {
    let (array, _) = from_any(obj, &Wanted::from(dtype), depth, depth, flags.into())?;
    Ok(Checked::new(array))
}

/// A view of an operand that has axes. Its class may change nothing but the shape.
fn view_of_operand<'py>(view: Arr<'py>, dtype: &DType) -> PyResult<Checked<'py>> {
    let view = Checked::new(view);
    let layout = &view.layout;
    let is_plain = layout.is_aligned() && !layout.dtype.is_swapped() && layout.ndim() > 0;
    match is_plain && layout.dtype.equiv(dtype) {
        true => Ok(view),
        false => Err(changed_by_finalize(&view.array)),
    }
}

/// The array that a product is written to (`new_array_for_sum`): a new one, whose class is
/// that of the operand with the higher priority, or `out`. If that overlaps an operand, it
/// is a copy to write back.
///
/// Its memory is also returned as an array of the given shape, because `__array_finalize__` may
/// have changed that of the new one. `np.matrix` does it, for example.
fn output<'py>(
    a: &Checked<'py>,
    b: &Checked<'py>,
    out: Option<&Arr<'py>>,
    shape: &[isize],
    dtype: &DType,
) -> PyResult<(Arr<'py>, RawArray)> {
    let Some(out) = out else {
        let (a, b) = (&a.array, &b.array);
        let like = if a.get_type().is(b.get_type())
            || priority(b.as_any(), 0.0) <= priority(a.as_any(), 0.0)
        {
            a
        } else {
            b
        };
        let class = like.get_type();
        let options = Options {
            subtype: Some(&class),
            finalize: Some(like.as_any()),
            ..Options::default()
        };
        let result = allocate(a.py(), dtype, shape, Layout::C, options)?;
        let strides = c_strides(shape, dtype.itemsize() as isize);
        let memory = RawArray::new(result.data(), shape, &strides, dtype.clone(), true);
        check_size(&result, &memory)?;
        return Ok((result, memory));
    };
    let needed = ArrayFlags::C_CONTIGUOUS | ArrayFlags::ALIGNED | ArrayFlags::WRITEABLE;
    if out.ndim() != shape.len()
        || !out.dtype().equiv(dtype)
        || !out.flags().contains(needed)
        || out.dtype().is_swapped()
    {
        return Err(PyValueError::new_err(
            "output array is not acceptable (must have the right datatype, number of dimensions, and be a C-Array)",
        ));
    }
    if out.dims() != shape {
        return Err(PyValueError::new_err("output array has wrong dimensions"));
    }
    let is_apart = |operand: &Checked<'py>| {
        solve_may_share_memory(&out.raw(), &operand.layout, 1) == Overlap::No
    };
    let result = if is_apart(a) && is_apart(b) {
        out.clone()
    } else {
        let buffer = new_like(out, Order::C, None, None, false)?;
        set_writeback_base(&buffer, out)?;
        buffer
    };
    let memory = result.raw().detached();
    Ok((result, memory))
}

/// The Python wrappers do PyArray_Return even when the C operation
/// returns an array. A multiply ufunc can already have returned a scalar.
fn product_result<'py>(result: Obj<'py>) -> PyResult<Obj<'py>> {
    match result.cast_into::<PyArray>() {
        Ok(array) => unwrap_0d(array),
        Err(other) => Ok(other.into_inner()),
    }
}

pub fn matrix_product<'py>(
    a: &Obj<'py>,
    b: &Obj<'py>,
    out: Option<&Obj<'py>>,
) -> PyResult<Obj<'py>> {
    product_result(matrix_product_c(a, b, out)?)
}

/// The matrix product of two objects (`PyArray_MatrixProduct2`).
pub(crate) fn matrix_product_c<'py>(
    a: &Obj<'py>,
    b: &Obj<'py>,
    out: Option<&Obj<'py>>,
) -> PyResult<Obj<'py>> {
    let out = match out.filter(|out| !out.is_none()) {
        None => None,
        Some(out) => match out.cast::<PyArray>() {
            Ok(out) => Some(out),
            Err(_) => return Err(PyTypeError::new_err("'out' must be an array")),
        },
    };
    let (a, b, dtype) = operands(a, b, 0, ArrayFlags::ALIGNED)?;
    product_of(&a, &b, &dtype, out)
}

fn product_of<'py>(
    a: &Checked<'py>,
    b: &Checked<'py>,
    dtype: &DType,
    out: Option<&Arr<'py>>,
) -> PyResult<Obj<'py>> {
    let py = a.array.py();
    let (raw_a, raw_b) = (&a.layout, &b.layout);
    if products::is_multiplication(raw_a, raw_b) {
        let args: SmallVec<[&Obj<'py>; 3]> = [Some(&a.array), Some(&b.array), out]
            .into_iter()
            .flatten()
            .map(|array| array.as_any())
            .collect();
        return apply(Op::multiply, &args);
    }
    let shape = products::dot_shape(&raw_a.shape, &raw_b.shape).or_raise()?;
    let (first, second) = if products::swaps_operands(raw_a, raw_b) {
        (b, a)
    } else {
        (a, b)
    };
    let (result, memory) = output(first, second, out, &shape, dtype)?;
    let terms = raw_a.shape.last().map_or(1, |&n| n as usize);
    let work = memory.size().saturating_mul(terms);
    // SAFETY: arrays of the same dtype, which are aligned and in native byte order.
    // The memory has the right shape, is contiguous and overlaps none of them.
    detach_unless(py, dtype.needs_api(), work, || unsafe {
        products::dot_into(raw_a, raw_b, &memory)
    })
    .or_raise()?;
    resolve_writeback(&result)?;
    let result = out.unwrap_or(&result).clone();
    // cblas_matrixproduct already applies PyArray_Return. The generic
    // loop preserves the array, including the caller's output object.
    if products::uses_blas(raw_a, raw_b) {
        unwrap_0d(result)
    } else {
        Ok(result.into_any())
    }
}

/// `dot(a, b, out=None)`
pub fn dot<'py>(_py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([a, b], [out]) = args.parse_required("dot", ["a", "b"], ["|out"])?;
    matrix_product(a, b, out)
}

/// `inner(a, b, /)` (`PyArray_InnerProduct`)
pub fn inner<'py>(_py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([a, b], []) = args.parse_required("innerproduct", ["", ""], [])?;
    product_result(inner_product_c(a, b)?)
}

pub(crate) fn inner_product_c<'py>(a: &Obj<'py>, b: &Obj<'py>) -> PyResult<Obj<'py>> {
    let (a, b, dtype) = operands(a, b, 0, ArrayFlags::ALIGNED)?;
    match b.layout.ndim() {
        2.. if a.layout.ndim() > 0 => {
            let b = view_of_operand(matrix_transposed(&b.array)?, &dtype)?;
            product_of(&a, &b, &dtype, None)
        }
        _ => product_of(&a, &b, &dtype, None),
    }
}

/// `vdot(a, b, /)`
pub fn vdot<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([a, b], []) = args.parse_required("vdot", ["", ""], [])?;
    let dtype = common_dtype(&[a, b])?;
    let flat = |obj: &Obj<'py>, len: isize| {
        let array = operand(obj, &dtype, 0, ArrayFlags::ALIGNED)?.array;
        view_of_operand(reshape_to_dims(&array, &[len])?, &dtype)
    };
    // An `np.matrix` still has two axes after that, and only the first one counts. The second
    // array must have as many elements as the first one, nevertheless.
    let a = flat(a, -1)?;
    let b = flat(b, a.layout.size() as isize)?;
    let (result, memory) = output(&a, &b, None, &[], &dtype)?;
    // SAFETY: as in `product_of`.
    detach_unless(py, dtype.needs_api(), a.layout.size(), || unsafe {
        products::vdot_into(&a.layout, &b.layout, &memory)
    })
    .or_raise()?;
    unwrap_0d(result)
}

/// `correlate2(a, v, mode=0)`, and `correlate`, which neither conjugates `v` nor cares about
/// the order of the result if `v` is longer than `a`.
fn correlate_with<'py>(
    py: Python<'py>,
    args: &Args<'_, 'py>,
    name: &str,
    is_new: bool,
) -> PyResult<Obj<'py>> {
    let ([a, v], [mode]) = args.parse_required(name, ["a", "v"], ["|mode"])?;
    let mode = correlate_mode_arg(mode, CorrelateMode::Valid)?;
    let flags = ArrayFlags::C_CONTIGUOUS | ArrayFlags::ALIGNED | ArrayFlags::WRITEABLE;
    let (a, v, dtype) = operands(a, v, 1, flags)?;
    let v = if is_new && dtype.num().is_complex() {
        let conjugate = lookup(py, "conjugate")?.call1((v.array,))?;
        operand(&conjugate, &dtype, 1, flags)?
    } else {
        v
    };
    let plan = Correlation::new(a.layout.size(), v.layout.size(), mode).or_raise()?;
    let (long, short) = if plan.is_inverted { (&v, &a) } else { (&a, &v) };
    let (result, memory) = output(long, short, None, &[plan.len as isize], &dtype)?;
    // SAFETY: as in `product_of`. The vectors have the lengths of the plan.
    detach_unless(py, dtype.needs_api(), memory.size(), || unsafe {
        plan.run(&long.layout, &short.layout, &memory)?;
        if is_new && plan.is_inverted {
            products::reverse(&memory);
        }
        Ok(())
    })
    .or_raise()?;
    Ok(result.into_any())
}

pub fn correlate<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    correlate_with(py, args, "correlate", false)
}

pub fn correlate2<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    correlate_with(py, args, "correlate2", true)
}

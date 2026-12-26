//! Dot products and correlation (`multiarraymodule.c`, `vdot.c`).

use crate::array::coercion::common_dtype;
use crate::array::ctors::*;
use crate::array::number::{Op, apply};
use crate::array::object::{resolve_writeback, set_writeback_base};
use crate::array::shape::{permuted, reshape_to_dims};
use crate::prelude::*;
use crate::scalar::api::unwrap_0d;
use crate::support::binop::priority;
use crate::support::convert::correlate_mode_arg;
use crate::support::detach_unless;
use crate::ufunc::lookup;
use pyo3::exceptions::{PyTypeError, PyValueError};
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
) -> PyResult<(Arr<'py>, Arr<'py>, DType)> {
    let dtype = common_dtype(&[a, b])?;
    let wanted = Wanted::from(&dtype);
    let (a, _) = from_any(a, &wanted, depth, depth, flags.into())?;
    let (b, _) = from_any(b, &wanted, depth, depth, flags.into())?;
    Ok((a, b, dtype))
}

/// The array that a product is written to (`new_array_for_sum`): a new one, whose class is
/// that of the operand with the higher priority, or `out`. If that overlaps an operand, it
/// is a copy to write back.
fn output<'py>(
    a: &Arr<'py>,
    b: &Arr<'py>,
    out: Option<&Arr<'py>>,
    shape: &[isize],
    dtype: &DType,
) -> PyResult<Arr<'py>> {
    let Some(out) = out else {
        let like = if a.get_type().is(&b.get_type())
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
        return allocate(a.py(), dtype, shape, Layout::C, options);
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
    let is_apart =
        |array: &Arr<'py>| solve_may_share_memory(&out.raw(), &array.raw(), 1) == Overlap::No;
    if is_apart(a) && is_apart(b) {
        return Ok(out.clone());
    }
    let buffer = new_like(out, Order::C, None, None, false)?;
    set_writeback_base(&buffer, out)?;
    Ok(buffer)
}

/// The matrix product of two objects (`PyArray_MatrixProduct2`).
pub fn matrix_product<'py>(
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
    a: &Arr<'py>,
    b: &Arr<'py>,
    dtype: &DType,
    out: Option<&Arr<'py>>,
) -> PyResult<Obj<'py>> {
    let py = a.py();
    let result = if products::is_multiplication(&a.raw(), &b.raw()) {
        let args: SmallVec<[&Obj<'py>; 3]> = [Some(a), Some(b), out]
            .into_iter()
            .flatten()
            .map(|array| array.as_any())
            .collect();
        apply(Op::multiply, &args)?
    } else {
        let shape = products::dot_shape(a.dims(), b.dims()).or_raise()?;
        let (first, second) = if products::swaps_operands(&a.raw(), &b.raw()) {
            (b, a)
        } else {
            (a, b)
        };
        let result = output(first, second, out, &shape, dtype)?;
        {
            let (a, b, result) = (a.raw(), b.raw(), result.raw());
            let terms = a.shape.last().map_or(1, |&n| n as usize);
            let work = result.size().saturating_mul(terms);
            // SAFETY: arrays of the same dtype, which are aligned and in native byte order.
            // The result has the right shape, is contiguous and overlaps none of them.
            detach_unless(py, dtype.needs_api(), work, || unsafe {
                products::dot_into(&a, &b, &result)
            })
            .or_raise()?;
        }
        resolve_writeback(&result)?;
        out.unwrap_or(&result).clone().into_any()
    };
    match result.cast_into::<PyArray>() {
        Ok(array) => unwrap_0d(array),
        Err(other) => Ok(other.into_inner()),
    }
}

/// `dot(a, b, out=None)`
pub fn dot<'py>(_py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([a, b], [out]) = args.parse_required("dot", ["a", "b"], ["|out"])?;
    matrix_product(a, b, out)
}

/// `inner(a, b, /)` (`PyArray_InnerProduct`)
pub fn inner<'py>(_py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.no_keywords("inner")?;
    let ([a, b], []) = args.parse_required("innerproduct", ["", ""], [])?;
    let (a, b, dtype) = operands(a, b, 0, ArrayFlags::ALIGNED)?;
    let mut axes: SmallVec<[usize; 4]> = (0..b.ndim()).collect();
    match &mut axes[..] {
        [.., last_but_one, last] if a.ndim() > 0 => {
            std::mem::swap(last_but_one, last);
            product_of(&a, &permuted(&b, Some(&axes))?, &dtype, None)
        }
        _ => product_of(&a, &b, &dtype, None),
    }
}

/// `vdot(a, b, /)`
pub fn vdot<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.no_keywords("vdot")?;
    let ([a, b], []) = args.parse_required("vdot", ["", ""], [])?;
    let dtype = common_dtype(&[a, b])?;
    let array = |obj: &Obj<'py>| {
        let flags = ArrayFlags::ALIGNED.into();
        from_any(obj, &Wanted::from(&dtype), 0, 0, flags)
    };
    // An `np.matrix` still has two axes after that, and only the first one counts. The second
    // array must have as many elements as the first one, nevertheless.
    let a = reshape_to_dims(&array(a)?.0, &[-1])?;
    let b = reshape_to_dims(&array(b)?.0, &[a.size() as isize])?;
    let result = output(&a, &b, None, &[], &dtype)?;
    {
        let (a, b, result) = (a.raw(), b.raw(), result.raw());
        // SAFETY: as in `product_of`.
        detach_unless(py, dtype.needs_api(), a.size(), || unsafe {
            products::vdot_into(&a, &b, &result)
        })
        .or_raise()?;
    }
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
        lookup(py, "conjugate")?.call1((v,))?.cast_into()?
    } else {
        v
    };
    let plan = Correlation::new(a.size(), v.size(), mode).or_raise()?;
    let (long, short) = if plan.is_inverted { (&v, &a) } else { (&a, &v) };
    let result = output(long, short, None, &[plan.len as isize], &dtype)?;
    {
        let (long, short, result) = (long.raw(), short.raw(), result.raw());
        // SAFETY: as in `product_of`. The vectors have the lengths of the plan.
        detach_unless(py, dtype.needs_api(), result.size(), || unsafe {
            plan.run(&long, &short, &result)?;
            if is_new && plan.is_inverted {
                products::reverse(&result);
            }
            Ok(())
        })
        .or_raise()?;
    }
    Ok(result.into_any())
}

pub fn correlate<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    correlate_with(py, args, "correlate", false)
}

pub fn correlate2<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    correlate_with(py, args, "correlate2", true)
}

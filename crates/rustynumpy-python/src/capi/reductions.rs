//! Reductions in calculation.c apply the ufunc directly. Calling a Python
//! ndarray method instead can change the accumulator dtype, argument order,
//! scalar result, and the way an output array is handled.

use super::operations::output_dtype;
use super::*;
use crate::array::number::{Op, ufunc_of};
use crate::array::{assign, ctors, shape};
use crate::index::select;
use crate::support::convert::{out_arg, ravel_axis};
use pyo3::types::PyFloat;

pub(super) fn install(a: &mut [Ptr]) {
    slots!(a,
        139 => reduce::<139>, 140 => reduce::<140>, 141 => reduce::<141>,
        142 => typed::<142>, 148 => stddev,
        149 => typed::<149>, 150 => typed::<150>,
        151 => typed::<151>, 152 => typed::<152>,
        153 => reduce::<153>, 154 => reduce::<154>,
    );
}

fn along<'py>(a: &Arr<'py>, ax: c_int) -> PyResult<(Arr<'py>, usize)> {
    select::along_axis(a, ravel_axis(ax).map(|i| i as isize))
}

unsafe extern "C" fn reduce<const SLOT: usize>(a: Object, ax: c_int, out: Object) -> Object {
    boundary(null_mut(), |py| {
        let (array, index) = along(&array(py, a)?, ax)?;
        let out = optional(py, out);
        let out = out_arg(out.as_ref())?;
        let dtype = if SLOT == 153 || SLOT == 154 {
            TypeNum::Bool
        } else {
            array.dtype().num()
        };
        let operation = |name, dst| {
            select::ufunc_method(
                ufunc::lookup(py, name)?.as_any(),
                intern!(py, "reduce"),
                &array,
                index as isize,
                Some(PyDescr::builtin(py, dtype)),
                dst,
            )
        };
        let result = match SLOT {
            139 => operation("maximum", out)?,
            140 => operation("minimum", out)?,
            141 => {
                let max = operation("maximum", out)?;
                let min = operation("minimum", None)?;
                match out {
                    None => max.sub(min)?,
                    Some(dst) => ufunc_of(py, Op::subtract).call1((dst, min, dst))?,
                }
            }
            153 => operation("logical_and", out)?,
            154 => operation("logical_or", out)?,
            _ => unreachable!(),
        };
        Ok(result.into_ptr())
    })
}

fn sum<'py>(
    array: &Arr<'py>,
    index: usize,
    dtype: Option<Descr<'py>>,
    out: Option<&Arr<'py>>,
) -> PyResult<Obj<'py>> {
    let py = array.py();
    select::ufunc_method(
        ufunc_of(py, Op::add).as_any(),
        intern!(py, "reduce"),
        array,
        index as isize,
        dtype,
        out,
    )
}

fn mean<'py>(
    array: &Arr<'py>,
    index: usize,
    dtype: Option<Descr<'py>>,
    out: Option<&Arr<'py>>,
) -> PyResult<Obj<'py>> {
    let py = array.py();
    // Keep the extent from before the reduction. Object additions can
    // run arbitrary code, including a change to the input's shape.
    let count = PyFloat::new(py, array.dims()[index] as f64);
    let total = sum(array, index, dtype, out)?;
    match out {
        Some(dst) => ufunc_of(py, Op::divide).call1((dst, count, dst)),
        None => total.div(count),
    }
}

unsafe extern "C" fn typed<const SLOT: usize>(
    a: Object,
    ax: c_int,
    id: c_int,
    out: Object,
) -> Object {
    boundary(null_mut(), |py| {
        let (a, index) = along(&array(py, a)?, ax)?;
        let dtype = output_dtype(py, id)?;
        let out = optional(py, out);
        let out = out_arg(out.as_ref())?;
        let result = match SLOT {
            142 => mean(&a, index, dtype, out)?,
            149 => sum(&a, index, dtype, out)?,
            150..=152 => {
                let op = if SLOT == 150 { Op::add } else { Op::multiply };
                let method = if SLOT == 151 {
                    intern!(py, "reduce")
                } else {
                    intern!(py, "accumulate")
                };
                select::ufunc_method(
                    ufunc_of(py, op).as_any(),
                    method,
                    &a,
                    index as isize,
                    dtype,
                    out,
                )?
            }
            _ => unreachable!(),
        };
        Ok(result.into_ptr())
    })
}

unsafe extern "C" fn stddev(
    a: Object,
    ax: c_int,
    id: c_int,
    out: Object,
    variance: c_int,
) -> Object {
    boundary(null_mut(), |py| {
        let input = array(py, a)?;
        let (values, index) = along(&input, ax)?;
        let mut shape = values.dims().to_vec();
        let count = shape[index];
        shape[index] = 1;
        let mut dtype = output_dtype(py, id)?;
        let average = mean(&values, index, dtype.clone(), None)?;
        let average = shape::reshape_to_dims(&ctors::ensure_any_array(&average)?, &shape)?;
        let centered = ctors::ensure_any_array(&values.as_any().sub(average)?)?;
        let factor = if centered.dtype().num().is_complex() {
            ufunc::lookup(py, "conjugate")?.call1((&centered,))?
        } else {
            centered.clone().into_any()
        };
        let squares = ufunc_of(py, Op::multiply).call1((&centered, factor))?;
        let mut squares = ctors::ensure_any_array(&squares)?;
        if squares.dtype().num().is_complex() {
            squares = squares
                .getattr(intern!(py, "real"))?
                .cast_into::<PyArray>()?;
            if let Some(real) = dtype.as_ref().and_then(|d| d.dtype().num().real_part()) {
                dtype = Some(PyDescr::builtin(py, real));
            }
        }
        let total = sum(&squares, index, dtype, None)?;
        // The legacy C interface multiplies by the reciprocal. For an
        // empty reduction it uses one as divisor, unlike ndarray.var().
        let scale = PyFloat::new(py, 1.0 / count.max(1) as f64);
        let mut value = total.mul(scale)?;
        if variance == 0 {
            value = ufunc_of(py, Op::sqrt).call1((ctors::ensure_any_array(&value)?,))?;
        }
        if !input.is_base_class() && !value.get_type().is(input.get_type()) {
            value = ctors::ensure_array(&value)?.call_method1("view", (input.get_type(),))?;
        }
        if !out.is_null() {
            let dst = array(py, out)?;
            // A scalar result has no PyArrayObject fields. Convert it
            // before assigning even when the caller passed a 0-d output.
            let source = ctors::ensure_any_array(&value)?;
            assign::assign_array(&dst, &source.raw(), None, Casting::SameKind)?;
            return Ok(dst.into_ptr());
        }
        Ok(value.into_ptr())
    })
}

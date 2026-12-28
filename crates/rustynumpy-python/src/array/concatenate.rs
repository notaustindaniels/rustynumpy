//! `np.concatenate` (`multiarraymodule.c`). The rules are those of
//! [`Concatenation`].

use super::ARRAY_TYPE;
use super::ctors::{as_any_array, check_size, undecorate, view_as};
use super::object::writing_to;
use crate::casting::op_type;
use crate::descr::construct::optional_descr;
use crate::prelude::*;
use crate::support::binop::class_among;
use crate::support::convert::{
    axis_arg, casting_arg, is_sequence, sequence_item, sequence_len, vec_for,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use rustynumpy_core::dims;
use rustynumpy_core::shape::Concatenation;

/// A new array for the elements of `arrays`, and what it looks like while they are copied.
///
/// `__array_finalize__` may give it another shape, like that of `np.matrix`. NumPy goes by what
/// it finds afterwards, so that the arrays may not fit any more. If they do but the axis is too
/// short or not even there, NumPy writes to whatever comes behind the array. Here, they get
/// copied as if the shape was still the same.
fn new_result<'py>(
    py: Python<'py>,
    arrays: &[Arr<'py>],
    joined: &Concatenation<'_, Raw<'_>>,
    dtype: Option<&DType>,
) -> PyResult<(Arr<'py>, RawArray)> {
    let dtype = joined.dtype(dtype).or_raise()?;
    let mut shape = Dims::from_slice(joined.shape());
    let mut strides = joined.strides(dtype.itemsize());
    dtype.check_storage().or_raise()?;
    let (dtype, inner) = undecorate(&dtype);
    shape.extend_from_slice(&inner);
    strides.extend(dims::c_strides(&inner, dtype.itemsize() as isize));

    let class = class_among(arrays);
    let memory = Allocated::with_strides(&shape, &strides, dtype, false).or_raise()?;
    let mut raw = memory.raw().clone();
    let result = PyArray::wrap_allocated(py, memory, class.as_ref(), None)?;
    check_size(&result, &raw)?;
    let found = result.raw().detached();
    if joined.fits(&found).or_raise()? {
        return Ok((result, found));
    }
    raw.data = found.data;
    raw.dtype = found.dtype;
    Ok((result, raw))
}

/// `a + b` of the sequence protocol. The number protocol comes first, so this
/// only explains what `operator.concat` cannot do.
pub fn concat<'py>(_: &Obj<'py>, _: &Obj<'py>) -> PyResult<Obj<'py>> {
    Err(PyTypeError::new_err(
        "Concatenation operation is not implemented for NumPy arrays, use np.concatenate() \
         instead. Please do not rely on this error; it may not be given on all Python \
         implementations.",
    ))
}

/// `concatenate(seq, axis=0, out=None, *, dtype=None, casting='same_kind')`
pub fn concatenate<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([seq], [axis, out, dtype, casting]) = args.parse_required(
        "concatenate",
        ["seq"],
        ["|axis", "|out", "$dtype", "$casting"],
    )?;
    let axis = if axis.is_some() {
        axis_arg(axis)?
    } else {
        Some(0)
    };
    let dtype = optional_descr(dtype)?;
    let casting = casting_arg(casting, Casting::SameKind)?;
    let out = match out
        .filter(|out| !out.is_none())
        .map(|out| out.cast::<PyArray>())
    {
        None => None,
        Some(Ok(out)) => Some(out),
        Some(Err(_)) => return Err(PyTypeError::new_err("'out' must be an array")),
    };
    if !is_sequence(seq) {
        return Err(PyTypeError::new_err(
            "The first input argument needs to be a sequence",
        ));
    }
    if out.is_some() && dtype.is_some() {
        return Err(PyTypeError::new_err(
            "concatenate() only takes `out` or `dtype` as an argument, but both were provided.",
        ));
    }
    let n = sequence_len(seq)?;
    if n > i32::MAX as usize {
        return Err(PyValueError::new_err(format!(
            "concatenate() only supports up to {} arrays but got {n}.",
            i32::MAX
        )));
    }
    let mut arrays = vec_for(n)?;
    let mut ops = vec_for(n)?;
    for i in 0..n {
        let item = sequence_item(seq, i as isize)?;
        let array = as_any_array(&item)?;
        ops.push(op_type(&item, &array));
        arrays.push(array);
    }
    let raws: Vec<Raw<'_>> = arrays.iter().map(ArrayMethods::raw).collect();
    let joined = Concatenation::new(&raws, &ops, axis).or_raise()?;
    let (result, raw) = match out {
        Some(out) => {
            joined.check_output(&out.raw()).or_raise()?;
            (out.clone(), out.raw().detached())
        }
        None => new_result(
            py,
            &arrays,
            &joined,
            dtype.as_ref().map(|dtype| dtype.dtype()),
        )?,
    };
    // Warnings about writing are for a view of the output, which itself keeps the flag.
    let window = out
        .map(|out| view_as(out, Some(&ARRAY_TYPE.bind(py))))
        .transpose()?;
    // SAFETY: the arrays are alive, and the result can be written to.
    writing_to(window.as_ref().as_slice(), || unsafe {
        joined.run(&raw, casting)
    })
    .or_raise()?;
    Ok(result.into_any())
}

//! Functions of the module that select, count or replace elements (their arguments in
//! `_core/src/multiarray/multiarraymodule.c` and `compiled_base.c`).

use std::ops::RangeInclusive;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PySequence, PyTuple};
use rustynumpy_core::args::{Casting, Dims, MAXARGS, MAXDIMS, Order, Strides};
use rustynumpy_core::array::{ArrayFlags, NdArray};
use rustynumpy_core::dtype::DType;
use rustynumpy_core::index::funcs::{self, RavelMultiIndexOpts, Sequence, Where, WhereOpts};
use rustynumpy_core::operand::Operand;
use rustynumpy_core::sorting;

use crate::array::{self, NDARRAY, is_array, scalar_or_array, this};
use crate::coerce::{self, Need, Request, converters};
use crate::nditer::allocated;
use crate::runtime::args::{any, int, optional, required, typed, with};
use crate::runtime::{Args, Object, OrRaise};
use crate::{parse_args, parse_tuple, scalars};

/// An array, which the core crate converts itself, or another object as an array of `dtype`.
pub fn values(object: &Object<'_>, dtype: &DType, casting: Casting) -> PyResult<NdArray> {
    match array::extract(object) {
        Some(array) => Ok(array),
        None => converted(object, dtype, casting),
    }
}

/// Any object as an array of `dtype` in C order.
fn converted(object: &Object<'_>, dtype: &DType, casting: Casting) -> PyResult<NdArray> {
    let need = Need {
        force_cast: casting == Casting::Unsafe,
        same_kind_cast: casting == Casting::SameKind,
        ..Need::CONTIGUOUS
    };
    let request = Request::of(Some(dtype));
    let (made, _) = coerce::from_any_with(object, &request, 0, MAXDIMS, need)?;
    Ok(this(&made).handle())
}

/// `PyArray_FromAny(object, dtype, least, most, NPY_ARRAY_DEFAULT)` for the numbers of dimensions
/// from `least` to `most`. Only safe conversions are allowed.
pub fn contiguous(
    object: &Object<'_>,
    dtype: Option<&DType>,
    ndim: RangeInclusive<usize>,
) -> PyResult<NdArray> {
    let (least, most) = ndim.into_inner();
    let request = Request::of(dtype);
    let (made, _) = coerce::from_any_with(object, &request, least, most, Need::CONTIGUOUS)?;
    Ok(this(&made).handle())
}

/// Several arrays: the items of a sequence, or those of an array along its first axis. Numbers
/// among them keep their weak type.
pub fn sequence(object: &Object<'_>) -> PyResult<Sequence> {
    if let Some(array) = array::extract(object) {
        return Ok(Sequence::Array(array));
    }
    // SAFETY: a valid object.
    if unsafe { ffi::PySequence_Check(object.as_ptr()) } == 0 {
        return Ok(Sequence::Array(coerce::to_array(object, None)?));
    }
    // SAFETY: just checked.
    let items = unsafe { object.cast_unchecked::<PySequence>() };
    let items = (0..items.len()?).map(|i| coerce::operand(&items.get_item(i)?));
    Ok(Sequence::List(items.collect::<PyResult<_>>()?))
}

/// Positions, which must be integers; a list without any does not say so (`astype_anyint`).
fn positions(object: &Object<'_>) -> PyResult<NdArray> {
    let array = coerce::to_array(object, None)?;
    if array.size() == 0 && array.dtype() == &DType::F64 && !is_array(object) {
        return Err(PyTypeError::new_err(
            "indices must be integral: the provided empty sequence was inferred as float. Wrap it \
             with 'np.array(indices, dtype=np.intp)'",
        ));
    }
    if !array.dtype().num().is_integer() && !array.dtype().num().is_bool() {
        return Err(PyTypeError::new_err("only int indices permitted"));
    }
    Ok(array)
}

/// A tuple of arrays with positions along one axis each. Core has put them next to each other, and
/// they are views of the array with all of them. Those without dimensions become scalars if `scalars`
/// is set.
fn columns<'py>(
    py: Python<'py>,
    arrays: Vec<NdArray>,
    scalars: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let Some(first) = arrays.first() else { return Ok(PyTuple::empty(py)) };
    if scalars && first.ndim() == 0 {
        let items = arrays.into_iter().map(|handle| scalar_or_array(array::new(py, handle)?));
        return PyTuple::new(py, items.collect::<PyResult<Vec<_>>>()?);
    }
    let shape: Dims = first.shape().iter().copied().chain([arrays.len()]).collect();
    let strides: Strides =
        first.strides().iter().copied().chain([size_of::<isize>() as isize]).collect();
    // SAFETY: the block that the core crate has written; see `nonzero` and `unravel_index` there.
    let mut all = unsafe { first.view_raw(first.data_ptr(), DType::INTP, shape, strides) };
    all.set_flag(ArrayFlags::OWNDATA, true);
    let base = array::new(py, all)?;
    let class = NDARRAY.get(py)?;
    let items = arrays.into_iter().map(|a| array::create(py, &class, a, None, Some(base.clone())));
    PyTuple::new(py, items.collect::<PyResult<Vec<_>>>()?)
}

/// `a.nonzero()`, also for `np.where(a)`
pub fn nonzero<'py>(py: Python<'py>, a: &NdArray) -> PyResult<Object<'py>> {
    Ok(columns(py, funcs::nonzero(a).or_raise()?, false)?.into_any())
}

/// `_core.multiarray.count_nonzero(a)`
pub fn count_nonzero<'py>(slf: &Object<'py>, args: &[Object<'py>]) -> PyResult<Object<'py>> {
    let args = Args::positional_only(slf.py(), args);
    parse_args!(args, "count_nonzero", a: "" => |o| coerce::to_array(o, None));
    let count = funcs::count_nonzero(&a).or_raise()?;
    scalars::from_array0d(&array::new(slf.py(), NdArray::from_elem(count as isize))?)
}

/// `np.where(condition, x, y)`
pub fn where_<'py>(slf: &Object<'py>, args: &[Object<'py>]) -> PyResult<Object<'py>> {
    let args = Args::positional_only(slf.py(), args);
    parse_args!(args, "where", condition: "" => any, x: "|x" ? any, y: "|y" ? any);
    let condition = coerce::to_array(condition, None)?;
    if x.is_some() != y.is_some() {
        return Err(PyValueError::new_err("either both or neither of x and y should be given"));
    }
    let opts = WhereOpts {
        x: x.map(coerce::operand).transpose()?,
        y: y.map(coerce::operand).transpose()?,
        ..Default::default()
    };
    let py = slf.py();
    match funcs::where_with(&condition, &opts).or_raise()? {
        // Without conversion to a scalar.
        Where::Array(a) => array::new(py, a),
        Where::Positions(arrays) => Ok(columns(py, arrays, false)?.into_any()),
    }
}

/// `np.lexsort(keys, axis=-1)`
pub fn lexsort<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "lexsort", keys: "keys" => any, axis: "|axis" => int; -1);
    let missing = || PyTypeError::new_err("need sequence of keys with len > 0 in lexsort");
    // SAFETY: a valid object.
    if unsafe { ffi::PySequence_Check(keys.as_ptr()) } == 0 {
        return Err(missing());
    }
    // SAFETY: just checked.
    let keys = unsafe { keys.cast_unchecked::<PySequence>() };
    let length = keys.len().unwrap_or(0);
    if length == 0 {
        return Err(missing());
    }
    let keys = (0..length)
        .map(|i| coerce::to_array(&keys.get_item(i)?, None))
        .collect::<PyResult<Vec<_>>>()?;
    let sorted = sorting::lexsort(&keys, axis as isize).or_raise()?;
    scalar_or_array(array::new(slf.py(), sorted)?)
}

/// `np.putmask(a, mask, values)`
pub fn putmask<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "putmask", a: "" => any, mask: "mask" => any, new: "values" => any);
    if !is_array(a) {
        // Not the message that NumPy sets first, but the one it ends with.
        return Err(PyTypeError::new_err("putmask: first argument must be an array"));
    }
    array::require_writeable(a, "putmask: output array")?;
    let target = this(a).handle();
    let mask = converted(mask, &DType::BOOL, Casting::Unsafe)?;
    if mask.size() != target.size() {
        return Err(PyValueError::new_err("putmask: mask and data must be the same size"));
    }
    let new = values(new, target.dtype(), Casting::Safe)?;
    funcs::putmask(&target, &mask, &new).or_raise()?;
    Ok(slf.py().None().into_bound(slf.py()))
}

/// `_place(arr, mask, vals)`
pub fn place<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    parse_tuple!(args, kwargs, c"O!OO:place", [c"input", c"mask", c"vals"],
        a: typed(&NDARRAY.get(py)?), mask: required(), new: required());
    let Some(a) = a else { return Err(PyTypeError::new_err("place() needs an array")) };
    let target = this(&a).handle();
    if !target.is_writeable() {
        return Err(PyValueError::new_err("WRITEBACKIFCOPY base is read-only"));
    }
    let mask = converted(&mask, &DType::BOOL, Casting::Unsafe)?;
    if mask.size() != target.size() {
        return Err(PyValueError::new_err("place: mask and data must be the same size"));
    }
    let new = values(&new, target.dtype(), Casting::Safe)?;
    funcs::place(&target, &mask, &new).or_raise()?;
    Ok(py.None().into_bound(py))
}

/// The items of `multi_index`, one for each of `n` axes (`int_sequence_to_arrays`).
fn one_for_each<'py>(object: &Object<'py>, n: usize) -> PyResult<Vec<Object<'py>>> {
    // SAFETY: a valid object.
    let is_sequence = unsafe { ffi::PySequence_Check(object.as_ptr()) } != 0;
    // An error of `len` is replaced.
    if !is_sequence || object.len().ok() != Some(n) {
        return Err(PyValueError::new_err(format!(
            "parameter multi_index must be a sequence of length {n}"
        )));
    }
    // SAFETY: just checked.
    let items = unsafe { object.cast_unchecked::<PySequence>() };
    (0..n).map(|i| items.get_item(i)).collect()
}

/// `np.ravel_multi_index(multi_index, dims, mode='raise', order='C')`
pub fn ravel_multi_index<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"OO&|OO&:ravel_multi_index",
        [c"multi_index", c"dims", c"mode", c"order"],
        index: required(), dims: with(converters::shape), mode: optional(),
        order: with(converters::order));
    let dims = dims.unwrap_or_default();
    if dims.len() + 1 > MAXARGS {
        return Err(PyValueError::new_err("too many dimensions passed to ravel_multi_index"));
    }
    let opts = RavelMultiIndexOpts {
        mode: converters::clip_modes(mode.as_ref(), dims.len())?,
        order: order.flatten().unwrap_or(Order::C),
        ..Default::default()
    };
    let positions = one_for_each(&index, dims.len()).and_then(|items| {
        let positions = items.iter().map(|item| positions(item).map(Operand::Array));
        Ok((Sequence::List(positions.collect::<PyResult<_>>()?), items))
    });
    let (positions, items) = positions.or_else(|error| {
        // What is wrong with the other arguments comes first.
        let nothing = Operand::Array(NdArray::zeros(0usize, DType::INTP).or_raise()?);
        let nothing = Sequence::List(vec![nothing; dims.len()]);
        funcs::ravel_multi_index_signed(nothing, &dims, &opts).or_raise().and(Err(error))
    })?;
    let flat = funcs::ravel_multi_index_signed(positions, &dims, &opts).or_raise()?;
    scalar_or_array(allocated(slf.py(), flat, items.iter())?)
}

/// `np.unravel_index(indices, shape, order='C')`
pub fn unravel_index<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"OO&|O&:unravel_index", [c"indices", c"shape", c"order"],
        indices: required(), dims: with(converters::shape), order: with(converters::order));
    let dims = dims.unwrap_or_default();
    let order = order.flatten().unwrap_or(Order::C);
    let indices = positions(&indices).or_else(|error| {
        // Lengths that are too large come first. There are none without axes.
        if !dims.is_empty() {
            let nothing = NdArray::zeros(0usize, DType::INTP).or_raise()?;
            funcs::unravel_index_signed(nothing, &dims, Order::C).or_raise()?;
        }
        Err(error)
    })?;
    let arrays = funcs::unravel_index_signed(&indices, &dims, order).or_raise()?;
    Ok(columns(slf.py(), arrays, true)?.into_any())
}

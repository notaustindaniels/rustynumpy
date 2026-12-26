//! Iterators of the C API that Python code cannot get at (`iterators.c`,
//! `nditer_api.c`).

use super::arguments::{unpack, unpack_optional};
use crate::array::coercion::common_dtype;
use crate::array::ctors::{Wanted, from_any};
use crate::prelude::*;
use crate::support::convert::{parsed_index, parsed_int, parsed_ssize};
use pyo3::exceptions::{PySystemError, PyTypeError, PyValueError};
use rustynumpy_core::index::{Center, FlatIter, Neighborhood, Padding};
use rustynumpy_core::nditer::{IterFlags, IterOperand, IterOptions, NdIter, OpFlags};

/// The dtype with which an array can hold all of these objects
/// (`PyArray_ObjectType`).
fn object_type(objects: &[&Obj<'_>]) -> PyResult<DType> {
    let dtype = common_dtype(objects)?;
    if dtype.num() == TypeNum::VString {
        return Err(PyTypeError::new_err(format!(
            "This function currently only supports native NumPy dtypes and old-style user \
             dtypes, but the dtype was {dtype}.\n(The function may need to be updated to support \
             arbitraryuser dtypes.)"
        )));
    }
    Ok(dtype)
}

/// `PyArray_FromObject`
fn from_object<'py>(
    obj: &Obj<'py>,
    dtype: &DType,
    min_dims: usize,
    max_dims: usize,
) -> PyResult<Arr<'py>> {
    let flags = ArrayFlags::BEHAVED | ArrayFlags::ENSUREARRAY;
    Ok(from_any(obj, &Wanted::from(dtype), min_dims, max_dims, flags.into())?.0)
}

/// Fails in the way of a C function that does not set an exception if an argument
/// is no sequence.
fn check_sequence(obj: &Obj<'_>, func: &str) -> PyResult<()> {
    // SAFETY: a live object.
    if unsafe { ffi::PySequence_Check(obj.as_ptr()) } != 0 {
        return Ok(());
    }
    Err(PySystemError::new_err(format!(
        "<built-in function {func}> returned NULL without setting an exception"
    )))
}

/// The first and the last coordinate for every axis, from a flat sequence.
fn bounds_arg(sequence: &Obj<'_>, ndim: usize) -> PyResult<Dims> {
    (0..2 * ndim)
        .map(|i| {
            let bound = sequence.get_item(i)?;
            parsed_index(&bound).map_err(|_| PyValueError::new_err("bound is invalid"))
        })
        .collect()
}

/// An iterator over the surroundings of what `center` is at.
///
/// # Safety
/// As for [`Neighborhood::new`].
unsafe fn surround<C: Center>(
    center: C,
    bounds: &[isize],
    mode: i32,
    constant: Option<&RawArray>,
) -> PyResult<Neighborhood<C>> {
    let padding = match (mode, constant) {
        (0, _) => Padding::Zero,
        (1, _) => Padding::One,
        (2, Some(constant)) => Padding::Constant(constant),
        (3, _) => Padding::Circular,
        (4, _) => Padding::Mirror,
        _ => return Err(PyValueError::new_err("Unsupported padding mode")),
    };
    let (bounds, _) = bounds.as_chunks();
    let bounds: SmallVec<[(isize, isize); 4]> =
        bounds.iter().map(|&[first, last]| (first, last)).collect();
    // SAFETY: forwarded.
    unsafe { Neighborhood::new(center, &bounds, padding) }.or_raise()
}

/// `test_neighborhood_iterator(x, bounds, fill, mode, start=0)`: a list of the
/// neighborhoods of all elements from `start` on.
///
/// For one-dimensional arrays with a `start` NumPy returns those of the first
/// elements instead, because the macro that moves the iterator there forgets to
/// tell where it went.
pub fn neighborhoods<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let func = "test_neighborhood_iterator";
    let ([x, bounds, fill, mode], [start]) = unpack_optional(args, func)?;
    let mode = parsed_int(mode)?;
    let start = start.map_or(Ok(0), parsed_ssize)?;
    check_sequence(bounds, func)?;
    let dtype = object_type(&[x, fill])?;
    let array = from_object(x, &dtype, 1, 10)?;
    let ndim = array.ndim();
    if bounds.len()? != 2 * ndim {
        return Err(PyValueError::new_err(
            "bounds sequence size not compatible with x input",
        ));
    }
    let center = center(x, &array)?;
    let bounds = bounds_arg(bounds, ndim)?;
    // Only one of the modes needs it.
    let fill = (mode == 2)
        .then(|| from_object(fill, &dtype, 0, 0))
        .transpose()?;
    if start >= center.size() {
        return Err(PyValueError::new_err(
            "start index not compatible with x input",
        ));
    }
    let fill = fill.as_ref().map(|fill| fill.raw());
    // SAFETY: the arrays live until the end of the function.
    let mut iter = unsafe { surround(center, &bounds, mode, fill.as_deref())? };
    iter.center_mut().seek(start).or_raise()?;
    if !matches!(
        dtype.num(),
        TypeNum::Object | TypeNum::Int | TypeNum::Double
    ) {
        return Err(PyValueError::new_err("Type not supported"));
    }
    let result = PyList::empty(py);
    while iter.center().index() < iter.center().size() {
        // SAFETY: as above.
        let copy = unsafe { iter.to_array() }.or_raise()?;
        result.append(PyArray::from_allocated(py, copy)?)?;
        iter.center_mut().advance();
    }
    Ok(result.into_any())
}

/// `test_neighborhood_iterator_oob(x, bounds1, mode1, bounds2, mode2)`: a list with
/// a neighborhood for each element of the neighborhood of the first element of `x`.
/// The outer ones have the second bounds.
pub fn nested_neighborhoods<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let func = "test_neighborhood_iterator_oob";
    let [x, bounds1, mode1, bounds2, mode2] = unpack(args, func)?;
    let (mode1, mode2) = (parsed_int(mode1)?, parsed_int(mode2)?);
    check_sequence(bounds1, func)?;
    check_sequence(bounds2, func)?;
    let dtype = object_type(&[x])?;
    let array = from_object(x, &dtype, 1, 10)?;
    let ndim = array.ndim();
    for (i, bounds) in [(1, bounds1), (2, bounds2)] {
        if bounds.len()? != 2 * ndim {
            return Err(PyValueError::new_err(format!(
                "bounds sequence {i} size not compatible with x input"
            )));
        }
    }
    let center = center(x, &array)?;
    // SAFETY: the array lives until the end of the function.
    let mut iter = unsafe {
        let inner = surround(center, &bounds_arg(bounds1, ndim)?, mode1, None)?;
        surround(inner, &bounds_arg(bounds2, ndim)?, mode2, None)?
    };
    if dtype.num() != TypeNum::Double {
        return Err(PyValueError::new_err("Type not supported"));
    }
    let result = PyList::empty(py);
    for _ in 0..iter.center().size() {
        // SAFETY: as above.
        let copy = unsafe { iter.to_array() }.or_raise()?;
        result.append(PyArray::from_allocated(py, copy)?)?;
        iter.center_mut().advance();
    }
    Ok(result.into_any())
}

/// An iterator over `array`, which was made from `x`. NumPy iterates over `x`
/// itself, and so only accepts arrays.
fn center(x: &Obj<'_>, array: &Arr<'_>) -> PyResult<FlatIter> {
    if !x.is_instance_of::<PyArray>() {
        return Err(PySystemError::new_err("bad argument to internal function"));
    }
    FlatIter::new(&array.raw()).or_raise()
}

/// `test_nditer_too_large(arrays, axis, mode)`: makes an iterator that may be too
/// large to be used, takes out an axis if it is not negative, and calls one of the
/// functions that notice whether the iterator is usable.
pub fn nditer_too_large<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [arrays, axis, mode] = unpack(args, "test_nditer_too_large")?;
    let (axis, mode) = (parsed_int(axis)?, parsed_int(mode)?);
    let Ok(arrays) = arrays.cast_exact::<PyTuple>() else {
        return Err(PyValueError::new_err("tuple required as first argument"));
    };
    // `NPY_MAXARGS` is 64.
    if arrays.len() > 64 {
        return Err(PyValueError::new_err("tuple must be smaller then maxargs"));
    }
    let operands = arrays
        .iter()
        .map(|array| match array.cast::<PyArray>() {
            Ok(array) if array.is_base_class() => Ok(IterOperand {
                array: Some(array.raw().detached()),
                flags: OpFlags::READONLY,
                dtype: None,
            }),
            _ => Err(PyValueError::new_err("require base class ndarray")),
        })
        .collect::<PyResult<Vec<_>>>()?;
    // SAFETY: the tuple keeps the arrays alive.
    let mut iter = unsafe {
        NdIter::new(
            &operands,
            IterFlags::MULTI_INDEX | IterFlags::RANGED,
            Order::Keep,
            Casting::No,
            IterOptions::default(),
        )
    }
    .or_raise()?;
    if let Ok(axis) = usize::try_from(axis) {
        iter.remove_axis(axis).or_raise()?;
    }
    // Modes 1 and 5 are those in which C code asks for the message instead of an
    // exception.
    match mode {
        0 | 1 => iter.check_iterable(),
        2 => iter.remove_multi_index(),
        3 => iter.goto_multi_index(&vec![0; iter.ndim()]),
        4 | 5 => iter.reset_to_iter_index_range(0, 1),
        _ => Ok(()),
    }
    .or_raise()?;
    Ok(py.None().into_bound(py))
}

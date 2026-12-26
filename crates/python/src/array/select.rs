//! Methods that pick, repeat, sort and search elements
//! (`_core/src/multiarray/item_selection.c`, their arguments in `methods.c`).

use pyo3::exceptions::PyValueError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rustynumpy_core::args::Casting;
use rustynumpy_core::array::{ArrayFlags, NdArray};
use rustynumpy_core::dtype::DType;
use rustynumpy_core::index::funcs::{
    ChooseOpts, ClipMode, CompressOpts, DiagonalOpts, PutOpts, Sequence, TakeOpts,
};
use rustynumpy_core::sorting::{
    PartitionOpts, SearchSide, SearchsortedOpts, SelectKind, SortKind, SortOpts,
};

use super::calculation::returned;
use super::shape::check_axis;
use super::{Array, create, is_array, new, require_writeable, scalar_or_array, this};
use crate::coerce::{converters, operand, to_array, to_vector};
use crate::index::functions::{contiguous, nonzero as nonzero_tuple, values};
use crate::runtime::args::{any, int, number, optional_boolean, required, with};
use crate::runtime::{Args, Object, OrRaise, imports};
use crate::{parse_args, parse_tuple};

/// A new array of the class of `slf`, or `out` if that was given.
fn like<'py>(slf: &Object<'py>, made: NdArray, out: Option<Object<'py>>) -> PyResult<Object<'py>> {
    match out {
        Some(out) => returned(out, true),
        None => returned(create(slf.py(), &slf.get_type(), made, Some(slf), None)?, false),
    }
}

/// `None` as the result of a method.
fn none<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    Ok(slf.py().None().into_bound(slf.py()))
}

// ---------------------------------------------------------------------------------------------
// picking elements

/// `take(indices, axis=None, out=None, mode='raise')`
pub(super) fn take<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "take",
        indices: "indices" => any,
        axis: "|axis" => converters::axis; None,
        out: "|out" => converters::output; None,
        mode: "|mode" => converters::clip_mode; ClipMode::Raise,
    );
    let opts = TakeOpts { out: out.as_ref().map(handle), mode, ..Default::default() };
    let (slf, axis) = check_axis(slf, axis)?;
    let indices = values(indices, &DType::INTP, Casting::SameKind)?;
    let taken = handle(&slf).take_with(&indices, axis, &opts).or_raise()?;
    like(&slf, taken, out)
}

fn handle(array: &Object<'_>) -> NdArray {
    this(array).handle()
}

/// `put(indices, values, mode='raise')`
pub(super) fn put<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"OO|O&:put", [c"indices", c"values", c"mode"],
        indices: required(), new: required(), mode: with(converters::clip_mode));
    super::require_writeable(slf, "put: output array")?;
    let own = handle(slf);
    let opts = PutOpts { mode: mode.unwrap_or(ClipMode::Raise), ..Default::default() };
    let indices = values(&indices, &DType::INTP, Casting::Safe)?;
    if own.size() == 0 && indices.size() > 0 {
        // The core crate tells what is wrong with the indices or `self`. That comes before `new`.
        own.put_with(&indices, NdArray::zeros(0usize, own.dtype()).or_raise()?, &opts)
            .or_raise()?;
    }
    let new = values(&new, own.dtype(), Casting::Unsafe)?;
    own.put_with(&indices, &new, &opts).or_raise()?;
    none(slf)
}

/// `repeat(repeats, axis=None)`
pub(super) fn repeat<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"O|O&:repeat", [c"repeats", c"axis"],
        repeats: required(), axis: with(converters::axis));
    let repeats = match super::extract(&repeats) {
        Some(repeats) if repeats.ndim() <= 1 => repeats,
        _ => contiguous(&repeats, Some(&DType::INTP), 0..=1)?,
    };
    let (slf, axis) = check_axis(slf, axis.flatten())?;
    let made = handle(&slf).repeat(&repeats, axis).or_raise()?;
    like(&slf, made, None)
}

/// The choices of `choose`: the items of anything with a length (`PyArray_ConvertToCommonType`).
fn all_choices(object: &Object<'_>) -> PyResult<Sequence> {
    // SAFETY: a valid object.
    let length = unsafe { ffi::PySequence_Size(object.as_ptr()) };
    if length < 0 {
        return Err(PyErr::fetch(object.py()));
    }
    if is_array(object) {
        return Ok(Sequence::Array(handle(object)));
    }
    let item = |i| {
        // SAFETY: a valid object; the function returns a new reference or an error.
        let item = unsafe {
            Object::from_owned_ptr_or_err(object.py(), ffi::PySequence_GetItem(object.as_ptr(), i))
        };
        operand(&item?)
    };
    Ok(Sequence::List((0..length).map(item).collect::<PyResult<_>>()?))
}

/// `choose(*choices, out=None, mode='raise')`
pub(super) fn choose<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let choices = if args.cast::<PyTuple>()?.len() <= 1 {
        parse_tuple!(args, c"O:choose", choices: required());
        choices
    } else {
        args.clone()
    };
    let nothing = PyTuple::empty(slf.py());
    parse_tuple!(&nothing, kwargs, c"|O&O&", [c"out", c"mode"],
        out: with(converters::output), mode: with(converters::clip_mode));
    let out = out.flatten();
    let opts = ChooseOpts {
        out: out.as_ref().map(handle),
        mode: mode.unwrap_or(ClipMode::Raise),
        ..Default::default()
    };
    let made = handle(slf).choose_with(all_choices(&choices)?, &opts).or_raise()?;
    like(slf, made, out)
}

/// `compress(condition, axis=None, out=None)`
pub(super) fn compress<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"O|O&O&:compress", [c"condition", c"axis", c"out"],
        condition: required(), axis: with(converters::axis), out: with(converters::output));
    let out = out.flatten();
    let opts = CompressOpts { out: out.as_ref().map(handle), ..Default::default() };
    let condition = values(&condition, &DType::BOOL, Casting::Safe)?;
    let slf_and_axis = |axis| match condition.ndim() {
        1 => check_axis(slf, axis),
        // The core crate reports the condition, before the axis.
        _ => Ok((slf.clone(), axis)),
    };
    let (slf, axis) = slf_and_axis(axis.flatten())?;
    let made = handle(&slf).compress_with(&condition, axis, &opts).or_raise()?;
    like(&slf, made, out)
}

/// `nonzero()`
pub(super) fn nonzero<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"",);
    nonzero_tuple(slf.py(), &handle(slf))
}

/// `diagonal(offset=0, axis1=0, axis2=1)`
pub(super) fn diagonal<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"|iii:diagonal", [c"offset", c"axis1", c"axis2"],
        offset: number(0i32), axis1: number(0i32), axis2: number(1i32));
    scalar_or_array(diagonal_of(slf, offset, axis1, axis2)?)
}

/// `PyArray_Diagonal`: a read-only view.
pub(super) fn diagonal_of<'py>(
    slf: &Object<'py>,
    offset: i32,
    axis1: i32,
    axis2: i32,
) -> PyResult<Object<'py>> {
    let opts = DiagonalOpts {
        offset: offset as isize,
        axis1: axis1 as isize,
        axis2: axis2 as isize,
        ..Default::default()
    };
    super::view_of(slf, handle(slf).diagonal_with(&opts).or_raise()?)
}

// ---------------------------------------------------------------------------------------------
// sorting

/// The options of `sort` and `argsort`.
fn sort_options(
    slf: &Object<'_>,
    kind: Option<SortKind>,
    order: Option<&Object<'_>>,
    stable: Option<bool>,
    descending: Option<bool>,
) -> PyResult<SortOpts> {
    if kind.is_some() && (stable.is_some() || descending.is_some()) {
        return Err(PyValueError::new_err(
            "`kind` and keyword parameters can't be provided at the same time. Use only one of \
             them.",
        ));
    }
    let order = field_order(slf, order)?;
    Ok(SortOpts { kind, order, stable, descending, ..Default::default() })
}

/// All fields of the array in the order `order=` asks for.
fn field_order(slf: &Object<'_>, order: Option<&Object<'_>>) -> PyResult<Option<Vec<String>>> {
    let py = slf.py();
    let Some(order) = order.filter(|o| !o.is_none()) else { return Ok(None) };
    let array: &Array = this(slf);
    if !array.borrow().dtype().has_fields() {
        return Err(PyValueError::new_err("Cannot specify order when the array has no fields."));
    }
    let dtype = array.dtype_object(py)?;
    Ok(Some(imports::NEWNAMES.get(py)?.call1((dtype, order))?.extract()?))
}

/// The handle to sort in place. The core crate reports read-only arrays, after errors in the
/// arguments that NumPy reports first.
fn handle_to_sort(slf: &Object<'_>, what: &str) -> PyResult<NdArray> {
    if this(slf).borrow().flags().contains(ArrayFlags::WRITEABLE) {
        require_writeable(slf, what)?;
    }
    Ok(this(slf).handle())
}

/// Indices into `slf`, as an array of its type.
fn indices<'py>(slf: &Object<'py>, result: NdArray) -> PyResult<Object<'py>> {
    scalar_or_array(create(slf.py(), &slf.get_type(), result, Some(slf), None)?)
}

/// `sort(axis=-1, kind=None, order=None, *, stable=None, descending=None)`
pub(super) fn sort<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "sort",
        axis: "|axis" => int; -1,
        kind: "|kind" => converters::sort_kind; None,
        order: "|order" ? any,
        stable: "$stable" => optional_boolean; None,
        descending: "$descending" => optional_boolean; None,
    );
    let opts = sort_options(slf, kind, order, stable, descending)?;
    handle_to_sort(slf, "sort array")?.sort_with(axis as isize, &opts).or_raise()?;
    Ok(slf.py().None().into_bound(slf.py()))
}

/// `argsort(axis=-1, kind=None, order=None, *, stable=None, descending=None)`
pub(super) fn argsort<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "argsort",
        axis: "|axis" => converters::axis; Some(-1),
        kind: "|kind" => converters::sort_kind; None,
        order: "|order" ? any,
        stable: "$stable" => optional_boolean; None,
        descending: "$descending" => optional_boolean; None,
    );
    let opts = sort_options(slf, kind, order, stable, descending)?;
    let (slf, axis) = check_axis(slf, axis)?;
    indices(&slf, handle(&slf).argsort_with(axis, &opts).or_raise()?)
}

/// `partition(kth, axis=-1, kind='introselect', order=None)`
pub(super) fn partition<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "partition",
        kth: "kth" => any,
        axis: "|axis" => int; -1,
        _kind: "|kind" => converters::select_kind; SelectKind::Introselect,
        order: "|order" ? any,
    );
    let opts = PartitionOpts { order: field_order(slf, order)?, ..Default::default() };
    let kth = to_vector(kth)?;
    let handle = handle_to_sort(slf, "partition array")?;
    handle.partition_with(kth, axis as isize, &opts).or_raise()?;
    Ok(slf.py().None().into_bound(slf.py()))
}

/// `argpartition(kth, axis=-1, kind='introselect', order=None)`
pub(super) fn argpartition<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "argpartition",
        kth: "kth" => any,
        axis: "|axis" => converters::axis; Some(-1),
        _kind: "|kind" => converters::select_kind; SelectKind::Introselect,
        order: "|order" ? any,
    );
    let opts = PartitionOpts { order: field_order(slf, order)?, ..Default::default() };
    let kth = to_vector(kth)?;
    let (slf, axis) = check_axis(slf, axis)?;
    indices(&slf, handle(&slf).argpartition_with(kth, axis, &opts).or_raise()?)
}

/// `searchsorted(v, side='left', sorter=None)`
pub(super) fn searchsorted<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "searchsorted",
        keys: "v" => any,
        side: "|side" => converters::search_side; SearchSide::Left,
        sorter: "|sorter" ? any,
    );
    let keys = to_array(keys, None)?;
    let sorter = sorter.filter(|s| !s.is_none()).map(|s| to_array(s, None)).transpose()?;
    let opts = SearchsortedOpts { side, sorter, ..Default::default() };
    let found = this(slf).handle().searchsorted_with(keys, &opts).or_raise()?;
    scalar_or_array(new(slf.py(), found)?)
}

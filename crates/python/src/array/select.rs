//! Methods that pick, repeat, sort and search elements
//! (`_core/src/multiarray/item_selection.c`, their arguments in `methods.c`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rustynumpy_core::array::{ArrayFlags, NdArray};
use rustynumpy_core::sorting::{PartitionOpts, SearchSide, SearchsortedOpts, SortKind, SortOpts};

use super::{Array, create, new, require_writeable, scalar_or_array, this};
use crate::coerce::converters::{self, ClipMode};
use crate::coerce::{to_array, to_vector};
use crate::runtime::args::{any, int, number, optional_boolean, required, with};
use crate::runtime::{Args, Object, OrRaise, imports};
use crate::{parse_args, parse_tuple};

/// The error for functions of the core crate that are not there yet.
fn not_ported<T>(function: &str) -> PyResult<T> {
    Err(pyo3::exceptions::PyNotImplementedError::new_err(format!("{function} is not ported yet")))
}

// ---------------------------------------------------------------------------------------------
// picking elements

/// `take(indices, axis=None, out=None, mode='raise')`
pub(super) fn take<'py>(_slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "take",
        _indices: "indices" => any,
        _axis: "|axis" => converters::axis; None,
        _out: "|out" => converters::output; None,
        _mode: "|mode" => converters::clip_mode; ClipMode::Raise,
    );
    not_ported("take")
}

/// `put(indices, values, mode='raise')`
pub(super) fn put<'py>(
    _slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"OO|O&:put", [c"indices", c"values", c"mode"],
        _indices: required(), _values: required(), _mode: with(converters::clip_mode));
    not_ported("put")
}

/// `repeat(repeats, axis=None)`
pub(super) fn repeat<'py>(
    _slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"O|O&:repeat", [c"repeats", c"axis"],
        _repeats: required(), _axis: with(converters::axis));
    not_ported("repeat")
}

/// `choose(*choices, out=None, mode='raise')`
pub(super) fn choose<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    if args.cast::<PyTuple>()?.len() <= 1 {
        parse_tuple!(args, c"O:choose", _choices: required());
    }
    let nothing = PyTuple::empty(slf.py());
    parse_tuple!(&nothing, kwargs, c"|O&O&", [c"out", c"mode"],
        _out: with(converters::output), _mode: with(converters::clip_mode));
    not_ported("choose")
}

/// `compress(condition, axis=None, out=None)`
pub(super) fn compress<'py>(
    _slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"O|O&O&:compress", [c"condition", c"axis", c"out"],
        _condition: required(), _axis: with(converters::axis), _out: with(converters::output));
    not_ported("compress")
}

/// `nonzero()`
pub(super) fn nonzero<'py>(_slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"",);
    not_ported("nonzero")
}

/// `diagonal(offset=0, axis1=0, axis2=1)`
pub(super) fn diagonal<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"|iii:diagonal", [c"offset", c"axis1", c"axis2"],
        offset: number(0i32), axis1: number(0i32), axis2: number(1i32));
    super::scalar_or_array(diagonal_of(slf, offset, axis1, axis2)?)
}

/// `PyArray_Diagonal`: a read-only view.
pub(super) fn diagonal_of<'py>(
    _slf: &Object<'py>,
    _offset: i32,
    _axis1: i32,
    _axis2: i32,
) -> PyResult<Object<'py>> {
    not_ported("diagonal")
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
    indices(slf, this(slf).handle().argsort_with(axis, &opts).or_raise()?)
}

/// `partition(kth, axis=-1, kind='introselect', order=None)`
pub(super) fn partition<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "partition",
        kth: "kth" => any,
        axis: "|axis" => int; -1,
        _kind: "|kind" => converters::select_kind; (),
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
        _kind: "|kind" => converters::select_kind; (),
        order: "|order" ? any,
    );
    let opts = PartitionOpts { order: field_order(slf, order)?, ..Default::default() };
    let kth = to_vector(kth)?;
    indices(slf, this(slf).handle().argpartition_with(kth, axis, &opts).or_raise()?)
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

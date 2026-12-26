//! Methods that pick, repeat, sort and search elements
//! (`_core/src/multiarray/item_selection.c`, their arguments in `methods.c`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rustynumpy_math::sorting::{Side, SortKind};

use super::{Array, this};
use crate::coerce::converters::{self, ClipMode};
use crate::runtime::args::{any, int, number, optional_boolean, required, with};
use crate::runtime::{Args, Object, OrRaise, imports, types};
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

/// The order of `kind=`, or the one the keywords ask for.
fn sorting(
    kind: Option<SortKind>,
    stable: Option<bool>,
    descending: Option<bool>,
) -> PyResult<(SortKind, bool)> {
    match kind {
        Some(kind) if stable.is_none() && descending.is_none() => Ok((kind, false)),
        Some(_) => Err(PyValueError::new_err(
            "`kind` and keyword parameters can't be provided at the same time. Use only one of \
             them.",
        )),
        None => {
            let kind = if stable == Some(true) { SortKind::Stable } else { SortKind::Quick };
            Ok((kind, descending == Some(true)))
        }
    }
}

/// Run `f` on the array with its fields in the order `order=` asks for. NumPy changes the dtype of
/// the array for that time; here `f` gets another handle to the same elements.
fn with_order<'py, T>(
    slf: &Object<'py>,
    order: Option<&Object<'py>>,
    f: impl FnOnce(rustynumpy_core::array::NdArray) -> PyResult<T>,
) -> PyResult<T> {
    let py = slf.py();
    let handle = this(slf).handle();
    let Some(order) = order.filter(|o| !o.is_none()) else {
        return f(handle);
    };
    if !handle.dtype().has_fields() {
        return Err(PyValueError::new_err("Cannot specify order when the array has no fields."));
    }
    let dtype = match types::data::<Array>(slf) {
        Some(array) => array.dtype_object(py)?,
        None => return f(handle),
    };
    let names: Vec<String> = imports::NEWNAMES.get(py)?.call1((dtype, order))?.extract()?;
    let sorted = handle.dtype().select_fields(&names).or_raise()?;
    f(handle.with_dtype(sorted))
}

/// `sort(axis=-1, kind=None, order=None, *, stable=None, descending=None)`
pub(super) fn sort<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "sort",
        _axis: "|axis" => int; -1,
        kind: "|kind" => converters::sort_kind; None,
        order: "|order" ? any,
        stable: "$stable" => optional_boolean; None,
        descending: "$descending" => optional_boolean; None,
    );
    let (_kind, _descending) = sorting(kind, stable, descending)?;
    with_order(slf, order, |_| not_ported("sort"))
}

/// `argsort(axis=-1, kind=None, order=None, *, stable=None, descending=None)`
pub(super) fn argsort<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "argsort",
        _axis: "|axis" => converters::axis; Some(-1),
        kind: "|kind" => converters::sort_kind; None,
        order: "|order" ? any,
        stable: "$stable" => optional_boolean; None,
        descending: "$descending" => optional_boolean; None,
    );
    let (_kind, _descending) = sorting(kind, stable, descending)?;
    with_order(slf, order, |_| not_ported("argsort"))
}

/// `partition(kth, axis=-1, kind='introselect', order=None)`
pub(super) fn partition<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "partition",
        _kth: "kth" => any,
        _axis: "|axis" => int; -1,
        _kind: "|kind" => converters::select_kind; (),
        order: "|order" ? any,
    );
    with_order(slf, order, |_| not_ported("partition"))
}

/// `argpartition(kth, axis=-1, kind='introselect', order=None)`
pub(super) fn argpartition<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "argpartition",
        _kth: "kth" => any,
        _axis: "|axis" => converters::axis; Some(-1),
        _kind: "|kind" => converters::select_kind; (),
        order: "|order" ? any,
    );
    with_order(slf, order, |_| not_ported("argpartition"))
}

/// `searchsorted(v, side='left', sorter=None)`
pub(super) fn searchsorted<'py>(_slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "searchsorted",
        _keys: "v" => any,
        _side: "|side" => converters::search_side; Side::Left,
        _sorter: "|sorter" ? any,
    );
    not_ported("searchsorted")
}

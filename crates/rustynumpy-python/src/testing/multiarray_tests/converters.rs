//! The parser of arguments and the converters for them (`npy_argparse.c`,
//! `conversion_utils.c`).

use super::arguments::{single, unpack};
use crate::casting::is_python_number;
use crate::prelude::*;
use crate::support::convert::{
    byteorder_arg, casting_arg, check_selectkind, clipmode_arg, dimension, int_sequence, order_arg,
    python_int_arg, searchside_arg, sequence_items, shape_arg, sortkind_arg,
};
use rustynumpy_core::dtype::ByteOrderChange;
use rustynumpy_core::flags::{ClipMode, SearchSide, SortFlags};

pub fn argparse_example<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let spec = ["", "arg2", "|arg3", "$arg3"];
    args.parse_with("func", spec, |[number, ..]| {
        number.map(python_int_arg).transpose()
    })?;
    Ok(py.None().into_bound(py))
}

pub fn threaded_argparse_example<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.parse_with("thread_func", ["$arg1", "$arg2"], |[number, _]| {
        number.map(python_int_arg).transpose()
    })?;
    Ok(py.None().into_bound(py))
}

/// `PyArray_IsPythonScalar`
pub fn is_python_scalar<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [obj] = unpack(args, "IsPythonScalar")?;
    let result = is_python_number(obj)
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyString>();
    Ok(PyBool::new(py, result).to_owned().into_any())
}

fn name<'py>(py: Python<'py>, name: &str) -> PyResult<Obj<'py>> {
    Ok(PyString::new(py, name).into_any())
}

pub fn byteorder<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [obj] = unpack(args, "run_byteorder_converter")?;
    name(
        py,
        match byteorder_arg(obj)? {
            ByteOrderChange::Big => "NPY_BIG",
            ByteOrderChange::Little => "NPY_LITTLE",
            ByteOrderChange::Native => "NPY_NATIVE",
            ByteOrderChange::Swap => "NPY_SWAP",
            ByteOrderChange::Ignore => "NPY_IGNORE",
        },
    )
}

pub fn sortkind<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [obj] = unpack(args, "run_sortkind_converter")?;
    name(
        py,
        match sortkind_arg(Some(obj))?.unwrap_or_default() {
            SortFlags::HEAP => "NPY_HEAPSORT",
            SortFlags::STABLE => "NPY_STABLESORT",
            _ => "NPY_QUICKSORT",
        },
    )
}

pub fn selectkind<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [obj] = unpack(args, "run_selectkind_converter")?;
    check_selectkind(Some(obj))?;
    name(py, "NPY_INTROSELECT")
}

pub fn searchside<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [obj] = unpack(args, "run_searchside_converter")?;
    name(
        py,
        match searchside_arg(Some(obj), SearchSide::Left)? {
            SearchSide::Left => "NPY_SEARCHLEFT",
            SearchSide::Right => "NPY_SEARCHRIGHT",
        },
    )
}

pub fn order<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [obj] = unpack(args, "run_order_converter")?;
    name(
        py,
        match order_arg(Some(obj), Order::C)? {
            Order::Any => "NPY_ANYORDER",
            Order::C => "NPY_CORDER",
            Order::F => "NPY_FORTRANORDER",
            Order::Keep => "NPY_KEEPORDER",
        },
    )
}

pub fn clipmode<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [obj] = unpack(args, "run_clipmode_converter")?;
    name(
        py,
        match clipmode_arg(Some(obj))? {
            ClipMode::Clip => "NPY_CLIP",
            ClipMode::Wrap => "NPY_WRAP",
            ClipMode::Raise => "NPY_RAISE",
        },
    )
}

pub fn casting<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [obj] = unpack(args, "run_casting_converter")?;
    name(
        py,
        match casting_arg(Some(obj), Casting::No)? {
            Casting::No => "NPY_NO_CASTING",
            Casting::Equiv => "NPY_EQUIV_CASTING",
            Casting::Safe => "NPY_SAFE_CASTING",
            Casting::SameKind => "NPY_SAME_KIND_CASTING",
            Casting::Unsafe => "NPY_UNSAFE_CASTING",
            Casting::SameValue => "NPY_SAME_VALUE_CASTING",
        },
    )
}

pub fn intp<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [obj] = unpack(args, "run_intp_converter")?;
    Ok(PyTuple::new(py, shape_arg(obj)?)?.into_any())
}

pub fn scalar_intp<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let obj = single(args, "run_scalar_intp_converter")?;
    Ok(PyTuple::new(py, shape_arg(obj)?)?.into_any())
}

/// `PyArray_IntpFromSequence`, which ignores the items that there is no room for,
/// and here there is only room for one.
pub fn scalar_intp_from_sequence<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let obj = single(args, "run_scalar_intp_from_sequence")?;
    let numbers = match sequence_items(obj) {
        Some(items) => {
            let first = items.iter().take(1).map(|item| dimension(&item));
            first.collect::<PyResult<Dims>>()?
        }
        None => int_sequence(obj)?,
    };
    Ok(PyTuple::new(py, numbers)?.into_any())
}

/// `npy_import_entry_point`: something from a module, written as
/// `module:name.attribute`. The module is this package if there is none.
pub fn import_entry_point<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let obj = single(args, "npy_import_entry_point")?;
    // SAFETY: returns a new reference or fails, also for other objects.
    let ascii = unsafe {
        Bound::from_owned_ptr_or_err(py, ffi::PyUnicode_AsASCIIString(obj.as_ptr()))?
            .cast_into::<PyBytes>()?
    };
    let text = String::from_utf8_lossy(ascii.as_bytes());
    let (module, names) = text.split_once(':').unwrap_or((package!(), &text));
    names
        .split('.')
        .try_fold(py.import(module)?.into_any(), |obj, name| obj.getattr(name))
}

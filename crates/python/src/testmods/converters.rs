//! `run_*_converter`: what converters of arguments make of an object
//! (`_core/src/multiarray/_multiarray_tests.c.src`).

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyComplex, PyFloat, PyInt, PyString, PyTuple};
use rustynumpy_core::args::{Casting, Order};
use rustynumpy_core::index::funcs::ClipMode;
use rustynumpy_core::sorting::{SearchSide, SortKind};

use crate::coerce::converters;
use crate::parse_tuple;
use crate::runtime::args::{required, with};
use crate::runtime::{Method, Object, imports};

/// The name of the constant for what `convert` makes of the only argument.
fn run<'py, T>(
    args: &Object<'py>,
    convert: impl FnMut(&Object<'py>) -> PyResult<T>,
    name: impl Fn(T) -> &'static str,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"O&", value: with(convert));
    let Some(value) = value else { unreachable!("a required argument") };
    Ok(PyString::new(args.py(), name(value)).into_any())
}

pub const BYTEORDER: Method = Method::varargs(c"run_byteorder_converter", |_, args| {
    run(args, converters::byteorder, |order| match order {
        '>' => "NPY_BIG",
        '<' => "NPY_LITTLE",
        '=' => "NPY_NATIVE",
        '|' => "NPY_IGNORE",
        _ => "NPY_SWAP",
    })
});

/// For `None` the C function shows a variable that was never set. Here it is the default of `sort`.
pub const SORT_KIND: Method = Method::varargs(c"run_sortkind_converter", |_, args| {
    run(args, converters::sort_kind, |kind| match kind {
        None | Some(SortKind::Quicksort) => "NPY_QUICKSORT",
        Some(SortKind::Heapsort) => "NPY_HEAPSORT",
        Some(_) => "NPY_STABLESORT",
    })
});

pub const SELECT_KIND: Method = Method::varargs(c"run_selectkind_converter", |_, args| {
    run(args, converters::select_kind, |_| "NPY_INTROSELECT")
});

pub const SEARCH_SIDE: Method = Method::varargs(c"run_searchside_converter", |_, args| {
    run(args, converters::search_side, |side| match side {
        SearchSide::Left => "NPY_SEARCHLEFT",
        _ => "NPY_SEARCHRIGHT",
    })
});

/// `None` as for [`SORT_KIND`].
pub const ORDER: Method = Method::varargs(c"run_order_converter", |_, args| {
    run(args, converters::order, |order| match order {
        None | Some(Order::C) => "NPY_CORDER",
        Some(Order::F) => "NPY_FORTRANORDER",
        Some(Order::A) => "NPY_ANYORDER",
        Some(Order::K) => "NPY_KEEPORDER",
    })
});

pub const CLIP_MODE: Method = Method::varargs(c"run_clipmode_converter", |_, args| {
    run(args, converters::clip_mode, |mode| match mode {
        ClipMode::Clip => "NPY_CLIP",
        ClipMode::Wrap => "NPY_WRAP",
        _ => "NPY_RAISE",
    })
});

pub const CASTING: Method = Method::varargs(c"run_casting_converter", |_, args| {
    run(args, converters::casting, |casting| match casting {
        Casting::No => "NPY_NO_CASTING",
        Casting::Equiv => "NPY_EQUIV_CASTING",
        Casting::Safe => "NPY_SAFE_CASTING",
        Casting::SameKind => "NPY_SAME_KIND_CASTING",
        Casting::Unsafe => "NPY_UNSAFE_CASTING",
        Casting::SameValue => "NPY_SAME_VALUE_CASTING",
        _ => unreachable!("NumPy has no other casting"),
    })
});

fn tuple<'py>(py: Python<'py>, numbers: &[isize]) -> PyResult<Object<'py>> {
    Ok(PyTuple::new(py, numbers)?.into_any())
}

pub const INTP: Method = Method::varargs(c"run_intp_converter", |slf, args| {
    parse_tuple!(args, c"O&", dims: with(converters::shape));
    match dims {
        Some(dims) => tuple(slf.py(), &dims),
        None => unreachable!("a required argument"),
    }
});

pub const SCALAR_INTP: Method = Method::one_arg(c"run_scalar_intp_converter", |slf, object| {
    tuple(slf.py(), &converters::shape(object)?)
});

/// Reads at most one number, and none from an empty sequence, for which the C function shows a
/// variable that was never set.
pub const SCALAR_INTP_FROM_SEQUENCE: Method =
    Method::one_arg(c"run_scalar_intp_from_sequence", |slf, object| {
        let first = converters::leading_ints(object, 1)?.first().copied();
        tuple(slf.py(), &[first.unwrap_or(0)])
    });

/// `IsPythonScalar(object)`: a number, `bytes` or `str` (`PyArray_IsPythonScalar`)
pub const IS_PYTHON_SCALAR: Method = Method::varargs(c"IsPythonScalar", |slf, args| {
    parse_tuple!(args, c"O", object: required());
    let is = object.is_instance_of::<PyInt>()
        || object.is_instance_of::<PyFloat>()
        || object.is_instance_of::<PyComplex>()
        || object.is_instance_of::<PyBytes>()
        || object.is_instance_of::<PyString>();
    Ok(PyBool::new(slf.py(), is).to_owned().into_any())
});

/// `npy_import_entry_point("module:name")`
pub const IMPORT_ENTRY_POINT: Method = Method::one_arg(c"npy_import_entry_point", |_, name| {
    let py = name.py();
    // SAFETY: the function checks the type and returns bytes.
    let name = unsafe {
        Bound::from_owned_ptr_or_err(py, pyo3::ffi::PyUnicode_AsASCIIString(name.as_ptr()))?
            .cast_into::<PyBytes>()?
    };
    imports::entry_point(py, &String::from_utf8_lossy(name.as_bytes()))
});

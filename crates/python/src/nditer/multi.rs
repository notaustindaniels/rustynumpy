//! `numpy.broadcast` (`PyArrayMultiIter_Type` in `_core/src/multiarray/iterators.c`).

use std::ffi::{CStr, c_int};
use std::mem::offset_of;

use pyo3::exceptions::PyValueError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rustynumpy_core::args::MAXARGS;
use rustynumpy_core::iter::{Broadcast, BroadcastArgs};

use super::flat;
use crate::array::this;
use crate::runtime::types::Instance;
use crate::runtime::{
    Member, Method, Object, OrRaise, Payload, Property, Slot, StaticType, TypeBuilder, slot, types,
};
use crate::{coerce, parse_tuple};

/// Iterators over several arrays that move together.
struct Multi {
    all: Broadcast,
    /// The iterators as instances of `flatiter`.
    iters: Vec<Py<PyAny>>,
    numiter: c_int,
    ndim: c_int,
}

// SAFETY: the type is made with `instances_of`.
unsafe impl Payload for Multi {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &BROADCAST;
}

/// `numpy.broadcast`
pub static BROADCAST: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy.broadcast")
        .instances_of::<Multi>()
        .slots(SLOTS)
        .methods(METHODS)
        .members(MEMBERS)
        .properties(PROPERTIES)
        .build(py)
});

static SLOTS: &[Slot] = &[
    slot::tp_new(|_, args, kwargs| {
        if kwargs.is_some_and(|kwargs| kwargs.len().is_ok_and(|n| n > 0)) {
            return Err(PyValueError::new_err("keyword arguments not accepted."));
        }
        new(args.py(), args.cast::<PyTuple>()?.as_slice())
    }),
    slot::tp_iter_self(),
    slot::tp_iternext(next),
];

static METHODS: &[Method] = &[Method::varargs(c"reset", |slf, args| {
    parse_tuple!(args, c"",);
    get(slf).all.reset();
    Ok(slf.py().None().into_bound(slf.py()))
})];

fn number<'py>(slf: &Object<'py>, value: isize) -> PyResult<Object<'py>> {
    Ok(value.into_pyobject(slf.py())?.into_any())
}

/// # Safety
/// `offset` must be that of a `c_int` of [`Multi`].
const unsafe fn number_at(name: &'static CStr, offset: usize) -> Member {
    // SAFETY: passed on.
    unsafe { Member::read_only(name, ffi::Py_T_INT, Instance::<Multi>::DATA + offset) }
}

// SAFETY: offsets of numbers.
static MEMBERS: &[Member] = unsafe {
    &[
        number_at(c"numiter", offset_of!(Multi, numiter)),
        number_at(c"nd", offset_of!(Multi, ndim)),
        number_at(c"ndim", offset_of!(Multi, ndim)),
    ]
};

static PROPERTIES: &[Property] = &[
    Property::read_only(c"size", |slf| number(slf, get(slf).all.size() as isize)),
    Property::read_only(c"index", |slf| number(slf, get(slf).all.index())),
    Property::read_only(c"shape", |slf| {
        Ok(PyTuple::new(slf.py(), get(slf).all.shape())?.into_any())
    }),
    Property::read_only(c"iters", |slf| Ok(PyTuple::new(slf.py(), &get(slf).iters)?.into_any())),
];

fn get<'a>(slf: &'a Object<'_>) -> &'a Multi {
    // SAFETY: the slots and methods are only called for instances.
    unsafe { types::data_unchecked(slf) }
}

/// `multiiter_new_impl`
fn new<'py>(py: Python<'py>, objects: &[Object<'py>]) -> PyResult<Object<'py>> {
    if objects.len() > MAXARGS {
        return Err(PyValueError::new_err(format!(
            "Need at least 0 and at most {MAXARGS} array objects."
        )));
    }
    let mut arrays: Vec<Object<'py>> = Vec::with_capacity(objects.len());
    let mut args = BroadcastArgs::new();
    for object in objects {
        args = match types::data::<Multi>(object) {
            Some(other) => {
                arrays.extend(other.iters.iter().map(|i| flat::array_of(i.bind(py)).clone()));
                args.broadcast(&other.all)
            }
            None => {
                let array = coerce::from_any(object, None)?;
                let handle = this(&array).handle();
                arrays.push(array);
                args.array(handle)
            }
        }
        .or_raise()?;
    }
    let all = Broadcast::from_args(args).or_raise()?;
    let iters = arrays.iter().zip(all.iters());
    let iters = iters
        .map(|(array, iter)| Ok(flat::flatiter_with(array, iter.clone_handle())?.unbind()))
        .collect::<PyResult<Vec<_>>>()?;
    let (numiter, ndim) = (iters.len() as c_int, all.ndim() as c_int);
    types::new_instance(py, None, Multi { all, iters, numiter, ndim })
}

fn next<'py>(slf: &Object<'py>) -> PyResult<Option<Object<'py>>> {
    let (py, multi) = (slf.py(), get(slf));
    let Some(items) = multi.all.next_ptrs() else { return Ok(None) };
    let items = multi.all.iters().iter().zip(&multi.iters).zip(items.or_raise()?);
    let items = items
        // SAFETY: the address of an element of this iterator.
        .map(|((iter, own), at)| unsafe { flat::scalar(iter, flat::array_of(own.bind(py)), at) })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(Some(PyTuple::new(py, items)?.into_any()))
}

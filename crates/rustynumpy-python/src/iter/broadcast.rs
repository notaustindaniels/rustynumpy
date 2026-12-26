//! `np.broadcast` (`iterators.c`).

use super::flatiter;
use crate::array::ctors::{Requirements, Wanted, from_any};
use crate::prelude::*;
use crate::support::{Instance, StaticType, slots};
use pyo3::exceptions::PyValueError;
use rustynumpy_core::dims::check_flat_ndim;
use std::cell::Cell;

/// The largest number of arrays that can be broadcast (`NPY_MAXARGS`).
const MAXARGS: usize = 64;

pub static TYPE: StaticType = StaticType::new();

struct State {
    arrays: Vec<Py<PyArray>>,
    /// A `flatiter` for each of them, all at the same position.
    iters: Vec<Py<PyAny>>,
    shape: Dims,
    size: isize,
    index: Cell<isize>,
}

fn state<'a>(slf: &'a Obj<'_>) -> &'a State {
    // SAFETY: the functions here are only called for instances of the type.
    unsafe { Instance::<State>::value(slf) }
}

pub fn type_object(py: Python<'_>) -> PyResult<Bound<'_, PyType>> {
    Ok(TYPE.bind(py))
}

fn too_many() -> PyErr {
    PyValueError::new_err(format!(
        "Need at least 0 and at most {MAXARGS} array objects."
    ))
}

/// Adds one of the objects to broadcast as an array, or all arrays of a `np.broadcast`. Errors in
/// the first object come before those in the others.
pub fn add_operand<'py>(arrays: &mut Vec<Arr<'py>>, obj: &Obj<'py>) -> PyResult<()> {
    let py = obj.py();
    if TYPE.is_type_of(obj) {
        let more = &state(obj).arrays;
        if arrays.len() + more.len() > MAXARGS {
            return Err(too_many());
        }
        arrays.extend(more.iter().map(|array| array.bind(py).clone()));
        return Ok(());
    }
    if arrays.len() == MAXARGS {
        return Err(too_many());
    }
    let (array, _) = from_any(obj, &Wanted::ANYTHING, 0, 0, Requirements::NONE)?;
    check_flat_ndim(array.ndim()).or_raise()?;
    arrays.push(array);
    Ok(())
}

/// `np.broadcast(*args)` (`arraymultiter_new`)
fn new<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = cls.py();
    if args.has_keywords() {
        return Err(PyValueError::new_err("keyword arguments not accepted."));
    }
    if args.positional.len() > MAXARGS {
        return Err(too_many());
    }
    let mut arrays: Vec<Arr<'py>> = Vec::with_capacity(args.positional.len());
    for obj in args.positional {
        add_operand(&mut arrays, obj)?;
    }
    let raws: Vec<RawArray> = arrays.iter().map(|array| array.raw().detached()).collect();
    let shape = rustynumpy_core::index::broadcast(&raws.iter().collect::<Vec<_>>()).or_raise()?;
    let iters = arrays
        .iter()
        .map(|array| flatiter::broadcast(array, &shape).map(Bound::unbind));
    let state = State {
        iters: iters.collect::<PyResult<_>>()?,
        arrays: arrays.into_iter().map(Bound::unbind).collect(),
        size: shape.iter().product(),
        shape,
        index: Cell::new(0),
    };
    // SAFETY: the type is made for this value.
    unsafe { Instance::create(&TYPE.bind(py), state) }
}

fn next<'py>(slf: &Obj<'py>) -> PyResult<Option<Obj<'py>>> {
    let state = state(slf);
    if state.index.get() >= state.size {
        return Ok(None);
    }
    let py = slf.py();
    let mut items: SmallVec<[Obj<'py>; 4]> = SmallVec::with_capacity(state.iters.len());
    for iter in &state.iters {
        // The iterators are visible to users, who may have used one up. NumPy reads what is
        // behind the array then.
        let Some(item) = flatiter::next(iter.bind(py))? else {
            return Ok(None);
        };
        items.push(item);
    }
    state.index.set(state.index.get() + 1);
    Ok(Some(PyTuple::new(py, items)?.into_any()))
}

fn reset<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.exactly::<0>("")?;
    let state = state(slf);
    state.index.set(0);
    for iter in &state.iters {
        flatiter::reset(iter.bind(slf.py()));
    }
    Ok(slf.py().None().into_bound(slf.py()))
}

fn int<'py>(slf: &Obj<'py>, value: isize) -> PyResult<Obj<'py>> {
    Ok(value.into_pyobject(slf.py())?.into_any())
}

fn numiter<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    int(slf, state(slf).iters.len() as isize)
}

fn ndim<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    int(slf, state(slf).shape.len() as isize)
}

fn size<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    int(slf, state(slf).size)
}

fn index<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    int(slf, state(slf).index.get())
}

fn shape<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(PyTuple::new(slf.py(), &state(slf).shape[..])?.into_any())
}

fn iters<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(PyTuple::new(slf.py(), &state(slf).iters)?.into_any())
}

pub fn init(py: Python<'_>) -> PyResult<()> {
    // SAFETY: runs once; the slots match the layout.
    unsafe {
        TYPE.ready(
            py,
            qualified!(".broadcast"),
            size_of::<Instance<State>>(),
            |t| {
                t.tp_dealloc = Some(slot!(dealloc Instance::<State>::dealloc));
                t.tp_new = Some(slot!(new new));
                t.tp_iter = Some(ffi::PyObject_SelfIter);
                t.tp_iternext = Some(slot!(next PyAny, next));
                t.tp_methods = methods!(PyAny {} positional { "reset" => reset });
                t.tp_getset = getset!(PyAny {
                    "numiter" => numiter, set slots::readonly;
                    "nd" => ndim, set slots::readonly;
                    "ndim" => ndim, set slots::readonly;
                    "size" => size;
                    "index" => index;
                    "shape" => shape;
                    "iters" => iters;
                });
            },
        )
    }
}

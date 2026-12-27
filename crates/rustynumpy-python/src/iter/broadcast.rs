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

/// PyArrayMultiIterObject. Each pointer owns a flat iterator which in turn
/// pins its array. C clients can advance or reset the whole group in place.
#[repr(C)]
struct State {
    numiter: i32,
    size: isize,
    index: Cell<isize>,
    nd: i32,
    dimensions: [isize; flatiter::MAX_DIMS],
    iters: [Option<Py<PyAny>>; MAXARGS],
}

impl State {
    fn iterators(&self) -> impl ExactSizeIterator<Item = &Py<PyAny>> {
        self.iters[..self.numiter as usize]
            .iter()
            .map(|it| it.as_ref().expect("initialized iterator"))
    }
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<Instance<State>>() == 816);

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
        let more = state(obj).iterators();
        if arrays.len() + more.len() > MAXARGS {
            return Err(too_many());
        }
        arrays.extend(more.map(|it| flatiter::array_of(it.bind(py)).clone()));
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
    from_objects(py, args.positional)
}

pub(crate) fn count(n: i32, extra: i32) -> PyResult<usize> {
    if n < 0 || extra < 0 || n.saturating_add(extra) > MAXARGS as i32 {
        return Err(too_many());
    }
    Ok((n + extra) as usize)
}

pub(crate) fn from_objects<'py>(py: Python<'py>, args: &[Obj<'py>]) -> PyResult<Obj<'py>> {
    if args.len() > MAXARGS {
        return Err(too_many());
    }
    let mut arrays: Vec<Arr<'py>> = Vec::with_capacity(args.len());
    for obj in args {
        add_operand(&mut arrays, obj)?;
    }
    let raws: Vec<RawArray> = arrays.iter().map(|array| array.raw().detached()).collect();
    let shape = rustynumpy_core::index::broadcast(&raws.iter().collect::<Vec<_>>()).or_raise()?;
    let mut state = State {
        numiter: arrays.len() as i32,
        size: shape.iter().product(),
        index: Cell::new(0),
        nd: shape.len() as i32,
        dimensions: [0; flatiter::MAX_DIMS],
        iters: [const { None }; MAXARGS],
    };
    state.dimensions[..shape.len()].copy_from_slice(&shape);
    for (slot, array) in state.iters.iter_mut().zip(arrays) {
        *slot = Some(flatiter::broadcast(&array, &shape)?.unbind());
    }
    // SAFETY: the type is made for this value.
    unsafe { Instance::create(&TYPE.bind(py), state) }
}

/// Recompute the common shape in place. C clients may have cached the
/// individual iterator pointers, so retain all of the original objects.
pub(crate) fn rebroadcast(slf: &Obj<'_>) -> PyResult<()> {
    let py = slf.py();
    let iters = state(slf)
        .iterators()
        .map(|it| it.bind(py).clone())
        .collect::<Vec<_>>();
    let raws = iters
        .iter()
        .map(|it| flatiter::array_of(it).raw().detached())
        .collect::<Vec<_>>();
    let dims = rustynumpy_core::index::broadcast(&raws.iter().collect::<Vec<_>>()).or_raise()?;
    check_flat_ndim(dims.len()).or_raise()?;
    for it in iters {
        flatiter::rebroadcast(&it, &dims)?;
    }
    // SAFETY: an exclusively modified broadcast, with no borrowed state alive.
    unsafe {
        let ptr = slf
            .as_ptr()
            .cast::<u8>()
            .add(Instance::<State>::OFFSET)
            .cast::<State>();
        (*ptr).nd = dims.len() as i32;
        (*ptr).size = dims.iter().product();
        (*ptr).index.set(0);
        (&mut (*ptr).dimensions)[..dims.len()].copy_from_slice(&dims);
    }
    Ok(())
}

pub(crate) fn remove_smallest(slf: &Obj<'_>) -> i32 {
    let py = slf.py();
    let s = state(slf);
    let Some(axis) = (0..s.nd as usize).min_by_key(|&i| {
        s.iterators().fold(0isize, |sum, it| {
            sum.wrapping_add(flatiter::stride(it.bind(py), i))
        })
    }) else {
        return -1;
    };
    let mut size = 0;
    for it in s.iterators() {
        size = flatiter::remove_axis(it.bind(py), axis);
    }
    // SAFETY: the caller exclusively updates this iterator under the GIL.
    unsafe {
        let ptr = slf
            .as_ptr()
            .cast::<u8>()
            .add(Instance::<State>::OFFSET)
            .cast::<State>();
        (*ptr).size = size;
    }
    axis as i32
}

fn next<'py>(slf: &Obj<'py>) -> PyResult<Option<Obj<'py>>> {
    let state = state(slf);
    if state.index.get() >= state.size {
        return Ok(None);
    }
    let py = slf.py();
    let mut items: SmallVec<[Obj<'py>; 4]> = SmallVec::with_capacity(state.numiter as usize);
    for iter in state.iterators() {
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
    for iter in state.iterators() {
        flatiter::reset(iter.bind(slf.py()));
    }
    Ok(slf.py().None().into_bound(slf.py()))
}

fn int<'py>(slf: &Obj<'py>, value: isize) -> PyResult<Obj<'py>> {
    Ok(value.into_pyobject(slf.py())?.into_any())
}

fn numiter<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    int(slf, state(slf).numiter as isize)
}

fn ndim<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    int(slf, state(slf).nd as isize)
}

fn size<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    int(slf, state(slf).size)
}

fn index<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    int(slf, state(slf).index.get())
}

fn shape<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(PyTuple::new(slf.py(), &state(slf).dimensions[..state(slf).nd as usize])?.into_any())
}

fn iters<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(PyTuple::new(slf.py(), state(slf).iterators())?.into_any())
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

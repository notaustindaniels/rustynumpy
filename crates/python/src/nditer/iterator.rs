//! `numpy.nditer` and `numpy.nested_iters` (`_core/src/multiarray/nditer_pywrap.c`).

use std::cell::RefCell;

use pyo3::exceptions::{
    PyAttributeError, PyRuntimeError, PySystemError, PyTypeError, PyValueError,
};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyInt, PySequence, PySlice, PyString, PyTuple};
use rustynumpy_core::args::{Casting, Order};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::DType;
use rustynumpy_core::error::Result;
use rustynumpy_core::index::NewAxis;
use rustynumpy_core::iter::{IterFlags, IterOperand, NdIter, NdIterOpts, OpFlags, OpOrigin};
use rustynumpy_core::warnings::Category;

use super::construct;
use crate::array::lookup::PRIORITY;
use crate::array::{self, NDARRAY, create, this};
use crate::coerce::{self, converters};
use crate::runtime::args::{int_from_index, number, optional, required, with};
use crate::runtime::{
    Method, Object, OrRaise, Payload, Property, Slot, StaticType, TypeBuilder, slot, types,
    warnings,
};
use crate::{dtype, parse_tuple};

/// An iterator and its operands as arrays of Python.
#[derive(Default)]
struct Nditer(RefCell<Option<Open>>);

/// Missing before `__init__` and after `close`.
struct Open {
    iter: NdIter,
    /// Those that were given if the iterator uses them directly.
    operands: Vec<Py<PyAny>>,
    /// The dtype objects of `op_dtypes=`.
    dtypes: Vec<Option<Py<PyAny>>>,
    /// Has it, or the iterator it is a copy of, made copies that have to be written back?
    has_writeback: bool,
}

impl Open {
    /// Write everything back.
    fn close(self, py: Python<'_>) -> PyResult<()> {
        let result = self.iter.close().or_raise();
        for operand in &self.operands {
            // The core crate has done it already.
            array::discard_writeback(operand.bind(py));
        }
        result
    }
}

// SAFETY: the type is made with `instances_of`.
unsafe impl Payload for Nditer {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &NDITER;
}

/// `numpy.nditer`
pub static NDITER: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy.nditer")
        .instances_of::<Nditer>()
        .slots(SLOTS)
        .methods(METHODS)
        .properties(PROPERTIES)
        .build(py)
});

fn length(slf: &Object<'_>) -> PyResult<isize> {
    match open(slf) {
        Some(iter) => Ok(iter.nop().or_raise()? as isize),
        None => Ok(0),
    }
}

static SLOTS: &[Slot] = &[
    slot::tp_new(|class, _, _| types::new_instance(class.py(), Some(class), Nditer::default())),
    slot::tp_init(init),
    slot::tp_iter_self(),
    slot::tp_iternext(|slf| match open(slf).and_then(|iter| iter.next_values()) {
        Some(values) => shown(slf, values.or_raise()?).map(Some),
        None => Ok(None),
    }),
    slot::mp_length(length),
    slot::mp_subscript(subscript),
    slot::mp_ass_subscript(assign),
    slot::sq_length(length),
    slot::sq_item(item),
    slot::sq_ass_item(|slf, i, value| match value {
        Some(value) => store(slf, i, value),
        None => Err(PyTypeError::new_err("Cannot delete iterator elements")),
    }),
];

static METHODS: &[Method] = &[
    Method::no_args(c"reset", |slf| none(slf, valid(slf)?.reset())),
    Method::no_args(c"copy", copy),
    Method::no_args(c"__copy__", copy),
    Method::no_args(c"iternext", |slf| {
        let more = match open(slf) {
            Some(iter) => iter.iternext().or_raise()?,
            None => false,
        };
        Ok(PyBool::new(slf.py(), more).to_owned().into_any())
    }),
    Method::varargs(c"remove_axis", |slf, args| {
        let iter = valid(slf)?;
        parse_tuple!(args, c"i:remove_axis", axis: number(0i32));
        none(slf, iter.remove_axis(axis as isize))
    }),
    Method::no_args(c"remove_multi_index", |slf| none(slf, valid(slf)?.remove_multi_index())),
    Method::no_args(c"enable_external_loop", |slf| none(slf, valid(slf)?.enable_external_loop())),
    Method::no_args(c"debug_print", |slf| {
        match open(slf) {
            Some(iter) => iter.debug_print().or_raise()?,
            None => println!("Iterator: (nil)"),
        }
        std::io::Write::flush(&mut std::io::stdout())?;
        none(slf, Ok(()))
    }),
    Method::no_args(c"__enter__", |slf| match open(slf) {
        Some(_) => Ok(slf.clone()),
        None => Err(PyRuntimeError::new_err("operation on non-initialized iterator")),
    }),
    Method::varargs(c"__exit__", |slf, _| close(slf)),
    Method::no_args(c"close", close),
];

static PROPERTIES: &[Property] = &[
    Property::read_only(c"value", |slf| shown(slf, current(slf)?.values().or_raise()?)),
    Property::read_only(c"shape", |slf| tuple(slf, current(slf)?.shape().or_raise()?.to_vec())),
    Property::new(
        c"multi_index",
        |slf| tuple(slf, current(slf)?.multi_index().or_raise()?.to_vec()),
        set_multi_index,
    ),
    Property::new(
        c"index",
        |slf| integer(slf, current(slf)?.index()),
        |slf, value| {
            let value = given(value, "index")?;
            let iter = valid(slf)?;
            if !iter.has_index().or_raise()? {
                return Err(PyValueError::new_err("Iterator does not have an index"));
            }
            iter.set_index(long(value)?).or_raise()
        },
    ),
    Property::new(
        c"iterindex",
        |slf| integer(slf, current(slf)?.iterindex()),
        |slf, value| {
            let value = given(value, "iterindex")?;
            valid(slf)?.set_iterindex(long(value)?).or_raise()
        },
    ),
    Property::new(
        c"iterrange",
        |slf| {
            let (start, end) = valid(slf)?.iterrange().or_raise()?;
            tuple(slf, vec![start, end])
        },
        |slf, value| {
            let value = given(value, "iterrange")?;
            let iter = valid(slf)?;
            if !value.is_instance_of::<PyTuple>() {
                // What `PyArg_ParseTuple` says to others.
                return Err(PySystemError::new_err(
                    "new style getargs format but argument is not a tuple",
                ));
            }
            parse_tuple!(value, c"nn", start: number(0isize), end: number(0isize));
            iter.set_iterrange(start, end).or_raise()
        },
    ),
    Property::read_only(c"operands", |slf| {
        valid(slf)?;
        let operands: Vec<_> = operands(slf);
        Ok(PyTuple::new(slf.py(), operands)?.into_any())
    }),
    Property::read_only(c"itviews", |slf| {
        let views = valid(slf)?.itviews().or_raise()?;
        let class = NDARRAY.get(slf.py())?;
        let views = views
            .into_iter()
            .zip(operands(slf))
            .map(|(view, operand)| create(slf.py(), &class, view, None, Some(operand)));
        Ok(PyTuple::new(slf.py(), views.collect::<PyResult<Vec<_>>>()?)?.into_any())
    }),
    Property::read_only(c"has_delayed_bufalloc", |slf| flag(slf, NdIter::has_delayed_bufalloc)),
    Property::read_only(c"iterationneedsapi", |slf| flag(slf, NdIter::iterationneedsapi)),
    Property::read_only(c"has_multi_index", |slf| flag(slf, NdIter::has_multi_index)),
    Property::read_only(c"has_index", |slf| flag(slf, NdIter::has_index)),
    Property::read_only(c"dtypes", dtypes),
    Property::read_only(c"ndim", |slf| integer(slf, valid(slf)?.ndim().map(|n| n as isize))),
    Property::read_only(c"nop", |slf| integer(slf, valid(slf)?.nop().map(|n| n as isize))),
    Property::read_only(c"itersize", |slf| integer(slf, valid(slf)?.itersize())),
    Property::read_only(c"finished", |slf| {
        let finished = open(slf).is_some_and(|iter| iter.finished());
        Ok(PyBool::new(slf.py(), finished).to_owned().into_any())
    }),
];

fn get<'a>(slf: &'a Object<'_>) -> &'a Nditer {
    // SAFETY: the slots and methods are only called for instances.
    unsafe { types::data_unchecked(slf) }
}

/// The iterator if it was made and not closed. The handle keeps it alive while it runs Python code.
#[inline]
fn open(slf: &Object<'_>) -> Option<NdIter> {
    get(slf).0.borrow().as_ref().map(|open| open.iter.clone_handle())
}

/// An iterator that was made and not closed.
#[inline]
fn valid(slf: &Object<'_>) -> PyResult<NdIter> {
    open(slf).ok_or_else(|| PyValueError::new_err("Iterator is invalid"))
}

/// Like [`valid`], for methods that need a position. Core checks whether there is one.
#[inline]
fn current(slf: &Object<'_>) -> PyResult<NdIter> {
    open(slf).ok_or_else(|| PyValueError::new_err("Iterator is past the end"))
}

fn operands<'py>(slf: &Object<'py>) -> Vec<Object<'py>> {
    let open = get(slf).0.borrow();
    open.iter().flat_map(|open| &open.operands).map(|o| o.bind(slf.py()).clone()).collect()
}

/// `iterator.dtypes`: the objects that were given, or those of the operands, where they are the same.
fn dtypes<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let used = valid(slf)?.dtypes().or_raise()?;
    let operands = operands(slf);
    let given: Vec<_> = match &*get(slf).0.borrow() {
        Some(open) => open.dtypes.iter().map(|d| d.as_ref().map(|d| d.bind(py).clone())).collect(),
        None => Vec::new(),
    };
    let mut objects = Vec::with_capacity(used.len());
    for (i, used) in used.iter().enumerate() {
        let same = |object: &Object<'py>| dtype::of(object).is_some_and(|d| used.is_same(d));
        objects.push(match given.get(i).cloned().flatten().filter(same) {
            Some(object) => object,
            None => match this(&operands[i]).dtype_object(py)? {
                object if same(&object) => object,
                _ => dtype::object(py, used)?,
            },
        });
    }
    tuple(slf, objects)
}

fn none<'py>(slf: &Object<'py>, result: Result<()>) -> PyResult<Object<'py>> {
    result.or_raise()?;
    Ok(slf.py().None().into_bound(slf.py()))
}

fn integer<'py>(slf: &Object<'py>, number: Result<isize>) -> PyResult<Object<'py>> {
    Ok(number.or_raise()?.into_pyobject(slf.py())?.into_any())
}

fn flag<'py>(slf: &Object<'py>, ask: fn(&NdIter) -> Result<bool>) -> PyResult<Object<'py>> {
    let flag = ask(&valid(slf)?).or_raise()?;
    Ok(PyBool::new(slf.py(), flag).to_owned().into_any())
}

fn tuple<'py, T: IntoPyObject<'py>>(slf: &Object<'py>, items: Vec<T>) -> PyResult<Object<'py>> {
    Ok(PyTuple::new(slf.py(), items)?.into_any())
}

fn given<'a, 'py>(value: Option<&'a Object<'py>>, what: &str) -> PyResult<&'a Object<'py>> {
    value.ok_or_else(|| PyAttributeError::new_err(format!("Cannot delete nditer {what}")))
}

/// `PyLong_AsLong`
fn long(object: &Object<'_>) -> PyResult<isize> {
    // SAFETY: a valid object.
    match unsafe { ffi::PyLong_AsLong(object.as_ptr()) } {
        -1 => PyErr::take(object.py()).map_or(Ok(-1), Err),
        value => Ok(value as isize),
    }
}

/// The current elements or chunk of an operand for Python: a view, also of a single element.
#[inline]
fn view<'py>(slf: &Object<'py>, value: NdArray) -> PyResult<Object<'py>> {
    create(slf.py(), &NDARRAY.get(slf.py())?, value, None, Some(slf.clone()))
}

/// The values of all operands: a tuple if there are several.
fn shown<'py>(slf: &Object<'py>, mut values: Vec<NdArray>) -> PyResult<Object<'py>> {
    if values.len() == 1
        && let Some(value) = values.pop()
    {
        return view(slf, value);
    }
    let views = values.into_iter().map(|value| view(slf, value)).collect::<PyResult<Vec<_>>>()?;
    tuple(slf, views)
}

/// `iterator[i]` (`npyiter_seq_item`)
fn item<'py>(slf: &Object<'py>, i: isize) -> PyResult<Object<'py>> {
    view(slf, current(slf)?.value(i).or_raise()?)
}

/// `iterator[i] = value` (`npyiter_seq_ass_item`)
fn store<'py>(slf: &Object<'py>, i: isize, value: &Object<'py>) -> PyResult<()> {
    let iter = current(slf)?;
    let mut dest = iter.value(i).or_raise()?;
    let writeable = iter.write_flags().or_raise()?;
    let n = if i < 0 { i + writeable.len() as isize } else { i };
    if !writeable[n as usize] {
        return Err(PyRuntimeError::new_err(format!("Iterator operand {i} is not writeable")));
    }
    if !iter.has_external_loop().or_raise()? {
        // One dimension also for a single element, which decides about what can be assigned.
        dest = dest.i(NewAxis).or_raise()?;
    }
    coerce::copy_object(&dest, value)
}

/// `iterator[start:stop]` as positions of operands. Beyond the end NumPy returns the last one.
fn range(
    slf: &Object<'_>,
    slice: &Bound<'_, PySlice>,
    step: &'static str,
) -> PyResult<(isize, isize)> {
    let nop = current(slf)?.nop().or_raise()? as isize;
    let slice = slice.indices(nop)?;
    if slice.step != 1 {
        return Err(PyValueError::new_err(step));
    }
    let start = if slice.start >= nop { nop - 1 } else { slice.start.max(0) };
    Ok((start, slice.stop.min(nop).max(start)))
}

/// Fails if there are no values now.
fn ready(slf: &Object<'_>) -> PyResult<()> {
    current(slf)?.values_slice(0..0).or_raise().map(drop)
}

/// Integers and what converts to them, but no sequences.
fn is_integer(key: &Object<'_>) -> bool {
    // SAFETY: a valid object.
    let (index, sequence) = unsafe {
        (ffi::PyIndex_Check(key.as_ptr()) != 0, ffi::PySequence_Check(key.as_ptr()) != 0)
    };
    key.is_instance_of::<PyInt>() || (index && !sequence)
}

fn wrong_key() -> PyErr {
    PyTypeError::new_err("invalid index type for iterator indexing")
}

fn subscript<'py>(slf: &Object<'py>, key: &Object<'py>) -> PyResult<Object<'py>> {
    ready(slf)?;
    if is_integer(key) {
        return item(slf, int_from_index(key)?);
    }
    let slice = key.cast::<PySlice>().map_err(|_| wrong_key())?;
    let (start, stop) = range(slf, slice, "Iterator slicing only supports a step of 1")?;
    let items = (start..stop).map(|i| item(slf, i)).collect::<PyResult<Vec<_>>>()?;
    Ok(PyTuple::new(slf.py(), items)?.into_any())
}

fn assign<'py>(slf: &Object<'py>, key: &Object<'py>, value: Option<&Object<'py>>) -> PyResult<()> {
    let Some(value) = value else {
        return Err(PyTypeError::new_err("Cannot delete iterator elements"));
    };
    ready(slf)?;
    if is_integer(key) {
        return store(slf, int_from_index(key)?, value);
    }
    let slice = key.cast::<PySlice>().map_err(|_| wrong_key())?;
    let (start, stop) = range(slf, slice, "Iterator slice assignment only supports a step of 1")?;
    let wrong_size = || PyValueError::new_err("Wrong size to assign to iterator slice");
    // SAFETY: a valid object.
    if unsafe { ffi::PySequence_Check(value.as_ptr()) } == 0 {
        return Err(wrong_size());
    }
    // SAFETY: just checked.
    let values = unsafe { value.cast_unchecked::<PySequence>() };
    if !values.len().is_ok_and(|n| n as isize == stop - start) {
        return Err(wrong_size());
    }
    for i in start..stop {
        store(slf, i, &values.get_item((i - start) as usize)?)?;
    }
    Ok(())
}

fn set_multi_index<'py>(slf: &Object<'py>, value: Option<&Object<'py>>) -> PyResult<()> {
    let value = given(value, "multi_index")?;
    let iter = valid(slf)?;
    if !iter.has_multi_index().or_raise()? {
        return Err(PyValueError::new_err("Iterator is not tracking a multi-index"));
    }
    // SAFETY: a valid object.
    if unsafe { ffi::PySequence_Check(value.as_ptr()) } == 0 {
        return Err(PyValueError::new_err("multi_index must be set with a sequence"));
    }
    // SAFETY: just checked.
    let value = unsafe { value.cast_unchecked::<PySequence>() };
    let ndim = iter.ndim().or_raise()?;
    if !value.len().is_ok_and(|n| n == ndim) {
        return Err(PyValueError::new_err("Wrong number of indices"));
    }
    let index = (0..ndim).map(|i| long(&value.get_item(i)?)).collect::<PyResult<Vec<_>>>()?;
    iter.set_multi_index(&index).or_raise()
}

/// A copy at the same element, without nested iterators.
fn copy<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let iter = valid(slf)?.copy().or_raise()?;
    let py = slf.py();
    let operands = operands(slf).into_iter().map(Bound::unbind).collect();
    let (dtypes, has_writeback) = match &*get(slf).0.borrow() {
        Some(open) => (
            open.dtypes.iter().map(|d| d.as_ref().map(|d| d.clone_ref(py))).collect(),
            open.has_writeback,
        ),
        None => (Vec::new(), false),
    };
    let open = Open { iter, operands, dtypes, has_writeback };
    types::new_instance(py, None, Nditer(RefCell::new(Some(open))))
}

/// Write back what is still in buffers and copies, and let go of the operands.
fn close<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let open = get(slf).0.borrow_mut().take();
    if let Some(open) = open {
        open.close(slf.py())?;
    }
    none(slf, Ok(()))
}

impl Drop for Nditer {
    fn drop(&mut self) {
        let Some(open) = self.0.get_mut().take() else { return };
        // SAFETY: Python objects are only released with the GIL.
        let py = unsafe { Python::assume_attached() };
        let earlier = PyErr::take(py);
        if open.has_writeback {
            let warned = warnings::warn(
                py,
                Category::Runtime,
                "Temporary data has not been written back to one of the operands. Typically \
                 nditer is used as a context manager otherwise 'close' must be called before \
                 reading iteration results.",
            );
            if let Err(error) = warned {
                error.write_unraisable(py, Some(PyString::new(py, "npyiter_dealloc").as_any()));
            }
        }
        if let Err(error) = open.close(py) {
            error.write_unraisable(py, None);
        }
        if let Some(error) = earlier {
            error.restore(py);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// construction

/// An array that an iterator allocates as an output. It is of the class of the array that has the
/// highest priority among those that are read, if that is above the priority of `ndarray`
/// (`npyiter_get_priority_subtype`, `npyiter_new_temp_array`).
pub fn allocated<'a, 'py: 'a>(
    py: Python<'py>,
    handle: NdArray,
    read: impl Iterator<Item = &'a Object<'py>>,
) -> PyResult<Object<'py>> {
    let mut best = (PRIORITY, None);
    for array in read.filter(|object| array::is_array(object)) {
        let priority = array::lookup::priority(array, PRIORITY);
        if priority > best.0 {
            best = (priority, Some(array));
        }
    }
    let Some(like) = best.1 else { return array::new(py, handle) };
    let shape = handle.shape().to_vec();
    let made = create(py, &like.get_type(), handle, None, None)?;
    if this(&made).borrow().shape() != &shape[..] {
        return Err(PyRuntimeError::new_err(
            "Iterator automatic output has an array subtype which changed the dimensions of the \
             output",
        ));
    }
    Ok(made)
}

/// Operands and their flags: those of the iterator as arrays of Python.
fn opened<'py>(
    py: Python<'py>,
    iter: NdIter,
    given: &[Option<Object<'py>>],
    flags: &[OpFlags],
    dtypes: &[Option<Object<'py>>],
) -> PyResult<Open> {
    let used = iter.operands().or_raise()?;
    let origins = iter.op_origins().or_raise()?;
    let written = iter.write_flags().or_raise()?;
    let read = iter.read_flags().or_raise()?;
    let has_writeback = origins.iter().zip(&written).any(|(o, w)| *o == OpOrigin::Copied && *w);
    let mut operands = Vec::with_capacity(used.len());
    for (i, handle) in used.into_iter().enumerate() {
        operands.push(match (origins[i], &given[i]) {
            (OpOrigin::Given, Some(array)) => array.clone(),
            (OpOrigin::Copied, Some(original)) => {
                let copy = array::new(py, handle)?;
                if written[i] {
                    array::set_writeback_base(&copy, original)?;
                }
                copy
            }
            _ if flags[i].contains(OpFlags::NO_SUBTYPE) => array::new(py, handle)?,
            _ => {
                let read = given.iter().zip(&read).filter(|(_, read)| **read);
                allocated(py, handle, read.filter_map(|(array, _)| array.as_ref()))?
            }
        });
        // New arrays show the dtype object that was given, or that of an operand.
        match (origins[i], &dtypes[i]) {
            (OpOrigin::Given, _) => {}
            (_, Some(dtype)) => array::keep_dtype_object(&operands[i], dtype),
            (_, None) => {
                let dtype = this(&operands[i]).borrow().dtype().clone();
                let same = |a: &&Object<'py>| this(a).borrow().dtype().is_same(&dtype);
                if let Some(like) = given.iter().flatten().find(same) {
                    array::keep_dtype_object(&operands[i], &this(like).dtype_object(py)?);
                }
            }
        }
    }
    let operands = operands.into_iter().map(Bound::unbind).collect();
    let dtypes = dtypes.iter().map(|d| d.clone().map(Bound::unbind)).collect();
    Ok(Open { iter, operands, dtypes, has_writeback })
}

/// The operands for the core crate, which also has to know which of them are the same object.
fn operands_of(arrays: &[Option<Object<'_>>]) -> Vec<IterOperand> {
    let operand = |array: &Option<Object<'_>>| {
        array.as_ref().map_or_else(IterOperand::default, |array| {
            IterOperand::with_identity(this(array).handle(), array.as_ptr().addr())
        })
    };
    arrays.iter().map(operand).collect()
}

fn plain(objects: &[Option<Object<'_>>]) -> Vec<Option<DType>> {
    objects.iter().map(|object| object.as_ref().and_then(dtype::of).cloned()).collect()
}

/// `npyiter_init`
fn init<'py>(slf: &Object<'py>, args: &Object<'py>, kwargs: Option<&Object<'py>>) -> PyResult<()> {
    if open(slf).is_some() {
        return Err(PyValueError::new_err("Iterator was already initialized"));
    }
    parse_tuple!(args, kwargs, c"O|O&OOO&O&OO&i:nditer",
        [c"op", c"flags", c"op_flags", c"op_dtypes", c"order", c"casting", c"op_axes",
         c"itershape", c"buffersize"],
        op: required(), flags: with(construct::global_flags), op_flags: optional(),
        op_dtypes: optional(), order: with(converters::order),
        casting: with(converters::casting), op_axes: optional(),
        itershape: with(converters::optional_shape), buffersize: number(0i32));
    let operands = construct::operands(&op, op_flags.as_ref())?;
    let n = operands.arrays.len();
    let op_dtypes = construct::dtypes(op_dtypes.as_ref(), n)?;
    let op_axes = match op_axes.filter(|o| !o.is_none()) {
        Some(axes) => Some(construct::op_axes(&axes, n)?),
        None => None,
    };
    let opts = NdIterOpts {
        flags: flags.unwrap_or(IterFlags::empty()),
        order: order.flatten().unwrap_or(Order::K),
        casting: casting.unwrap_or(Casting::Safe),
        op_flags: operands.flags,
        op_dtypes: plain(&op_dtypes),
        op_axes,
        itershape: itershape.flatten().map(|shape| shape.to_vec()),
        buffersize: buffersize as isize,
        ..Default::default()
    };
    let iter = NdIter::with(operands_of(&operands.arrays), &opts).or_raise()?;
    let open = opened(slf.py(), iter, &operands.arrays, &opts.op_flags, &op_dtypes)?;
    *get(slf).0.borrow_mut() = Some(open);
    Ok(())
}

/// `np.nested_iters` (`NpyIter_NestedIters`)
pub fn nested_iters<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"OO|O&OOO&O&i",
        [c"op", c"axes", c"flags", c"op_flags", c"op_dtypes", c"order", c"casting",
         c"buffersize"],
        op: required(), axes: required(), flags: with(construct::global_flags),
        op_flags: optional(), op_dtypes: optional(), order: with(converters::order),
        casting: with(converters::casting), buffersize: number(0i32));
    let py = slf.py();
    let axes = construct::nested_axes(&axes)?;
    let operands = construct::operands(&op, op_flags.as_ref())?;
    let op_dtypes = construct::dtypes(op_dtypes.as_ref(), operands.arrays.len())?;
    let opts = NdIterOpts {
        flags: flags.unwrap_or(IterFlags::empty()),
        order: order.flatten().unwrap_or(Order::K),
        casting: casting.unwrap_or(Casting::Safe),
        op_dtypes: plain(&op_dtypes),
        op_flags: operands.flags,
        buffersize: buffersize as isize,
        ..Default::default()
    };
    let iters = rustynumpy_core::iter::nested_iters(operands_of(&operands.arrays), &axes, &opts)
        .or_raise()?;
    let mut arrays = operands.arrays;
    let mut made = Vec::with_capacity(iters.len());
    for iter in iters {
        let open = opened(py, iter, &arrays, &opts.op_flags, &op_dtypes)?;
        if made.is_empty() {
            // The others use its copies and what it allocated.
            arrays = open.operands.iter().map(|a| Some(a.bind(py).clone())).collect();
        }
        made.push(types::new_instance(py, None, Nditer(RefCell::new(Some(open))))?);
    }
    Ok(PyTuple::new(py, made)?.into_any())
}

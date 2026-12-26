//! `arr.flat` (`iterators.c`).

use crate::array::ctors::{Memory, ObjectArg, as_any_array, view_memory};
use crate::array::{coercion, compare, shape as shapes};
use crate::index::mapping::{Keep, entries, push_items};
use crate::prelude::*;
use crate::scalar::api::from_memory;
use crate::support::{Instance, StaticType, leak_table};
use pyo3::basic::CompareOp;
use pyo3::exceptions::PyTypeError;
use rustynumpy_core::index::{
    FlatIter, FlatSelection, Index, IndexBuilder, IndexItem, IndexKind, Indexed, Subscript,
    flat_item_error,
};
use std::cell::RefCell;
use std::mem::offset_of;

pub static TYPE: StaticType = StaticType::new();

struct State {
    array: Pinned,
    /// The dtype of the elements. The array may get another one, which NumPy then uses with the old
    /// strides.
    descr: Py<PyDescr>,
    iter: RefCell<FlatIter>,
}

fn state<'a>(slf: &'a Obj<'_>) -> &'a State {
    // SAFETY: the functions here are only called for instances of the type.
    unsafe { Instance::<State>::value(slf) }
}

fn array_of<'a, 'py>(slf: &'a Obj<'py>) -> &'a Arr<'py> {
    state(slf).array.bind(slf.py())
}

fn descr_of<'a, 'py>(slf: &'a Obj<'py>) -> &'a Descr<'py> {
    state(slf).descr.bind(slf.py())
}

/// Creates `arr.flat` (`PyArray_IterNew`).
pub fn new<'py>(array: &Arr<'py>) -> PyResult<Obj<'py>> {
    with_iter(array, FlatIter::new(&array.raw()).or_raise()?)
}

/// Iterates over an array as if it had another shape
/// (`PyArray_BroadcastToShape`).
pub fn broadcast<'py>(array: &Arr<'py>, shape: &[isize]) -> PyResult<Obj<'py>> {
    with_iter(array, FlatIter::broadcast(&array.raw(), shape).or_raise()?)
}

fn with_iter<'py>(array: &Arr<'py>, iter: FlatIter) -> PyResult<Obj<'py>> {
    let state = State {
        array: Pinned::new(array),
        descr: array.descr().clone().unbind(),
        iter: RefCell::new(iter),
    };
    // SAFETY: the type is made for this value.
    unsafe { Instance::create(&TYPE.bind(array.py()), state) }
}

/// Goes back to the first element (`PyArray_ITER_RESET`).
pub fn reset(slf: &Obj<'_>) {
    state(slf).iter.borrow_mut().reset();
}

/// The current element, after which the iterator moves on. `slf` must be an
/// instance of the type.
pub fn next<'py>(slf: &Obj<'py>) -> PyResult<Option<Obj<'py>>> {
    let Some(item) = state(slf).iter.borrow_mut().next() else {
        return Ok(None);
    };
    scalar_at(slf, item).map(Some)
}

fn scalar_at<'py>(slf: &Obj<'py>, item: *mut u8) -> PyResult<Obj<'py>> {
    // SAFETY: an element of the array.
    unsafe { from_memory(item, descr_of(slf), Some(array_of(slf).as_any())) }
}

fn len(slf: &Obj<'_>) -> PyResult<usize> {
    Ok(state(slf).iter.borrow().size() as usize)
}

/// The index, and whether it is a tuple.
fn index_of<'py>(slf: &Obj<'py>, key: &Obj<'py>, keep: &mut Keep<'py>) -> PyResult<(Index, bool)> {
    let items = entries(key)?;
    let shape = [state(slf).iter.borrow().size()];
    let mut builder = IndexBuilder::with_target(items.len(), Indexed::FlatIter).or_raise()?;
    if key.is_instance_of::<PyBool>() {
        // Other booleans that are not in arrays are not allowed.
        let array = as_any_array(key)?;
        // SAFETY: the array stays alive in `keep`.
        unsafe {
            builder
                .push(IndexItem::Array(array.raw().detached()), &shape)
                .or_raise()?
        };
        keep.push(array);
    } else {
        push_items(&mut builder, &items, || &shape, keep)?;
    }
    let index = builder.finish(&shape).or_raise()?;
    Ok((index, key.is_instance_of::<PyTuple>()))
}

/// `iter[key]` (`iter_subscript`)
fn subscript<'py>(slf: &Obj<'py>, key: &Obj<'py>) -> PyResult<Obj<'py>> {
    let mut keep = Keep::new();
    let (index, _) = index_of(slf, key, &mut keep)?;
    // Python code may use the iterator while a slice is evaluated, so work on a copy. By then,
    // the iterator is back at the start.
    let mut iter = state(slf).iter.borrow().clone();
    if index.kind() == IndexKind::SLICE {
        reset(slf);
    }
    // SAFETY: the arrays are alive, and the lock is held.
    let result = unsafe { iter.get(index) }.or_raise();
    *state(slf).iter.borrow_mut() = iter;
    let array = array_of(slf);
    match result? {
        Subscript::Element(item) => scalar_at(slf, item),
        Subscript::View(_) => unreachable!("flat iterators return copies"),
        Subscript::New(result) => {
            let class = array.get_type();
            let result =
                PyArray::from_allocated_as(slf.py(), result, Some(&class), Some(array.as_any()))?;
            Ok(result.into_any())
        }
    }
}

/// `iter[key] = value` (`iter_ass_subscript`)
fn assign_subscript<'py>(slf: &Obj<'py>, key: &Obj<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let Some(value) = value else {
        return Err(PyTypeError::new_err("Cannot delete iterator elements"));
    };
    array_of(slf).require_writeable("underlying array")?;
    let dtype = descr_of(slf).dtype();
    let mut keep = Keep::new();
    let (index, is_tuple) = index_of(slf, key, &mut keep)?;
    // As above. This also holds while the value is converted.
    let mut iter = state(slf).iter.borrow().clone();
    let result = match iter.select(index, is_tuple).or_raise() {
        Err(err) => Err(err),
        Ok(FlatSelection::Nothing) => Ok(()),
        // The iterator stays where it is, unless the value moves it.
        // SAFETY (for all): the array is writeable, and the lock is held.
        Ok(FlatSelection::Current(item)) => {
            return unsafe { coercion::pack(dtype, value, item) };
        }
        Ok(FlatSelection::Element { index, item }) => {
            state(slf).iter.borrow_mut().seek(index).or_raise()?;
            unsafe { coercion::pack(dtype, value, item) }
                .map_err(|_| crate::support::to_pyerr(flat_item_error()))
        }
        Ok(FlatSelection::Several(elements)) => {
            reset(slf);
            unsafe { elements.set(ObjectArg(value)) }.or_raise()
        }
    };
    *state(slf).iter.borrow_mut() = iter;
    result
}

/// The elements as a 1-d array: a view if possible, else a read-only copy
/// (`iter_array`).
fn to_array<'py>(slf: &Obj<'py>) -> PyResult<Arr<'py>> {
    let array = array_of(slf);
    // SAFETY: the array is alive, and the lock is held.
    match unsafe { state(slf).iter.borrow().to_array() }.or_raise()? {
        Subscript::New(copy) => {
            let copy = PyArray::from_allocated(slf.py(), copy)?;
            copy.set_flag(ArrayFlags::WRITEABLE, false);
            Ok(copy)
        }
        Subscript::Element(_) => unreachable!("arrays are not elements"),
        Subscript::View(view) => {
            let memory = Memory {
                data: view.data,
                strides: Some(&view.strides),
                flags: array.flags(),
                base: Some(array.clone().into_any()),
                subtype: None,
                finalize: None,
            };
            // SAFETY: the memory of the base.
            unsafe { view_memory(descr_of(slf), &view.shape, memory) }
        }
    }
}

fn array<'py>(slf: &Obj<'py>, _: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    to_array(slf).map(Bound::into_any)
}

fn copy<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.exactly::<0>("")?;
    shapes::flattened(array_of(slf), Order::C).map(Bound::into_any)
}

fn richcompare<'py>(slf: &Obj<'py>, other: &Obj<'py>, op: CompareOp) -> PyResult<Obj<'py>> {
    compare::richcompare(&to_array(slf)?, other, op)
}

fn index<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    Ok(state(slf)
        .iter
        .borrow()
        .index()
        .into_pyobject(slf.py())?
        .into_any())
}

fn coords<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let coordinates = state(slf).iter.borrow().coordinates();
    Ok(PyTuple::new(slf.py(), &coordinates[..])?.into_any())
}

pub fn init(py: Python<'_>) -> PyResult<()> {
    // SAFETY: runs once; the slots match the layout.
    unsafe {
        TYPE.ready(
            py,
            qualified!(".flatiter"),
            size_of::<Instance<State>>(),
            |t| {
                t.tp_flags = ffi::Py_TPFLAGS_DEFAULT | ffi::Py_TPFLAGS_DISALLOW_INSTANTIATION;
                t.tp_dealloc = Some(slot!(dealloc Instance::<State>::dealloc));
                t.tp_as_mapping = leak_table([ffi::PyMappingMethods {
                    mp_length: Some(slot!(len PyAny, len)),
                    mp_subscript: Some(slot!(subscript PyAny, subscript)),
                    mp_ass_subscript: Some(slot!(assign PyAny, assign_subscript)),
                }]);
                t.tp_richcompare = Some(slot!(richcompare PyAny, richcompare));
                t.tp_hash = Some(ffi::PyObject_HashNotImplemented);
                t.tp_iter = Some(ffi::PyObject_SelfIter);
                t.tp_iternext = Some(slot!(next PyAny, next));
                t.tp_methods =
                    methods!(PyAny { "__array__" => array } positional { "copy" => copy });
                t.tp_getset = getset!(PyAny { "index" => index; "coords" => coords; });
                t.tp_members = leak_table([
                    ffi::PyMemberDef {
                        name: c"base".as_ptr(),
                        type_code: ffi::Py_T_OBJECT_EX,
                        offset: (Instance::<State>::OFFSET + offset_of!(State, array)) as isize,
                        flags: ffi::Py_READONLY,
                        doc: std::ptr::null(),
                    },
                    std::mem::zeroed(),
                ]);
            },
        )
    }
}

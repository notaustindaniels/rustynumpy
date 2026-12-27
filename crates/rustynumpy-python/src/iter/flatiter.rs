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
use std::cell::{Cell, RefCell, RefMut};
use std::ffi::c_int;
use std::mem::offset_of;

pub static TYPE: StaticType = StaticType::new();

pub const MAX_DIMS: usize = 32;

/// The part of PyArrayIterObject following PyObject_HEAD (ndarraytypes.h).
/// C callers write the cursor directly through PyArray_ITER_* macros.
#[repr(C)]
pub(crate) struct Fields {
    pub nd_m1: c_int,
    pub index: Cell<isize>,
    pub size: isize,
    pub coordinates: [Cell<isize>; MAX_DIMS],
    pub dims_m1: [isize; MAX_DIMS],
    pub strides: [isize; MAX_DIMS],
    pub backstrides: [isize; MAX_DIMS],
    pub factors: [isize; MAX_DIMS],
    pub ao: *mut crate::array::ArrayObject,
    pub dataptr: Cell<*mut u8>,
    pub contiguous: u8,
    pub bounds: [[isize; 2]; MAX_DIMS],
    pub limits: [[isize; 2]; MAX_DIMS],
    pub limits_sizes: [isize; MAX_DIMS],
    pub translate: unsafe extern "C" fn(*mut ffi::PyObject, *const isize) -> *mut u8,
}

#[repr(C)]
struct State {
    fields: Fields,
    // Private tail, allocated by alloc. Never reuse the published bounds,
    // translation callback or spare dimensions for internal bookkeeping.
    array: Pinned,
    descr: Py<PyDescr>,
    iter: RefCell<FlatIter>,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<Instance<Fields>>() == 2632);

pub(crate) unsafe extern "C" fn alloc<T>(
    ty: *mut ffi::PyTypeObject,
    _: isize,
) -> *mut ffi::PyObject {
    // SAFETY: this final, non-GC type is only constructed with Instance::create.
    // Its public size is fixed, and the inherited tp_free is PyObject_Free.
    unsafe {
        let ptr: *mut ffi::PyObject = ffi::PyObject_Malloc(size_of::<Instance<T>>()).cast();
        if ptr.is_null() {
            ffi::PyErr_NoMemory();
            return ptr;
        }
        ffi::PyObject_Init(ptr, ty)
    }
}

unsafe extern "C" fn translate(obj: *mut ffi::PyObject, coords: *const isize) -> *mut u8 {
    // SAFETY: the caller supplies an iterator and one coordinate per axis.
    unsafe {
        let fields = Instance::<Fields>::value_of(obj);
        let mut ptr = (*fields.ao).data;
        for i in 0..((*fields.ao).nd as usize).min(MAX_DIMS) {
            ptr = ptr.wrapping_offset((*coords.add(i)).wrapping_mul(fields.strides[i]));
        }
        ptr
    }
}

impl State {
    fn current(&self) -> RefMut<'_, FlatIter> {
        let mut iter = self.iter.borrow_mut();
        iter.sync_index(self.fields.index.get());
        iter
    }

    fn store(&self, iter: &FlatIter) {
        let (data, coords) = iter.cursor();
        self.fields.index.set(iter.index());
        self.fields.dataptr.set(data);
        for (field, &coordinate) in self.fields.coordinates.iter().zip(coords) {
            field.set(coordinate);
        }
    }

    fn replace(&self, iter: FlatIter) {
        self.store(&iter);
        *self.iter.borrow_mut() = iter;
    }
}

fn state<'a>(slf: &'a Obj<'_>) -> &'a State {
    // SAFETY: the functions here are only called for instances of the type.
    unsafe { Instance::<State>::value(slf) }
}

pub(super) fn array_of<'a, 'py>(slf: &'a Obj<'py>) -> &'a Arr<'py> {
    state(slf).array.bind(slf.py())
}

fn descr_of<'a, 'py>(slf: &'a Obj<'py>) -> &'a Descr<'py> {
    state(slf).descr.bind(slf.py())
}

/// Creates `arr.flat` (`PyArray_IterNew`).
pub fn new<'py>(array: &Arr<'py>) -> PyResult<Obj<'py>> {
    with_iter(array, FlatIter::new(&array.raw()).or_raise()?)
}

/// PyArray_IterAllButAxis. Each address is the start of a line along
/// the chosen axis, including for negative strides and non-contiguous data.
pub(crate) fn all_but_axis<'py>(array: &Arr<'py>, axis: &mut i32) -> PyResult<Obj<'py>> {
    if array.ndim() == 0 {
        return new(array);
    }
    let mut raw = array.raw().detached();
    if *axis < 0 {
        let first = raw.strides.iter().copied().find(|&n| n != 0).unwrap_or(0);
        let mut minimum = first;
        *axis = 0;
        for (i, &stride) in raw.strides.iter().enumerate().skip(1) {
            if stride > 0 && stride < minimum {
                minimum = stride;
                *axis = i as i32;
            }
        }
    }
    if *axis as usize >= raw.ndim() {
        return Err(pyo3::exceptions::PyValueError::new_err("invalid axis"));
    }
    if raw.size() != 0 {
        raw.shape[*axis as usize] = 1;
    }
    raw.flags = raw.flags.without(ArrayFlags::C_CONTIGUOUS);
    let result = with_iter(array, FlatIter::new(&raw).or_raise()?)?;
    // SAFETY: private object, before it is returned to the caller.
    unsafe {
        let f = result
            .as_ptr()
            .cast::<u8>()
            .add(Instance::<Fields>::OFFSET)
            .cast::<Fields>();
        (*f).dims_m1[*axis as usize] = 0;
        (*f).backstrides[*axis as usize] = 0;
    }
    Ok(result)
}

/// Iterates over an array as if it had another shape
/// (`PyArray_BroadcastToShape`).
pub fn broadcast<'py>(array: &Arr<'py>, shape: &[isize]) -> PyResult<Obj<'py>> {
    with_iter(array, FlatIter::broadcast(&array.raw(), shape).or_raise()?)
}

fn with_iter<'py>(array: &Arr<'py>, iter: FlatIter) -> PyResult<Obj<'py>> {
    let fields = fields_for(array, &iter)?;
    let state = State {
        fields,
        array: Pinned::new(array),
        descr: array.descr().clone().unbind(),
        iter: RefCell::new(iter),
    };
    // SAFETY: the type is made for this value.
    unsafe { Instance::create(&TYPE.bind(array.py()), state) }
}

pub(crate) fn fields_for(array: &Arr<'_>, iter: &FlatIter) -> PyResult<Fields> {
    let (shape, strides, contiguous) = iter.layout();
    rustynumpy_core::dims::check_flat_ndim(shape.len()).or_raise()?;
    let mut fields = Fields {
        nd_m1: shape.len() as c_int - 1,
        index: Cell::new(0),
        size: iter.size(),
        coordinates: [const { Cell::new(0) }; MAX_DIMS],
        dims_m1: [0; MAX_DIMS],
        strides: [0; MAX_DIMS],
        backstrides: [0; MAX_DIMS],
        factors: [0; MAX_DIMS],
        ao: array.as_array_ptr(),
        dataptr: Cell::new(array.data()),
        contiguous: contiguous.into(),
        bounds: [[0; 2]; MAX_DIMS],
        limits: [[0; 2]; MAX_DIMS],
        limits_sizes: [0; MAX_DIMS],
        translate,
    };
    for (i, &dim) in array.dims().iter().enumerate() {
        fields.bounds[i][1] = dim - 1;
        fields.limits[i][1] = dim - 1;
        fields.limits_sizes[i] = dim;
    }
    let mut factor = 1isize;
    for i in (0..shape.len()).rev() {
        fields.dims_m1[i] = shape[i] - 1;
        fields.strides[i] = strides[i];
        fields.backstrides[i] = strides[i].wrapping_mul(shape[i] - 1);
        fields.factors[i] = factor;
        factor = factor.wrapping_mul(shape[i]);
    }
    Ok(fields)
}

pub(super) fn rebroadcast(slf: &Obj<'_>, dims: &[isize]) -> PyResult<()> {
    let array = array_of(slf);
    let iter = FlatIter::broadcast(&array.raw(), dims).or_raise()?;
    let fields = fields_for(array, &iter)?;
    state(slf).replace(iter);
    // SAFETY: changes only the C prefix of a flat iterator. No call into
    // Python can occur between the two updates.
    unsafe {
        slf.as_ptr()
            .cast::<u8>()
            .add(Instance::<Fields>::OFFSET)
            .cast::<Fields>()
            .write(fields);
    }
    Ok(())
}

pub(super) fn stride(slf: &Obj<'_>, i: usize) -> isize {
    state(slf).fields.strides[i]
}

pub(super) fn remove_axis(slf: &Obj<'_>, axis: usize) -> isize {
    let size = {
        let mut iter = state(slf).current();
        iter.remove_axis(axis);
        iter.size()
    };
    // SAFETY: as for rebroadcast, caller supplies a valid axis.
    unsafe {
        let ptr = slf
            .as_ptr()
            .cast::<u8>()
            .add(Instance::<Fields>::OFFSET)
            .cast::<Fields>();
        (*ptr).size = size;
        (*ptr).contiguous = 0;
        (*ptr).dims_m1[axis] = 0;
        (*ptr).backstrides[axis] = 0;
    }
    size
}

/// Goes back to the first element (`PyArray_ITER_RESET`).
pub fn reset(slf: &Obj<'_>) {
    let state = state(slf);
    let mut iter = state.iter.borrow_mut();
    iter.reset();
    state.store(&iter);
}

/// The current element, after which the iterator moves on. `slf` must be an
/// instance of the type.
pub fn next<'py>(slf: &Obj<'py>) -> PyResult<Option<Obj<'py>>> {
    let state = state(slf);
    let item = {
        let mut iter = state.current();
        let Some(item) = iter.next() else {
            return Ok(None);
        };
        state.store(&iter);
        item
    };
    scalar_at(slf, item).map(Some)
}

fn scalar_at<'py>(slf: &Obj<'py>, item: *mut u8) -> PyResult<Obj<'py>> {
    // SAFETY: an element of the array.
    unsafe { from_memory(item, descr_of(slf), Some(array_of(slf).as_any())) }
}

fn len(slf: &Obj<'_>) -> PyResult<usize> {
    Ok(state(slf).fields.size as usize)
}

/// The index, and whether it is a tuple.
fn index_of<'py>(slf: &Obj<'py>, key: &Obj<'py>, keep: &mut Keep<'py>) -> PyResult<(Index, bool)> {
    let items = entries(key)?;
    let shape = [state(slf).fields.size];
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
    let mut iter = state(slf).current().clone();
    if index.kind() == IndexKind::SLICE {
        reset(slf);
    }
    // SAFETY: the arrays are alive, and the lock is held.
    let result = unsafe { iter.get(index) }.or_raise();
    state(slf).replace(iter);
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
    let mut iter = state(slf).current().clone();
    let result = match iter.select(index, is_tuple).or_raise() {
        Err(err) => Err(err),
        Ok(FlatSelection::Nothing) => Ok(()),
        // The iterator stays where it is, unless the value moves it.
        // SAFETY (for all): the array is writeable, and the lock is held.
        Ok(FlatSelection::Current(item)) => {
            return unsafe { coercion::pack(dtype, value, item) };
        }
        Ok(FlatSelection::Element { index, item }) => {
            {
                let state = state(slf);
                let mut position = state.current();
                position.seek(index).or_raise()?;
                state.store(&position);
            }
            unsafe { coercion::pack(dtype, value, item) }
                .map_err(|_| crate::support::to_pyerr(flat_item_error()))
        }
        Ok(FlatSelection::Several(elements)) => {
            reset(slf);
            unsafe { elements.set(ObjectArg(value)) }.or_raise()
        }
    };
    state(slf).replace(iter);
    result
}

/// The elements as a 1-d array: a view if possible, else a read-only copy
/// (`iter_array`).
fn to_array<'py>(slf: &Obj<'py>) -> PyResult<Arr<'py>> {
    let array = array_of(slf);
    let iter = state(slf).current().clone();
    // SAFETY: the array is alive, and the lock is held.
    match unsafe { iter.to_array() }.or_raise()? {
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
        .fields
        .index
        .get()
        .into_pyobject(slf.py())?
        .into_any())
}

fn coords<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let coordinates = state(slf).current().coordinates();
    Ok(PyTuple::new(slf.py(), &coordinates[..])?.into_any())
}

pub fn init(py: Python<'_>) -> PyResult<()> {
    // SAFETY: runs once; the slots match the layout.
    unsafe {
        TYPE.ready(
            py,
            qualified!(".flatiter"),
            size_of::<Instance<Fields>>(),
            |t| {
                t.tp_alloc = Some(alloc::<State>);
                t.tp_flags = ffi::Py_TPFLAGS_DEFAULT | ffi::Py_TPFLAGS_DISALLOW_INSTANTIATION;
                t.tp_dealloc = Some(slot!(dealloc Instance::<State>::dealloc));
                t.tp_as_mapping = leak_table([ffi::PyMappingMethods {
                    mp_length: Some(slot!(len PyAny, len)),
                    mp_subscript: Some(slot!(subscript PyAny, subscript)),
                    mp_ass_subscript: Some(slot!(assign PyAny, assign_subscript)),
                }]);
                // Without a hash, this makes the type unhashable.
                t.tp_richcompare = Some(slot!(richcompare PyAny, richcompare));
                t.tp_iter = Some(ffi::PyObject_SelfIter);
                t.tp_iternext = Some(slot!(next PyAny, next));
                t.tp_methods =
                    methods!(PyAny { "__array__" => array } positional { "copy" => copy });
                t.tp_getset = getset!(PyAny { "index" => index; "coords" => coords; });
                t.tp_members = leak_table([
                    ffi::PyMemberDef {
                        name: c"base".as_ptr(),
                        type_code: ffi::Py_T_OBJECT_EX,
                        offset: (Instance::<Fields>::OFFSET + offset_of!(Fields, ao)) as isize,
                        flags: ffi::Py_READONLY,
                        doc: std::ptr::null(),
                    },
                    std::mem::zeroed(),
                ]);
            },
        )
    }
}

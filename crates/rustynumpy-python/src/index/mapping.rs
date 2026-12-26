//! Indexing with `arr[...]` (`mapping.c`).

use crate::array::ctors::{Memory, Requirements, Wanted, from_any, new_copy, view_as, view_memory};
use crate::array::{assign, coercion};
use crate::descr::methods::field_subset;
use crate::prelude::*;
use crate::scalar::api::from_memory;
use crate::support::convert::{int_arg, is_sequence, sequence_item};
use crate::support::{check_exact, detach_unless, foreign, to_pyerr};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::types::{PyInt, PySlice};
use rustynumpy_core::dtype::find_field;
use rustynumpy_core::index::{
    self, Index, IndexBuilder, IndexItem, IndexKind, LateSlice, Selection,
};

/// The arrays an index was made of, which must live as long as the index.
pub type Keep<'py> = SmallVec<[Arr<'py>; 2]>;

/// Hands the entries of `key` to `builder` (`prepare_index_noarray`). `shape` returns the
/// shape of what is indexed, which can change whenever an entry is converted.
pub fn push_items<'a, 'py>(
    builder: &mut IndexBuilder,
    items: &[Obj<'py>],
    shape: impl Fn() -> &'a [isize],
    keep: &mut Keep<'py>,
) -> PyResult<()> {
    for obj in items {
        let item = index_item(obj, shape().len(), keep)?;
        let is_converted = matches!(item, IndexItem::Converted(_));
        // SAFETY: arrays stay alive in `keep`.
        let pushed = unsafe { builder.push(item, shape()) };
        pushed.or_raise().map_err(|error| {
            // See `IndexItem::Converted`.
            if is_converted && error.is_instance_of::<PyValueError>(obj.py()) {
                to_pyerr(builder.indexed().invalid_index(false))
            } else {
                error
            }
        })?;
    }
    Ok(())
}

fn index_item<'py>(obj: &Obj<'py>, ndim: usize, keep: &mut Keep<'py>) -> PyResult<IndexItem> {
    let py = obj.py();
    if let Ok(int) = obj.cast_exact::<PyInt>()
        && ndim != 0
        && let Ok(value) = int_arg(int)
    {
        return Ok(IndexItem::Integer(value));
    }
    if let Ok(slice) = obj.cast::<PySlice>() {
        return Ok(slice_item(slice));
    }
    if obj.is(py.Ellipsis()) {
        return Ok(IndexItem::Ellipsis);
    }
    if obj.is_none() {
        return Ok(IndexItem::NewAxis);
    }
    if let Ok(array) = obj.cast::<PyArray>() {
        keep.push(array.clone());
        return Ok(IndexItem::Array(array.raw().detached()));
    }
    // Lists are arrays more often than not, so do not bother with the error.
    if ndim != 0
        && !obj.is_exact_instance_of::<PyList>()
        && let Ok(value) = int_arg(obj)
    {
        return Ok(IndexItem::Integer(value));
    }
    let array = from_any(obj, &Wanted::ANYTHING, 0, 0, Requirements::NONE)?.0;
    let raw = array.raw().detached();
    keep.push(array);
    Ok(IndexItem::Converted(raw))
}

fn slice_item(slice: &Bound<'_, PySlice>) -> IndexItem {
    // SAFETY: a live slice, whose bounds do not change.
    let bounds = unsafe {
        let slice = &*slice.as_ptr().cast::<ffi::PySliceObject>();
        [slice.start, slice.stop, slice.step]
    };
    // Converting anything else can fail, or run code that uses the array.
    let is_plain = bounds.iter().all(|&bound| {
        // SAFETY: live objects.
        unsafe { bound == ffi::Py_None() || ffi::PyLong_CheckExact(bound) != 0 }
    });
    if is_plain && let Ok([start, stop, step]) = unpack_slice(slice) {
        return IndexItem::Slice {
            start: Some(start),
            stop: Some(stop),
            step: Some(step),
        };
    }
    IndexItem::LateSlice(Box::new(PythonSlice(slice.clone().unbind())))
}

/// Start, stop and step of a slice. Bounds that are not given become the largest or smallest
/// numbers, which means the same.
fn unpack_slice(slice: &Bound<'_, PySlice>) -> PyResult<[isize; 3]> {
    let (mut start, mut stop, mut step) = (0, 0, 0);
    // SAFETY: a live slice and room for three numbers.
    if unsafe { ffi::PySlice_Unpack(slice.as_ptr(), &mut start, &mut stop, &mut step) } < 0 {
        return Err(PyErr::fetch(slice.py()));
    }
    Ok([start, stop, step])
}

#[derive(Debug)]
struct PythonSlice(Py<PySlice>);

impl LateSlice for PythonSlice {
    fn bounds(&self) -> rustynumpy_core::Result<[isize; 3]> {
        Python::attach(|py| unpack_slice(self.0.bind(py)).map_err(foreign))
    }
}

/// Classifies `key` (`prepare_index`). The index belongs to the shape that `shape` returns
/// afterwards.
pub fn prepare<'a, 'py>(
    shape: impl Fn() -> &'a [isize],
    key: &Obj<'py>,
    keep: &mut Keep<'py>,
) -> PyResult<Index> {
    let items: SmallVec<[Obj<'py>; 4]>;
    let items = match unpack_tuple(key)? {
        Some(tuple) => {
            items = tuple.iter().collect();
            &items[..]
        }
        None => std::slice::from_ref(key),
    };
    let mut builder = IndexBuilder::new(items.len()).or_raise()?;
    push_items(&mut builder, items, &shape, keep)?;
    builder.finish(shape()).or_raise()
}

/// The items of a tuple. Instances of subclasses are iterated over.
pub fn unpack_tuple<'py>(key: &Obj<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
    if let Ok(tuple) = key.cast_exact::<PyTuple>() {
        return Ok(Some(tuple.clone()));
    }
    if !key.is_instance_of::<PyTuple>() {
        return Ok(None);
    }
    // SAFETY: returns a new reference to a tuple or fails.
    unsafe {
        let tuple = Bound::from_owned_ptr_or_err(key.py(), ffi::PySequence_Tuple(key.as_ptr()))?;
        Ok(Some(tuple.cast_into_unchecked()))
    }
}

/// An array for a part of the memory of `slf`; of the same class unless it is an
/// intermediate result.
fn view_of<'py>(slf: &Arr<'py>, view: &RawArray, keep_class: bool) -> PyResult<Arr<'py>> {
    let own_descr;
    let descr = if view.dtype.ptr_eq(slf.dtype()) {
        slf.descr()
    } else {
        own_descr = PyDescr::from_dtype(slf.py(), &view.dtype);
        &own_descr
    };
    let class = slf.get_type();
    let memory = Memory {
        data: view.data,
        strides: Some(&view.strides),
        flags: slf.flags(),
        base: Some(slf.clone().into_any()),
        subtype: keep_class.then_some(&class),
        finalize: keep_class.then_some(slf.as_any()),
    };
    // SAFETY: the view is within the memory that `slf` keeps alive.
    unsafe { view_memory(descr, &view.shape, memory) }
}

/// Gives a new array the class of `slf`. If that is a subclass, the result is a view.
fn with_class_of<'py>(slf: &Arr<'py>, array: Arr<'py>) -> PyResult<Obj<'py>> {
    if check_exact(slf, &crate::array::ARRAY_TYPE) {
        return Ok(array.into_any());
    }
    let class = slf.get_type();
    let memory = Memory {
        data: array.data(),
        strides: Some(array.strides()),
        flags: array.flags(),
        base: Some(array.clone().into_any()),
        subtype: Some(&class),
        finalize: Some(slf.as_any()),
    };
    // SAFETY: the same memory as `array`, which is the base.
    unsafe { view_memory(array.descr(), array.dims(), memory) }.map(Bound::into_any)
}

/// `arr["field"]` and `arr[["a", "b"]]` (`_get_field_view`), `None` for other
/// indices.
fn field_view<'py>(slf: &Arr<'py>, key: &Obj<'py>) -> PyResult<Option<Arr<'py>>> {
    let py = slf.py();
    let raw = slf.raw();
    if let Ok(name) = key.cast::<PyString>() {
        let fields = raw.dtype.any_fields().unwrap_or_default();
        let found = name.to_str().ok().and_then(|name| find_field(fields, name));
        let Some(field) = found else {
            return Err(PyValueError::new_err(format!(
                "no field of name {}",
                name.to_string_lossy()
            )));
        };
        let class = slf.get_type();
        let memory = Memory {
            data: raw.data.wrapping_add(field.offset),
            strides: Some(&raw.strides),
            flags: slf.flags(),
            base: Some(slf.clone().into_any()),
            subtype: Some(&class),
            finalize: Some(slf.as_any()),
        };
        // SAFETY: fields are within the elements.
        return unsafe { view_memory(&PyDescr::from_dtype(py, &field.dtype), &raw.shape, memory) }
            .map(Some);
    }
    if key.is_instance_of::<PyTuple>() || !is_sequence(key) {
        return Ok(None);
    }
    let Some(names) = names_of(key) else {
        return Ok(None);
    };
    let dtype = field_subset(slf.descr(), &names)?;
    view_of(
        slf,
        &RawArray {
            dtype,
            ..raw.detached()
        },
        true,
    )
    .map(Some)
}

/// The items of a sequence that is not empty and has only strings in it.
fn names_of<'py>(key: &Obj<'py>) -> Option<Vec<Bound<'py, PyString>>> {
    let len = key.len().ok().filter(|&len| len != 0)?;
    (0..len)
        .map(|i| sequence_item(key, i as isize).ok()?.cast_into().ok())
        .collect()
}

/// `arr[key]` (`array_subscript`)
pub fn subscript<'py>(slf: &Arr<'py>, key: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    if slf.dtype().any_fields().is_some()
        && let Some(view) = field_view(slf, key)?
    {
        return Ok(view.into_any());
    }
    let mut keep = Keep::new();
    let mut index = prepare(|| slf.dims(), key, &mut keep)?;
    let kind = index.kind();
    if kind == IndexKind::ELLIPSIS {
        return view_as(slf, None).map(Bound::into_any);
    }
    index.convert_slices(|| slf.dims()).or_raise()?;
    let raw = slf.raw();
    let needs_api = raw.dtype.needs_api();
    match index.select(&raw).or_raise()? {
        // SAFETY: an element of the array.
        Selection::Element(item) => unsafe { from_memory(item, slf.descr(), Some(slf.as_any())) },
        Selection::View(view) => view_of(slf, &view, true).map(Bound::into_any),
        Selection::CopiedView(view) => {
            new_copy(&view_of(slf, &view, true)?, Order::Keep).map(Bound::into_any)
        }
        Selection::Masked(masked) => {
            // SAFETY: `slf` and `keep` keep the arrays alive.
            let result =
                detach_unless(py, needs_api, raw.size(), || unsafe { masked.get() }).or_raise()?;
            with_class_of(slf, PyArray::from_allocated(py, result)?)
        }
        Selection::Fancy(fancy) => {
            let size: usize = keep.iter().map(|array| array.size()).sum();
            // SAFETY: as above.
            let result =
                detach_unless(py, needs_api, size, || unsafe { fancy.get() }).or_raise()?;
            let result = PyArray::from_allocated(py, result)?;
            match fancy.in_result_order(&result.raw()) {
                Some(view) => with_class_of(slf, view_of(&result, &view, false)?),
                None => with_class_of(slf, result),
            }
        }
    }
}

/// The value as an array of the dtype of `slf`, unless it is an array already.
fn value_array<'py>(slf: &Arr<'py>, value: &Obj<'py>) -> PyResult<Arr<'py>> {
    match value.cast::<PyArray>() {
        Ok(array) => Ok(array.clone()),
        Err(_) => Ok(from_any(
            value,
            &Wanted::from(slf.dtype()),
            0,
            0,
            ArrayFlags::FORCECAST.into(),
        )?
        .0),
    }
}

/// `arr[key] = value`; `del arr[key]` is an error (`array_assign_subscript`).
pub fn assign_subscript<'py>(
    slf: &Arr<'py>,
    key: &Obj<'py>,
    value: Option<&Obj<'py>>,
) -> PyResult<()> {
    let py = slf.py();
    let Some(value) = value else {
        return Err(PyValueError::new_err("cannot delete array elements"));
    };
    slf.require_writeable("assignment destination")?;
    if slf.dtype().any_fields().is_some()
        && let Some(view) = field_view(slf, key)?
    {
        return assign::copy_object(&view, value);
    }
    let mut keep = Keep::new();
    let mut index = prepare(|| slf.dims(), key, &mut keep)?;
    let kind = index.kind();
    if kind == IndexKind::ELLIPSIS {
        return if value.is(slf) {
            Ok(())
        } else {
            assign::copy_object(slf, value)
        };
    }
    if !kind.intersects(IndexKind::FANCY | IndexKind::SCALAR_ARRAY | IndexKind::BOOL)
        && kind != IndexKind::INTEGER
        && !slf.is_base_class()
    {
        // Subclasses may have their own ideas about what is being assigned to.
        let view = slf.as_any().get_item(key)?;
        let Ok(view) = view.cast::<PyArray>() else {
            return Err(PyRuntimeError::new_err("Getitem not returning array"));
        };
        return assign::copy_object(view, value);
    }
    index.convert_slices(|| slf.dims()).or_raise()?;
    // It may have become read-only in the meantime.
    slf.require_writeable("assignment destination")?;
    let raw = slf.raw();
    match index.select(&raw).or_raise()? {
        // SAFETY: a writeable element of the array.
        Selection::Element(item) => unsafe { coercion::pack(&raw.dtype, value, item) },
        Selection::View(view) | Selection::CopiedView(view) => {
            if slf.is_base_class() {
                // SAFETY: a view of a writeable array.
                unsafe { assign::copy_object_to(&view, value) }
            } else {
                assign::copy_object(&view_of(slf, &view, true)?, value)
            }
        }
        Selection::Masked(masked) => {
            let value = value_array(slf, value)?;
            let value = value.raw();
            let needs_api = raw.dtype.needs_api() || value.dtype.needs_api();
            // SAFETY: `slf`, `keep` and `value` keep the arrays alive.
            detach_unless(py, needs_api, raw.size(), || unsafe { masked.set(&value) }).or_raise()
        }
        Selection::Fancy(fancy) => {
            if raw.dtype.has_refs() && !value.is_instance_of::<PyArray>() && is_sequence(value) {
                // SAFETY: as above; the lock is held.
                return unsafe {
                    fancy
                        .set_with(|target| assign::copy_object_to(target, value).map_err(foreign))
                        .or_raise()
                };
            }
            let value = value_array(slf, value)?;
            let value = value.raw();
            let needs_api = raw.dtype.needs_api() || value.dtype.needs_api();
            let size: usize = keep.iter().map(|array| array.size()).sum();
            let discover = coercion::discover_for_iterator(py);
            let set = || {
                // SAFETY: as above.
                unsafe { fancy.set(&value, Some(&discover)) }
            };
            detach_unless(py, needs_api, size, set).or_raise()
        }
    }
}

/// `arr[i]` through the sequence protocol, as iteration uses it (`array_item`).
pub fn item<'py>(slf: &Arr<'py>, i: isize) -> PyResult<Obj<'py>> {
    if slf.ndim() == 1 {
        let view = index::item(&slf.raw(), i).or_raise()?;
        // SAFETY: an element of the array.
        return unsafe { from_memory(view.data, slf.descr(), Some(slf.as_any())) };
    }
    row(slf, i).map(Bound::into_any)
}

/// `arr[i, ...]`, which is an array of the same class (`array_item_asarray`).
pub fn row<'py>(slf: &Arr<'py>, i: isize) -> PyResult<Arr<'py>> {
    view_of(slf, &index::item(&slf.raw(), i).or_raise()?, true)
}

/// `arr[i] = value` through the sequence protocol, which only C code uses
/// (`array_assign_item`).
pub fn assign_item<'py>(slf: &Arr<'py>, i: isize, value: Option<&Obj<'py>>) -> PyResult<()> {
    let Some(value) = value else {
        return Err(PyValueError::new_err("cannot delete array elements"));
    };
    slf.require_writeable("assignment destination")?;
    if slf.ndim() == 1 {
        let view = index::item(&slf.raw(), i).or_raise()?;
        // SAFETY: a writeable element of the array.
        return unsafe { coercion::pack(&view.dtype, value, view.data) };
    }
    assign::copy_object(&row(slf, i)?, value)
}

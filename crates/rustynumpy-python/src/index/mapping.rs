//! Indexing with `arr[...]` (`mapping.c`).

use crate::array::ctors::{
    Memory, Requirements, Wanted, as_any_array, from_any, new_copy, view_as, view_memory,
};
use crate::array::{assign, coercion};
use crate::descr::methods::field_subset;
use crate::prelude::*;
use crate::scalar::api::from_memory;
use crate::support::convert::int_arg;
use crate::support::{check_exact, detach_unless, foreign};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::types::{PyInt, PySlice};
use rustynumpy_core::dtype::{Field, Title};
use rustynumpy_core::index::{self, Index, IndexBuilder, IndexItem, IndexKind, Selection};

/// The arrays an index was made of, which must live as long as the index.
pub type Keep<'py> = SmallVec<[Arr<'py>; 2]>;

/// Hands the entries of `key` to `builder` (`prepare_index_noarray`). `ndim` is the
/// number of dimensions of what is indexed.
pub fn push_items<'py>(
    builder: &mut IndexBuilder<'_>,
    items: &[Obj<'py>],
    ndim: usize,
    keep: &mut Keep<'py>,
) -> PyResult<()> {
    for obj in items {
        let item = index_item(obj, ndim, keep)?;
        // SAFETY: arrays stay alive in `keep`.
        unsafe { builder.push(item).or_raise()? };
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
    let (mut start, mut stop, mut step) = (0, 0, 0);
    // SAFETY: a live slice and room for three numbers. Bounds that are not given
    // become the largest or smallest numbers, which means the same.
    if unsafe { ffi::PySlice_Unpack(slice.as_ptr(), &mut start, &mut stop, &mut step) } < 0 {
        return IndexItem::InvalidSlice(foreign(PyErr::fetch(slice.py())));
    }
    IndexItem::Slice {
        start: Some(start),
        stop: Some(stop),
        step: Some(step),
    }
}

/// Classifies `key` for an array of the given shape (`prepare_index`).
pub fn prepare<'py>(shape: &[isize], key: &Obj<'py>, keep: &mut Keep<'py>) -> PyResult<Index> {
    let items: SmallVec<[Obj<'py>; 4]>;
    let items = match unpack_tuple(key)? {
        Some(tuple) => {
            items = tuple.iter().collect();
            &items[..]
        }
        None => std::slice::from_ref(key),
    };
    let mut builder = IndexBuilder::new(shape, items.len()).or_raise()?;
    push_items(&mut builder, items, shape.len(), keep)?;
    builder.finish().or_raise()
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

/// Gives a new array the class of `slf`. NumPy returns a view of it if that is a
/// subclass, or if it has moved axes after making the array.
fn with_class_of<'py>(slf: &Arr<'py>, result: Allocated, moved: bool) -> PyResult<Obj<'py>> {
    let array = PyArray::from_allocated(slf.py(), result)?;
    let is_exact = check_exact(slf, &crate::array::ARRAY_TYPE);
    if is_exact && !moved {
        return Ok(array.into_any());
    }
    let class = slf.get_type();
    let memory = Memory {
        data: array.data(),
        strides: Some(array.strides()),
        flags: array.flags(),
        base: Some(array.clone().into_any()),
        subtype: (!is_exact).then_some(&class),
        finalize: (!is_exact).then_some(slf.as_any()),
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
        let found = name.to_str().ok().and_then(|name| {
            let is_called = |field: &&Field| {
                &*field.name == name
                    || matches!(&field.title, Some(Title::Str(title)) if &**title == name)
            };
            let field = crate::descr::fields(&raw.dtype)?.iter().find(is_called)?;
            Some((field.dtype.clone(), field.offset))
        });
        let Some((dtype, offset)) = found else {
            return Err(PyValueError::new_err(format!(
                "no field of name {}",
                name.to_string_lossy()
            )));
        };
        let class = slf.get_type();
        let memory = Memory {
            data: raw.data.wrapping_add(offset),
            strides: Some(&raw.strides),
            flags: slf.flags(),
            base: Some(slf.clone().into_any()),
            subtype: Some(&class),
            finalize: Some(slf.as_any()),
        };
        // SAFETY: fields are within the elements.
        return unsafe { view_memory(&PyDescr::from_dtype(py, &dtype), &raw.shape, memory) }
            .map(Some);
    }
    if key.is_instance_of::<PyTuple>() || key.is_instance_of::<PyArray>() || !is_sequence(key) {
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

fn is_sequence(obj: &Obj<'_>) -> bool {
    // SAFETY: a plain check.
    unsafe { ffi::PySequence_Check(obj.as_ptr()) != 0 }
}

/// The items of a sequence that is not empty and has only strings in it.
fn names_of<'py>(key: &Obj<'py>) -> Option<Vec<Bound<'py, PyString>>> {
    let len = key.len().ok().filter(|&len| len != 0)?;
    (0..len)
        .map(|i| sequence_item(key, i as isize).ok()?.cast_into().ok())
        .collect()
}

fn sequence_item<'py>(obj: &Obj<'py>, i: isize) -> PyResult<Obj<'py>> {
    // SAFETY: returns a new reference or fails.
    unsafe { Bound::from_owned_ptr_or_err(obj.py(), ffi::PySequence_GetItem(obj.as_ptr(), i)) }
}

/// `arr[key]` (`array_subscript`)
pub fn subscript<'py>(slf: &Arr<'py>, key: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    if slf.dtype().has_fields()
        && let Some(view) = field_view(slf, key)?
    {
        return Ok(view.into_any());
    }
    let mut keep = Keep::new();
    let mut index = prepare(slf.dims(), key, &mut keep)?;
    let kind = index.kind();
    if kind == IndexKind::ELLIPSIS {
        return view_as(slf, None).map(Bound::into_any);
    }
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
            with_class_of(slf, result, false)
        }
        Selection::Fancy(fancy) => {
            let size: usize = keep.iter().map(|array| array.size()).sum();
            // SAFETY: as above.
            let result =
                detach_unless(py, needs_api, size, || unsafe { fancy.get() }).or_raise()?;
            with_class_of(slf, result, fancy.is_transposed())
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
    if slf.dtype().has_fields()
        && let Some(view) = field_view(slf, key)?
    {
        return assign::copy_object(&view, value);
    }
    let mut keep = Keep::new();
    let mut index = prepare(slf.dims(), key, &mut keep)?;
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

/// `arr[key]` as an array, whatever the class of `arr` makes of it
/// (`array_subscript_asarray`).
pub fn subscript_as_array<'py>(slf: &Arr<'py>, key: &Obj<'py>) -> PyResult<Arr<'py>> {
    as_any_array(&subscript(slf, key)?)
}

/// The error for an index that must not be used.
pub fn unsupported_index() -> PyErr {
    PyIndexError::new_err("unsupported iterator index")
}

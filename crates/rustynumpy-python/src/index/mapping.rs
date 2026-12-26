//! Indexing with `arr[...]` (`mapping.c`).

use crate::array::ctors::{Memory, Requirements, Wanted, from_any, new_copy, view_as, view_memory};
use crate::array::{NewArray, assign, coercion, new_array};
use crate::descr::methods::field_subset;
use crate::prelude::*;
use crate::scalar::api::from_memory;
use crate::support::convert::{int_arg, is_sequence, sequence_item};
use crate::support::{check_exact, detach_unless, foreign, to_pyerr};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::types::{PyInt, PySlice};
use rustynumpy_core::dims::MAXDIMS;
use rustynumpy_core::dtype::find_field;
use rustynumpy_core::index::{
    self, Cut, Index, IndexBuilder, IndexItem, IndexKind, LateSlice, Selection, slice_indices,
};
use std::borrow::Cow;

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
    match plain_bounds(slice) {
        Some([start, stop, step]) => IndexItem::Slice {
            start: Some(start),
            stop: Some(stop),
            step: Some(step),
        },
        None => IndexItem::LateSlice(Box::new(PythonSlice(slice.clone().unbind()))),
    }
}

/// Start, stop and step of a slice if they are Python integers or not given, see
/// [`unpack_slice`]. Converting anything else can fail, or run code that uses the array.
#[inline]
fn plain_bounds(slice: &Bound<'_, PySlice>) -> Option<[isize; 3]> {
    // SAFETY: a live slice, whose bounds do not change.
    let bounds = unsafe {
        let slice = &*slice.as_ptr().cast::<ffi::PySliceObject>();
        [slice.start, slice.stop, slice.step]
    };
    let is_plain = bounds.iter().all(|&bound| {
        // SAFETY: live objects.
        unsafe { bound == ffi::Py_None() || ffi::PyLong_CheckExact(bound) != 0 }
    });
    if is_plain {
        unpack_slice(slice).ok()
    } else {
        None
    }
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

/// Classifies `key` (`prepare_index`), and calls a function with the index and the arrays it
/// was made of. The index belongs to the shape that `shape` returns then.
fn with_index<'a, 'py, R>(
    shape: impl Fn() -> &'a [isize],
    key: &Obj<'py>,
    function: impl FnOnce(&mut Index, &Keep<'py>) -> PyResult<R>,
) -> PyResult<R> {
    let items = entries(key)?;
    let mut keep = Keep::new();
    let mut builder = IndexBuilder::new(items.len()).or_raise()?;
    push_items(&mut builder, &items, &shape, &mut keep)?;
    function(builder.complete(shape()).or_raise()?, &keep)
}

/// The items of a tuple, or whatever else it is.
#[inline]
fn items_of<'a, 'py>(key: &'a Obj<'py>) -> &'a [Obj<'py>] {
    match key.cast_exact::<PyTuple>() {
        Ok(key) => key.as_slice(),
        Err(_) => std::slice::from_ref(key),
    }
}

/// The entries of an index: the items of a tuple, or whatever else it is. Instances of
/// subclasses of `tuple` are iterated over.
pub fn entries<'a, 'py>(key: &'a Obj<'py>) -> PyResult<Cow<'a, [Obj<'py>]>> {
    if key.is_instance_of::<PyTuple>() && !key.is_exact_instance_of::<PyTuple>() {
        return key.try_iter()?.collect();
    }
    Ok(Cow::Borrowed(items_of(key)))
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

/// An array of the same class for a part of `slf`.
fn cut_out<'py>(slf: &Arr<'py>, part: &Cut<'_>) -> PyResult<Arr<'py>> {
    let class = slf.get_type();
    let how = NewArray {
        subtype: Some(&class),
        base: Some(slf.clone().into_any()),
        finalize: Some(slf.as_any()),
    };
    // SAFETY: the part is within the memory that `slf` keeps alive.
    unsafe { new_array(slf.descr(), part.view(), how) }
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
    if let Ok(name) = key.cast::<PyString>() {
        let raw = slf.raw();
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
    // Only now, since reading the names can run Python code that changes the array.
    let dtype = field_subset(slf.descr(), &names)?;
    let layout = RawArray {
        dtype,
        ..slf.raw().detached()
    };
    view_of(slf, &layout, true).map(Some)
}

/// The items of a sequence that is not empty and has only strings in it.
fn names_of<'py>(key: &Obj<'py>) -> Option<Vec<Bound<'py, PyString>>> {
    let len = key.len().ok().filter(|&len| len != 0)?;
    (0..len)
        .map(|i| sequence_item(key, i as isize).ok()?.cast_into().ok())
        .collect()
}

/// The address of an element for the simplest indices: a Python integer for each dimension.
/// `None` for all others, and for integers that are out of bounds.
#[inline]
fn element_at(slf: &Arr<'_>, key: &Obj<'_>) -> Option<*mut u8> {
    let (shape, strides) = (slf.dims(), slf.strides());
    let offset = |axis: usize, index: &Obj<'_>| {
        let index = int_arg(index.cast_exact::<PyInt>().ok()?).ok()?;
        let len = shape[axis];
        let index = if index < 0 { index + len } else { index };
        (0..len)
            .contains(&index)
            .then(|| index.wrapping_mul(strides[axis]))
    };
    let offset = match key.cast_exact::<PyTuple>() {
        Err(_) if shape.len() == 1 => offset(0, key)?,
        Ok(key) if key.len() == shape.len() && !key.is_empty() => {
            let mut offsets = key.iter_borrowed().enumerate();
            offsets.try_fold(0isize, |sum, (axis, index)| {
                Some(sum.wrapping_add(offset(axis, &index)?))
            })?
        }
        _ => return None,
    };
    Some(slf.data().wrapping_offset(offset))
}

/// The part of an array that the usual indices for more than one element select: Python's
/// integers, slices with such bounds, `None` and `...`. `None` for all others, and if anything
/// is wrong with them.
#[inline]
fn part_at<'a>(slf: &'a Arr<'_>, key: &Obj<'_>) -> Option<Cut<'a>> {
    let items = items_of(key);
    // Nothing here runs other code, which could change the array.
    let mut cut = Cut::new(slf.layout());
    let mut is_element = true;
    let mut has_ellipsis = false;
    for (i, item) in items.iter().enumerate() {
        if item.is_none() {
            cut.new_axis();
            is_element = false;
        } else if item.is(item.py().Ellipsis()) {
            if has_ellipsis {
                return None;
            }
            let later = items[i + 1..].iter().filter(|item| !item.is_none());
            cut.keep(cut.remaining().checked_sub(later.count())?);
            (is_element, has_ellipsis) = (false, true);
        } else if cut.remaining() == 0 {
            return None;
        } else if let Ok(slice) = item.cast::<PySlice>() {
            let [start, stop, step] = plain_bounds(slice)?;
            cut.slice(slice_indices(Some(start), Some(stop), Some(step), cut.len()).ok()?);
            is_element = false;
        } else {
            let index = int_arg(item.cast_exact::<PyInt>().ok()?).ok()?;
            cut.integer(index).ok()?;
        }
    }
    if is_element && cut.remaining() == 0 {
        return None;
    }
    cut.keep(cut.remaining());
    (cut.ndim() <= MAXDIMS).then_some(cut)
}

/// `arr[key]` for the simplest array of several elements, and another small array as the only
/// index. `None` for all others.
fn chosen_by_array<'py>(slf: &Arr<'py>, key: &Obj<'py>) -> PyResult<Option<Arr<'py>>> {
    /// From this size on it is worth giving up the lock.
    const MAX_SIZE: usize = 500;
    match key.cast_exact::<PyArray>() {
        Ok(key) if key.size() <= MAX_SIZE && slf.is_base_class() => {
            // SAFETY: both arrays are alive and nothing changes them, as the lock is held.
            let array = unsafe { index::get_plain(&slf.layout(), &key.layout()) }.or_raise()?;
            array
                .map(|array| PyArray::from_allocated(slf.py(), array))
                .transpose()
        }
        _ => Ok(None),
    }
}

/// `arr[key]` (`array_subscript`)
pub fn subscript<'py>(slf: &Arr<'py>, key: &Obj<'py>) -> PyResult<Obj<'py>> {
    if let Some(item) = element_at(slf, key) {
        // SAFETY: an element of the array.
        return unsafe { from_memory(item, slf.descr(), Some(slf.as_any())) };
    }
    if let Some(part) = part_at(slf, key) {
        return cut_out(slf, &part).map(Bound::into_any);
    }
    if let Some(array) = chosen_by_array(slf, key)? {
        return Ok(array.into_any());
    }
    if slf.dtype().any_fields().is_some()
        && let Some(view) = field_view(slf, key)?
    {
        return Ok(view.into_any());
    }
    with_index(|| slf.dims(), key, |index, keep| part_for(slf, index, keep))
}

/// The part of an array that an index selects.
fn part_for<'py>(slf: &Arr<'py>, index: &mut Index, keep: &Keep<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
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
    if let Some(item) = element_at(slf, key) {
        // SAFETY: a writeable element of the array.
        return unsafe { coercion::pack(&slf.dtype().clone(), value, item) };
    }
    let selects_all = items_of(key).iter().all(|item| item.is(py.Ellipsis()));
    if !selects_all
        && slf.is_base_class()
        && let Some(part) = part_at(slf, key)
    {
        // SAFETY: a part of a writeable array, which `slf` keeps alive.
        return unsafe { assign::copy_object_to(&RawArray::from(part), value) };
    }
    if slf.dtype().any_fields().is_some()
        && let Some(view) = field_view(slf, key)?
    {
        return assign::copy_object(&view, value);
    }
    with_index(
        || slf.dims(),
        key,
        |index, keep| assign_to_part(slf, (key, index), keep, value),
    )
}

/// Assigns a value to the elements that an index selects, which has been made from `key`.
fn assign_to_part<'py>(
    slf: &Arr<'py>,
    (key, index): (&Obj<'py>, &mut Index),
    keep: &Keep<'py>,
    value: &Obj<'py>,
) -> PyResult<()> {
    let py = slf.py();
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
        let element = index::item(slf.layout(), i).or_raise()?.view().data;
        // SAFETY: an element of the array.
        return unsafe { from_memory(element, slf.descr(), Some(slf.as_any())) };
    }
    row(slf, i).map(Bound::into_any)
}

/// `arr[i, ...]`, which is an array of the same class (`array_item_asarray`).
pub fn row<'py>(slf: &Arr<'py>, i: isize) -> PyResult<Arr<'py>> {
    cut_out(slf, &index::item(slf.layout(), i).or_raise()?)
}

/// `arr[i] = value` through the sequence protocol, which only C code uses
/// (`array_assign_item`).
pub fn assign_item<'py>(slf: &Arr<'py>, i: isize, value: Option<&Obj<'py>>) -> PyResult<()> {
    let Some(value) = value else {
        return Err(PyValueError::new_err("cannot delete array elements"));
    };
    slf.require_writeable("assignment destination")?;
    if slf.ndim() == 1 {
        let element = index::item(slf.layout(), i).or_raise()?.view().data;
        // SAFETY: a writeable element of the array.
        return unsafe { coercion::pack(&slf.dtype().clone(), value, element) };
    }
    assign::copy_object(&row(slf, i)?, value)
}

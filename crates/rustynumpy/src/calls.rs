//! What the engine does, as safe functions. Besides the modules of the array type, this is the
//! only one with `unsafe` code: everything else in the crate is built on these functions.
//!
//! They rely on the invariants of [`ArrayView`] and [`Elements`]: the memory of an array can be
//! read as long as it is borrowed, and nobody writes to it. Only one [`Elements`] can write to
//! its memory, which no array shares.

#![allow(unsafe_code)]

use crate::args::{Axes, Call, Index, Item, Number, Operand, Reduce, Sort};
use crate::array::{check_shape, shape_of, with_axes_of};
use crate::{Array, ArrayView, DType, Elements, dtype};
use engine::alloc::Allocated;
use engine::datetime::busday::{BusdayCalendar, Roll};
use engine::datetime::error::TimeKind;
use engine::datetime::meta::DatetimeMetaData;
use engine::datetime::pyfields::{self, TimeObject};
use engine::datetimes::{TimeZone, busday};
use engine::dims::{self, Dims};
use engine::dtype::{ByteOrderChange, DTypeClass, DatetimeMeta, OpType};
use engine::environment::HostEnvironment;
use engine::error::{Error, Result};
use engine::flags::{Casting, ClipMode, CopyMode, CorrelateMode, Order, SearchSide, SortFlags};
use engine::index::{IndexBuilder, IndexItem, Subscript};
use engine::shape::Reshaped;
use engine::strings::CompareOp;
use engine::ufunc::accumulate::{AccumulateArgs, prepare_accumulate, prepare_reduceat};
use engine::ufunc::exec::{AxesList, CallArgs, CoreAxes, Input, Prepared, prepare};
use engine::ufunc::reduce::{Initial, ReduceArgs, prepare_reduce};
use engine::ufunc::reduction::ReduceAxes;
use engine::ufunc::{Literal, Ufunc};
use engine::{RawArray, TypeNum, transfer};
use rustynumpy_core as engine;
use smallvec::SmallVec;
use std::borrow::Cow;

/// Wraps a new array.
///
/// # Safety
/// All elements must have been written.
unsafe fn wrap(array: Allocated) -> Result<Array> {
    if array.dtype.has_subarray() {
        return Err(Error::type_(
            "the elements of an array cannot be arrays; its shape should have their axes",
        ));
    }
    if array.dtype.needs_api() || array.dtype.num() == TypeNum::Object {
        dtype::check(&array.dtype)?;
    }
    if array.dtype.fields().is_some() {
        clear_gaps(&array);
    }
    // SAFETY: the caller says that all elements were written, and there is nothing in between.
    // The dtype was checked.
    Ok(unsafe { Array::from_engine(array) })
}

/// Structs may have bytes that belong to no field, which are not written if the fields are
/// copied one by one. Reading them would be undefined behaviour.
fn clear_gaps(array: &Allocated) {
    /// The bytes of an element that belong to a field.
    fn mark(dtype: &engine::DType, bytes: &mut [bool]) {
        if let Some((base, _)) = dtype.subarray_info() {
            if base.itemsize() > 0 {
                bytes
                    .chunks_mut(base.itemsize())
                    .for_each(|item| mark(base, item));
            }
        } else if let Some(fields) = dtype.fields() {
            for field in fields {
                mark(
                    &field.dtype,
                    &mut bytes[field.offset..][..field.dtype.itemsize()],
                );
            }
        } else {
            bytes.fill(true);
        }
    }
    let mut is_field = vec![false; array.itemsize()];
    mark(&array.dtype, &mut is_field);
    let gaps: Vec<isize> = (0..)
        .zip(&is_field)
        .filter(|(_, is_field)| !**is_field)
        .map(|(i, _)| i)
        .collect();
    if gaps.is_empty() {
        return;
    }
    let elements = engine::raw::StridedLoop::new(&array.shape, [(array.data, &array.strides[..])]);
    let result = elements.for_each(|[data], [stride], n| {
        for i in 0..n as isize {
            for &gap in &gaps {
                // SAFETY: a byte of an element of a new array.
                unsafe { data.offset(i * stride + gap).write(0) };
            }
        }
        Ok(())
    });
    debug_assert!(result.is_ok());
}

/// Refuses to calculate with elements that need Python.
fn check_dtypes(dtypes: &[engine::DType]) -> Result<()> {
    for dtype in dtypes {
        if dtype.needs_api() || dtype.num() == TypeNum::Object {
            dtype::check(dtype)?;
        }
    }
    Ok(())
}

// ---- Copies

/// `np.array(array, dtype, order=order)`. A dtype without a size or unit gets that of the data.
pub fn copy(array: &ArrayView<'_>, dtype: Option<&DType>, order: Order) -> Result<Array> {
    let raw = array.raw();
    let dtype = match dtype {
        None => raw.dtype.clone(),
        Some(dtype) => adapt(array, dtype)?,
    };
    if dtype.has_subarray() {
        // Each element becomes an array of equal elements.
        let (shape, dtype) = with_axes_of(&raw.shape, &dtype);
        let mut expanded = raw.shape.clone();
        expanded.resize(shape.len(), 1);
        let repeated = broadcast_to(&array.reshaped(&expanded)?, &shape)?;
        return copy(&repeated, Some(&DType::new(dtype)?), order);
    }
    // SAFETY: the array can be read, and the result was written completely.
    unsafe { wrap(transfer::to_new(raw, &dtype, order)?) }
}

/// The dtype that the array gets when it is converted to one that leaves the size or the unit
/// open.
pub fn adapt(array: &ArrayView<'_>, dtype: &DType) -> Result<engine::DType> {
    let mut no_objects = |_| Err(Error::type_("there are no objects without Python"));
    // SAFETY: the array can be read.
    unsafe { engine::dtype::adapt_to_array(array.raw(), dtype.engine(), &mut no_objects) }
}

/// The value of an assignment to elements of a dtype. Python numbers are converted to it one by
/// one, with other rules than arrays: they must fit.
fn value_for<'a>(dtype: &engine::DType, value: &'a Operand<'_>) -> Result<Cow<'a, ArrayView<'a>>> {
    match value {
        Operand::Borrowed(array) => Ok(Cow::Borrowed(array)),
        Operand::Owned(array) | Operand::View(array) => Ok(Cow::Borrowed(array)),
        Operand::Number(number) if is_numeric(dtype) => {
            let mut array = Array::zeroed(&[], &DType::new(dtype.clone())?)?;
            store(array.elements_mut()?.raw_mut(), 0, *number)?;
            Ok(Cow::Owned(array.0))
        }
        Operand::Number(number) => Ok(Cow::Owned(number.array().0)),
    }
}

/// Whether [`Literal::store`] knows what to do.
fn is_numeric(dtype: &engine::DType) -> bool {
    let num = dtype.num();
    num.is_bool() || num.is_number() || num.is_datetime()
}

/// Stores a number in an element of a numeric dtype. `array` must come from
/// [`Elements::raw_mut`], and `offset` must be that of an element.
fn store(array: &RawArray, offset: isize, number: Number) -> Result<()> {
    debug_assert!(is_numeric(&array.dtype) && array.is_writeable());
    // SAFETY: an element, which may be written to.
    unsafe {
        number
            .literal()
            .store(&array.dtype, array.data.offset(offset))
    }
}

/// `array[...] = value`
pub fn assign(array: &mut Elements<'_>, value: &Operand<'_>) -> Result<()> {
    let raw = array.raw_mut();
    let value = value_for(&raw.dtype, value)?;
    // SAFETY: the value can be read, and shares no memory with the elements.
    unsafe { transfer::assign_array(raw, value.raw(), None, Casting::Unsafe) }
}

/// `np.copyto(array, value, casting, where)`
pub fn copy_to(
    array: &mut Elements<'_>,
    value: &Operand<'_>,
    casting: Casting,
    mask: Option<&ArrayView<'_>>,
) -> Result<()> {
    let raw = array.raw_mut();
    if let Some(mask) = mask
        && !mask.raw().dtype.num().is_bool()
    {
        return Err(Error::type_(format!(
            "Cannot cast array data from {:?} to dtype('bool') according to the rule 'safe'",
            mask.raw().dtype
        )));
    }
    if let Operand::Number(number) = value {
        // A number may be converted if the rule allows it for numbers of its class.
        if !engine::dtype::can_cast_pyscalar(&op_type(value), &raw.dtype, casting) {
            let from = number.literal().array_dtype();
            return Err(transfer::invalid_cast_error(
                &from, &raw.dtype, casting, true,
            ));
        }
    }
    let is_number = matches!(value, Operand::Number(_));
    let value = value_for(&raw.dtype, value)?;
    let casting = if is_number { Casting::Unsafe } else { casting };
    // SAFETY: the value and the mask can be read, and share no memory with the elements.
    unsafe { transfer::assign_array(raw, value.raw(), mask.map(ArrayView::raw), casting) }
}

/// Copies all elements in the order of both arrays, which need not have the same shape.
pub fn copy_as_flat(array: &mut Elements<'_>, value: &ArrayView<'_>, order: Order) -> Result<()> {
    // SAFETY: the value can be read, and shares no memory with the elements.
    unsafe { transfer::copy_as_flat(array.raw_mut(), value.raw(), order) }
}

// ---- Indexing

/// Converts an index for an array of this shape. The arrays in it have to live until it is used.
fn engine_index(index: &Index<'_>, shape: &[isize]) -> Result<engine::index::Index> {
    let mut builder = IndexBuilder::new(shape, index.0.len())?;
    for item in &index.0 {
        let item = match item {
            Item::Integer(i) => IndexItem::Integer(*i),
            Item::Slice(slice) => IndexItem::Slice {
                start: slice.start,
                stop: slice.stop,
                step: slice.step,
            },
            Item::Ellipsis => IndexItem::Ellipsis,
            Item::NewAxis => IndexItem::NewAxis,
            Item::Array(array) => IndexItem::Array(array.raw().clone()),
        };
        // SAFETY: arrays can be read.
        unsafe { builder.push(item)? };
    }
    builder.finish()
}

/// `array[index]`
pub fn get<'a>(array: &ArrayView<'a>, index: &Index<'_>) -> Result<ArrayView<'a>> {
    let raw = array.raw();
    let index = engine_index(index, &raw.shape)?;
    // SAFETY: the array and those in the index can be read. An element or a view of the array
    // stays within it, and new arrays are written completely.
    unsafe {
        match engine::index::get(raw, index)? {
            Subscript::Element(data) => {
                let mut element = raw.with_layout(&[], &[]);
                element.data = data;
                element.update_flags();
                Ok(array.with_raw(element))
            }
            Subscript::View(view) => Ok(array.with_raw(view)),
            Subscript::New(array) => Ok(wrap(array)?.into()),
        }
    }
}

/// The part that an index selects, as long as it consists of integers and slices.
pub fn basic_index(raw: &RawArray, index: &Index<'_>) -> Result<RawArray> {
    use engine::index::Selection;
    let mut index = engine_index(index, &raw.shape)?;
    match index.select(raw)? {
        Selection::Element(data) => {
            let mut element = raw.with_layout(&[], &[]);
            element.data = data;
            element.update_flags();
            Ok(element)
        }
        Selection::View(view) => Ok(view),
        _ => Err(Error::index(
            "only integers and ranges select a part that can be borrowed; use `set` to assign to \
             what a list or a mask selects",
        )),
    }
}

/// Assigns to the element at an offset, which must come from
/// [`IntoIndex::offset`](crate::args::IntoIndex::offset).
pub fn set_element(array: &mut Elements<'_>, offset: isize, value: &Operand<'_>) -> Result<()> {
    let raw = array.raw_mut();
    if let Operand::Number(number) = value
        && is_numeric(&raw.dtype)
    {
        return store(raw, offset, *number);
    }
    let mut element = raw.with_layout(&[], &[]);
    element.data = element.data.wrapping_offset(offset);
    element.update_flags();
    let value = value_for(&element.dtype, value)?;
    // SAFETY: one of the elements. The value can be read, and shares no memory with it.
    unsafe { transfer::assign_array(&element, value.raw(), None, Casting::Unsafe) }
}

/// `array[index] = value`
pub fn set_index(array: &mut Elements<'_>, index: &Index<'_>, value: &Operand<'_>) -> Result<()> {
    let raw = array.raw_mut();
    let index = engine_index(index, &raw.shape)?;
    let value = value_for(&raw.dtype, value)?;
    // SAFETY: the value and the arrays in the index can be read, and share no memory with the
    // elements.
    unsafe { engine::index::set(raw, index, value.raw()) }
}

/// `np.take(array, indices, axis, mode=mode)`
pub fn take(
    array: &ArrayView<'_>,
    indices: &ArrayView<'_>,
    axis: Option<isize>,
    mode: ClipMode,
) -> Result<Array> {
    // SAFETY: both can be read, and the result was written completely.
    unsafe {
        let result = engine::index::take(array.raw(), indices.raw(), axis, None, mode)?;
        wrap(result.expect("there is no `out`"))
    }
}

/// `np.put(array, indices, values, mode)`
pub fn put(
    array: &mut Elements<'_>,
    indices: &ArrayView<'_>,
    values: &Operand<'_>,
    mode: ClipMode,
) -> Result<()> {
    let raw = array.raw_mut();
    let values = value_for(&raw.dtype, values)?;
    // SAFETY: the other arrays can be read, and share no memory with the elements.
    unsafe { engine::index::put(raw, indices.raw(), values.raw(), mode) }
}

/// `np.putmask(array, mask, values)`
pub fn putmask(array: &mut Elements<'_>, mask: &ArrayView<'_>, values: &Operand<'_>) -> Result<()> {
    let raw = array.raw_mut();
    let values = value_for(&raw.dtype, values)?;
    // SAFETY: as above.
    unsafe { engine::index::putmask(raw, mask.raw(), values.raw()) }
}

/// `np.place(array, mask, values)`
pub fn place(array: &mut Elements<'_>, mask: &ArrayView<'_>, values: &Operand<'_>) -> Result<()> {
    let raw = array.raw_mut();
    let values = value_for(&raw.dtype, values)?;
    // SAFETY: as above.
    unsafe { engine::index::place(raw, mask.raw(), values.raw()) }
}

/// `np.repeat(array, repeats, axis)`
pub fn repeat(
    array: &ArrayView<'_>,
    repeats: &ArrayView<'_>,
    axis: Option<isize>,
) -> Result<Array> {
    // SAFETY: both can be read, and the result was written completely.
    unsafe { wrap(engine::index::repeat(array.raw(), repeats.raw(), axis)?) }
}

/// `np.compress(condition, array, axis)`
pub fn compress(
    array: &ArrayView<'_>,
    condition: &ArrayView<'_>,
    axis: Option<isize>,
) -> Result<Array> {
    // SAFETY: as above.
    unsafe {
        let result = engine::index::compress(array.raw(), condition.raw(), axis, None)?;
        wrap(result.expect("there is no `out`"))
    }
}

/// `np.choose(index, choices, mode=mode)`
pub fn choose(index: &ArrayView<'_>, choices: &[ArrayView<'_>], mode: ClipMode) -> Result<Array> {
    let types: Vec<_> = choices
        .iter()
        .map(|array| op_type(&Operand::Borrowed(array)))
        .collect();
    let dtype = engine::dtype::result_type(&types)?;
    let choices: Vec<RawArray> = choices.iter().map(|array| array.raw().clone()).collect();
    // SAFETY: as above.
    unsafe {
        let result = engine::index::choose(index.raw(), &choices, &dtype, None, mode)?;
        wrap(result.expect("there is no `out`"))
    }
}

/// `np.nonzero(array)`: an index array for each axis.
pub fn nonzero(array: &ArrayView<'_>) -> Result<Vec<Array>> {
    let indices = argwhere(array)?;
    let columns = (0..array.ndim()).map(|axis| {
        // SAFETY: a column of the array.
        Array(unsafe { indices.with_raw(engine::index::nonzero_column(indices.raw(), axis)) })
    });
    Ok(columns.collect())
}

/// `np.argwhere(array)`: the indices of elements that are not zero, one after the other. Not for
/// arrays without axes.
pub fn argwhere(array: &ArrayView<'_>) -> Result<Array> {
    // SAFETY: the array can be read, and the result was written completely.
    unsafe { wrap(engine::index::nonzero(array.raw())?) }
}

/// `np.ravel_multi_index(indices, dims, mode, order)`, with a mode for each dimension or one for
/// all.
pub fn ravel_multi_index(
    indices: &[ArrayView<'_>],
    dims: &[isize],
    modes: &[ClipMode],
    order: Order,
) -> Result<Array> {
    let mode = |i: usize| modes[i % modes.len()];
    let indices: Vec<Result<RawArray>> = indices
        .iter()
        .map(|array| Ok(array.raw().clone()))
        .collect();
    // SAFETY: the arrays can be read, and the result was written completely.
    unsafe {
        wrap(engine::index::ravel_multi_index(
            indices, dims, mode, order,
        )?)
    }
}

/// `np.unravel_index(indices, shape, order)`: an index array for each axis.
pub fn unravel_index(indices: &ArrayView<'_>, shape: &[isize], order: Order) -> Result<Vec<Array>> {
    check_shape(shape, 1)?;
    // SAFETY: the array can be read, and the result was written completely.
    let result = unsafe {
        let raw = indices.raw().clone();
        wrap(engine::index::unravel_index(|| Ok(raw), shape, order)?)?
    };
    let last = result.ndim() - 1;
    let parts = (0..shape.len()).map(|axis| {
        // SAFETY: a part of the array.
        Array(unsafe { result.with_raw(result.raw().index_axis(last, axis as isize)) })
    });
    Ok(parts.collect())
}

/// `array.diagonal(offset, axis1, axis2)`, a view.
pub fn diagonal<'a>(
    array: &ArrayView<'a>,
    offset: isize,
    axis1: isize,
    axis2: isize,
) -> Result<ArrayView<'a>> {
    let raw = engine::index::diagonal(array.raw(), offset, axis1, axis2)?;
    // SAFETY: some of the elements.
    Ok(unsafe { array.with_raw(raw) })
}

// ---- Shapes

/// `array.reshape(shape, order=order, copy=copy)`. One of the dimensions may be -1.
pub fn reshape<'a>(
    array: &ArrayView<'a>,
    shape: &[isize],
    order: Order,
    copy: CopyMode,
) -> Result<ArrayView<'a>> {
    // SAFETY: the array can be read. A view has the same elements.
    unsafe {
        match engine::shape::reshape(array.raw(), shape, order, copy)? {
            Reshaped::View(view) => Ok(array.with_raw(view)),
            Reshaped::Copy(copy) => Ok(wrap(copy)?.into()),
        }
    }
}

/// `array.ravel(order)`
pub fn ravel<'a>(array: &ArrayView<'a>, order: Order) -> Result<ArrayView<'a>> {
    // SAFETY: as above.
    unsafe {
        match engine::shape::ravel(array.raw(), order)? {
            Reshaped::View(view) => Ok(array.with_raw(view)),
            Reshaped::Copy(copy) => Ok(wrap(copy)?.into()),
        }
    }
}

/// `array.flatten(order)`
pub fn flatten(array: &ArrayView<'_>, order: Order) -> Result<Array> {
    // SAFETY: the array can be read, and the result was written completely.
    unsafe { wrap(engine::shape::flatten(array.raw(), order)?) }
}

/// `array.transpose(axes)`
pub fn transpose<'a>(array: &ArrayView<'a>, axes: Option<&[isize]>) -> Result<ArrayView<'a>> {
    let raw = engine::shape::transpose(array.raw(), axes)?;
    // SAFETY: the same elements.
    Ok(unsafe { array.with_raw(raw) })
}

/// `array.swapaxes(axis1, axis2)`
pub fn swap_axes<'a>(array: &ArrayView<'a>, axis1: isize, axis2: isize) -> Result<ArrayView<'a>> {
    let raw = engine::shape::swap_axes(array.raw(), axis1, axis2)?;
    // SAFETY: the same elements.
    Ok(unsafe { array.with_raw(raw) })
}

/// `array.mT`
pub fn matrix_transpose<'a>(array: &ArrayView<'a>) -> Result<ArrayView<'a>> {
    let raw = engine::shape::matrix_transpose(array.raw())?;
    // SAFETY: the same elements.
    Ok(unsafe { array.with_raw(raw) })
}

/// `array.squeeze(axes)`
pub fn squeeze<'a>(array: &ArrayView<'a>, axes: Option<&[isize]>) -> Result<ArrayView<'a>> {
    let raw = array.raw();
    let marked = axes
        .map(|axes| engine::shape::mark_axes(axes, raw.ndim()))
        .transpose()?;
    let raw = engine::shape::squeeze(raw, marked.as_deref())?;
    // SAFETY: the same elements.
    Ok(unsafe { array.with_raw(raw) })
}

/// `np.broadcast_to(array, shape)`
pub fn broadcast_to<'a>(array: &ArrayView<'a>, shape: &[isize]) -> Result<ArrayView<'a>> {
    if shape.iter().any(|&dim| dim < 0) {
        return Err(Error::value(
            "all elements of broadcast shape must be non-negative",
        ));
    }
    check_shape(shape, array.itemsize())?;
    let raw = array.raw().broadcast_to(shape).map_err(|_| {
        Error::value(format!(
            "operands could not be broadcast together with remapped shapes [original->remapped]: \
             {} and requested shape {}",
            dims::shape_string(&array.raw().shape),
            dims::shape_string(shape)
        ))
    })?;
    // SAFETY: the same elements, some of them more than once.
    Ok(unsafe { array.with_raw(raw) })
}

/// `np.lib.stride_tricks.as_strided(array, shape, strides)`, except that all elements must be
/// elements of the array.
pub fn as_strided<'a>(
    array: &ArrayView<'a>,
    shape: &[isize],
    strides: &[isize],
) -> Result<ArrayView<'a>> {
    let raw = array.raw();
    if shape.len() != strides.len() {
        return Err(Error::value("shape and strides must have the same length"));
    }
    if check_shape(shape, raw.itemsize())? > 0 {
        let is_part = is_part_of(raw, shape, strides);
        if !is_part.ok_or_else(|| Error::value("the strides are too large"))? {
            return Err(Error::value(
                "the elements of the new array have to be elements of the old one",
            ));
        }
    }
    // SAFETY: just checked.
    Ok(unsafe { array.with_raw(raw.with_layout(shape, strides)) })
}

/// Whether each element of another layout is an element of the array. `None` if this is not
/// easy to see, or the numbers are too large.
fn is_part_of(raw: &RawArray, shape: &[isize], strides: &[isize]) -> Option<bool> {
    let itemsize = raw.itemsize() as isize;
    // The distances of the elements in memory, without axes of length 1.
    let axes = |shape: &[isize], strides: &[isize]| -> Vec<(isize, isize)> {
        let axes = shape.iter().copied().zip(strides.iter().copied());
        axes.filter(|&(dim, stride)| dim > 1 && stride != 0)
            .collect()
    };
    let new = axes(shape, strides);
    let (mut low, mut high) = (0isize, 0isize);
    for &(dim, stride) in &new {
        let reach = (dim - 1).checked_mul(stride)?;
        let end = if reach < 0 { &mut low } else { &mut high };
        *end = end.checked_add(reach)?;
    }
    if raw.size() == 0 {
        return Some(false);
    }
    if raw.is_c_contiguous() || raw.is_f_contiguous() {
        // Without gaps between the elements, the bounds are enough.
        let is_aligned = new
            .iter()
            .all(|&(_, stride)| itemsize == 0 || stride % itemsize == 0);
        return Some(is_aligned && low >= 0 && high <= raw.nbytes() as isize - itemsize);
    }
    // Otherwise each new axis must be one of the old ones with the same or fewer elements.
    let mut old = axes(&raw.shape, &raw.strides);
    for &(dim, stride) in &new {
        let same = old
            .iter()
            .position(|&(len, step)| step == stride && dim <= len);
        old.swap_remove(same?);
    }
    Some(true)
}

/// `array.view(dtype)`: the same memory as elements of another dtype. If they have another
/// size, the last axis has to be contiguous.
pub fn view_as<'a>(array: &ArrayView<'a>, dtype: &DType) -> Result<ArrayView<'a>> {
    let raw = array.raw();
    let new = dtype.engine();
    if new.has_refs() || raw.dtype.has_refs() {
        return Err(Error::type_(
            "Cannot change data-type for array of references.",
        ));
    }
    let (old_size, new_size) = (raw.itemsize(), new.itemsize());
    let (mut shape, mut strides) = (raw.shape.clone(), raw.strides.clone());
    if new.is_unsized() {
        return Err(Error::type_("the new dtype has no size"));
    }
    if new.has_subarray() {
        if old_size != new_size {
            return Err(Error::value(
                "Changing the dtype to a subarray type is only supported if the total itemsize is \
                 unchanged",
            ));
        }
        let (inner, base) = with_axes_of(&[], new);
        shape.extend_from_slice(&inner);
        strides.extend(dims::c_strides(&inner, base.itemsize() as isize));
        check_shape(&shape, base.itemsize())?;
        let view = RawArray::new(raw.data, &shape, &strides, base, false);
        // SAFETY: the same bytes, all of which are initialised. No element owns anything.
        return Ok(unsafe { array.with_raw(view) });
    }
    if old_size != new_size {
        let (Some(len), Some(stride)) = (shape.last_mut(), strides.last_mut()) else {
            return Err(Error::value(
                "Changing the dtype of a 0d array is only supported if the itemsize is unchanged",
            ));
        };
        if *len != 1 && raw.size() != 0 && *stride != old_size as isize {
            return Err(Error::value(
                "To change to a dtype of a different size, the last axis must be contiguous",
            ));
        }
        if new_size < old_size {
            if new_size == 0 || !old_size.is_multiple_of(new_size) {
                return Err(Error::value(
                    "When changing to a smaller dtype, its size must be a divisor of the size of \
                     original dtype",
                ));
            }
            *len *= (old_size / new_size) as isize;
        } else {
            let bytes = *len as usize * old_size;
            if !bytes.is_multiple_of(new_size) {
                return Err(Error::value(
                    "When changing to a larger dtype, its size must be a divisor of the total \
                     size in bytes of the last axis of the array.",
                ));
            }
            *len = (bytes / new_size) as isize;
        }
        *stride = new_size as isize;
    }
    let view = RawArray::new(raw.data, &shape, &strides, new.clone(), false);
    // SAFETY: the same bytes, all of which are initialised. No element owns anything.
    Ok(unsafe { array.with_raw(view) })
}

/// `np.concatenate(arrays, axis, dtype=dtype, casting=casting)`. Without an axis, the arrays are
/// flattened.
pub fn concatenate(
    arrays: &[Operand<'_>],
    axis: Option<isize>,
    dtype: Option<&DType>,
    casting: Casting,
) -> Result<Array> {
    use engine::shape::Concatenation;
    let types: Vec<_> = arrays.iter().map(op_type).collect();
    let views: Vec<Cow<'_, ArrayView<'_>>> = arrays.iter().map(to_array).collect();
    let raws: Vec<RawArray> = views.iter().map(|array| array.raw().clone()).collect();
    let plan = Concatenation::new(&raws, &types, axis)?;
    let dtype = plan.dtype(dtype.map(DType::engine))?;
    let strides = plan.strides(dtype.itemsize());
    check_shape(plan.shape(), dtype.itemsize())?;
    let out = Allocated::with_strides(plan.shape(), &strides, dtype, false)?;
    // SAFETY: the arrays can be read, and `out` is new. It is written completely.
    unsafe {
        plan.run(&out, casting)?;
        wrap(out)
    }
}

// ---- Dtypes

/// What `np.result_type` looks at.
pub fn op_type(operand: &Operand<'_>) -> engine::dtype::OpType {
    match operand {
        Operand::Number(Number::Int(_)) => OpType::PyInt,
        Operand::Number(Number::Float(_)) => OpType::PyFloat,
        Operand::Number(Number::Complex(_)) => OpType::PyComplex,
        Operand::Borrowed(array) => OpType::Concrete(array.raw().dtype.clone()),
        Operand::Owned(array) | Operand::View(array) => OpType::Concrete(array.raw().dtype.clone()),
    }
}

/// `np.result_type(*operands)`
pub fn result_type(operands: &[Operand<'_>]) -> Result<DType> {
    let types: Vec<_> = operands.iter().map(op_type).collect();
    DType::new(engine::dtype::result_type(&types)?)
}

fn to_array<'a>(operand: &'a Operand<'_>) -> Cow<'a, ArrayView<'a>> {
    match operand {
        Operand::Borrowed(array) => Cow::Borrowed(array),
        Operand::Owned(array) | Operand::View(array) => Cow::Borrowed(array),
        Operand::Number(number) => Cow::Owned(number.array().0),
    }
}

/// The option `dtype` of a ufunc, as the engine wants it.
fn class_of(dtype: &DType) -> Result<DTypeClass> {
    let num = dtype.engine().num();
    if !engine::DType::builtin_ref(num).equiv(dtype.engine()) {
        return Err(Error::type_(
            "The `dtype` and `signature` arguments to ufuncs only select the general DType and \
             not details such as the byte order or time unit. You can avoid this error by using \
             the scalar types `np.float64` or the dtype string notation.",
        ));
    }
    Ok(DTypeClass::Num(num))
}

// ---- Ufuncs

/// The numbers among the operands, in a form that the engine can borrow.
type Literals = SmallVec<[Option<Literal>; 2]>;

fn literals(operands: &[Operand<'_>]) -> Literals {
    let literal = |operand: &Operand<'_>| match operand {
        Operand::Number(number) => Some(number.literal()),
        _ => None,
    };
    operands.iter().map(literal).collect()
}

fn inputs<'a>(operands: &'a [Operand<'_>], literals: &'a Literals) -> SmallVec<[Input<'a>; 2]> {
    operands
        .iter()
        .zip(literals)
        .map(|(operand, literal)| input(operand, literal))
        .collect()
}

fn input<'a>(operand: &'a Operand<'_>, literal: &'a Option<Literal>) -> Input<'a> {
    match operand {
        Operand::Borrowed(array) => Input::Array(array.raw()),
        Operand::Owned(array) | Operand::View(array) => Input::Array(array.raw()),
        Operand::Number(_) => Input::Literal(literal.as_ref().expect("made for this number")),
    }
}

/// Calls a ufunc with its default options.
pub fn ufunc(ufunc: &Ufunc, operands: &[Operand<'_>]) -> Result<Results> {
    let literals = literals(operands);
    let inputs = inputs(operands, &literals);
    let prepared = prepare(ufunc, &CallArgs::new(&inputs))?;
    check_dtypes(prepared.dtypes())?;
    // SAFETY: the inputs can be read.
    unsafe { finish(prepared) }
}

/// The same for operands that are borrowed.
fn ufunc_ref(ufunc: &Ufunc, operands: &[&Operand<'_>; 2]) -> Result<Results> {
    let literal = |operand: &Operand<'_>| match operand {
        Operand::Number(number) => Some(number.literal()),
        _ => None,
    };
    let literals = operands.map(literal);
    let inputs = [
        input(operands[0], &literals[0]),
        input(operands[1], &literals[1]),
    ];
    let prepared = prepare(ufunc, &CallArgs::new(&inputs))?;
    check_dtypes(prepared.dtypes())?;
    // SAFETY: the inputs can be read.
    unsafe { finish(prepared) }
}

/// The results of a ufunc.
pub type Results = SmallVec<[Array; 1]>;

/// # Safety
/// There must be no `where_`, or else an output for each result. For the rest, see
/// [`Prepared::run`].
unsafe fn finish(prepared: Prepared<'_>) -> Result<Results> {
    // SAFETY: passed on. Without a mask, all elements are written.
    unsafe {
        prepared
            .run()?
            .into_iter()
            .flatten()
            .map(|array| wrap(array))
            .collect()
    }
}

/// Calls a ufunc with one result. This takes the memory of an operand that was given away, if
/// possible: large new arrays take more time to get their memory than to compute.
pub fn ufunc_one(function: &Ufunc, operands: &mut [Operand<'_>]) -> Result<Array> {
    for i in 0..operands.len() {
        if let Operand::Owned(array) = &mut operands[i]
            && array.is_reusable()
            && let Some(result) = replace_operand(function, operands, i)?
        {
            return Ok(result);
        }
    }
    let mut results = ufunc(function, operands)?;
    Ok(results.pop().expect("a ufunc with one result"))
}

/// Writes the result of a ufunc to one of its operands, if that has the right shape and dtype.
fn replace_operand(ufunc: &Ufunc, operands: &mut [Operand<'_>], i: usize) -> Result<Option<Array>> {
    let Operand::Owned(target) = &operands[i] else {
        return Ok(None);
    };
    let shape = &target.raw().shape;
    let has_same_shape = |operand: &Operand<'_>| match operand {
        Operand::Number(_) => true,
        Operand::Borrowed(array) => array.ndim() == 0 || array.raw().shape == *shape,
        Operand::Owned(array) | Operand::View(array) => {
            array.ndim() == 0 || array.raw().shape == *shape
        }
    };
    if ufunc.signature.is_some()
        || !operands.iter().all(has_same_shape)
        || !has_result(ufunc, operands, &target.raw().dtype)?
    {
        return Ok(None);
    }
    let nothing = Operand::Number(Number::Int(0));
    let Operand::Owned(mut target) = std::mem::replace(&mut operands[i], nothing) else {
        unreachable!("just checked");
    };
    {
        let mut elements = target.elements_mut()?;
        let target = elements.raw_mut();
        let literals = literals(operands);
        let mut inputs = inputs(operands, &literals);
        inputs[i] = Input::Array(target);
        // SAFETY: the inputs can be read. Those that are not the output share no memory with
        // it. The engine makes a copy if the loop could read elements that it has overwritten.
        unsafe { call(ufunc, &inputs, &[Some(target)], &Call::default())? };
    }
    Ok(Some(target.into_owned()))
}

/// Calls a ufunc that writes its results to memory that nobody else uses.
pub fn ufunc_into(
    ufunc: &Ufunc,
    operands: &[Operand<'_>],
    targets: &mut [crate::ArrayViewMut<'_>],
    options: &Call,
) -> Result<()> {
    let outputs: SmallVec<[_; 2]> = targets
        .iter_mut()
        .map(|target| Some(target.raw_mut()))
        .collect();
    let literals = literals(operands);
    // SAFETY: the inputs can be read, and the outputs share no memory with them.
    unsafe { call(ufunc, &inputs(operands, &literals), &outputs, options)? };
    Ok(())
}

/// `ufunc(target, *others, out=target)`: replaces the elements of an array.
pub fn update(
    ufunc: &Ufunc,
    target: &mut Elements<'_>,
    others: &[Operand<'_>],
    options: &Call,
) -> Result<()> {
    let target = target.raw_mut();
    let literals = literals(others);
    let mut operands: SmallVec<[Input<'_>; 2]> = smallvec::smallvec![Input::Array(target)];
    operands.extend(inputs(others, &literals));
    // SAFETY: the inputs can be read. Those that are not the output share no memory with it. The
    // engine makes a copy if the loop could read elements that it has overwritten already.
    unsafe { call(ufunc, &operands, &[Some(target)], options)? };
    Ok(())
}

/// Calls a ufunc with options.
pub fn ufunc_with(ufunc: &Ufunc, operands: &[Operand<'_>], options: &Call) -> Result<Results> {
    let literals = literals(operands);
    let inputs = inputs(operands, &literals);
    let Some(mask) = &options.where_ else {
        // SAFETY: the inputs can be read.
        return unsafe { call(ufunc, &inputs, &[], options) };
    };
    // Elements that the mask leaves out are zero.
    let signature = signature(ufunc, options)?;
    let args = CallArgs {
        signature: &signature,
        casting: options.casting.engine(),
        where_: Some(mask.raw()),
        ..CallArgs::new(&inputs)
    };
    let prepared = prepare(ufunc, &args)?;
    check_dtypes(prepared.dtypes())?;
    let shapes: SmallVec<[&[isize]; 4]> = operands
        .iter()
        .filter_map(|operand| match operand {
            Operand::Borrowed(array) => Some(&array.raw().shape[..]),
            Operand::Owned(array) | Operand::View(array) => Some(&array.raw().shape[..]),
            Operand::Number(_) => None,
        })
        .chain([&mask.raw().shape[..]])
        .collect();
    let shape = dims::broadcast_shapes(&shapes)?;
    let mut results = Results::new();
    for dtype in &prepared.dtypes()[ufunc.nin..] {
        let dtype = DType::new(dtype.clone())?;
        results.push(Array::zeroed_in(&shape, &dtype, options.order.engine())?);
    }
    let mut targets = SmallVec::<[_; 1]>::new();
    for result in &mut results {
        targets.push(result.elements_mut()?);
    }
    ufunc_into(ufunc, operands, &mut targets, options)?;
    drop(targets);
    Ok(results)
}

/// `dtype=`: the class of all outputs.
fn signature(ufunc: &Ufunc, options: &Call) -> Result<SmallVec<[Option<DTypeClass>; 3]>> {
    let Some(dtype) = options.dtype.get()? else {
        return Ok(SmallVec::new());
    };
    let class = class_of(dtype)?;
    Ok((0..ufunc.nargs())
        .map(|i| (i >= ufunc.nin).then_some(class))
        .collect())
}

/// `axes=`: a list of axes for each operand.
struct AxesOfOperands<'a>(&'a [Vec<isize>]);

impl AxesList for AxesOfOperands<'_> {
    fn len(&self) -> Result<usize> {
        Ok(self.0.len())
    }

    fn tuple_len(&self, operand: usize) -> Option<usize> {
        self.0.get(operand).map(Vec::len)
    }

    fn axis(&self, operand: usize, index: usize) -> Result<i32> {
        core_axis(self.0[operand][index])
    }
}

fn core_axis(axis: isize) -> Result<i32> {
    // Python's error for such numbers is about the C type.
    i32::try_from(axis).map_err(|_| Error::overflow("the axis is too large"))
}

/// # Safety
/// The inputs must be readable, and nobody else may use the outputs. If there is a mask, there
/// must be an output for each result.
unsafe fn call(
    ufunc: &Ufunc,
    inputs: &[Input<'_>],
    outputs: &[Option<&RawArray>],
    options: &Call,
) -> Result<Results> {
    let axis = || core_axis(options.axis.unwrap_or(-1));
    let axes = options.axes.as_deref().map(AxesOfOperands);
    let args = CallArgs {
        outputs,
        where_: options.where_.as_ref().map(|mask| mask.raw()),
        signature: &signature(ufunc, options)?,
        casting: options.casting.engine(),
        order: options.order.engine(),
        axes: match (&axes, options.axis) {
            (Some(axes), _) => CoreAxes::Axes(axes),
            (None, Some(_)) => CoreAxes::Axis(&axis),
            (None, None) => CoreAxes::Default,
        },
        keepdims: options.keepdims.then_some(true),
        ..CallArgs::new(inputs)
    };
    let prepared = prepare(ufunc, &args)?;
    check_dtypes(prepared.dtypes())?;
    // SAFETY: passed on.
    unsafe { finish(prepared) }
}

/// Finds out whether the results of a ufunc have this dtype.
pub fn has_result(ufunc: &Ufunc, operands: &[Operand<'_>], dtype: &engine::DType) -> Result<bool> {
    let literals = literals(operands);
    let inputs = inputs(operands, &literals);
    let prepared = prepare(ufunc, &CallArgs::new(&inputs))?;
    Ok(prepared.dtypes()[ufunc.nin..]
        .iter()
        .all(|result| result.ptr_eq(dtype)))
}

/// `axis=` of reductions.
fn reduce_axes(axes: &Axes) -> ReduceAxes<'_> {
    match axes.list() {
        None => ReduceAxes::All,
        Some([axis]) => ReduceAxes::One(*axis),
        Some(axes) => ReduceAxes::Several(axes),
    }
}

/// `ufunc.reduce(array, ...)`
pub fn reduce(ufunc: &Ufunc, array: &ArrayView<'_>, options: &Reduce) -> Result<Array> {
    match reduction(ufunc, array, None, options)? {
        // SAFETY: a reduction writes every element.
        Some(result) => unsafe { wrap(result) },
        None => unreachable!("there is no `out`"),
    }
}

/// `ufunc.reduce(array, out=target, ...)`
pub fn reduce_into(
    ufunc: &Ufunc,
    array: &ArrayView<'_>,
    target: &mut Elements<'_>,
    options: &Reduce,
) -> Result<()> {
    reduction(ufunc, array, Some(target), options)?;
    Ok(())
}

fn reduction(
    ufunc: &Ufunc,
    array: &ArrayView<'_>,
    target: Option<&mut Elements<'_>>,
    options: &Reduce,
) -> Result<Option<Allocated>> {
    let initial = options.initial.as_ref().map(single_literal).transpose()?;
    let args = ReduceArgs {
        axes: reduce_axes(&options.axis),
        dtype: options.dtype.get()?.map(class_of).transpose()?,
        out: target.map(Elements::raw_mut),
        keepdims: options.keepdims,
        initial: initial.as_ref().map_or(Initial::Default, Initial::Literal),
        where_: options.where_.as_ref().map(|mask| mask.raw()),
        ..ReduceArgs::new(array.raw())
    };
    let prepared = prepare_reduce(ufunc, &args)?;
    check_dtypes(prepared.dtypes())?;
    // SAFETY: the array and the mask can be read, and share no memory with the target.
    unsafe { prepared.run() }
}

/// A number that was given as an option, perhaps as an array with one element.
fn single_literal(value: &crate::args::Single) -> Result<Literal> {
    use crate::args::Single;
    let array = match value {
        Single::Number(number) => return Ok(number.literal()),
        Single::Array(array) => array,
    };
    let num = array.raw().dtype.num();
    if num.is_bool() || num.is_unsigned() {
        Ok(Literal::int(array.item::<u64>()?.into()))
    } else if num.is_integer() {
        Ok(Literal::int(array.item::<i64>()?.into()))
    } else if num.is_float() {
        Ok(Literal::float(array.item()?))
    } else if num.is_complex() {
        Ok(Literal::complex(array.item()?))
    } else {
        Err(Error::type_(format!(
            "a value of {:?} is not supported here, only numbers",
            array.dtype()
        )))
    }
}

/// `ufunc.accumulate(array, axis, dtype)`
pub fn accumulate(
    ufunc: &Ufunc,
    array: &ArrayView<'_>,
    axis: isize,
    dtype: Option<&DType>,
) -> Result<Array> {
    let args = AccumulateArgs {
        axes: ReduceAxes::One(axis),
        dtype: dtype.map(class_of).transpose()?,
        ..AccumulateArgs::new(array.raw())
    };
    let prepared = prepare_accumulate(ufunc, &args)?;
    check_dtypes(prepared.dtypes())?;
    // SAFETY: the array can be read, and the result was written completely.
    unsafe { wrap(prepared.run()?.expect("there is no `out`")) }
}

/// `ufunc.reduceat(array, indices, axis, dtype)`
pub fn reduceat(
    ufunc: &Ufunc,
    array: &ArrayView<'_>,
    indices: &[isize],
    axis: isize,
    dtype: Option<&DType>,
) -> Result<Array> {
    let args = AccumulateArgs {
        axes: ReduceAxes::One(axis),
        dtype: dtype.map(class_of).transpose()?,
        ..AccumulateArgs::new(array.raw())
    };
    let prepared = prepare_reduceat(ufunc, &args, indices)?;
    check_dtypes(prepared.dtypes())?;
    // SAFETY: as above.
    unsafe { wrap(prepared.run()?.expect("there is no `out`")) }
}

/// `ufunc.at(array, index, other)`
pub fn at(
    ufunc: &Ufunc,
    array: &mut Elements<'_>,
    index: &Index<'_>,
    other: Option<&Operand<'_>>,
) -> Result<()> {
    let raw = array.raw_mut();
    let other = other.map(to_array);
    let prepared = engine::ufunc::at::prepare_at(ufunc, raw, other.as_deref().map(ArrayView::raw))?;
    if prepared.needs_host() {
        dtype::check(&raw.dtype)?;
        other
            .as_deref()
            .map_or(Ok(()), |other| dtype::check(&other.raw().dtype))?;
    }
    let index = engine_index(index, &raw.shape)?;
    // SAFETY: only we have the elements. The other arrays can be read, and share no memory with
    // them.
    unsafe { prepared.run(index) }
}

// ---- Sorting and searching

fn sort_flags(options: &Sort) -> SortFlags {
    let mut flags = SortFlags::NONE;
    flags.set(SortFlags::STABLE, options.stable);
    flags.set(SortFlags::DESCENDING, options.descending);
    flags
}

/// The array with its fields in the order in which they are to be compared.
fn in_field_order<'a>(raw: &'a RawArray, order: &[String]) -> Result<Cow<'a, RawArray>> {
    if order.is_empty() {
        return Ok(Cow::Borrowed(raw));
    }
    let names: Vec<&str> = order.iter().map(String::as_str).collect();
    let dtype = engine::select::with_field_order(&raw.dtype, &names)?;
    Ok(Cow::Owned(RawArray {
        dtype,
        ..raw.clone()
    }))
}

/// `array.sort(...)`
pub fn sort(array: &mut Elements<'_>, axis: isize, options: &Sort) -> Result<()> {
    let raw = in_field_order(array.raw_mut(), &options.order)?;
    // SAFETY: only we have the elements.
    unsafe { engine::select::sort(&raw, axis, sort_flags(options)) }
}

/// `array.argsort(...)`, flattened if there is no axis.
pub fn argsort(array: &ArrayView<'_>, axis: Option<isize>, options: &Sort) -> Result<Array> {
    let raw = in_field_order(array.raw(), &options.order)?;
    // SAFETY: the array can be read, and the result was written completely.
    unsafe { wrap(engine::select::argsort(&raw, axis, sort_flags(options))?) }
}

/// `array.partition(kth, axis)`
pub fn partition(array: &mut Elements<'_>, kth: &ArrayView<'_>, axis: isize) -> Result<()> {
    // SAFETY: only we have the elements, and `kth` can be read.
    unsafe { engine::select::partition(array.raw_mut(), kth.raw(), axis) }
}

/// `array.argpartition(kth, axis)`, flattened if there is no axis.
pub fn argpartition(
    array: &ArrayView<'_>,
    kth: &ArrayView<'_>,
    axis: Option<isize>,
) -> Result<Array> {
    // SAFETY: the arrays can be read, and the result was written completely.
    unsafe { wrap(engine::select::argpartition(array.raw(), kth.raw(), axis)?) }
}

/// `np.lexsort(keys, axis)`
pub fn lexsort(keys: &[ArrayView<'_>], axis: isize) -> Result<Array> {
    let keys: Vec<&RawArray> = keys.iter().map(ArrayView::raw).collect();
    // SAFETY: as above.
    unsafe { wrap(engine::select::lexsort(&keys, axis)?) }
}

/// `array.searchsorted(keys, side, sorter)`
pub fn searchsorted(
    array: &ArrayView<'_>,
    keys: &ArrayView<'_>,
    side: SearchSide,
    sorter: Option<&ArrayView<'_>>,
) -> Result<Array> {
    let common = engine::select::search_dtype(&array.raw().dtype, &keys.raw().dtype);
    dtype::check(&common)?;
    let sorter = sorter.map(ArrayView::raw);
    // SAFETY: as above.
    unsafe {
        wrap(engine::select::searchsorted(
            array.raw(),
            keys.raw(),
            side,
            sorter,
        )?)
    }
}

/// `array.argmax(axis, keepdims=keepdims)`
pub fn argmax(array: &ArrayView<'_>, axis: Option<isize>, keepdims: bool) -> Result<Array> {
    // SAFETY: as above.
    unsafe {
        let result = engine::select::argmax(array.raw(), axis, None, keepdims)?;
        wrap(result.expect("there is no `out`"))
    }
}

/// `array.argmin(axis, keepdims=keepdims)`
pub fn argmin(array: &ArrayView<'_>, axis: Option<isize>, keepdims: bool) -> Result<Array> {
    // SAFETY: as above.
    unsafe {
        let result = engine::select::argmin(array.raw(), axis, None, keepdims)?;
        wrap(result.expect("there is no `out`"))
    }
}

/// `np.count_nonzero(array)`
pub fn count_nonzero(array: &ArrayView<'_>) -> Result<usize> {
    // SAFETY: the array can be read.
    unsafe { engine::select::count_nonzero(array.raw()) }
}

/// The different elements of an array in no particular order, or `None` if there is no such
/// function for the dtype.
pub fn unique_hash(array: &ArrayView<'_>, equal_nan: bool) -> Result<Option<Array>> {
    // SAFETY: the array can be read, and the result was written completely.
    unsafe {
        let result = engine::select::unique_hash(array.raw(), equal_nan)?;
        result.map(|array| wrap(array)).transpose()
    }
}

/// `np.where(condition, x, y)`
pub fn where_(condition: &ArrayView<'_>, x: &Operand<'_>, y: &Operand<'_>) -> Result<Array> {
    let dtype = engine::dtype::result_type(&[op_type(x), op_type(y)])?;
    dtype::check(&dtype)?;
    let (x, y) = (value_for(&dtype, x)?, value_for(&dtype, y)?);
    let shapes = [condition, &*x, &*y].map(|array| &array.raw().shape[..]);
    check_shape(&dims::broadcast_shapes(&shapes)?, dtype.itemsize())?;
    // SAFETY: the arrays can be read, and the result was written completely.
    unsafe {
        wrap(engine::conditional::choose(
            condition.raw(),
            x.raw(),
            y.raw(),
            &dtype,
        )?)
    }
}

// ---- Products

/// `np.dot(a, b)`
pub fn dot(a: &ArrayView<'_>, b: &ArrayView<'_>) -> Result<Array> {
    // SAFETY: the arrays can be read, and the result was written completely.
    unsafe { wrap(engine::products::dot(a.raw(), b.raw())?) }
}

/// `np.inner(a, b)`
pub fn inner(a: &ArrayView<'_>, b: &ArrayView<'_>) -> Result<Array> {
    // SAFETY: as above.
    unsafe { wrap(engine::products::inner(a.raw(), b.raw())?) }
}

/// `np.vdot(a, b)`
pub fn vdot(a: &ArrayView<'_>, b: &ArrayView<'_>) -> Result<Array> {
    // SAFETY: as above.
    unsafe { wrap(engine::products::vdot(a.raw(), b.raw())?) }
}

/// `np.correlate(a, v, mode)`
pub fn correlate(a: &ArrayView<'_>, v: &ArrayView<'_>, mode: CorrelateMode) -> Result<Array> {
    // SAFETY: as above.
    unsafe { wrap(engine::products::correlate(a.raw(), v.raw(), mode)?) }
}

/// `np.einsum(subscripts, *operands)`, as a single step.
pub fn einsum<'a>(
    subscripts: &str,
    operands: &[ArrayView<'a>],
    dtype: Option<&DType>,
    order: Order,
    casting: Casting,
) -> Result<ArrayView<'a>> {
    use engine::einsum::{Options, Sum};
    let raws: Vec<RawArray> = operands.iter().map(|array| array.raw().clone()).collect();
    let options = Options {
        dtype: dtype.map(DType::engine),
        order,
        casting,
        out: None,
    };
    // SAFETY: the operands can be read. A view is one of the only operand, and a new array was
    // written completely.
    unsafe {
        match engine::einsum::einsum(subscripts.as_bytes(), &raws, options)? {
            Sum::View(view) => Ok(operands[0].with_raw(view)),
            Sum::New(array) => Ok(wrap(array)?.into()),
            Sum::Written => unreachable!("there is no `out`"),
        }
    }
}

// ---- Others

/// `np.bincount(values, weights, minlength)`
pub fn bincount(
    values: &ArrayView<'_>,
    weights: Option<&ArrayView<'_>>,
    minlength: isize,
) -> Result<Array> {
    // SAFETY: the arrays can be read, and the result was written completely.
    unsafe {
        wrap(engine::compiled::bincount(
            values.raw(),
            weights.map(ArrayView::raw),
            minlength,
        )?)
    }
}

/// Whether an array of floats increases (1), decreases (-1), or neither (0).
pub fn monotonicity(bins: &ArrayView<'_>) -> Result<i32> {
    // SAFETY: the array can be read.
    unsafe { engine::compiled::monotonicity(bins.raw()) }
}

/// `np.packbits(array, axis, bitorder)`
pub fn packbits(
    array: &ArrayView<'_>,
    axis: Option<isize>,
    order: engine::compiled::BitOrder,
) -> Result<Array> {
    // SAFETY: the array can be read, and the result was written completely.
    unsafe { wrap(engine::compiled::packbits(array.raw(), axis, order)?) }
}

/// `np.unpackbits(array, axis, count, bitorder)`
pub fn unpackbits(
    array: &ArrayView<'_>,
    axis: Option<isize>,
    count: Option<isize>,
    order: engine::compiled::BitOrder,
) -> Result<Array> {
    // SAFETY: as above.
    unsafe {
        wrap(engine::compiled::unpackbits(
            array.raw(),
            axis,
            count,
            order,
        )?)
    }
}

/// `np.interp(x, xp, fp, left, right)` for `f64` or complex values.
pub fn interp<T: engine::compiled::Ordinate>(
    x: &ArrayView<'_>,
    xp: &ArrayView<'_>,
    fp: &ArrayView<'_>,
    left: Option<T>,
    right: Option<T>,
) -> Result<Array> {
    // SAFETY: as above.
    unsafe {
        wrap(engine::compiled::interp(
            x.raw(),
            xp.raw(),
            fp.raw(),
            left,
            right,
        )?)
    }
}

/// Fills an array with a range: `array[0]`, `array[1]`, and then with the same distance.
pub fn arange(start: f64, stop: f64, step: f64, dtype: &DType) -> Result<Array> {
    // SAFETY: the result was written completely.
    unsafe { wrap(engine::creation::arange(start, stop, step, dtype.engine())?) }
}

/// `np.fromstring(text, dtype, count, sep)`, for text.
pub fn from_text(
    text: &[u8],
    dtype: &DType,
    count: Option<usize>,
    separator: &str,
) -> Result<Array> {
    let (array, _) =
        engine::creation::from_text(text, dtype.engine(), count, separator.as_bytes())?;
    // SAFETY: the result was written completely.
    unsafe { wrap(array) }
}

/// `np.array_equal(a, b)`: whether the shapes are the same, and all elements are equal.
pub fn array_equal(a: &Operand<'_>, b: &Operand<'_>) -> Result<bool> {
    let (x, y) = (to_array(a), to_array(b));
    if x.raw().shape != y.raw().shape {
        return Ok(false);
    }
    let equal = equal(a, b, true)?;
    let all = reduce(
        crate::ufunc::LOGICAL_AND.engine(),
        &equal,
        &Reduce::default(),
    )?;
    Ok(count_nonzero(&all)? > 0)
}

/// `a == b`, element by element, or `a != b` if `expected` is false (`array_richcompare`).
///
/// Unlike the ufuncs, this compares structured arrays, and elements without a common dtype are
/// not equal.
pub fn equal(a: &Operand<'_>, b: &Operand<'_>, expected: bool) -> Result<Array> {
    let is_void = |operand: &Operand<'_>| match op_type(operand) {
        OpType::Concrete(dtype) => dtype.num() == TypeNum::Void,
        _ => false,
    };
    match (is_void(a), is_void(b)) {
        (false, false) => {}
        (true, true) => return equal_voids(&to_array(a), &to_array(b), expected),
        _ => {
            return Err(Error::type_(
                "Cannot compare structured or void to non-void arrays.",
            ));
        }
    }
    let function = match expected {
        true => crate::ufunc::EQUAL.engine(),
        false => crate::ufunc::NOT_EQUAL.engine(),
    };
    match ufunc_ref(function, &[a, b]) {
        Ok(mut results) => Ok(results.pop().expect("there is one result")),
        Err(error) if is_without_loop(&error) => {
            filled_with_bool(&broadcast_shape(&[&to_array(a), &to_array(b)])?, !expected)
        }
        Err(error) => Err(error),
    }
}

/// Whether a ufunc failed because it has no loop for these dtypes.
fn is_without_loop(error: &Error) -> bool {
    matches!(
        error.ufunc_details(),
        Some(engine::error::UFuncError::NoLoop { .. })
    )
}

/// A new array of booleans that are all the same.
fn filled_with_bool(shape: &[isize], value: bool) -> Result<Array> {
    let mut result = Array::zeroed(shape, &crate::dtype::bool)?;
    if value {
        assign(
            &mut *result.elements_mut()?,
            &Operand::Number(Number::Int(1)),
        )?;
    }
    Ok(result)
}

/// Compares elements that have fields, or are only bytes (`_void_compare`).
fn equal_voids(a: &ArrayView<'_>, b: &ArrayView<'_>, expected: bool) -> Result<Array> {
    let (Some(a_fields), Some(b_fields)) = (a.raw().dtype.fields(), b.raw().dtype.fields()) else {
        if a.raw().dtype.fields().is_some() || b.raw().dtype.fields().is_some() {
            return Err(Error::type_(
                "Cannot compare structured with unstructured void arrays. (unreachable error, \
                 please report to NumPy devs.)",
            ));
        }
        if a.itemsize() != b.itemsize() {
            return Err(Error::type_(
                "cannot compare unstructured voids of different length. Use bytes to compare. \
                 (This may return array of False in the future.)",
            ));
        }
        let op = match expected {
            true => CompareOp::Eq,
            false => CompareOp::Ne,
        };
        // SAFETY: the arrays can be read, and the result was written completely.
        return unsafe {
            let result = engine::strings::compare_arrays(a.raw(), b.raw(), op, false)?;
            wrap(result.expect("both are of the same type"))
        };
    };
    if engine::dtype::promote_types(&a.raw().dtype, &b.raw().dtype).is_err() {
        return Err(Error::type_(
            "Cannot compare structured arrays unless they have a common dtype.  I.e. \
             `np.result_type(arr1, arr2)` must be defined.",
        ));
    }
    let ndim = a.ndim().max(b.ndim());
    // All fields have to be equal, or one of them different.
    let combine = match expected {
        true => crate::ufunc::LOGICAL_AND.engine(),
        false => crate::ufunc::LOGICAL_OR.engine(),
    };
    let mut result: Option<Array> = None;
    for (a_field, b_field) in a_fields.iter().zip(b_fields) {
        let (a, b) = (field(a, &a_field.name)?, field(b, &b_field.name)?);
        let mut fields_equal = equal(&Operand::Borrowed(&a), &Operand::Borrowed(&b), expected)?;
        if fields_equal.ndim() > ndim {
            // So do all elements of a subarray.
            let axes: Vec<usize> = (ndim..fields_equal.ndim()).collect();
            fields_equal = reduce(combine, &fields_equal, &Reduce::new().axis(axes))?;
        }
        result = Some(match result {
            Some(result) => {
                let operands = [
                    &Operand::Borrowed(&result),
                    &Operand::Borrowed(&fields_equal),
                ];
                ufunc_ref(combine, &operands)?
                    .pop()
                    .expect("there is one result")
            }
            None => fields_equal,
        });
    }
    match result {
        Some(result) => Ok(result),
        // Without fields everything is equal.
        None => filled_with_bool(&broadcast_shape(&[a, b])?, expected),
    }
}

/// `array[name]`, a view.
pub fn field<'a>(array: &ArrayView<'a>, name: &str) -> Result<ArrayView<'a>> {
    let raw = engine::index::field(array.raw(), name)?;
    // SAFETY: a part of each element.
    Ok(unsafe { array.with_raw(raw) })
}

/// `np.broadcast(*arrays).shape`, for any number of arrays.
pub fn broadcast_shape(arrays: &[&ArrayView<'_>]) -> Result<Dims> {
    let raws: Vec<&RawArray> = arrays.iter().map(|array| array.raw()).collect();
    let (first, others) = raws.split_at(raws.len().min(32));
    let mut shape = engine::index::broadcast(first)?;
    for others in others.chunks(31) {
        let before = raws[0].with_layout(&shape, &dims::c_strides(&shape, 0));
        let arrays: Vec<&RawArray> = std::iter::once(&before)
            .chain(others.iter().copied())
            .collect();
        shape = engine::index::broadcast(&arrays)?;
    }
    Ok(shape)
}

/// The strings of an array of strings of any length, in C order. Missing ones have the text that
/// NumPy converts them to.
pub fn strings(array: &ArrayView<'_>) -> Vec<String> {
    let info = array
        .raw()
        .dtype
        .vstring_info()
        .expect("strings of any length");
    let mut strings = Vec::with_capacity(array.size());
    array.for_each_element(|item| {
        // SAFETY: a valid element, that nobody changes while the array is borrowed.
        let text = unsafe { engine::vstring::get(item) };
        strings.push(text.unwrap_or(info.missing_text()).to_owned());
    });
    strings
}

/// An array of strings of any length. `None` stands for missing ones.
pub fn of_strings<'s>(strings: impl ExactSizeIterator<Item = Option<&'s str>>) -> Result<Array> {
    let dtype = engine::DType::vstring(engine::vstring::VStringInfo::default());
    let array = Allocated::zeros(&[strings.len() as isize], dtype, Order::C)?;
    for (i, text) in strings.enumerate() {
        // SAFETY: one of the elements, which all are valid from the start.
        unsafe { engine::vstring::set(array.data.add(i * array.itemsize()), text)? };
    }
    // SAFETY: all elements are valid.
    unsafe { wrap(array) }
}

/// All bytes of a contiguous array.
pub fn as_bytes<'a>(array: &'a ArrayView<'_>) -> Option<&'a [u8]> {
    let raw = array.raw();
    if !raw.is_c_contiguous() || raw.dtype.has_refs() {
        return None;
    }
    if raw.nbytes() == 0 {
        return Some(&[]);
    }
    // SAFETY: all bytes are initialised, and nobody writes to them while the array is borrowed.
    Some(unsafe { std::slice::from_raw_parts(raw.data, raw.nbytes()) })
}

/// Borrows all bytes of a contiguous array for changes. There must be no element that owns
/// something.
pub fn as_bytes_mut<'a>(array: &'a mut Elements<'_>) -> Option<&'a mut [u8]> {
    let raw = array.raw_mut();
    if !raw.is_c_contiguous() || raw.dtype.has_refs() {
        return None;
    }
    if raw.nbytes() == 0 {
        return Some(&mut []);
    }
    // SAFETY: only we have the elements, all of whose bytes are initialised and may get any
    // value.
    Some(unsafe { std::slice::from_raw_parts_mut(raw.data, raw.nbytes()) })
}

/// The shape for messages: `(3,4)`.
pub fn shape_text(array: &ArrayView<'_>) -> String {
    let shape: Dims = shape_of(array.raw())
        .iter()
        .map(|&dim| dim as isize)
        .collect();
    dims::shape_string(&shape)
}

// ---- Dates

/// A date, a time difference, or what stands for one.
enum Time {
    Text(String),
    /// `None` if it does not fit into 64 bits.
    Integer(Option<i64>),
    Value(TimeKind, DatetimeMeta, i64),
    /// More than one value.
    Array(TimeKind),
    Other,
}

impl Time {
    fn new(array: &ArrayView<'_>) -> Result<Time> {
        let dtype = &array.raw().dtype;
        let kind = match dtype.num() {
            TypeNum::Datetime => TimeKind::Datetime,
            TypeNum::Timedelta => TimeKind::Timedelta,
            _ if array.ndim() > 0 => return Ok(Time::Other),
            TypeNum::Unicode | TypeNum::String | TypeNum::VString => {
                return Ok(Time::Text(crate::text::read_all(array)?.remove(0)));
            }
            num if num.is_integer() || num == TypeNum::Bool => {
                return Ok(Time::Integer(array.only_item::<i64>().ok()));
            }
            _ => return Ok(Time::Other),
        };
        if array.ndim() > 0 {
            return Ok(Time::Array(kind));
        }
        let meta = dtype.datetime_meta().unwrap_or(DatetimeMeta::GENERIC);
        let native = array.cast_to(&dtype.new_byteorder(ByteOrderChange::Native))?;
        let value = view_as(&native, &dtype::int64)?.only_item()?;
        Ok(Time::Value(kind, meta, value))
    }

    fn object(&self) -> TimeObject<'_> {
        match *self {
            Time::Text(ref text) => TimeObject::Text(text.as_bytes()),
            Time::Integer(number) => TimeObject::Integer(number),
            Time::Value(kind, meta, value) => {
                let meta = meta.into();
                match kind {
                    TimeKind::Datetime => TimeObject::Datetime64 { meta, value },
                    TimeKind::Timedelta => TimeObject::Timedelta64 { meta, value },
                }
            }
            Time::Array(kind) => TimeObject::TimeArray(kind),
            Time::Other => TimeObject::Other,
        }
    }
}

/// `np.datetime64(value, unit)` or `np.timedelta64(value, unit)`
pub fn time_scalar(
    value: &ArrayView<'_>,
    unit: Option<DatetimeMeta>,
    kind: TimeKind,
) -> Result<Array> {
    let value = Time::new(value)?;
    let mut environment = HostEnvironment::default();
    let unit = unit.map(DatetimeMetaData::from);
    let casting = Casting::SameKind.into();
    let result = match kind {
        TimeKind::Datetime => {
            pyfields::convert_pyobject_to_datetime(unit, &value.object(), casting, &mut environment)
        }
        TimeKind::Timedelta => pyfields::convert_pyobject_to_timedelta(
            unit,
            &value.object(),
            casting,
            &mut environment,
        ),
    };
    let (meta, value) = environment.finish(result)?;
    let dtype = match kind {
        TimeKind::Datetime => engine::DType::datetime64(meta.into()),
        TimeKind::Timedelta => engine::DType::timedelta64(meta.into()),
    };
    Ok(view_as(&Array::of_number(value), &DType::new(dtype)?)?.into_owned())
}

/// `np.arange(start, stop, step)` if one of these is a date or a time difference.
pub fn date_range(
    start: Option<&ArrayView<'_>>,
    stop: &ArrayView<'_>,
    step: Option<&ArrayView<'_>>,
) -> Result<Array> {
    let start = start.map(Time::new).transpose()?;
    let stop = Time::new(stop)?;
    let step = step.map(Time::new).transpose()?;
    let mut environment = HostEnvironment::default();
    let result = engine::datetimes::arange(
        start.as_ref().map(Time::object).as_ref(),
        Some(&stop.object()),
        step.as_ref().map(Time::object).as_ref(),
        None,
        &mut environment,
    );
    let array = environment.finish(result)?;
    // SAFETY: the engine has written all elements.
    unsafe { wrap(array) }
}

/// `np.busday_offset(dates, offsets, roll, busdaycal=calendar)`
pub fn busday_offset(
    dates: &ArrayView<'_>,
    offsets: &ArrayView<'_>,
    roll: Roll,
    calendar: &BusdayCalendar,
) -> Result<Array> {
    // SAFETY: the arrays can be read.
    let result = unsafe { busday::busday_offset(dates.raw(), offsets.raw(), roll, calendar, None) };
    new_dates(result)
}

/// `np.busday_count(begins, ends, busdaycal=calendar)`
pub fn busday_count(
    begins: &ArrayView<'_>,
    ends: &ArrayView<'_>,
    calendar: &BusdayCalendar,
) -> Result<Array> {
    // SAFETY: the arrays can be read.
    let result = unsafe { busday::busday_count(begins.raw(), ends.raw(), calendar, None) };
    new_dates(result)
}

/// `np.is_busday(dates, busdaycal=calendar)`
pub fn is_busday(dates: &ArrayView<'_>, calendar: &BusdayCalendar) -> Result<Array> {
    // SAFETY: the array can be read.
    let result = unsafe { busday::is_busday(dates.raw(), calendar, None) };
    new_dates(result)
}

fn new_dates(result: Result<Option<Allocated>>) -> Result<Array> {
    let array = result?.expect("there is no `out`");
    // SAFETY: the engine has written all elements.
    unsafe { wrap(array) }
}

/// The argument `holidays` of the functions for business days, as days since 1970.
pub fn holidays(dates: &ArrayView<'_>) -> Result<Vec<i64>> {
    // SAFETY: the array can be read.
    unsafe { busday::holidays(dates.raw()) }
}

/// `np.datetime_as_string(dates, unit, timezone, casting)`
pub fn datetime_as_string(
    dates: &ArrayView<'_>,
    unit: Option<&str>,
    timezone: &str,
    casting: Casting,
) -> Result<Array> {
    let mut environment = HostEnvironment::default();
    // SAFETY: the array can be read.
    let result = unsafe {
        engine::datetimes::datetime_as_string(
            dates.raw(),
            unit.map(str::as_bytes),
            TimeZone::Named(timezone.as_bytes()),
            casting,
            &mut environment,
        )
    };
    let array = environment.finish(result)?;
    // SAFETY: the engine has written all elements.
    unsafe { wrap(array) }
}

#[cfg(test)]
mod tests;

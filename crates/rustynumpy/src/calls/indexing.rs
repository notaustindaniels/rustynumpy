//! Indexing, `take`, `put` and what is similar.

use super::*;

/// Converts an index for an array of this shape. The arrays in it have to live until it is used.
pub(super) fn engine_index(index: &Index<'_>, shape: &[isize]) -> Result<engine::index::Index> {
    let mut builder = IndexBuilder::new(index.0.len())?;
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
        unsafe { builder.push(item, shape)? };
    }
    builder.finish(shape)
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
    let index = engine_index(index, &raw.shape)?;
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
pub fn choose(index: &ArrayView<'_>, choices: &[Operand<'_>], mode: ClipMode) -> Result<Array> {
    let types: Vec<_> = choices.iter().map(op_type).collect();
    let dtype = engine::dtype::result_type(&types)?;
    let arrays: Vec<ArrayView<'_>> = choices.iter().map(crate::ArrayLike::asarray).collect();
    let choices: Vec<RawArray> = arrays.iter().map(|array| array.raw().clone()).collect();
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

/// `array[name]`, a view.
pub fn field<'a>(array: &ArrayView<'a>, name: &str) -> Result<ArrayView<'a>> {
    let raw = engine::index::field(array.raw(), name)?;
    // SAFETY: a part of each element.
    Ok(unsafe { array.with_raw(raw) })
}

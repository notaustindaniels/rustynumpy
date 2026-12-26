//! Sorting, searching and counting.

use super::*;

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
    let raw = in_field_order(array.raw_mut(), options.order.as_slice())?;
    // SAFETY: only we have the elements.
    unsafe { engine::select::sort(&raw, axis, sort_flags(options)) }
}

/// `array.argsort(...)`, flattened if there is no axis.
pub fn argsort(array: &ArrayView<'_>, axis: Option<isize>, options: &Sort) -> Result<Array> {
    let raw = in_field_order(array.raw(), options.order.as_slice())?;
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

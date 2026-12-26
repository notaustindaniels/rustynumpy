//! Views with another shape, and joining arrays.

use super::*;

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
    if array.ndim() > shape.len() {
        // The engine would remove axes of length 1, as an assignment does.
        return Err(Error::value(match shape.len() {
            0 => "cannot broadcast a non-scalar to a scalar array",
            _ => "input operand has more dimensions than allowed by the axis remapping",
        }));
    }
    check_shape(shape, array.itemsize())?;
    let raw = array.raw().broadcast_to(shape).map_err(|_| {
        Error::value(format!(
            "operands could not be broadcast together with remapped shapes [original->remapped]: \
             {}  and requested shape {}",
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

/// The shape for messages: `(3,4)`.
pub fn shape_text(array: &ArrayView<'_>) -> String {
    let shape: Dims = shape_of(array.raw())
        .iter()
        .map(|&dim| dim as isize)
        .collect();
    dims::shape_string(&shape)
}

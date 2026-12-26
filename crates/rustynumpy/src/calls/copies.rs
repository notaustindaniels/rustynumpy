//! Copying elements, and bytes.

use super::*;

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
pub(super) fn value_for<'a>(
    dtype: &engine::DType,
    value: &'a Operand<'_>,
) -> Result<Cow<'a, ArrayView<'a>>> {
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
pub(super) fn is_numeric(dtype: &engine::DType) -> bool {
    let num = dtype.num();
    num.is_bool() || num.is_number() || num.is_datetime()
}

/// Stores a number in an element of a numeric dtype. `array` must come from
/// [`Elements::raw_mut`], and `offset` must be that of an element.
pub(super) fn store(array: &RawArray, offset: isize, number: Number) -> Result<()> {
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

/// Reverses the bytes of all numbers, but does not change the dtype.
pub fn swap_bytes(array: &mut Elements<'_>) -> Result<()> {
    // SAFETY: only we have the elements, whose bytes may get any value. The engine refuses those
    // that own memory.
    unsafe { transfer::swap_in_place(array.raw_mut()) }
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

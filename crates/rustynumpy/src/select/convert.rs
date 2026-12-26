//! Arrays in the form a function can work with.
//!
//! Ported from `PyArray_FromArray` and the checks of `PyArray_FromAny` in
//! `multiarray/ctors.c`.

use crate::alloc::Allocated;
use crate::dtype::{DType, can_cast_types};
use crate::error::{Error, Result};
use crate::flags::{Casting, Order};
use crate::raw::RawArray;
use crate::transfer;

/// An array that was converted if it had to be.
pub(crate) enum Converted<'a> {
    Borrowed(&'a RawArray),
    Owned(Allocated),
}

impl std::ops::Deref for Converted<'_> {
    type Target = RawArray;
    fn deref(&self) -> &RawArray {
        match self {
            Converted::Borrowed(array) => array,
            Converted::Owned(array) => array,
        }
    }
}

/// An aligned array of type `dtype` with the elements of `array`, C contiguous if
/// `contiguous`. Does not check whether the cast is allowed.
///
/// # Safety
/// The array must be readable.
pub(crate) unsafe fn convert<'a>(
    array: &'a RawArray,
    dtype: &DType,
    contiguous: bool,
) -> Result<Converted<'a>> {
    if array.is_aligned() && (!contiguous || array.is_c_contiguous()) && array.dtype.equiv(dtype) {
        return Ok(Converted::Borrowed(array));
    }
    let order = if contiguous { Order::C } else { Order::Keep };
    // SAFETY: guaranteed by the caller.
    unsafe { transfer::to_new(array, dtype, order) }.map(Converted::Owned)
}

/// Fails unless elements can be converted safely (`npy_set_invalid_cast_error`).
pub(crate) fn check_safe_cast(array: &RawArray, dtype: &DType) -> Result<()> {
    if can_cast_types(&array.dtype, dtype, Casting::Safe) {
        return Ok(());
    }
    let what = if array.ndim() == 0 {
        "scalar"
    } else {
        "array data"
    };
    Err(Error::type_(format!(
        "Cannot cast {what} from {:?} to {dtype:?} according to the rule 'safe'",
        array.dtype
    )))
}

/// Fails unless an array has one dimension.
pub(crate) fn check_one_dimensional(array: &RawArray) -> Result<()> {
    Err(Error::value(match array.ndim() {
        0 => "object of too small depth for desired array",
        1 => return Ok(()),
        _ => "object too deep for desired array",
    }))
}

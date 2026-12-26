//! Helpers behind `numpy.lib` functions: `bincount`, `digitize`, `interp`, `packbits`
//! and `unpackbits` (`compiled_base.c`). The functions of that file that deal with
//! indices are in [`index`](crate::index).

mod bincount;
mod bits;
mod interp;

pub use bincount::{Bincount, bincount, monotonicity};
pub use bits::{BitOrder, PackedBits, packbits, unpackbits};
pub use interp::{Interpolation, Ordinate, interp};

use crate::Element;
use crate::dtype::DType;
use crate::error::Result;
use crate::flags::Casting;
use crate::raw::RawArray;
use crate::select::convert::{Converted, check_one_dimensional, check_safe_cast, convert};

/// A contiguous, aligned array with one dimension and type `dtype`
/// (`PyArray_ContiguousFromAny`). `casting` has to be `Safe` or `Unsafe`.
///
/// # Safety
/// The array must be readable.
unsafe fn vector<'a>(
    array: &'a RawArray,
    dtype: &DType,
    casting: Casting,
) -> Result<Converted<'a>> {
    check_one_dimensional(array)?;
    if casting != Casting::Unsafe {
        check_safe_cast(array, dtype)?;
    }
    // SAFETY: guaranteed by the caller.
    unsafe { convert(array, dtype, true) }
}

/// The elements of an array that was made by [`convert`].
///
/// # Safety
/// The array must be contiguous, aligned and readable, with elements of type `T` that
/// nobody changes while the result is used.
unsafe fn elements<T: Element>(array: &RawArray) -> &[T] {
    if array.size() == 0 {
        return &[];
    }
    // SAFETY: guaranteed by the caller.
    unsafe { std::slice::from_raw_parts(array.data.cast(), array.size()) }
}

#[cfg(test)]
mod tests;

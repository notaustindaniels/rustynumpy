//! Arrays from numbers, memory, iterators and text (`ctors.c`).
//!
//! * `np.arange`: [`range_length`], [`fill_range`], and [`arange`] for floats
//! * `np.frombuffer`: [`check_buffer_dtype`], [`buffer_count`]
//! * `np.fromiter`: [`Growing`]
//! * `np.fromstring` and `np.fromfile` with a separator: [`from_text`], [`from_text_stream`]
//!
//! New arrays without particular contents are made by [`Allocated`], which also knows the
//! layout of `np.empty_like`, and filled by [`assign_scalar`](crate::transfer::assign_scalar).

mod range;
#[cfg(test)]
mod tests;
mod text;

pub use range::{arange, complex_range_length, fill_range, has_range, range_length};
pub use text::{from_text, from_text_stream};

use crate::alloc::Allocated;
use crate::dims::Dims;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::flags::Order;

/// Whether elements of this dtype can be found in a buffer.
///
/// NumPy checks that before it asks for the buffer.
pub fn check_buffer_dtype(dtype: &DType) -> Result<()> {
    if dtype.has_refs() {
        return Err(Error::value(
            "cannot create an OBJECT array from memory buffer",
        ));
    }
    if dtype.looks_unsized() {
        return Err(Error::value("itemsize cannot be zero in type"));
    }
    Ok(())
}

/// The number of elements that `np.frombuffer` takes from a buffer of `len` bytes, starting
/// at `offset`. A negative `count` stands for all of them, which must end where the buffer
/// ends (`PyArray_FromBuffer`).
pub fn buffer_count(len: usize, itemsize: usize, count: isize, offset: isize) -> Result<usize> {
    buffer_count_with_axes(len, itemsize, count, offset, 0)
}

/// Like [`buffer_count`] when each buffer item expands into a subarray.
/// NumPy validates the byte range, then the expanded rank, then the
/// product of the dimensions. Keep that order even on integer overflow.
pub fn buffer_count_with_axes(
    len: usize,
    itemsize: usize,
    count: isize,
    offset: isize,
    inner_ndim: usize,
) -> Result<usize> {
    let available = usize::try_from(offset)
        .ok()
        .and_then(|offset| len.checked_sub(offset))
        .ok_or_else(|| {
            Error::value(format!(
                "offset must be non-negative and no greater than buffer length ({len})"
            ))
        })?;
    let count = if let Ok(n) = usize::try_from(count) {
        // The product may overflow in NumPy, which goes on if the rest is small enough.
        if (available as isize) < count.wrapping_mul(itemsize as isize) {
            return Err(Error::value("buffer is smaller than requested size"));
        }
        n
    } else {
        if itemsize == 0 {
            return Err(Error::value("cannot determine count if itemsize is 0"));
        }
        if !available.is_multiple_of(itemsize) {
            return Err(Error::value(
                "buffer size must be a multiple of element size",
            ));
        }
        available / itemsize
    };
    if inner_ndim >= crate::MAXDIMS {
        return Err(Error::value(format!(
            "number of dimensions must be within [0, {}]",
            crate::MAXDIMS
        )));
    }
    crate::alloc::allocation_size(&[count as isize], itemsize)?;
    Ok(count)
}

/// An array to which one item after the other is added (`PyArray_FromIter`).
#[derive(Debug)]
pub struct Growing {
    array: Allocated,
    /// The shape of the array. The first length is the number of items there is room for.
    shape: Dims,
    itemsize: usize,
    len: usize,
}

impl Growing {
    /// An array of this dtype with room for some items. If the dtype is a subarray, its axes
    /// are added to those of the array.
    pub fn new(dtype: &DType, room: usize) -> Result<Growing> {
        dtype.check_storage()?;
        if dtype.is_unsized() {
            return Err(Error::value(
                "Must specify length when using variable-size data-type.",
            ));
        }
        let mut shape = Dims::from_elem(isize::try_from(room).unwrap_or(isize::MAX), 1);
        let mut element = dtype;
        while let Some((base, inner)) = element.subarray_info() {
            shape.extend_from_slice(inner);
            element = base;
        }
        Ok(Growing {
            array: Allocated::uninit(&shape, element.clone(), Order::C)?,
            shape,
            itemsize: dtype.itemsize(),
            len: 0,
        })
    }

    /// The number of items so far.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The dtype of the elements. For strings of variable width it differs from the one that
    /// was given to [`new`](Self::new), because each array has memory of its own for them.
    pub fn dtype(&self) -> &DType {
        &self.array.dtype
    }

    /// Adds an item and returns its address. If its dtype holds references, they are valid
    /// or zero, otherwise the memory is not initialised.
    pub fn next_item(&mut self) -> Result<*mut u8> {
        let i = self.len as isize;
        if i >= self.shape[0] && self.itemsize != 0 {
            // By half, and some more if there are few: 0, 4, 8, 14, 23, 36, 56, 86 ...
            self.resize((i >> 1) + if i < 4 { 4 } else { 2 } + i)?;
        }
        self.len += 1;
        // There is room for this item.
        Ok(self.array.data.wrapping_add(i as usize * self.itemsize))
    }

    /// The array with the items that have been added. If their number was known before, it is
    /// an error if there are fewer.
    pub fn finish(mut self, expected: Option<usize>) -> Result<Allocated> {
        if let Some(expected) = expected.filter(|&expected| self.len < expected) {
            return Err(Error::value(format!(
                "iterator too short: Expected {expected} but iterator had only {} items.",
                self.len
            )));
        }
        self.resize(self.len as isize)?;
        Ok(self.array)
    }

    fn resize(&mut self, room: isize) -> Result<()> {
        self.shape[0] = room;
        self.array.resize(&self.shape)
    }
}

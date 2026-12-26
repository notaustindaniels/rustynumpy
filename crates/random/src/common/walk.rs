//! Reading the elements of arrays, alone or broadcast together (`PyArray_MultiIter`).

use rustynumpy_core::args::{Casting, Dims, Strides};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::cast::cast_error;
use rustynumpy_core::dtype::{DType, can_cast_dtypes};
use rustynumpy_core::element::Element;
use rustynumpy_core::error::Result;

/// The array with another dtype and aligned memory, itself if possible. Fails with a `TypeError` if
/// the rule `casting` does not allow the conversion.
pub fn cast(array: &NdArray, dtype: &DType, casting: Casting) -> Result<NdArray> {
    if array.dtype().is_equivalent(dtype) && array.is_aligned() {
        return Ok(array.clone());
    }
    if !can_cast_dtypes(array.dtype(), dtype, casting) {
        return Err(cast_error(array.dtype(), dtype, casting, array.ndim() == 0));
    }
    array.astype(dtype)
}

/// Copies of the elements of an array of `T`, in C order.
///
/// Panics if the elements have another size. Any type of the same size is fine otherwise: it gets
/// the bits.
pub fn elements<T: Element>(array: &NdArray) -> impl ExactSizeIterator<Item = T> + use<T> {
    assert_eq!(array.itemsize(), size_of::<T>());
    let mut walk = Walk::new(array.shape(), [array]);
    let contiguous = array.is_c_contiguous().then(|| array.data_ptr());
    (0..array.size()).map(move |i| {
        let at = match contiguous {
            Some(first) => first.wrapping_add(i * size_of::<T>()),
            None => match walk.next() {
                Some([at]) => at,
                None => unreachable!("one step for each element"),
            },
        };
        // SAFETY: `walk` keeps the array alive, and this is the address of one of its elements.
        unsafe { T::read(at) }
    })
}

/// Goes over arrays that are broadcast to a common shape, in C order.
pub struct Walk<const N: usize> {
    arrays: [NdArray; N],
    strides: [Strides; N],
    shape: Dims,
    index: Dims,
    at: [*mut u8; N],
    left: usize,
    /// The steps along the last axis, and how many of them are left in this row.
    steps: [isize; N],
    left_in_row: usize,
}

impl<const N: usize> Walk<N> {
    /// Panics unless the arrays can be broadcast to the shape.
    pub fn new(shape: &[usize], arrays: [&NdArray; N]) -> Walk<N> {
        let strides = arrays.map(|array| match array.broadcast_strides(shape) {
            Some(strides) => strides,
            None => panic!("{:?} cannot be broadcast to {shape:?}", array.shape()),
        });
        Walk {
            steps: std::array::from_fn(|i| strides[i].last().copied().unwrap_or(0)),
            left_in_row: shape.last().map_or(0, |n| n.saturating_sub(1)),
            strides,
            at: arrays.map(NdArray::data_ptr),
            arrays: arrays.map(NdArray::clone),
            shape: Dims::from_slice(shape),
            index: Dims::from_elem(0, shape.len()),
            left: shape.iter().product(),
        }
    }

    /// The addresses of the next elements. They are valid as long as the arrays are.
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Option<[*mut u8; N]> {
        self.left = self.left.checked_sub(1)?;
        let here = self.at;
        if self.left_in_row > 0 {
            self.left_in_row -= 1;
            for (at, step) in self.at.iter_mut().zip(&self.steps) {
                *at = at.wrapping_offset(*step);
            }
        } else if self.left > 0 {
            self.next_row();
        }
        debug_assert!(self.arrays.iter().all(|array| array.size() > 0));
        Some(here)
    }

    /// Go from the end of a row to the start of the next one, which exists.
    fn next_row(&mut self) {
        let last = self.shape.len() - 1;
        self.left_in_row = self.shape[last] - 1;
        self.index[last] = self.left_in_row;
        for axis in (0..=last).rev() {
            self.index[axis] += 1;
            let back = self.index[axis] == self.shape[axis];
            let steps = if back { 1 - self.shape[axis] as isize } else { 1 };
            for (at, strides) in self.at.iter_mut().zip(&self.strides) {
                *at = at.wrapping_offset(strides[axis] * steps);
            }
            if !back {
                break;
            }
            self.index[axis] = 0;
        }
    }
}

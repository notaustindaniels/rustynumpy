//! `arr.resize(shape)` (`shape.c`).

use crate::dims::{Dims, MAXDIMS};
use crate::error::{Error, Result};
use crate::flags::{ArrayFlags, Order};
use crate::raw::{RawArray, strides_for};
use crate::refs;

/// How to change the shape and size of an array in place, which may move its memory
/// (`PyArray_Resize_int`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Resize {
    pub shape: Dims,
    pub strides: Dims,
    /// The order of the strides.
    order: Order,
    old_nbytes: usize,
    nbytes: usize,
}

impl Resize {
    /// The array must be contiguous. If it needs more or less memory than before, it must also
    /// have the flag [`OWNDATA`](ArrayFlags::OWNDATA).
    pub fn new(array: &RawArray, shape: &[isize]) -> Result<Resize> {
        if !array.is_c_contiguous() && !array.is_f_contiguous() {
            return Err(Error::value("resize only works on single-segment arrays"));
        }
        // Without a text, like Python's own.
        let too_large = || Error::memory("");
        let mut size = 1isize;
        for &len in shape {
            if len < 0 {
                return Err(Error::value("negative dimensions not allowed"));
            }
            // What comes after a zero may be as large as it wants.
            size = size.checked_mul(len).ok_or_else(too_large)?;
        }
        let nbytes = size
            .checked_mul(array.itemsize() as isize)
            .ok_or_else(too_large)? as usize;
        if shape.len() > MAXDIMS {
            return Err(Error::value(format!(
                "number of dimensions must be within [0, {MAXDIMS}]"
            )));
        }
        let order = if array.is_fortran() {
            Order::F
        } else {
            Order::C
        };
        let resize = Resize {
            shape: Dims::from_slice(shape),
            strides: strides_for(shape, array.itemsize(), order),
            order,
            old_nbytes: array.nbytes(),
            nbytes,
        };
        if resize.moves_memory() && !array.flags.contains(ArrayFlags::OWNDATA) {
            return Err(Error::value(
                "cannot resize this array: it does not own its data",
            ));
        }
        Ok(resize)
    }

    /// Whether the memory gets reallocated. If this is the case, nobody else may use it: it is
    /// up to the host to look for other references to the array.
    pub fn moves_memory(&self) -> bool {
        self.old_nbytes != self.nbytes
    }

    /// How many bytes the elements need afterwards.
    pub fn nbytes(&self) -> usize {
        self.nbytes
    }

    /// Does it. Surplus elements are released, and new ones are zero.
    ///
    /// `realloc` works like the C function: It gets the memory of the array and the number of
    /// bytes needed, at least one, and returns the new place, or null, in which case the old
    /// one stays valid. `array` always describes the memory as it is, even after an error.
    ///
    /// # Safety
    /// `array` must be the array that this was made for. If [`Resize::moves_memory`], the
    /// array must own its memory, which `realloc` can reallocate, and which nobody else uses.
    pub unsafe fn run(
        &self,
        array: &mut RawArray,
        realloc: impl FnOnce(*mut u8, usize) -> *mut u8,
    ) -> Result<()> {
        if self.moves_memory() {
            // SAFETY: guaranteed by the caller.
            unsafe { self.move_memory(array, realloc)? };
        }
        self.describe(array);
        Ok(())
    }

    /// Gives an array the new shape. Its memory must already have the new size.
    pub fn describe(&self, array: &mut RawArray) {
        array.shape = self.shape.clone();
        array.strides = self.strides.clone();
        if !self.shape.is_empty() {
            // NumPy forgets about this if there are no axes left.
            array.set_order(self.order);
        }
    }

    /// Fills the elements that the array did not have before with zeros.
    ///
    /// # Safety
    /// `array` must be the array that this was made for, but with writable memory for
    /// [`nbytes`](Resize::nbytes) bytes, and no elements in the ones that are new.
    pub unsafe fn fill_added(&self, array: &RawArray) -> Result<()> {
        let (old, new) = (self.old_nbytes, self.nbytes);
        if new <= old {
            return Ok(());
        }
        // SAFETY: guaranteed by the caller.
        unsafe {
            let added = array.data.add(old);
            added.write_bytes(0, new - old);
            if array.is_writeable() {
                let shape = [((new - old) / array.itemsize()) as isize];
                let dtype = array.dtype.clone();
                refs::zero_fill(&RawArray::contiguous(added, &shape, dtype, true))?;
            }
        }
        Ok(())
    }

    /// # Safety
    /// See [`Resize::run`].
    unsafe fn move_memory(
        &self,
        array: &mut RawArray,
        realloc: impl FnOnce(*mut u8, usize) -> *mut u8,
    ) -> Result<()> {
        let (old, new) = (self.old_nbytes, self.nbytes);
        // There would be nothing to do for elements without bytes.
        let itemsize = array.itemsize();
        // SAFETY: the array has `old` bytes, and `new` after the call of `realloc`.
        unsafe {
            if new < old {
                let surplus = array.data.add(new);
                refs::clear_strided(
                    &array.dtype,
                    surplus,
                    itemsize as isize,
                    (old - new) / itemsize,
                );
            }
            let data = realloc(array.data, new.max(1));
            if data.is_null() {
                return Err(Error::memory("cannot allocate memory for array"));
            }
            array.data = data;
            self.fill_added(array)
        }
    }
}

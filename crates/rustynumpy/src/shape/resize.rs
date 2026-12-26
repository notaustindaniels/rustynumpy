//! `arr.resize(shape)` (`shape.c`).

use crate::dims::{Dims, MAXDIMS};
use crate::error::{Error, Result};
use crate::flags::{ArrayFlags, Order};
use crate::raw::{RawArray, contiguity, strides_for};
use crate::refs;

/// How to change the shape and size of an array in place, which may move its memory
/// (`PyArray_Resize_int`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Resize {
    pub shape: Dims,
    pub strides: Dims,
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
        let resize = Resize {
            shape: Dims::from_slice(shape),
            strides: strides_for(
                shape,
                array.itemsize(),
                if array.is_fortran() {
                    Order::F
                } else {
                    Order::C
                },
            ),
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
        array.shape = self.shape.clone();
        array.strides = self.strides.clone();
        if !self.shape.is_empty() {
            // NumPy forgets about this if there are no axes left.
            let itemsize = array.itemsize() as isize;
            let (is_c, is_f) = contiguity(&array.shape, &array.strides, itemsize);
            array.flags.set(ArrayFlags::C_CONTIGUOUS, is_c);
            array.flags.set(ArrayFlags::F_CONTIGUOUS, is_f);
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
            if new > old {
                let added = data.add(old);
                added.write_bytes(0, new - old);
                if array.is_writeable() {
                    let shape = [((new - old) / itemsize) as isize];
                    let dtype = array.dtype.clone();
                    refs::zero_fill(&RawArray::contiguous(added, &shape, dtype, true))?;
                }
            }
        }
        Ok(())
    }
}

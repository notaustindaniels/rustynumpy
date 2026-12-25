//! Bounded writing of fixed-width string elements.

use std::marker::PhantomData;

use super::unit::CodeUnit;

/// Writes one fixed-width string from left to right and pads it with NULs.
///
/// This plays the role of the output `Buffer` in
/// `_core/src/umath/string_buffer.h`, except that anything that does not fit
/// into the element is cut off.  NumPy sizes its outputs in Python and would
/// write out of bounds if a ufunc were called directly with a smaller `out`.
///
/// Dropping a writer pads the rest of the element.
pub struct FieldWriter<'a, T: CodeUnit> {
    next: *mut T,
    room: usize,
    element: PhantomData<&'a mut [T]>,
}

impl<'a, T: CodeUnit> From<&'a mut [T]> for FieldWriter<'a, T> {
    fn from(element: &'a mut [T]) -> Self {
        // SAFETY: the slice is valid for writes and borrowed for 'a.
        unsafe { Self::from_raw(element.as_mut_ptr(), element.len()) }
    }
}

impl<T: CodeUnit> FieldWriter<'_, T> {
    /// Creates a writer for the `len` code units at `ptr`, which may be
    /// uninitialised.
    ///
    /// # Safety
    /// `ptr` must be aligned and valid for writes of `len` units, and nothing
    /// else may access them while the writer exists.
    #[inline]
    pub unsafe fn from_raw(ptr: *mut T, len: usize) -> Self {
        FieldWriter {
            next: ptr,
            room: len,
            element: PhantomData,
        }
    }

    /// Code units that can still be written.
    #[inline]
    pub fn room(&self) -> usize {
        self.room
    }

    /// Appends a string.
    #[inline]
    pub fn push_slice(&mut self, s: &[T]) {
        let len = s.len().min(self.room);
        // SAFETY: there is room for `len` more units, and `s` cannot overlap
        // them because the writer has exclusive access.
        unsafe {
            std::ptr::copy_nonoverlapping(s.as_ptr(), self.next, len);
            self.next = self.next.add(len);
        }
        self.room -= len;
    }

    /// Appends one character.
    #[inline]
    pub fn push(&mut self, c: T) {
        if self.room > 0 {
            // SAFETY: there is room for one more unit.
            unsafe {
                self.next.write(c);
                self.next = self.next.add(1);
            }
            self.room -= 1;
        }
    }

    /// Appends `count` copies of a character.
    #[inline]
    pub fn fill(&mut self, c: T, count: usize) {
        let count = count.min(self.room);
        for i in 0..count {
            // SAFETY: `count` is at most the remaining room.
            unsafe { self.next.add(i).write(c) };
        }
        // SAFETY: as above.
        self.next = unsafe { self.next.add(count) };
        self.room -= count;
    }
}

impl<T: CodeUnit> Drop for FieldWriter<'_, T> {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: `room` units starting at `next` belong to the element, and
        // zero bytes are the NUL unit.
        unsafe { std::ptr::write_bytes(self.next, 0, self.room) };
    }
}

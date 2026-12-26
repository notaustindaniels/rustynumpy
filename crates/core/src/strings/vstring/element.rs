//! Memory layout of `StringDType` elements.
//!
//! An element is 16 bytes and owns its text. The last byte is a tag:
//!
//! * `0..=15`: that many bytes of text follow from the start of the element;
//! * `HEAP`: the first word points to a heap block with the text and the
//!   second one holds its length (the tag is the top byte of that word);
//! * `MISSING`: the missing value; the rest is zero.
//!
//! So all zero is the empty string, and memory of this dtype must always be
//! initialised. NumPy keeps long strings in an arena that belongs to the dtype
//! instance; here every element owns its block, which makes equal dtypes
//! interchangeable.
//!
//! The text is always valid UTF-8. NULs have no special meaning.

use std::alloc::{Layout, alloc, alloc_zeroed, dealloc, handle_alloc_error, realloc};

use crate::error::{Error, ErrorKind, Result};

/// Text up to this length is stored in the element itself.
const INLINE: usize = 15;
const HEAP: u8 = 0x40;
const MISSING: u8 = 0x80;

/// The bytes of an element. The first word is typed as a pointer so that copies
/// keep its provenance; it may as well hold text.
#[repr(C)]
#[derive(Clone, Copy)]
struct Raw {
    word: *mut u8,
    tail: [u8; 8],
}

const EMPTY: Raw = Raw { word: std::ptr::null_mut(), tail: [0; 8] };

fn heap_layout(len: usize) -> Layout {
    Layout::from_size_align(len, 1).expect("string length fits a layout")
}

impl Raw {
    unsafe fn read(ptr: *const u8) -> Raw {
        unsafe { (ptr as *const Raw).read_unaligned() }
    }
    unsafe fn write(self, ptr: *mut u8) {
        unsafe { (ptr as *mut Raw).write_unaligned(self) }
    }
    fn is_heap(&self) -> bool {
        self.tail[7] == HEAP
    }
    /// Length of the text in the heap block.
    fn heap_len(&self) -> usize {
        let mut len = self.tail;
        len[7] = 0;
        u64::from_le_bytes(len) as usize
    }

    /// Take over a block of the global allocator that holds `len` bytes.
    fn set_heap(&mut self, block: *mut u8, len: usize) {
        self.word = block;
        self.tail = (len as u64).to_le_bytes();
        self.tail[7] = HEAP;
    }

    /// Free the text.
    ///
    /// # Safety
    /// No copy of the element may be used afterwards.
    #[inline]
    unsafe fn free(&self) {
        if self.is_heap() {
            // SAFETY: the element owns a block of this size.
            unsafe { dealloc(self.word, heap_layout(self.heap_len())) }
        }
    }

    #[inline]
    fn new(text: Option<&str>) -> Raw {
        let mut raw = EMPTY;
        match text.map(str::as_bytes) {
            None => raw.tail[7] = MISSING,
            Some(t) if t.len() <= INLINE => unsafe {
                let p = &mut raw as *mut Raw as *mut u8;
                p.copy_from_nonoverlapping(t.as_ptr(), t.len());
                *p.add(INLINE) = t.len() as u8;
            },
            Some(t) => unsafe {
                let layout = heap_layout(t.len());
                let block = alloc(layout);
                if block.is_null() {
                    handle_alloc_error(layout);
                }
                block.copy_from_nonoverlapping(t.as_ptr(), t.len());
                raw.set_heap(block, t.len());
            },
        }
        raw
    }
}

/// Text of the element at `ptr`; `None` if it is missing.
///
/// # Safety
/// `ptr` must hold an initialised element, and the result must not be used after
/// the element has been written, released or moved.
#[inline]
pub unsafe fn get<'a>(ptr: *const u8) -> Option<&'a str> {
    unsafe {
        let tag = *ptr.add(INLINE);
        let bytes = if tag <= INLINE as u8 {
            std::slice::from_raw_parts(ptr, tag as usize)
        } else if tag == HEAP {
            let raw = Raw::read(ptr);
            std::slice::from_raw_parts(raw.word, raw.heap_len())
        } else {
            return None;
        };
        Some(std::str::from_utf8_unchecked(bytes))
    }
}

/// An element that is not part of an array.
pub struct Element(Raw);

impl Element {
    #[inline]
    pub fn new(text: Option<&str>) -> Element {
        Element(Raw::new(text))
    }

    /// An element of up to `size` bytes, which `write` fills in place. It gets zeros, and
    /// returns how many of the bytes the text takes.
    ///
    /// Without memory for them the result is `MemoryError: Failed to allocate string in
    /// {operation}`.
    ///
    /// # Safety
    /// The part that `write` reports has to be valid UTF-8.
    #[inline]
    pub unsafe fn build(
        size: usize,
        operation: &str,
        write: impl FnOnce(&mut [u8]) -> Result<usize>,
    ) -> Result<Element> {
        // Dropping the element frees the block if `write` fails.
        let mut element = Element(EMPTY);
        let raw = &mut element.0;
        let start = raw as *mut Raw as *mut u8;
        if size <= INLINE {
            // SAFETY: the element has room for that many bytes, which are initialised. The tag
            // comes after them, so `write` cannot change it.
            unsafe {
                let len = write(std::slice::from_raw_parts_mut(start, size))?;
                assert!(len <= size, "more text than announced");
                *start.add(INLINE) = len as u8;
            }
            return Ok(element);
        }
        let failed =
            || Error::new(ErrorKind::Memory, format!("Failed to allocate string in {operation}"));
        let layout = Layout::from_size_align(size, 1).map_err(|_| failed())?;
        // SAFETY: the size is not zero.
        let block = unsafe { alloc_zeroed(layout) };
        if block.is_null() {
            return Err(failed());
        }
        raw.set_heap(block, size);
        // SAFETY: the block was just allocated with this size.
        let len = write(unsafe { std::slice::from_raw_parts_mut(block, size) })?;
        assert!(len <= size, "more text than announced");
        if len <= INLINE {
            // SAFETY: the block holds `len` bytes of text, which the caller vouches for.
            let text =
                unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(block, len)) };
            return Ok(Element::new(Some(text)));
        }
        if len < size {
            // SAFETY: the block has this layout, and the new size is neither zero nor larger.
            let smaller = unsafe { realloc(block, layout, len) };
            if smaller.is_null() {
                return Err(failed());
            }
            raw.set_heap(smaller, len);
        }
        Ok(element)
    }

    /// Move the element into an array, replacing the one at `ptr`.
    ///
    /// Use this instead of [`set`] if the text may come from the element that is
    /// replaced, as in `a[...] = np.strings.strip(a)` without a buffer.
    ///
    /// # Safety
    /// `ptr` must hold an initialised element.
    #[inline]
    pub unsafe fn store(self, ptr: *mut u8) {
        unsafe {
            let old = Raw::read(ptr);
            self.0.write(ptr);
            old.free();
        }
        std::mem::forget(self);
    }
}

impl Drop for Element {
    #[inline]
    fn drop(&mut self) {
        unsafe { self.0.free() }
    }
}

/// Replace the element at `dst` by a copy of the one at `src`, which may be the same.
///
/// # Safety
/// Both must hold initialised elements.
#[inline]
pub unsafe fn copy(src: *const u8, dst: *mut u8) {
    unsafe {
        let raw = Raw::read(src);
        Element(if raw.is_heap() { Raw::new(get(src)) } else { raw }).store(dst)
    }
}

/// Replace the element at `ptr`.
///
/// # Safety
/// `ptr` must hold an initialised element, and `text` must not point into it.
pub unsafe fn set(ptr: *mut u8, text: Option<&str>) {
    unsafe { Element::new(text).store(ptr) }
}

/// Free what the element at `ptr` owns and leave the empty string.
///
/// # Safety
/// `ptr` must hold an initialised element.
pub unsafe fn release(ptr: *mut u8) {
    unsafe {
        let old = Raw::read(ptr);
        EMPTY.write(ptr);
        old.free();
    }
}

/// Make the element at `ptr`, a byte copy of another one, own its text.
///
/// # Safety
/// `ptr` must hold a byte copy of an initialised element that is still alive.
pub unsafe fn duplicate(ptr: *mut u8) {
    unsafe {
        if Raw::read(ptr).is_heap() {
            Raw::new(get(ptr)).write(ptr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elements_own_their_text() {
        let long = "x".repeat(1000);
        let texts = ["", "abc", "123456789012345", "1234567890123456", &long];
        for text in texts.into_iter().map(Some).chain([None]) {
            let (mut a, mut b) = (EMPTY, EMPTY);
            let (a, b) = (&raw mut a as *mut u8, &raw mut b as *mut u8);
            unsafe {
                assert_eq!(get(a), Some(""));
                set(a, text);
                assert_eq!(get(a), text);
                b.copy_from_nonoverlapping(a, size_of::<Raw>());
                duplicate(b);
                release(a);
                assert_eq!((get(a), get(b)), (Some(""), text));
                // The new text may be a part of the old one.
                if let Some(t) = get(b).filter(|t| !t.is_empty()) {
                    Element::new(Some(&t[1..])).store(b);
                    assert_eq!(get(b), Some(&text.unwrap()[1..]));
                }
                release(b);
                drop(Element::new(text));
            }
        }
    }

    /// Texts that turn out shorter than announced, and those that fail.
    #[test]
    fn elements_built_in_place() {
        for size in [0, 1, 15, 16, 40, 300] {
            for len in [0, 1, 15, 16, 40, 300].into_iter().filter(|&len| len <= size) {
                let mut raw = EMPTY;
                let ptr = &raw mut raw as *mut u8;
                let element = unsafe {
                    Element::build(size, "test", |out| {
                        assert_eq!(out.len(), size);
                        assert!(out.iter().all(|&b| b == 0));
                        out.fill(b'x');
                        Ok(len)
                    })
                };
                unsafe {
                    element.unwrap().store(ptr);
                    assert_eq!(get(ptr), Some(&*"x".repeat(len)));
                    release(ptr);
                }
            }
            let failed = unsafe { Element::build(size, "test", |_| Err(Error::value("no"))) };
            assert_eq!(failed.err().unwrap().message(), "no");
        }
        let huge = unsafe { Element::build(usize::MAX, "test", |_| Ok(0)) };
        assert_eq!(huge.err().unwrap().message(), "Failed to allocate string in test");
    }
}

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

use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};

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
                raw.word = alloc(layout);
                if raw.word.is_null() {
                    handle_alloc_error(layout);
                }
                raw.word.copy_from_nonoverlapping(t.as_ptr(), t.len());
                raw.tail = (t.len() as u64).to_le_bytes();
                raw.tail[7] = HEAP;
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
    pub fn new(text: Option<&str>) -> Element {
        Element(Raw::new(text))
    }

    /// Move the element into an array, replacing the one at `ptr`.
    ///
    /// Use this instead of [`set`] if the text may come from the element that is
    /// replaced, as in `a[...] = np.strings.strip(a)` without a buffer.
    ///
    /// # Safety
    /// `ptr` must hold an initialised element.
    pub unsafe fn store(self, ptr: *mut u8) {
        unsafe {
            release(ptr);
            self.0.write(ptr);
        }
        std::mem::forget(self);
    }
}

impl Drop for Element {
    fn drop(&mut self) {
        unsafe { release(&raw mut self.0 as *mut u8) }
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
        if old.is_heap() {
            dealloc(old.word, heap_layout(old.heap_len()));
        }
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
}

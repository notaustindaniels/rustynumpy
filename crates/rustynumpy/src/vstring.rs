//! Variable-width strings: the parameters of `numpy.dtypes.StringDType`.

use crate::object::HostObject;
use std::sync::Arc;

/// How a `StringDType` represents missing data.
#[derive(Clone, Default)]
pub enum Missing {
    /// No missing values.
    #[default]
    None,
    /// A float-like NaN object: propagates through operations and sorts last.
    NanLike(HostObject),
    /// A string used as the missing value, so it behaves like that string.
    Str { value: Arc<str>, object: Option<HostObject> },
    /// Any other sentinel (`None`, say): operations on it raise.
    Other(HostObject),
}

/// The parameters carried by a `StringDType` instance.
#[derive(Clone)]
pub struct VStringInfo {
    missing: Missing,
    coerce: bool,
    /// `repr` of the missing value object, for display.
    missing_repr: Arc<str>,
}

impl VStringInfo {
    pub fn new(missing: Missing, coerce: bool, missing_repr: &str) -> VStringInfo {
        VStringInfo { missing, coerce, missing_repr: missing_repr.into() }
    }

    pub fn missing(&self) -> &Missing {
        &self.missing
    }

    /// Whether non-strings are converted with `str()` on assignment.
    pub fn coerce(&self) -> bool {
        self.coerce
    }

    /// What goes between the parentheses of the repr.
    pub fn parameters_repr(&self) -> String {
        let mut parts = Vec::new();
        if !matches!(self.missing, Missing::None) {
            parts.push(format!("na_object={}", self.missing_repr));
        }
        if !self.coerce {
            parts.push("coerce=False".to_string());
        }
        parts.join(", ")
    }

    /// Whether two instances compare equal as dtypes.
    pub fn same_parameters(&self, other: &VStringInfo) -> bool {
        self.coerce == other.coerce
            && match (&self.missing, &other.missing) {
                (Missing::None, Missing::None) => true,
                (Missing::NanLike(_), Missing::NanLike(_)) => true,
                (Missing::Str { value: a, .. }, Missing::Str { value: b, .. }) => a == b,
                (Missing::Other(a), Missing::Other(b)) => a == b,
                _ => false,
            }
    }
}

impl Default for VStringInfo {
    fn default() -> VStringInfo {
        VStringInfo::new(Missing::None, true, "")
    }
}

/// Bytes per element of a `StringDType` array.
pub const ITEMSIZE: usize = 16;
/// Longest string stored inside the element itself.
pub const MAX_INLINE: usize = 15;

const TAG_MISSING: u8 = 0x80;
const TAG_HEAP: u8 = 0x40;

/// One element of a `StringDType` array: 16 bytes that hold a short UTF-8
/// string directly, or the address of a longer one.
///
/// The last byte is a tag. Inline strings store their length there and zeroed
/// memory is the empty string; [`TAG_HEAP`] elements keep a `malloc`ed pointer in
/// the first and the length in the second word; [`TAG_MISSING`] marks a missing
/// value.
#[derive(Clone, Copy)]
#[repr(C, align(8))]
pub struct VString([u8; ITEMSIZE]);

impl VString {
    pub const EMPTY: VString = VString([0; ITEMSIZE]);
    pub const MISSING: VString = {
        let mut bytes = [0; ITEMSIZE];
        bytes[ITEMSIZE - 1] = TAG_MISSING;
        VString(bytes)
    };

    fn tag(&self) -> u8 {
        self.0[ITEMSIZE - 1]
    }

    pub fn is_missing(&self) -> bool {
        self.tag() & TAG_MISSING != 0
    }

    fn heap(&self) -> Option<(*mut u8, usize)> {
        if self.tag() & TAG_HEAP == 0 {
            return None;
        }
        let word = |i: usize| u64::from_le_bytes(self.0[i..i + 8].try_into().expect("8 bytes"));
        // The tag occupies the top byte of the length.
        Some((word(0) as usize as *mut u8, (word(8) & 0x00ff_ffff_ffff_ffff) as usize))
    }

    /// Stores a string, allocating if it does not fit inline.
    pub fn new(text: &[u8]) -> crate::Result<VString> {
        let mut bytes = [0; ITEMSIZE];
        if text.len() <= MAX_INLINE {
            bytes[..text.len()].copy_from_slice(text);
            bytes[ITEMSIZE - 1] = text.len() as u8;
            return Ok(VString(bytes));
        }
        let buffer = crate::alloc::Buffer::uninit(text.len())?;
        // SAFETY: a fresh allocation of that size.
        unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), buffer.as_ptr(), text.len()) };
        bytes[..8].copy_from_slice(&(buffer.into_raw() as usize as u64).to_le_bytes());
        bytes[8..].copy_from_slice(&(text.len() as u64).to_le_bytes());
        bytes[ITEMSIZE - 1] = TAG_HEAP;
        Ok(VString(bytes))
    }

    /// The UTF-8 bytes, or `None` for a missing value.
    ///
    /// # Safety
    /// The element must own its heap string for as long as the result is used.
    pub unsafe fn as_bytes(&self) -> Option<&[u8]> {
        if self.is_missing() {
            return None;
        }
        Some(match self.heap() {
            // SAFETY: guaranteed by the caller.
            Some((ptr, len)) => unsafe { std::slice::from_raw_parts(ptr, len) },
            None => &self.0[..(self.tag() as usize).min(MAX_INLINE)],
        })
    }
}

/// Reads the element at `item` without taking ownership.
///
/// # Safety
/// `item` must be a valid element.
#[inline]
pub unsafe fn load(item: *const u8) -> VString {
    // SAFETY: guaranteed by the caller.
    unsafe { item.cast::<VString>().read_unaligned() }
}

/// Replaces the element at `item`, freeing the string it held.
///
/// # Safety
/// `item` must be a valid, writable element, and `value` not owned elsewhere.
#[inline]
pub unsafe fn store(item: *mut u8, value: VString) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        clear(item);
        item.cast::<VString>().write_unaligned(value);
    }
}

/// Frees the string held by an element and leaves the empty string behind.
///
/// # Safety
/// `item` must be a valid, writable element.
#[inline]
pub unsafe fn clear(item: *mut u8) {
    // SAFETY: the element owns its heap string and forgets it here.
    unsafe {
        if let Some((ptr, _)) = load(item).heap() {
            libc::free(ptr.cast());
        }
        item.cast::<VString>().write_unaligned(VString::EMPTY);
    }
}

/// Gives a bitwise copy of an element its own copy of the string.
///
/// # Safety
/// `item` must be a bitwise copy of a valid element.
pub unsafe fn adopt_copy(item: *mut u8) {
    // SAFETY: the original is valid, so its string can be read; the copy's
    // pointer is replaced without being freed.
    unsafe {
        let original = load(item);
        if original.heap().is_some()
            && let Some(text) = original.as_bytes()
        {
            // Out of memory degrades to a missing value rather than aliasing.
            let copy = VString::new(text).unwrap_or(VString::MISSING);
            item.cast::<VString>().write_unaligned(copy);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elements_round_trip() {
        for text in ["", "short", "exactly 15 byte", "sixteen bytes ok", "a considerably longer string"] {
            let mut slot = VString::EMPTY;
            let p = (&raw mut slot).cast::<u8>();
            unsafe {
                store(p, VString::new(text.as_bytes()).unwrap());
                assert_eq!(load(p).as_bytes().unwrap(), text.as_bytes());
                let mut copy = load(p);
                let q = (&raw mut copy).cast::<u8>();
                adopt_copy(q);
                clear(p);
                assert_eq!(load(p).as_bytes().unwrap(), b"");
                assert_eq!(load(q).as_bytes().unwrap(), text.as_bytes());
                clear(q);
            }
        }
        assert!(VString::MISSING.is_missing());
        assert!(unsafe { VString::MISSING.as_bytes() }.is_none());
    }
}

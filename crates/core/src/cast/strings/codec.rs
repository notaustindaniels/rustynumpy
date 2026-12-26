//! Elements of `S` and `U` arrays, and the codecs `ascii` and `utf-8` with Python's errors.

use smallvec::SmallVec;

use crate::dtype::{DType, TypeNum};
use crate::error::Result;
use crate::{bail, err};

/// Largest code point (`sys.maxunicode`).
const MAX_CHAR: u32 = 0x10ffff;

/// Characters of one element.
pub(super) type Chars = SmallVec<[u32; 64]>;

/// Memory layout of the elements of an `S` or `U` dtype.
#[derive(Clone, Copy, Debug)]
pub(super) struct Layout {
    /// `S`, not `U`.
    pub is_bytes: bool,
    /// Room for this many characters.
    pub width: usize,
    /// `U` in the other byte order.
    pub swapped: bool,
}

impl Layout {
    /// The layout of a string dtype, `None` for others.
    pub fn of(dtype: &DType) -> Option<Layout> {
        let (is_bytes, size) = match dtype.num() {
            TypeNum::String => (true, 1),
            TypeNum::Unicode => (false, 4),
            _ => return None,
        };
        let swapped = !is_bytes && dtype.is_swapped();
        Some(Layout { is_bytes, width: dtype.itemsize() / size, swapped })
    }

    pub fn itemsize(self) -> usize {
        if self.is_bytes { self.width } else { 4 * self.width }
    }

    /// # Safety
    /// `ptr` must point to an element of this layout, and `i` be less than its width.
    #[inline(always)]
    unsafe fn get(self, ptr: *const u8, i: usize) -> u32 {
        // SAFETY: guaranteed by the caller.
        unsafe {
            if self.is_bytes {
                return *ptr.add(i) as u32;
            }
            let c = (ptr as *const u32).add(i).read_unaligned();
            if self.swapped { c.swap_bytes() } else { c }
        }
    }

    /// The text of an element without the NULs at its end. An error if it is one number that is
    /// no code point; longer texts can contain such numbers.
    ///
    /// # Safety
    /// `ptr` must point to an element of this layout.
    #[inline(always)]
    pub unsafe fn read(self, ptr: *const u8) -> Result<Chars> {
        let mut len = self.width;
        // SAFETY: indices are less than the width.
        unsafe {
            while len > 0 && self.get(ptr, len - 1) == 0 {
                len -= 1;
            }
            let chars: Chars = (0..len).map(|i| self.get(ptr, i)).collect();
            // Python checks the character of a string of length one only.
            if !self.is_bytes && len == 1 && chars[0] > MAX_CHAR {
                bail!(System, "invalid maximum character passed to PyUnicode_New");
            }
            Ok(chars)
        }
    }

    /// Write a text, cut or filled up with NULs.
    ///
    /// # Safety
    /// `ptr` must be writable for an element of this layout.
    #[inline(always)]
    pub unsafe fn store(self, ptr: *mut u8, text: impl Iterator<Item = u32>) {
        let mut len = 0;
        // SAFETY: no more than `width` characters are written.
        unsafe {
            if self.is_bytes {
                for c in text.take(self.width) {
                    *ptr.add(len) = c as u8;
                    len += 1;
                }
                std::ptr::write_bytes(ptr.add(len), 0, self.width - len);
            } else {
                for c in text.take(self.width) {
                    let c = if self.swapped { c.swap_bytes() } else { c };
                    (ptr as *mut u32).add(len).write_unaligned(c);
                    len += 1;
                }
                std::ptr::write_bytes(ptr.add(4 * len), 0, 4 * (self.width - len));
            }
        }
    }
}

/// `bytes.decode("ascii")` would succeed.
pub(super) fn check_ascii_bytes(s: &[u32]) -> Result<()> {
    match s.iter().position(|&c| c >= 0x80) {
        None => Ok(()),
        Some(at) => Err(err!(
            UnicodeDecode,
            "'ascii' codec can't decode byte 0x{:x} in position {at}: ordinal not in range(128)",
            s[at]
        )),
    }
}

/// `str.encode("ascii")` would succeed.
pub(super) fn check_ascii_chars(s: &[u32]) -> Result<()> {
    check_chars(s, "ascii", |c| c < 0x80, "ordinal not in range(128)")
}

/// `str.encode("utf-8")` would succeed.
pub(super) fn check_utf8_chars(s: &[u32]) -> Result<()> {
    check_chars(s, "utf-8", |c| !(0xd800..0xe000).contains(&c), "surrogates not allowed")
}

/// The error for the first run of characters that a codec cannot encode.
fn check_chars(s: &[u32], codec: &str, valid: impl Fn(u32) -> bool, reason: &str) -> Result<()> {
    let Some(start) = s.iter().position(|&c| !valid(c)) else { return Ok(()) };
    let run = s[start..].iter().take_while(|&&c| !valid(c)).count();
    if run > 1 {
        bail!(
            UnicodeEncode,
            "'{codec}' codec can't encode characters in position {start}-{}: {reason}",
            start + run - 1
        );
    }
    let shown = match s[start] {
        c @ 0..0x100 => format!("\\x{c:02x}"),
        c @ 0x100..0x10000 => format!("\\u{c:04x}"),
        c => format!("\\U{c:08x}"),
    };
    Err(err!(
        UnicodeEncode,
        "'{codec}' codec can't encode character '{shown}' in position {start}: {reason}"
    ))
}

/// `bytes.decode("utf-8")`, with Python's `UnicodeDecodeError`.
pub(super) fn decode_utf8(s: &[u8]) -> Result<&str> {
    std::str::from_utf8(s).map_err(|e| {
        // Python and Rust agree on what the longest valid beginning of a character is.
        let start = e.valid_up_to();
        let (len, reason) = match e.error_len() {
            None => (s.len() - start, "unexpected end of data"),
            Some(len) if matches!(s[start], 0xc2..0xf5) => (len, "invalid continuation byte"),
            Some(len) => (len, "invalid start byte"),
        };
        if len == 1 {
            err!(
                UnicodeDecode,
                "'utf-8' codec can't decode byte 0x{:02x} in position {start}: {reason}",
                s[start]
            )
        } else {
            err!(
                UnicodeDecode,
                "'utf-8' codec can't decode bytes in position {start}-{}: {reason}",
                start + len - 1
            )
        }
    })
}

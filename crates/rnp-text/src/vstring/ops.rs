//! Operations on single UTF-8 strings: the `ENCODING::UTF8` side of
//! `_core/src/umath/string_buffer.h` and what the loops in
//! `_core/src/umath/stringdtype_ufuncs.cpp` add to it.
//!
//! Positions and widths count characters.  Unlike in fixed-width strings, a
//! trailing NUL is a character like any other.
//!
//! Strings are byte slices because that is what the storage has, and checking
//! them again would cost time.  They should be valid UTF-8.  For anything else
//! the results are unspecified, but everything stays within bounds.
//!
//! Functions that build a string write it to a buffer, replacing its contents.
//! A buffer that is reused does not have to be allocated for every element.

use std::cmp::Ordering;

use super::storage::StorageError;
use super::utf8;
use crate::error::{Error, Result};
use crate::strings::{Justify, Side, Strip, fastsearch, ops as fixed};
use crate::unicode;

/// Compares two strings (`NpyString_cmp`).  The order of the bytes is also that
/// of the code points.
#[inline]
pub fn compare(a: &[u8], b: &[u8]) -> Ordering {
    a.cmp(b)
}

/// `numpy.strings.str_len`: number of characters.
#[inline]
pub fn str_len(s: &[u8]) -> usize {
    utf8::num_codepoints(s)
}

#[inline]
fn all_chars(s: &[u8], predicate: impl Fn(u32) -> bool) -> bool {
    let s = utf8::valid_prefix(s);
    !s.is_empty() && s.chars().all(|c| predicate(u32::from(c)))
}

/// `numpy.strings.isalpha`
#[inline]
pub fn isalpha(s: &[u8]) -> bool {
    all_chars(s, unicode::is_alpha)
}

/// `numpy.strings.isdecimal`
#[inline]
pub fn isdecimal(s: &[u8]) -> bool {
    all_chars(s, unicode::is_decimal)
}

/// `numpy.strings.isdigit`
#[inline]
pub fn isdigit(s: &[u8]) -> bool {
    all_chars(s, unicode::is_digit)
}

/// `numpy.strings.isnumeric`
#[inline]
pub fn isnumeric(s: &[u8]) -> bool {
    all_chars(s, unicode::is_numeric)
}

/// `numpy.strings.isspace`
#[inline]
pub fn isspace(s: &[u8]) -> bool {
    all_chars(s, unicode::is_space)
}

/// `numpy.strings.isalnum`
#[inline]
pub fn isalnum(s: &[u8]) -> bool {
    all_chars(s, unicode::is_alnum)
}

/// `numpy.strings.islower`
#[inline]
pub fn islower(s: &[u8]) -> bool {
    has_case(s, unicode::is_lower, unicode::is_upper)
}

/// `numpy.strings.isupper`
#[inline]
pub fn isupper(s: &[u8]) -> bool {
    has_case(s, unicode::is_upper, unicode::is_lower)
}

#[inline]
fn has_case(s: &[u8], wanted: impl Fn(u32) -> bool, other: impl Fn(u32) -> bool) -> bool {
    let mut cased = false;
    for c in utf8::valid_prefix(s).chars() {
        let c = u32::from(c);
        if other(c) || unicode::is_title(c) {
            return false;
        }
        cased = cased || wanted(c);
    }
    cased
}

/// `numpy.strings.istitle`
#[inline]
pub fn istitle(s: &[u8]) -> bool {
    fixed::istitle_chars(utf8::valid_prefix(s).chars().map(u32::from))
}

/// A string restricted to the characters `start..end`.
struct Window<'a> {
    /// The bytes of the window.
    bytes: &'a [u8],
    /// Characters before the window.
    start: usize,
    /// Characters in the window.
    len: usize,
}

impl<'a> Window<'a> {
    /// Applies `start` and `end` with Python's rules.  `None` if the result has
    /// less than `min_len` characters.
    #[inline]
    fn new(s: &'a [u8], start: i64, end: i64, min_len: usize) -> Option<Self> {
        let len = utf8::num_codepoints(s);
        let chars = fixed::window(start, end, len, min_len)?;
        let bytes = if len == s.len() {
            // Only ASCII characters.
            &s[chars.clone()]
        } else {
            let first = utf8::byte_offset(s, chars.start);
            let rest = &s[first..];
            // Usually the window ends with the string.
            if chars.end == len {
                rest
            } else {
                &rest[..utf8::byte_offset(rest, chars.len())]
            }
        };
        Some(Window {
            bytes,
            start: chars.start,
            len: chars.len(),
        })
    }

    /// Converts a position in `bytes` to a character of the original string.
    #[inline]
    fn char_position(&self, byte: usize) -> isize {
        let index = if self.bytes.len() == self.len {
            byte
        } else {
            utf8::char_index(self.bytes, byte)
        };
        (self.start + index) as isize
    }
}

/// `numpy.strings.find`: position of the first `sub` in `s[start:end]`, or -1.
#[inline]
pub fn find(s: &[u8], sub: &[u8], start: i64, end: i64) -> isize {
    let Some(window) = Window::new(s, start, end, utf8::num_codepoints(sub)) else {
        return -1;
    };
    if sub.is_empty() {
        return window.start as isize;
    }
    fastsearch::find(window.bytes, sub).map_or(-1, |i| window.char_position(i))
}

/// `numpy.strings.rfind`: position of the last `sub` in `s[start:end]`, or -1.
#[inline]
pub fn rfind(s: &[u8], sub: &[u8], start: i64, end: i64) -> isize {
    let Some(window) = Window::new(s, start, end, utf8::num_codepoints(sub)) else {
        return -1;
    };
    if sub.is_empty() {
        return (window.start + window.len) as isize;
    }
    fastsearch::rfind(window.bytes, sub).map_or(-1, |i| window.char_position(i))
}

/// `numpy.strings.index`: like [`find`], but a missing substring is an error.
#[inline]
pub fn index(s: &[u8], sub: &[u8], start: i64, end: i64) -> Result<isize> {
    match find(s, sub, start, end) {
        -1 => Err(fixed::substring_not_found()),
        i => Ok(i),
    }
}

/// `numpy.strings.rindex`: like [`rfind`], but a missing substring is an error.
#[inline]
pub fn rindex(s: &[u8], sub: &[u8], start: i64, end: i64) -> Result<isize> {
    match rfind(s, sub, start, end) {
        -1 => Err(fixed::substring_not_found()),
        i => Ok(i),
    }
}

/// `numpy.strings.count`: non-overlapping occurrences of `sub` in
/// `s[start:end]`.
#[inline]
pub fn count(s: &[u8], sub: &[u8], start: i64, end: i64) -> isize {
    let Some(window) = Window::new(s, start, end, utf8::num_codepoints(sub)) else {
        return 0;
    };
    if sub.is_empty() {
        return window.len as isize + 1;
    }
    fastsearch::count(window.bytes, sub, usize::MAX) as isize
}

/// `numpy.strings.startswith` and `numpy.strings.endswith` (`tailmatch`).
#[inline]
pub fn tailmatch(s: &[u8], affix: &[u8], start: i64, end: i64, side: Side) -> bool {
    let Some(window) = Window::new(s, start, end, utf8::num_codepoints(affix)) else {
        return false;
    };
    match side {
        Side::Front => window.bytes.starts_with(affix),
        Side::Back => window.bytes.ends_with(affix),
    }
}

/// `numpy.strings.startswith`
#[inline]
pub fn startswith(s: &[u8], prefix: &[u8], start: i64, end: i64) -> bool {
    tailmatch(s, prefix, start, end, Side::Front)
}

/// `numpy.strings.endswith`
#[inline]
pub fn endswith(s: &[u8], suffix: &[u8], start: i64, end: i64) -> bool {
    tailmatch(s, suffix, start, end, Side::Back)
}

/// Removes characters from the ends of `s` as long as `strip_char` accepts
/// their bytes.
#[inline]
fn strip_where(mut s: &[u8], strip: Strip, strip_char: impl Fn(&[u8]) -> bool) -> &[u8] {
    if strip != Strip::Right {
        while !s.is_empty() {
            let (first, rest) = s.split_at(utf8::first_char_len(s));
            if !strip_char(first) {
                break;
            }
            s = rest;
        }
    }
    if strip != Strip::Left {
        while !s.is_empty() {
            let (rest, last) = s.split_at(utf8::last_char_start(s));
            if !strip_char(last) {
                break;
            }
            s = rest;
        }
    }
    s
}

/// `strip`, `lstrip` and `rstrip` without a `chars` argument.
#[inline]
pub fn strip_whitespace(s: &[u8], strip: Strip) -> &[u8] {
    strip_where(s, strip, |c| unicode::is_space(utf8::decode_char(c)))
}

/// `strip`, `lstrip` and `rstrip` with a `chars` argument.
///
/// NumPy looks for an ASCII character only among the first `n` *bytes* of
/// `chars`, where `n` is the number of its characters.  So with non-ASCII
/// characters in front, an ASCII character at the end of `chars` may not be
/// stripped: `"xé"` works, `"éx"` does not remove `x`.
#[inline]
pub fn strip_chars<'a>(s: &'a [u8], chars: &[u8], strip: Strip) -> &'a [u8] {
    let ascii_chars = &chars[..utf8::num_codepoints(chars)];
    strip_where(s, strip, |c| match *c {
        [c] => fastsearch::find_char(ascii_chars, c).is_some(),
        _ => fastsearch::find(chars, c).is_some(),
    })
}

/// Clears `out` and makes room for `size` bytes.
#[inline]
fn start(out: &mut Vec<u8>, size: usize, ufunc: &str) -> Result<()> {
    out.clear();
    out.try_reserve_exact(size)
        .map_err(|_| StorageError::Allocate.in_ufunc(ufunc))
}

/// `numpy.strings.add`
#[inline]
pub fn add(a: &[u8], b: &[u8], out: &mut Vec<u8>) -> Result<()> {
    start(out, a.len().saturating_add(b.len()), "add")?;
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    Ok(())
}

/// `numpy.strings.multiply`.  A negative `i64` factor means 0.
#[inline]
pub fn multiply(s: &[u8], factor: u64, out: &mut Vec<u8>) -> Result<()> {
    if factor == 0 || s.is_empty() {
        out.clear();
        return Ok(());
    }
    let size = usize::try_from(factor)
        .ok()
        .and_then(|factor| s.len().checked_mul(factor))
        .filter(|&size| size <= isize::MAX as usize)
        .ok_or_else(|| Error::overflow("Overflow encountered in string multiply"))?;
    start(out, size, "multiply")?;
    if let [c] = *s {
        out.resize(size, c);
    } else {
        for _ in 0..factor {
            out.extend_from_slice(s);
        }
    }
    Ok(())
}

/// `numpy.strings.replace`: replaces the first `count` occurrences, or all if
/// `count` is negative.  An empty `old` matches between all characters.
#[inline]
pub fn replace(s: &[u8], old: &[u8], new: &[u8], count: i64, out: &mut Vec<u8>) -> Result<()> {
    // `None` if there is no limit.
    let mut limit = usize::try_from(count).ok();
    if limit == Some(0) || old == new {
        start(out, s.len(), "replace")?;
        out.extend_from_slice(s);
        return Ok(());
    }

    // NumPy counts the matches first and allocates the largest size possible,
    // too, if characters are inserted between others.
    let (matches, growth) = if old.is_empty() {
        (s.len() + 1, new.len())
    } else {
        let growth = new.len().saturating_sub(old.len());
        let matches = if growth == 0 {
            0
        } else {
            fastsearch::count(s, old, limit.unwrap_or(usize::MAX))
        };
        (matches, growth)
    };
    let size = matches.saturating_mul(growth).saturating_add(s.len());
    start(out, size, "replace")?;

    let mut rest = s;
    let mut may_replace = || match &mut limit {
        Some(0) => false,
        Some(limit) => {
            *limit -= 1;
            true
        }
        None => true,
    };
    if old.is_empty() {
        while may_replace() {
            out.extend_from_slice(new);
            if rest.is_empty() {
                break;
            }
            let (first, tail) = rest.split_at(utf8::first_char_len(rest));
            out.extend_from_slice(first);
            rest = tail;
        }
    } else {
        while may_replace() {
            let Some(pos) = fastsearch::find(rest, old) else {
                break;
            };
            out.extend_from_slice(&rest[..pos]);
            out.extend_from_slice(new);
            rest = &rest[pos + old.len()..];
        }
    }
    out.extend_from_slice(rest);
    Ok(())
}

/// `numpy.strings.expandtabs`
#[inline]
pub fn expandtabs(s: &[u8], tabsize: i64, out: &mut Vec<u8>) -> Result<()> {
    let s = utf8::valid_prefix(s);
    let mut size = 0i64;
    for_expanded_tabs(s, tabsize, |piece| {
        size = size.wrapping_add(match piece {
            Piece::Spaces(count) => count,
            Piece::Char(len) => len as i64,
        });
        if size > i64::from(i32::MAX) || size < 0 {
            return Err(fixed::expandtabs_too_long());
        }
        Ok(())
    })?;
    start(out, size as usize, "expandtabs")?;
    let mut rest = s.as_bytes();
    for_expanded_tabs(s, tabsize, |piece| {
        match piece {
            // At most `i32::MAX`, or the first pass would have failed.
            Piece::Spaces(count) => out.resize(out.len() + count as usize, b' '),
            Piece::Char(len) => out.extend_from_slice(&rest[..len]),
        }
        rest = &rest[piece.source_len()..];
        Ok(())
    })
}

/// What a character becomes if tabs are expanded.
#[derive(Clone, Copy)]
enum Piece {
    /// A tab, replaced by a number of spaces.
    Spaces(i64),
    /// Any other character of the given size.
    Char(usize),
}

impl Piece {
    #[inline]
    fn source_len(self) -> usize {
        match self {
            Piece::Spaces(_) => 1,
            Piece::Char(len) => len,
        }
    }
}

#[inline]
fn for_expanded_tabs(
    s: &str,
    tabsize: i64,
    mut f: impl FnMut(Piece) -> Result<()>,
) -> Result<()> {
    let mut line_pos = 0i64;
    for c in s.chars() {
        if c == '\t' {
            let mut spaces = 0;
            if tabsize > 0 {
                spaces = tabsize - line_pos % tabsize;
                line_pos = line_pos.wrapping_add(spaces);
            }
            f(Piece::Spaces(spaces))?;
        } else {
            line_pos += 1;
            if c == '\n' || c == '\r' {
                line_pos = 0;
            }
            f(Piece::Char(c.len_utf8()))?;
        }
    }
    Ok(())
}

/// Name of the ufunc that pads a string.
pub(crate) fn pad_ufunc(justify: Justify) -> &'static str {
    match justify {
        Justify::Center => "_center",
        Justify::Left => "_ljust",
        Justify::Right => "_rjust",
    }
}

/// `numpy.strings.center`, `ljust` and `rjust`.
///
/// Only the first character of `fill` is used, or NUL if it is empty.  The
/// caller has to check that there is exactly one: "The fill character must be
/// exactly one character long" is raised in Python.
#[inline]
pub fn pad(
    s: &[u8],
    width: i64,
    fill: &[u8],
    justify: Justify,
    out: &mut Vec<u8>,
) -> Result<()> {
    let ufunc = pad_ufunc(justify);
    let fill = utf8::encode_char(utf8::decode_char(fill));
    let len = utf8::num_codepoints(s);
    let width = to_width(width).max(len);
    let padding = width - len;
    let size = padding
        .checked_mul(fill.as_bytes().len())
        .and_then(|size| size.checked_add(s.len()))
        .filter(|&size| size <= isize::MAX as usize)
        .ok_or_else(|| Error::overflow(format!("Overflow encountered in {ufunc}")))?;
    start(out, size, ufunc)?;
    let (left, right) = fixed::split_padding(padding, width, justify);
    push_repeated(out, fill.as_bytes(), left);
    out.extend_from_slice(s);
    push_repeated(out, fill.as_bytes(), right);
    Ok(())
}

#[inline]
fn to_width(width: i64) -> usize {
    usize::try_from(width.max(0)).unwrap_or(usize::MAX)
}

#[inline]
fn push_repeated(out: &mut Vec<u8>, c: &[u8], count: usize) {
    if let [c] = *c {
        out.resize(out.len() + count, c);
    } else {
        for _ in 0..count {
            out.extend_from_slice(c);
        }
    }
}

/// `numpy.strings.zfill`
#[inline]
pub fn zfill(s: &[u8], width: i64, out: &mut Vec<u8>) -> Result<()> {
    let len = utf8::num_codepoints(s);
    let zeros = to_width(width).saturating_sub(len);
    let size = zeros
        .checked_add(s.len())
        .filter(|&size| size <= isize::MAX as usize)
        .ok_or_else(|| Error::overflow("Overflow encountered in zfill"))?;
    start(out, size, "zfill")?;
    let sign_len = usize::from(matches!(s.first(), Some(b'+' | b'-')));
    let (sign, digits) = s.split_at(sign_len);
    out.extend_from_slice(sign);
    push_repeated(out, b"0", zeros);
    out.extend_from_slice(digits);
    Ok(())
}

/// `numpy.strings.partition` and `rpartition`.
#[inline]
pub fn partition<'a>(s: &'a [u8], sep: &'a [u8], side: Side) -> Result<[&'a [u8]; 3]> {
    if sep.is_empty() {
        return Err(fixed::empty_separator());
    }
    let found = match side {
        Side::Front => fastsearch::find(s, sep),
        Side::Back => fastsearch::rfind(s, sep),
    };
    Ok(match (found, side) {
        (Some(i), _) => [&s[..i], sep, &s[i + sep.len()..]],
        (None, Side::Front) => [s, &[], &[]],
        (None, Side::Back) => [&[], &[], s],
    })
}

/// `numpy.strings.slice`: `s[start:stop:step]`.
///
/// `offsets` is a buffer for the positions of the characters, which keeps its
/// memory between calls.
pub fn slice(
    s: &[u8],
    start: isize,
    stop: isize,
    step: isize,
    offsets: &mut Vec<usize>,
    out: &mut Vec<u8>,
) -> Result<()> {
    if step == 0 {
        return Err(fixed::zero_step());
    }
    out.clear();
    offsets.clear();
    let mut offset = 0;
    while offset < s.len() {
        offsets.push(offset);
        offset += utf8::first_char_len(&s[offset..]);
    }
    let (first, count) = fixed::adjust_slice(offsets.len(), start, stop, step);
    offsets.push(s.len());

    if step == 1 {
        let first = first as usize;
        let piece = &s[offsets[first]..offsets[first + count]];
        self::start(out, piece.len(), "slice")?;
        out.extend_from_slice(piece);
        return Ok(());
    }
    // The selected characters are at most the whole string.
    self::start(out, s.len().min(count.saturating_mul(4)), "slice")?;
    let mut i = first;
    for _ in 0..count {
        out.extend_from_slice(&s[offsets[i as usize]..offsets[i as usize + 1]]);
        // An extreme step overflows after the last character.
        i = i.wrapping_add(step);
    }
    Ok(())
}

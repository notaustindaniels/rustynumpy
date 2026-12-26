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
use crate::strings::ops::{self as fixed, Piece};
use crate::strings::{Justify, Side, Strip, fastsearch};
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
        Side::Front => {
            window.bytes.len() >= affix.len()
                && fixed::equal_ends(&window.bytes[..affix.len()], affix)
        }
        Side::Back => {
            window.bytes.len() >= affix.len()
                && fixed::equal_ends(&window.bytes[window.bytes.len() - affix.len()..], affix)
        }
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
    let s = utf8::valid_prefix(s).as_bytes();
    let mut size = 0i64;
    fixed::for_expanded_tabs(s, tabsize, utf8::num_codepoints, |piece| {
        size = size.wrapping_add(match piece {
            Piece::Text(text) => text.len() as i64,
            Piece::Spaces(count) => count,
        });
        if size > i64::from(i32::MAX) || size < 0 {
            return Err(fixed::expandtabs_too_long());
        }
        Ok(())
    })?;
    start(out, size as usize, "expandtabs")?;
    fixed::for_expanded_tabs(s, tabsize, utf8::num_codepoints, |piece| {
        match piece {
            Piece::Text(text) => out.extend_from_slice(text),
            // At most `i32::MAX`, or the first pass would have failed.
            Piece::Spaces(count) => out.resize(out.len() + count as usize, b' '),
        }
        Ok(())
    })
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
pub fn pad(s: &[u8], width: i64, fill: &[u8], justify: Justify, out: &mut Vec<u8>) -> Result<()> {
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

#[cfg(test)]
mod tests {
    use super::*;

    const END: i64 = i64::MAX;

    /// Results come from the functions of `numpy.strings`.
    #[track_caller]
    fn check(expected: &str, f: impl FnOnce(&mut Vec<u8>) -> Result<()>) {
        // The previous contents of the buffer do not matter.
        let mut out = b"previous".to_vec();
        f(&mut out).unwrap();
        assert_eq!(std::str::from_utf8(&out), Ok(expected));
    }

    fn b(s: &str) -> &[u8] {
        s.as_bytes()
    }

    #[test]
    fn positions_count_characters() {
        let s = b("héllo héllo");
        assert_eq!(find(s, b"llo", 3, END), 8);
        assert_eq!(rfind(s, b"llo", 0, END), 8);
        assert_eq!(rfind(s, b"llo", 0, -1), 2);
        assert_eq!(index(s, b("é"), 2, END), Ok(7));
        assert_eq!(rindex(s, b("é"), 0, 7), Ok(1));
        assert_eq!(
            index(s, b"x", 0, END),
            Err(Error::value("substring not found"))
        );
        assert_eq!(find(b("é"), b"", 1, END), 1);
        assert_eq!(find(b("é"), b"", 2, END), -1);
        assert_eq!(rfind(b("éa"), b"", 0, 1), 1);
        assert_eq!(count(b("ééé"), b("éé"), 0, END), 1);
        assert_eq!(count(b("éé"), b"", 0, END), 3);
        assert_eq!(count(b("éaé"), b("é"), 1, END), 1);
        assert!(startswith(b("éab"), b"ab", 1, END));
        assert!(endswith(b("éab"), b("é"), 0, 1));
        assert!(!startswith(b("éab"), b"", 4, END));
        assert!(!endswith(b"ab", b"abc", 0, END));
    }

    #[test]
    fn nuls_are_characters() {
        assert_eq!(str_len(b("hé\0")), 3);
        assert_eq!(str_len(b"\0\0"), 2);
        assert_eq!(compare(b"a\0", b"a"), Ordering::Greater);
        assert_eq!(find(b"a\0", b"\0", 0, END), 1);
        assert_eq!(strip_whitespace(b"a\0 ", Strip::Both), b"a\0");
    }

    #[test]
    fn character_classes() {
        assert!(isalpha(b("é中")) && !isalpha(b("é1")) && !isalpha(b""));
        assert!(isalnum(b("a½")) && !isalnum(b"a-"));
        assert!(isspace(b("\u{2003}\u{1c}")) && !isspace(b"a ") && !isspace(b""));
        assert!(isdigit(b("²")) && !isdigit(b"1a"));
        assert!(!isdecimal(b("²")) && isdecimal(b("\u{661}")));
        assert!(isnumeric(b("½")) && isnumeric(b("一")) && !isnumeric(b"a"));
        assert!(istitle(b("\u{1c5}a")) && !istitle(b("\u{1c5}A")));
        assert!(!islower(b("\u{1c5}a")) && islower(b("\u{aa}")));
        assert!(!isupper(b("\u{1c5}")) && isupper(b"A1"));
    }

    #[test]
    fn strip() {
        assert_eq!(
            strip_whitespace(b("\u{2003} aé\u{3000}"), Strip::Both),
            b("aé")
        );
        assert_eq!(strip_whitespace(b" a ", Strip::Left), b"a ");
        assert_eq!(strip_whitespace(b" a ", Strip::Right), b" a");
        assert_eq!(strip_whitespace(b("\u{3000} "), Strip::Right), b"");
        assert_eq!(strip_chars(b("xéax"), b("xé"), Strip::Both), b"a");
        assert_eq!(strip_chars(b"a", b"", Strip::Both), b"a");
    }

    /// NumPy does not find `x`, the third byte of two characters.
    #[test]
    fn strip_misses_ascii_characters_after_others() {
        assert_eq!(strip_chars(b("éxé"), b("éx"), Strip::Both), b"x");
        assert_eq!(strip_chars(b("xéx"), b("éx"), Strip::Both), b("xéx"));
        assert_eq!(strip_chars(b("xéx"), b("xé"), Strip::Both), b"");
    }

    #[test]
    fn replacement() {
        check("-é-a-", |out| replace(b("éa"), b"", b"-", -1, out));
        check("-é-a", |out| replace(b("éa"), b"", b"-", 2, out));
        check("-é-a-", |out| replace(b("éa"), b"", b"-", 9, out));
        check("eeaé", |out| replace(b("éaé"), b("é"), b"ee", 1, out));
        check("ba", |out| replace(b"aaa", b"aa", b"b", -1, out));
        check("aaa", |out| replace(b"aaa", b"aa", b"b", 0, out));
        check("aaa", |out| replace(b"aaa", b"aa", b"aa", -1, out));
    }

    #[test]
    fn new_strings() {
        check("aé", |out| add(b"a", b("é"), out));
        check("ééé", |out| multiply(b("é"), 3, out));
        check("aaa", |out| multiply(b"a", 3, out));
        check("", |out| multiply(b"a", 0, out));
        check("", |out| multiply(b"", u64::MAX, out));
        check("é   b\n    ", |out| expandtabs(b("é\tb\n\t"), 4, out));
        check("éb\n", |out| expandtabs(b("é\tb\n\t"), 0, out));
        check("-00é", |out| zfill(b("-é"), 4, out));
        check("+000", |out| zfill(b"+", 4, out));
        check("0000", |out| zfill(b"", 4, out));
        check("12345", |out| zfill(b"12345", 4, out));
    }

    #[test]
    fn padding() {
        let fill = b("中");
        check("中中é中中", |out| {
            pad(b("é"), 5, fill, Justify::Center, out)
        });
        check("中中éa中", |out| {
            pad(b("éa"), 5, fill, Justify::Center, out)
        });
        check("é  ", |out| pad(b("é"), 3, b" ", Justify::Left, out));
        check("00é", |out| pad(b("é"), 3, b"0", Justify::Right, out));
        check("é", |out| pad(b("é"), i64::MIN, b"0", Justify::Right, out));
    }

    #[test]
    fn partitions() {
        let (s, sep) = (b("aébéc"), b("é"));
        assert_eq!(partition(s, sep, Side::Front), Ok([b"a", sep, b("béc")]));
        assert_eq!(partition(s, sep, Side::Back), Ok([b("aéb"), sep, b"c"]));
        assert_eq!(partition(s, b"x", Side::Front), Ok([s, b"", b""]));
        assert_eq!(partition(s, b"x", Side::Back), Ok([b"", b"", s]));
        assert_eq!(
            partition(s, b"", Side::Back),
            Err(Error::value("empty separator"))
        );
    }

    #[test]
    fn slices() {
        let s = b("hél中o");
        let mut offsets = Vec::new();
        let mut check_slice = |start, stop, step, expected| {
            check(expected, |out| {
                slice(s, start, stop, step, &mut offsets, out)
            });
        };
        check_slice(1, 4, 1, "él中");
        check_slice(-1, isize::MIN, -2, "olh");
        check_slice(-2, isize::MAX, 1, "中o");
        check_slice(4, 1, 1, "");
        check_slice(0, 5, isize::MAX, "h");
        let error = Error::value("slice step cannot be zero");
        assert_eq!(slice(s, 0, 1, 0, &mut offsets, &mut Vec::new()), Err(error));
    }

    #[test]
    fn results_that_are_too_long() {
        let mut out = Vec::new();
        let error = |message| Err(Error::overflow(message));
        assert_eq!(
            multiply(b"ab", i64::MAX as u64, &mut out),
            error("Overflow encountered in string multiply")
        );
        assert_eq!(
            multiply(b"ab", u64::MAX, &mut out),
            error("Overflow encountered in string multiply")
        );
        assert_eq!(
            expandtabs(b"a\t", 1 << 31, &mut out),
            error("new string is too long")
        );
        assert_eq!(
            pad(b"a", i64::MAX, b("é"), Justify::Left, &mut out),
            error("Overflow encountered in _ljust")
        );
        // The size of the string fits, but there is not so much memory.
        for result in [
            multiply(b"a", i64::MAX as u64, &mut out),
            pad(b"", i64::MAX, b"x", Justify::Center, &mut out),
            zfill(b"", i64::MAX, &mut out),
        ] {
            let message = result.unwrap_err().to_string();
            let start = "MemoryError: Failed to allocate string in ";
            assert!(message.starts_with(start), "{message}");
        }
    }

    /// Whatever the bytes are, nothing panics.
    #[test]
    fn malformed_strings() {
        let bytes = [0x00, b'\t', b'a', 0x80, 0xC3, 0xE4, 0xF0, 0xFF];
        let strings: Vec<Vec<u8>> = (0..512usize)
            .map(|i| [i % 8, i / 8 % 8, i / 64].map(|k| bytes[k]).to_vec())
            .collect();
        let mut out = Vec::new();
        let mut offsets = Vec::new();
        for (s, other) in strings.iter().zip(strings.iter().rev()) {
            for class in [isalpha, isdecimal, isnumeric, isspace, islower, istitle] {
                class(s);
            }
            for (start, end) in [(0, END), (1, 2), (-2, -1)] {
                find(s, other, start, end);
                rfind(s, &other[1..], start, end);
                count(s, &other[2..], start, end);
                startswith(s, &other[2..], start, end);
                endswith(s, &other[1..], start, end);
                let (start, end) = (start as isize, end as isize);
                slice(s, start, end, 1, &mut offsets, &mut out).unwrap();
                slice(s, end, start, -1, &mut offsets, &mut out).unwrap();
            }
            strip_whitespace(s, Strip::Both);
            strip_chars(s, other, Strip::Both);
            replace(s, b"", other, -1, &mut out).unwrap();
            replace(s, &other[2..], b"xy", -1, &mut out).unwrap();
            expandtabs(s, 4, &mut out).unwrap();
            pad(s, 5, other, Justify::Center, &mut out).unwrap();
            zfill(s, 5, &mut out).unwrap();
            partition(s, &other[2..], Side::Back).unwrap();
        }
    }
}

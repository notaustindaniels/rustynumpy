//! UTF-8 helpers, ported from
//! `_core/src/multiarray/stringdtype/utf8_utils.{c,h}`.
//!
//! StringDType stores valid UTF-8, but nothing enforces that at this level, so
//! all functions accept arbitrary bytes.  For malformed input the results are
//! unspecified unless documented; there are never reads out of bounds.

use std::ops::Range;

/// Length in bytes of the character that starts with `lead`; 0 if no character
/// can start with it (`num_bytes_for_utf8_character`).
#[inline]
pub fn char_len(lead: u8) -> usize {
    match lead >> 3 {
        0..=15 => 1,
        24..=27 => 2,
        28 | 29 => 3,
        30 => 4,
        _ => 0,
    }
}

/// Length of the first character of `s`, limited to `1..=s.len()` so that
/// walking over malformed input always makes progress and stays in bounds.  0
/// if `s` is empty (`num_bytes_for_utf8_character_bounded`).
#[inline]
pub fn first_char_len(s: &[u8]) -> usize {
    s.first().map_or(0, |&c| char_len(c).max(1).min(s.len()))
}

/// Decodes the character at the start of `s` without validating it
/// (`utf8_char_to_ucs4_code`).  Bytes missing at the end count as zero, and so
/// does the whole character if `s` is empty.
#[inline]
pub fn decode_char(s: &[u8]) -> u32 {
    let byte = |i: usize| u32::from(s.get(i).copied().unwrap_or(0));
    let c = byte(0);
    match c {
        0..=0x7F => c,
        // 110yyyyy 10zzzzzz -> 00000yyy yyzzzzzz
        0x80..=0xDF => ((c << 6) + byte(1)).wrapping_sub((0xC0 << 6) + 0x80),
        // 1110xxxx 10yyyyyy 10zzzzzz -> xxxxyyyy yyzzzzzz
        0xE0..=0xEF => {
            ((c << 12) + (byte(1) << 6) + byte(2)).wrapping_sub((0xE0 << 12) + (0x80 << 6) + 0x80)
        }
        // 11110www 10xxxxxx 10yyyyyy 10zzzzzz -> 000wwwxx xxxxyyyy yyzzzzzz
        _ => ((c << 18) + (byte(1) << 12) + (byte(2) << 6) + byte(3))
            .wrapping_sub((0xF0 << 18) + (0x80 << 12) + (0x80 << 6) + 0x80),
    }
}

/// An encoded character.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodedChar {
    bytes: [u8; 4],
    len: u8,
}

impl EncodedChar {
    /// The bytes of the character.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..usize::from(self.len)]
    }
}

/// Encodes a code point (`ucs4_code_to_utf8_char`).
///
/// Nothing is checked: surrogates give the bytes one would expect, which are
/// not valid UTF-8, and numbers above `0x10FFFF` give garbage.
#[inline]
pub fn encode_char(code: u32) -> EncodedChar {
    let tail = |shift: u32| 0x80 | (code >> shift & 0x3F) as u8;
    let (bytes, len) = match code {
        0..=0x7F => ([code as u8, 0, 0, 0], 1),
        0x80..=0x07FF => ([0xC0 | (code >> 6) as u8, tail(0), 0, 0], 2),
        0x0800..=0xFFFF => ([0xE0 | (code >> 12) as u8, tail(6), tail(0), 0], 3),
        _ => ([0xF0 | (code >> 18) as u8, tail(12), tail(6), tail(0)], 4),
    };
    EncodedChar { bytes, len }
}

/// Number of bytes needed for a code point, or `None` for surrogates and
/// numbers above `0x10FFFF` (`num_utf8_bytes_for_codepoint`).
#[inline]
pub fn encoded_len(code: u32) -> Option<usize> {
    match code {
        0..=0x7F => Some(1),
        0x80..=0x07FF => Some(2),
        0xD800..=0xDFFF => None,
        0x0800..=0xFFFF => Some(3),
        0x1_0000..=0x10_FFFF => Some(4),
        _ => None,
    }
}

/// Size of a NUL-padded UCS4 string in UTF-8 (`utf8_size`).
///
/// Returns the number of characters without the padding and the number of bytes
/// they need, or `None` if there is an invalid code point.
pub fn size_of_ucs4(s: &[u32]) -> Option<(usize, usize)> {
    let len = s.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1);
    let mut bytes = 0;
    for &c in &s[..len] {
        bytes += encoded_len(c)?;
    }
    Some((len, bytes))
}

/// Appends a NUL-padded UCS4 string to `out`.  Returns whether all of its code
/// points are valid; nothing is appended otherwise.
pub fn encode_ucs4(s: &[u32], out: &mut Vec<u8>) -> bool {
    let Some((len, bytes)) = size_of_ucs4(s) else {
        return false;
    };
    out.reserve(bytes);
    for &c in &s[..len] {
        out.extend_from_slice(encode_char(c).as_bytes());
    }
    true
}

/// Decodes `s` into the NUL-padded UCS4 string `out`, cutting off what does
/// not fit.  Returns the number of characters written.
pub fn decode_to_ucs4(s: &[u8], out: &mut [u32]) -> usize {
    let mut rest = s;
    let mut written = 0;
    while written < out.len() && !rest.is_empty() {
        out[written] = decode_char(rest);
        rest = &rest[first_char_len(rest)..];
        written += 1;
    }
    out[written..].fill(0);
    written
}

/// Size of NUL-padded bytes that hold UTF-8, without the padding.  `None` if
/// they are not valid, complete UTF-8 (`utf8_buffer_size`).
pub fn trimmed_size(s: &[u8]) -> Option<usize> {
    let len = s.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1);
    std::str::from_utf8(&s[..len]).ok().map(str::len)
}

/// The longest valid prefix of `s`.  NumPy's functions that count characters
/// first ignore everything after it.
#[inline]
pub fn valid_prefix(s: &[u8]) -> &str {
    match std::str::from_utf8(s) {
        Ok(text) => text,
        Err(error) => {
            // SAFETY: this is what `valid_up_to` promises.
            unsafe { std::str::from_utf8_unchecked(&s[..error.valid_up_to()]) }
        }
    }
}

/// Number of characters.  Counting stops at the first byte that is not valid
/// (`num_codepoints_for_utf8_bytes`).
#[inline]
pub fn num_codepoints(s: &[u8]) -> usize {
    if is_ascii(s) {
        return s.len();
    }
    valid_prefix(s).chars().count()
}

/// Like `s.is_ascii()`, but faster for the short strings that are typical for
/// arrays.
#[inline]
pub(crate) fn is_ascii(s: &[u8]) -> bool {
    const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
    if s.len() > 16 {
        s.is_ascii()
    } else if let (Some(first), Some(last)) = (s.first_chunk(), s.last_chunk()) {
        // The two words may overlap.
        (u64::from_ne_bytes(*first) | u64::from_ne_bytes(*last)) & HIGH_BITS == 0
    } else if let (Some(first), Some(last)) = (s.first_chunk(), s.last_chunk()) {
        let bits = u32::from_ne_bytes(*first) | u32::from_ne_bytes(*last);
        bits & HIGH_BITS as u32 == 0
    } else {
        s.iter().fold(0, |bits, &c| bits | c) < 0x80
    }
}

/// Position in bytes of character `index`, or the length of `s` if there are
/// not as many characters.
#[inline]
pub fn byte_offset(s: &[u8], index: usize) -> usize {
    let mut offset = 0;
    for _ in 0..index {
        if offset >= s.len() {
            break;
        }
        offset += first_char_len(&s[offset..]);
    }
    offset
}

/// Range in bytes of the characters `start..end` (`find_start_end_locs`).
#[inline]
pub fn byte_range(s: &[u8], start: usize, end: usize) -> Range<usize> {
    let first = byte_offset(s, start);
    first..first + byte_offset(&s[first..], end.saturating_sub(start))
}

/// Number of characters that start before byte `offset`
/// (`utf8_character_index`).
#[inline]
pub fn char_index(s: &[u8], offset: usize) -> usize {
    let mut index = 0;
    let mut consumed = 0;
    while consumed < s.len() && consumed < offset {
        consumed += first_char_len(&s[consumed..]);
        index += 1;
    }
    index
}

/// Start of the last character of `s` (`find_previous_utf8_character`), 0 if
/// there is no byte that can start a character.
#[inline]
pub fn last_char_start(s: &[u8]) -> usize {
    s.iter().rposition(|&c| c & 0xC0 != 0x80).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoding_round_trips_for_every_character() {
        for c in (0..=0x10_FFFF).filter_map(char::from_u32) {
            let code = u32::from(c);
            let encoded = encode_char(code);
            let mut buffer = [0; 4];
            assert_eq!(encoded.as_bytes(), c.encode_utf8(&mut buffer).as_bytes());
            assert_eq!(encoded_len(code), Some(c.len_utf8()));
            assert_eq!(char_len(encoded.as_bytes()[0]), c.len_utf8());
            assert_eq!(decode_char(encoded.as_bytes()), code);
        }
        assert_eq!(encoded_len(0xD800), None);
        assert_eq!(encoded_len(0xDFFF), None);
        assert_eq!(encoded_len(0x11_0000), None);
        assert_eq!(encode_char(0xD800).as_bytes(), [0xED, 0xA0, 0x80]);
    }

    #[test]
    fn positions() {
        let s = "a\u{e9}\u{4e00}\u{1f600}z".as_bytes();
        assert_eq!(num_codepoints(s), 5);
        let offsets = [0, 1, 3, 6, 10, 11];
        for (i, &offset) in offsets.iter().enumerate() {
            assert_eq!(byte_offset(s, i), offset);
            assert_eq!(char_index(s, offset), i);
        }
        assert_eq!(byte_offset(s, 100), s.len());
        assert_eq!(byte_range(s, 1, 4), 1..10);
        assert_eq!(byte_range(s, 2, 1), 3..3);
        assert_eq!(last_char_start(&s[..10]), 6);
        assert_eq!(last_char_start(b""), 0);
    }

    #[test]
    fn padding_is_trimmed() {
        assert_eq!(size_of_ucs4(&[0x61, 0, 0xE9, 0, 0]), Some((3, 4)));
        assert_eq!(size_of_ucs4(&[0, 0]), Some((0, 0)));
        assert_eq!(size_of_ucs4(&[0x61, 0xD800]), None);
        assert_eq!(trimmed_size(b"a\0\xC3\xA9\0\0"), Some(4));
        assert_eq!(trimmed_size(b"\0\0"), Some(0));
        assert_eq!(trimmed_size(b"a\xC3"), None);
        assert_eq!(trimmed_size(b"a\xED\xA0\x80"), None);

        let mut out = Vec::new();
        assert!(encode_ucs4(&[0x61, 0, 0x1F600, 0], &mut out));
        assert_eq!(out, "a\0\u{1f600}".as_bytes());
        assert!(!encode_ucs4(&[0x61, 0x11_0000], &mut out));
        assert_eq!(out.len(), 6);
        let mut decoded = [7; 5];
        assert_eq!(decode_to_ucs4(&out, &mut decoded), 3);
        assert_eq!(decoded, [0x61, 0, 0x1F600, 0, 0]);
        let mut decoded = [7; 2];
        assert_eq!(decode_to_ucs4(&out, &mut decoded), 2);
    }

    #[test]
    fn malformed_input_is_harmless() {
        assert_eq!(num_codepoints(b"ab\xC3"), 2);
        assert_eq!(num_codepoints(b"ab\xFFcd"), 2);
        assert_eq!(valid_prefix(b"\xE4\xB8"), "");
        for lead in 0..=255u8 {
            for s in [&[lead][..], &[lead, 0x80], &[lead, 0x80, 0xFF], &[lead; 7]] {
                decode_char(s);
                let len = first_char_len(s);
                assert!(1 <= len && len <= s.len());
                assert_eq!(byte_offset(s, 100), s.len());
                assert!(char_index(s, 100) <= s.len());
                assert!(last_char_start(s) < s.len());
                decode_to_ucs4(s, &mut [0; 9]);
            }
        }
    }
}

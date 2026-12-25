//! UTF-8 helpers (`multiarray/stringdtype/utf8_utils.{c,h}`).
//!
//! NumPy trusts most of its UTF-8. These functions give the same answers for valid
//! text and stay within the slice for any other bytes.

use crate::strings::search::Unit;

/// Length of a character according to its first byte; 0 for a byte that cannot
/// start one (`num_bytes_for_utf8_character`).
#[inline]
pub fn num_bytes_for_utf8_character(lead: u8) -> usize {
    match lead {
        0..=0x7f => 1,
        0x80..=0xbf => 0,
        0xc0..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf7 => 4,
        0xf8..=0xff => 0,
    }
}

/// How far to step over the character at the start of `s`: between 1 and
/// `s.len()`, and 0 if `s` is empty (`num_bytes_for_utf8_character_bounded`).
#[inline]
pub fn utf8_char_len(s: &[u8]) -> usize {
    match s.first() {
        None => 0,
        Some(&lead) => num_bytes_for_utf8_character(lead).clamp(1, s.len().max(1)),
    }
}

/// Code point and size of the character at the start of `s`, which must not be
/// empty. Does not validate; bytes missing at the end count as zero, and the size
/// may then exceed the slice (`utf8_char_to_ucs4_code`).
#[inline]
pub fn utf8_char_to_ucs4(s: &[u8]) -> (u32, usize) {
    let byte = |i: usize| s.get(i).map_or(0, |&b| b as u32);
    let c0 = s[0] as u32;
    match c0 {
        0..=0x7f => (c0, 1),
        0x80..=0xdf => ((c0 << 6).wrapping_add(byte(1)).wrapping_sub((0xc0 << 6) + 0x80), 2),
        0xe0..=0xef => {
            let sum = (c0 << 12) + (byte(1) << 6) + byte(2);
            (sum.wrapping_sub((0xe0 << 12) + (0x80 << 6) + 0x80), 3)
        }
        _ => {
            let sum = (c0 << 18) + (byte(1) << 12) + (byte(2) << 6) + byte(3);
            (sum.wrapping_sub((0xf0 << 18) + (0x80 << 12) + (0x80 << 6) + 0x80), 4)
        }
    }
}

/// Position of the character `nchar` characters before position `at` of `s`,
/// at least 0.
#[inline]
pub fn find_previous_utf8_character(s: &[u8], mut at: usize, nchar: usize) -> usize {
    for _ in 0..nchar {
        if at == 0 {
            break;
        }
        at -= 1;
        while at > 0 && s[at] & 0xc0 == 0x80 {
            at -= 1;
        }
    }
    at
}

/// Bytes needed for a code point; `None` for surrogates and values that are not
/// code points.
#[inline]
pub fn num_utf8_bytes_for_codepoint(code: u32) -> Option<usize> {
    match code {
        0..=0x7f => Some(1),
        0x80..=0x7ff => Some(2),
        0xd800..=0xdfff => None,
        0x800..=0xffff => Some(3),
        0x1_0000..=0x10_ffff => Some(4),
        _ => None,
    }
}

/// Encode `code` at the start of `out`; returns its length. Does not reject
/// surrogates or values beyond U+10FFFF.
#[inline]
pub fn ucs4_code_to_utf8_char(code: u32, out: &mut [u8; 4]) -> usize {
    let continuation = |shift: u32| (0x80 | (code >> shift & 0x3f)) as u8;
    match code {
        0..=0x7f => {
            out[0] = code as u8;
            1
        }
        0x80..=0x7ff => {
            out[..2].copy_from_slice(&[(0xc0 | code >> 6) as u8, continuation(0)]);
            2
        }
        0x800..=0xffff => {
            let bytes = [(0xe0 | code >> 12) as u8, continuation(6), continuation(0)];
            out[..3].copy_from_slice(&bytes);
            3
        }
        _ => {
            *out = [(0xf0 | code >> 18) as u8, continuation(12), continuation(6), continuation(0)];
            4
        }
    }
}

/// Size of UTF-32 text in UTF-8: the numbers of characters and of bytes, both
/// without trailing NULs. `None` if a character cannot be encoded.
pub fn utf8_size<U: Unit>(codepoints: &[U]) -> Option<(usize, usize)> {
    let len = codepoints.iter().rposition(|&c| c != U::NUL).map_or(0, |i| i + 1);
    let mut num_bytes = 0usize;
    for c in &codepoints[..len] {
        num_bytes = num_bytes.checked_add(num_utf8_bytes_for_codepoint(c.code())?)?;
    }
    Some((len, num_bytes))
}

/// Size of UTF-8 text without trailing NULs; `None` if it is not valid, complete
/// UTF-8.
pub fn utf8_buffer_size(s: &[u8]) -> Option<usize> {
    let len = s.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1);
    std::str::from_utf8(&s[..len]).ok().map(str::len)
}

/// Number of characters, including NULs. `Err` holds the number of characters
/// before the first invalid or incomplete one.
pub fn num_codepoints_for_utf8_bytes(s: &[u8]) -> Result<usize, usize> {
    // Rust's validation accepts the same sequences as NumPy's state machine.
    match std::str::from_utf8(s) {
        Ok(text) => Ok(text.chars().count()),
        Err(e) => Err(s[..e.valid_up_to()].iter().filter(|&&b| b & 0xc0 != 0x80).count()),
    }
}

/// Byte positions of the characters number `start` and `end`; positions beyond
/// the text give its end (`find_start_end_locs`).
pub fn find_start_end_locs(s: &[u8], start: usize, end: usize) -> (usize, usize) {
    let (mut at, mut index) = (0, 0);
    let mut start_loc = (start == 0).then_some(0);
    while at < s.len() && index < end {
        at += utf8_char_len(&s[at..]);
        index += 1;
        if index == start {
            start_loc = Some(at);
        }
    }
    (start_loc.unwrap_or(s.len()), at)
}

/// Number of characters that start before byte `offset` of `s`
/// (`utf8_character_index`).
pub fn utf8_character_index(s: &[u8], offset: usize) -> usize {
    let (mut at, mut index) = (0, 0);
    while at < s.len() && at < offset {
        at += utf8_char_len(&s[at..]);
        index += 1;
    }
    index
}

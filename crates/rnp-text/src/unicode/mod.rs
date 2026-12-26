//! CPython's character properties and case mappings.
//!
//! NumPy's string ufuncs (`_core/src/umath/string_buffer.h`) and its text
//! reader (`_core/src/multiarray/textreading`) classify characters with
//! `Py_UNICODE_ISALPHA` and friends, and `numpy.strings.upper` & co. call the
//! `str` methods.  This module provides the same functions for Python 3.13,
//! backed by tables generated with `tools/gen_unicode_tables.py`.
//!
//! Characters are plain `u32` values because NumPy arrays may hold anything:
//! surrogates and values above U+10FFFF simply have no properties, as in
//! CPython.

mod tables;

pub use tables::UNICODE_VERSION;

use tables::*;

const ASCII_DIGIT: u16 = DECIMAL | DIGIT | NUMERIC;

#[inline]
fn flags(c: u32) -> u16 {
    let record = if c < 256 {
        FLAG_LATIN1[c as usize]
    } else if c <= 0x10FFFF {
        let c = c as usize;
        let mid = FLAG_TOP[c >> (FLAG_LEAF_SHIFT + FLAG_MID_SHIFT)] as usize;
        let mid_low = (c >> FLAG_LEAF_SHIFT) & ((1 << FLAG_MID_SHIFT) - 1);
        let leaf = FLAG_MID[(mid << FLAG_MID_SHIFT) | mid_low] as usize;
        FLAG_LEAF[(leaf << FLAG_LEAF_SHIFT) | (c & ((1 << FLAG_LEAF_SHIFT) - 1))]
    } else {
        0
    };
    FLAG_RECORDS[record as usize]
}

/// `Py_UNICODE_ISALPHA`.
#[inline]
pub fn is_alpha(c: u32) -> bool {
    flags(c) & ALPHA != 0
}

/// `Py_UNICODE_ISDECIMAL`.
#[inline]
pub fn is_decimal(c: u32) -> bool {
    flags(c) & DECIMAL != 0
}

/// `Py_UNICODE_ISDIGIT`.
#[inline]
pub fn is_digit(c: u32) -> bool {
    flags(c) & DIGIT != 0
}

/// `Py_UNICODE_ISNUMERIC`.
#[inline]
pub fn is_numeric(c: u32) -> bool {
    flags(c) & NUMERIC != 0
}

/// `Py_UNICODE_ISALNUM`: alphabetic, decimal, digit or numeric.
#[inline]
pub fn is_alnum(c: u32) -> bool {
    flags(c) & (ALPHA | ASCII_DIGIT) != 0
}

/// `Py_UNICODE_ISSPACE`.
#[inline]
pub fn is_space(c: u32) -> bool {
    if c < 0x80 {
        matches!(c, 0x09..=0x0D | 0x1C..=0x20)
    } else {
        // U+3000 is the last one.
        c <= 0x3000 && flags(c) & SPACE != 0
    }
}

/// `Py_UNICODE_ISLOWER`.
#[inline]
pub fn is_lower(c: u32) -> bool {
    flags(c) & LOWER != 0
}

/// `Py_UNICODE_ISUPPER`.
#[inline]
pub fn is_upper(c: u32) -> bool {
    flags(c) & UPPER != 0
}

/// `Py_UNICODE_ISTITLE`.
#[inline]
pub fn is_title(c: u32) -> bool {
    flags(c) & TITLE != 0
}

/// `Py_UNICODE_ISPRINTABLE`: whether `repr` shows the character as it is.
#[inline]
pub fn is_printable(c: u32) -> bool {
    flags(c) & PRINTABLE != 0
}

/// `_PyUnicode_IsCased`.
#[inline]
pub fn is_cased(c: u32) -> bool {
    flags(c) & CASED != 0
}

/// `_PyUnicode_IsCaseIgnorable`.
#[inline]
pub fn is_case_ignorable(c: u32) -> bool {
    flags(c) & CASE_IGNORABLE != 0
}

/// Full case mapping of one character: one to three characters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaseMapping {
    chars: [u32; 3],
    len: u8,
}

impl CaseMapping {
    #[inline]
    fn single(c: u32) -> Self {
        CaseMapping {
            chars: [c, 0, 0],
            len: 1,
        }
    }

    #[inline]
    fn from_entry(c: u32, entry: i32) -> Self {
        if entry < EXPANSION_BASE {
            // The tables only hold deltas that lead to valid code points.
            return Self::single(c.wrapping_add_signed(entry));
        }
        let chars = EXPANSIONS[(entry - EXPANSION_BASE) as usize];
        CaseMapping {
            chars,
            len: if chars[2] == 0 { 2 } else { 3 },
        }
    }

    /// The mapped characters.
    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        &self.chars[..self.len as usize]
    }
}

impl core::ops::Deref for CaseMapping {
    type Target = [u32];

    #[inline]
    fn deref(&self) -> &[u32] {
        self.as_slice()
    }
}

#[inline]
fn case_record(c: u32) -> &'static (i32, i32, i32) {
    if c >= CASE_LIMIT {
        return &CASE_RECORDS[0];
    }
    let c = c as usize;
    let mid = CASE_TOP[c >> (CASE_LEAF_SHIFT + CASE_MID_SHIFT)] as usize;
    let mid_low = (c >> CASE_LEAF_SHIFT) & ((1 << CASE_MID_SHIFT) - 1);
    let leaf = CASE_MID[(mid << CASE_MID_SHIFT) | mid_low] as usize;
    let low = c & ((1 << CASE_LEAF_SHIFT) - 1);
    &CASE_RECORDS[CASE_LEAF[(leaf << CASE_LEAF_SHIFT) | low] as usize]
}

/// `_PyUnicode_ToUpperFull`: what `chr(c).upper()` returns.
#[inline]
pub fn to_upper(c: u32) -> CaseMapping {
    CaseMapping::from_entry(c, case_record(c).0)
}

/// `_PyUnicode_ToLowerFull`: what `chr(c).lower()` returns.
///
/// [`lower`] additionally handles the final sigma, which depends on context.
#[inline]
pub fn to_lower(c: u32) -> CaseMapping {
    CaseMapping::from_entry(c, case_record(c).1)
}

/// `_PyUnicode_ToTitleFull`: what `chr(c).title()` returns.
#[inline]
pub fn to_title(c: u32) -> CaseMapping {
    CaseMapping::from_entry(c, case_record(c).2)
}

/// CPython's `handle_capital_sigma`: U+03A3 becomes a final sigma after a
/// cased character that is not followed by another one, ignoring
/// case-ignorable characters in between.
fn lower_capital_sigma(s: &[u32], i: usize) -> u32 {
    let before = s[..i].iter().rev().find(|&&c| !is_case_ignorable(c));
    if !before.is_some_and(|&c| is_cased(c)) {
        return 0x3C3;
    }
    let after = s[i + 1..].iter().find(|&&c| !is_case_ignorable(c));
    if after.is_some_and(|&c| is_cased(c)) {
        0x3C3
    } else {
        0x3C2
    }
}

/// CPython's `lower_ucs4`.
#[inline]
fn lower_in_context(s: &[u32], i: usize) -> CaseMapping {
    if s[i] == 0x3A3 {
        CaseMapping::single(lower_capital_sigma(s, i))
    } else {
        to_lower(s[i])
    }
}

/// `str.upper`.
pub fn upper(s: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(s.len());
    for &c in s {
        out.extend_from_slice(&to_upper(c));
    }
    out
}

/// `str.lower`.
pub fn lower(s: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(s.len());
    for i in 0..s.len() {
        out.extend_from_slice(&lower_in_context(s, i));
    }
    out
}

/// `str.swapcase`.
pub fn swapcase(s: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(s.len());
    for (i, &c) in s.iter().enumerate() {
        if is_upper(c) {
            out.extend_from_slice(&lower_in_context(s, i));
        } else if is_lower(c) {
            out.extend_from_slice(&to_upper(c));
        } else {
            out.push(c);
        }
    }
    out
}

/// `str.capitalize`.
pub fn capitalize(s: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(s.len());
    for (i, &c) in s.iter().enumerate() {
        if i == 0 {
            out.extend_from_slice(&to_title(c));
        } else {
            out.extend_from_slice(&lower_in_context(s, i));
        }
    }
    out
}

/// `str.title`.
pub fn title(s: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(s.len());
    let mut previous_is_cased = false;
    for (i, &c) in s.iter().enumerate() {
        if previous_is_cased {
            out.extend_from_slice(&lower_in_context(s, i));
        } else {
            out.extend_from_slice(&to_title(c));
        }
        previous_is_cased = is_cased(c);
    }
    out
}

/// `repr(str)`, limited to the first `max_chars` characters of the result as
/// `PyErr_Format("%.100R", ...)` does.
///
/// The result never contains surrogates because `repr` escapes them.
pub fn repr_limited(s: &[u32], max_chars: usize) -> String {
    let has = |quote: char| s.contains(&(quote as u32));
    let quote = if has('\'') && !has('"') { '"' } else { '\'' };

    let mut out = String::new();
    let mut room = max_chars;
    let mut push = |part: &str| {
        for ch in part.chars() {
            if room == 0 {
                return false;
            }
            room -= 1;
            out.push(ch);
        }
        true
    };

    push(quote.encode_utf8(&mut [0; 4]));
    for &c in s {
        let more = match c {
            0x5C => push("\\\\"),
            0x09 => push("\\t"),
            0x0A => push("\\n"),
            0x0D => push("\\r"),
            _ if c == quote as u32 => push(&format!("\\{quote}")),
            0x20..=0x7E => push((c as u8 as char).encode_utf8(&mut [0; 4])),
            _ => match char::from_u32(c) {
                Some(ch) if is_printable(c) => push(ch.encode_utf8(&mut [0; 4])),
                _ if c <= 0xFF => push(&format!("\\x{c:02x}")),
                _ if c <= 0xFFFF => push(&format!("\\u{c:04x}")),
                _ => push(&format!("\\U{c:08x}")),
            },
        };
        if !more {
            break;
        }
    }
    push(quote.encode_utf8(&mut [0; 4]));
    out
}

/// `repr(str)`.
pub fn repr(s: &[u32]) -> String {
    repr_limited(s, usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fnv1a(hash: u64, bytes: &[u8]) -> u64 {
        bytes.iter().fold(hash, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01B3)
        })
    }

    const FNV_START: u64 = 0xCBF2_9CE4_8422_2325;

    fn chars(s: &str) -> Vec<u32> {
        s.chars().map(|c| c as u32).collect()
    }

    fn string(s: &[u32]) -> String {
        s.iter().map(|&c| char::from_u32(c).unwrap()).collect()
    }

    /// The hashes are computed by the table generator from the reference
    /// Python's answers, not from the tables.
    #[test]
    fn properties_agree_with_cpython_for_every_code_point() {
        let hash = (0..=0x10FFFF).fold(FNV_START, |h, c| {
            let mut value = 0u16;
            for (bit, property) in [
                is_alpha,
                is_decimal,
                is_digit,
                is_numeric,
                is_space,
                is_lower,
                is_upper,
                is_title,
                is_printable,
                is_cased,
                is_case_ignorable,
            ]
            .into_iter()
            .enumerate()
            {
                value |= u16::from(property(c)) << bit;
            }
            fnv1a(h, &value.to_le_bytes())
        });
        assert_eq!(hash, FLAG_HASH);
    }

    #[test]
    fn case_mappings_agree_with_cpython_for_every_code_point() {
        let hash = (0..=0x10FFFF).fold(FNV_START, |mut h, c| {
            // Every mapping of a lone character is context free.
            for mapping in [upper(&[c]), lower(&[c]), title(&[c])] {
                for m in mapping {
                    h = fnv1a(h, &m.to_le_bytes());
                }
                h = fnv1a(h, &[0xFF]);
            }
            h
        });
        assert_eq!(hash, CASE_HASH);
    }

    #[test]
    fn out_of_range_values_have_no_properties() {
        for c in [0x110000, 0x7FFF_FFFF, u32::MAX] {
            assert!(!is_alnum(c) && !is_space(c) && !is_printable(c));
            assert!(!is_upper(c) && !is_lower(c) && !is_title(c) && !is_cased(c));
            assert_eq!(*to_upper(c), [c]);
            assert_eq!(*to_lower(c), [c]);
            assert_eq!(*to_title(c), [c]);
        }
    }

    #[test]
    fn whole_string_mappings() {
        // Expected values from Python 3.13.
        let s = "ὈΔΥΣΣΕΎΣ ΑΣ. Σ ΑΣΑ straße ﬁne ǆungla İx ŉ";
        assert_eq!(
            string(&lower(&chars(s))),
            "ὀδυσσεύς ας. σ ασα straße ﬁne ǆungla i̇x ŉ"
        );
        assert_eq!(
            string(&upper(&chars(s))),
            "ὈΔΥΣΣΕΎΣ ΑΣ. Σ ΑΣΑ STRASSE FINE ǄUNGLA İX ʼN"
        );
        assert_eq!(
            string(&title(&chars(s))),
            "Ὀδυσσεύς Ας. Σ Ασα Straße Fine ǅungla İx ʼN"
        );
        assert_eq!(
            string(&capitalize(&chars(s))),
            "Ὀδυσσεύς ας. σ ασα straße ﬁne ǆungla i̇x ŉ"
        );
        assert_eq!(
            string(&swapcase(&chars(s))),
            "ὀδυσσεύς ας. σ ασα STRASSE FINE ǄUNGLA i̇X ʼN"
        );
        assert!(capitalize(&[]).is_empty());
        // Case-ignorable characters do not separate the sigma from a letter.
        assert_eq!(string(&lower(&chars("Α\u{301}'Σ'"))), "α\u{301}'ς'");
        assert_eq!(string(&lower(&chars("1Σ"))), "1σ");
    }

    #[test]
    fn python_repr() {
        // Expected values from Python 3.13.
        assert_eq!(repr(&chars("abc")), "'abc'");
        assert_eq!(repr(&chars("it's")), "\"it's\"");
        assert_eq!(repr(&chars("it's \"x\"")), "'it\\'s \"x\"'");
        assert_eq!(
            repr(&chars(
                "a\\\t\n\r\0\x7F\u{a0}é\u{202f}€\u{e000}😊\u{10FFFF}"
            )),
            "'a\\\\\\t\\n\\r\\x00\\x7f\\xa0é\\u202f€\\ue000😊\\U0010ffff'"
        );
        assert_eq!(repr(&[0xD800, 0xDFFF]), "'\\ud800\\udfff'");
        assert_eq!(repr_limited(&chars("abcdef"), 4), "'abc");
        assert_eq!(repr_limited(&chars("ab\n"), 4), "'ab\\");
    }
}

//! Character classes and case mapping, identical to Python's `str` methods.
//!
//! NumPy leaves these questions to CPython (`Objects/unicodectype.c`,
//! `Objects/unicodeobject.c`, `Objects/bytes_methods.c`). Rust's `char` methods
//! follow another Unicode version and other definitions, so the tables come from
//! Python itself; see `tools/golden/gen_unicode_tables.py`.
//!
//! Characters are `u32` because arrays may hold surrogates and values beyond
//! U+10FFFF; the latter belong to no class and map to themselves.

use smallvec::{SmallVec, smallvec};

#[path = "unicode_tables.rs"]
#[rustfmt::skip]
mod tables;

use tables::*;

/// The result of a full case mapping: one to three characters.
pub type Mapping = SmallVec<[u32; 3]>;

#[inline]
fn record(c: u32) -> &'static Record {
    let Some(&block) = BLOCKS.get((c >> SHIFT) as usize) else { return &RECORDS[0] };
    let within = (c & ((1 << SHIFT) - 1)) as usize;
    &RECORDS[INDEX[((block as usize) << SHIFT) + within] as usize]
}

macro_rules! class {
    ($($(#[$doc:meta])* $name:ident: $flags:expr;)*) => {$(
        $(#[$doc])*
        #[inline]
        pub fn $name(c: u32) -> bool {
            record(c).flags & ($flags) != 0
        }
    )*};
}
class! {
    /// `Py_UNICODE_ISALPHA`
    is_alpha: ALPHA;
    /// `Py_UNICODE_ISALNUM`
    is_alnum: ALPHA | DECIMAL | DIGIT | NUMERIC;
    /// `Py_UNICODE_ISDIGIT`: decimal digits and others such as superscripts.
    is_digit: DIGIT;
    /// `Py_UNICODE_ISDECIMAL`: digits of positional number systems.
    is_decimal: DECIMAL;
    /// `Py_UNICODE_ISNUMERIC`: everything with a numeric value.
    is_numeric: NUMERIC;
    /// `Py_UNICODE_ISSPACE`
    is_space: SPACE;
    /// `Py_UNICODE_ISLOWER`
    is_lower: LOWER;
    /// `Py_UNICODE_ISUPPER`
    is_upper: UPPER;
    /// `Py_UNICODE_ISTITLE`: titlecase digraphs only, unlike `str.istitle`.
    is_title: TITLE;
}

fn is_cased(c: u32) -> bool {
    record(c).flags & CASED != 0
}

fn is_case_ignorable(c: u32) -> bool {
    record(c).flags & CASE_IGNORABLE != 0
}

fn map(c: u32, full: bool, value: i32) -> Mapping {
    if full {
        let (start, len) = (value as usize >> 2, value as usize & 3);
        EXTENDED[start..start + len].iter().map(|&c| c as u32).collect()
    } else {
        smallvec![c.wrapping_add_signed(value)]
    }
}

macro_rules! mapping {
    ($($(#[$doc:meta])* $name:ident: $field:ident, $flag:ident;)*) => {$(
        $(#[$doc])*
        #[inline]
        pub fn $name(c: u32) -> Mapping {
            let r = record(c);
            map(c, r.flags & $flag != 0, r.$field)
        }
    )*};
}
mapping! {
    /// Full uppercase mapping.
    to_upper: upper, UPPER_FULL;
    /// Full lowercase mapping of an isolated character. A capital sigma may need
    /// its final form in a string: use [`lower`] there.
    to_lower: lower, LOWER_FULL;
    /// Full titlecase mapping.
    to_title: title, TITLE_FULL;
    /// Full case folding.
    to_casefold: fold, FOLD_FULL;
}

/// Lowercase of `s[i]`, taking care of the final form of the capital sigma.
fn lower_at(s: &[u32], i: usize) -> Mapping {
    const CAPITAL_SIGMA: u32 = 0x3a3;
    if s[i] != CAPITAL_SIGMA {
        return to_lower(s[i]);
    }
    // Final if a cased character precedes and none follows, where characters
    // that are ignorable for this purpose may stand in between.
    let cased = |c: Option<&u32>| c.is_some_and(|&c| is_cased(c));
    let is_final = cased(s[..i].iter().rev().find(|&&c| !is_case_ignorable(c)))
        && !cased(s[i + 1..].iter().find(|&&c| !is_case_ignorable(c)));
    smallvec![if is_final { 0x3c2 } else { 0x3c3 }]
}

/// Maps every position of `s` with a function of the text and the position.
fn map_text(s: &[u32], mut f: impl FnMut(usize) -> Mapping) -> Vec<u32> {
    let mut out = Vec::with_capacity(s.len());
    for i in 0..s.len() {
        out.extend_from_slice(&f(i));
    }
    out
}

/// `str.upper`
pub fn upper(s: &[u32]) -> Vec<u32> {
    map_text(s, |i| to_upper(s[i]))
}

/// `str.lower`
pub fn lower(s: &[u32]) -> Vec<u32> {
    map_text(s, |i| lower_at(s, i))
}

/// `str.casefold`
pub fn casefold(s: &[u32]) -> Vec<u32> {
    map_text(s, |i| to_casefold(s[i]))
}

/// `str.swapcase`
pub fn swapcase(s: &[u32]) -> Vec<u32> {
    map_text(s, |i| match s[i] {
        c if is_upper(c) => lower_at(s, i),
        c if is_lower(c) => to_upper(c),
        c => smallvec![c],
    })
}

/// `str.capitalize`
pub fn capitalize(s: &[u32]) -> Vec<u32> {
    map_text(s, |i| if i == 0 { to_title(s[0]) } else { lower_at(s, i) })
}

/// `str.title`
pub fn title(s: &[u32]) -> Vec<u32> {
    let mut previous_is_cased = false;
    map_text(s, |i| {
        let mapped = if previous_is_cased { lower_at(s, i) } else { to_title(s[i]) };
        previous_is_cased = is_cased(s[i]);
        mapped
    })
}

/// Shared by `str.istitle` and `bytes.istitle`.
fn is_title_text(chars: impl Iterator<Item = (bool, bool)>) -> bool {
    let (mut cased, mut previous_is_cased) = (false, false);
    for (starts_word, continues_word) in chars {
        if starts_word || continues_word {
            if starts_word == previous_is_cased {
                return false;
            }
            cased = true;
        }
        previous_is_cased = starts_word || continues_word;
    }
    cased
}

/// `str.istitle`
pub fn istitle(s: &[u32]) -> bool {
    is_title_text(s.iter().map(|&c| (is_upper(c) || is_title(c), is_lower(c))))
}

/// `bytes.istitle`
pub fn bytes_istitle(s: &[u8]) -> bool {
    is_title_text(s.iter().map(|c| (c.is_ascii_uppercase(), c.is_ascii_lowercase())))
}

/// `bytes.upper`: changes ASCII letters only, like all the functions on bytes.
pub fn bytes_upper(s: &[u8]) -> Vec<u8> {
    s.to_ascii_uppercase()
}

/// `bytes.lower`
pub fn bytes_lower(s: &[u8]) -> Vec<u8> {
    s.to_ascii_lowercase()
}

/// `bytes.swapcase`
pub fn bytes_swapcase(s: &[u8]) -> Vec<u8> {
    s.iter().map(|&c| if c.is_ascii_alphabetic() { c ^ 0x20 } else { c }).collect()
}

/// `bytes.capitalize`
pub fn bytes_capitalize(s: &[u8]) -> Vec<u8> {
    let mut out = s.to_ascii_lowercase();
    if let Some(first) = out.first_mut() {
        first.make_ascii_uppercase();
    }
    out
}

/// `bytes.title`
pub fn bytes_title(s: &[u8]) -> Vec<u8> {
    let mut in_word = false;
    s.iter()
        .map(|c| {
            let mapped = if in_word { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() };
            in_word = c.is_ascii_alphabetic();
            mapped
        })
        .collect()
}

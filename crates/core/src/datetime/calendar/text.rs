//! C string rules the datetime parsers of `multiarray/datetime*.c` rely on: reading
//! up to and including a terminating NUL, `isspace`, `strtol` and `%s`.

use std::borrow::Cow;

/// Byte `i` of the NUL-terminated string `s`.
pub(crate) fn at(s: &[u8], i: usize) -> u8 {
    s.get(i).copied().unwrap_or(0)
}

/// C `isspace` in the locales Python runs in.
pub(crate) fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t'..=b'\r')
}

/// What `PyErr_Format("%s")` shows: the text up to the first NUL, invalid UTF-8 replaced.
pub(crate) fn shown(s: &[u8]) -> Cow<'_, str> {
    let end = s.iter().position(|&c| c == 0).unwrap_or(s.len());
    String::from_utf8_lossy(&s[..end])
}

/// C `strtol(s + start, &end, 10)`: the saturated value and the index after the last
/// digit, which is `start` if there is no number.
pub(crate) fn strtol(s: &[u8], start: usize) -> (i64, usize) {
    let mut i = start;
    while is_space(at(s, i)) {
        i += 1;
    }
    let negative = at(s, i) == b'-';
    if negative || at(s, i) == b'+' {
        i += 1;
    }
    let first_digit = i;
    let mut value = 0i64;
    while at(s, i).is_ascii_digit() {
        // Accumulate negatively: the magnitude of i64::MIN does not fit in i64.
        let digit = i64::from(at(s, i) - b'0');
        value = value.saturating_mul(10).saturating_sub(digit);
        i += 1;
    }
    if i == first_digit {
        return (0, start);
    }
    (if negative { value } else { value.checked_neg().unwrap_or(i64::MAX) }, i)
}

/// ASCII case-insensitive comparison with a lower case word.
pub(crate) fn is_word(s: &[u8], word: &str) -> bool {
    s.eq_ignore_ascii_case(word.as_bytes())
}

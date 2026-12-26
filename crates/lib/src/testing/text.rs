//! Python's string methods that the messages need.

use rustynumpy_core::pytext::repr_str;
use rustynumpy_core::strings::unicode;

/// `str.splitlines(keepends)`
pub(super) fn split_lines(s: &str, keep_ends: bool) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = s.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        let is_break = matches!(
            c,
            '\n' | '\r' | '\x0b' | '\x0c' | '\x1c'..='\x1e' | '\u{85}' | '\u{2028}' | '\u{2029}'
        );
        if !is_break {
            continue;
        }
        let mut end = at + c.len_utf8();
        if c == '\r' && chars.next_if(|&(_, next)| next == '\n').is_some() {
            end += 1;
        }
        lines.push(&s[start..if keep_ends { end } else { at }]);
        start = end;
    }
    if start < s.len() {
        lines.push(&s[start..]);
    }
    lines
}

/// `str.isspace` of one character
pub(super) fn is_space(c: char) -> bool {
    unicode::is_space(c.into())
}

/// `str.rstrip()`
pub(super) fn strip_end(s: &str) -> &str {
    s.trim_end_matches(is_space)
}

/// `repr` of a `str`
pub(super) fn quoted(s: &str) -> String {
    repr_str(&s.chars().map(u32::from).collect::<Vec<_>>())
}

/// `len` of a `str`
pub(super) fn len(s: &str) -> usize {
    s.chars().count()
}

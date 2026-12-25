//! Python's `repr` of `str` and `bytes`.
//!
//! NumPy shows string elements with `repr(np.str_)` and `repr(np.bytes_)`, which
//! are CPython's `unicode_repr` (`Objects/unicodeobject.c`) and `PyBytes_Repr`
//! (`Objects/bytesobject.c`).  Both prefer single quotes, switch to double quotes
//! when the text contains a single but no double quote, and escape whatever would
//! not be printed.

use crate::unicode;

pub use crate::unicode::is_printable;

/// `repr` of a Python `str`.
///
/// ```
/// use rnp_format::pyrepr::repr_str;
/// assert_eq!(repr_str("café"), "'café'");
/// assert_eq!(repr_str("it's\n"), r#""it's\n""#);
/// assert_eq!(repr_str("'\""), r#"'\'"'"#);
/// assert_eq!(repr_str("\u{200b}"), r"'\u200b'");
/// ```
pub fn repr_str(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    write_repr(&mut out, text.chars().map(u32::from));
    out
}

/// `repr` of a Python `str` given as UCS4 code points, the storage of NumPy's `U`
/// dtype.
///
/// Trailing NULs are not removed: NumPy strips them when it reads the element.
/// Surrogates are escaped (`'\ud800'`), like in Python.  Values above U+10FFFF,
/// which cannot occur in a Python string, are shown as a `\U` escape.
pub fn repr_ucs4(text: &[u32]) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    write_repr(&mut out, text.iter().copied());
    out
}

/// `repr` of a Python `bytes` object.
///
/// ```
/// use rnp_format::pyrepr::repr_bytes;
/// assert_eq!(repr_bytes(b"abc"), "b'abc'");
/// assert_eq!(repr_bytes(b"\x00'\xff"), r#"b"\x00'\xff""#);
/// ```
pub fn repr_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() + 3);
    let quote = select_quote(bytes.contains(&b'\''), bytes.contains(&b'"'));
    out.push('b');
    out.push(quote);
    for &byte in bytes {
        match byte {
            b'\t' => out.push_str("\\t"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b' '..=b'~' => {
                if byte == b'\\' || byte == quote as u8 {
                    out.push('\\');
                }
                out.push(byte as char);
            }
            _ => push_hex(&mut out, "\\x", byte as u32, 2, HEX_LOWER),
        }
    }
    out.push(quote);
    out
}

pub(crate) const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
pub(crate) const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

/// Appends `prefix` and the last `width` hexadecimal digits of `value`.
pub(crate) fn push_hex(
    out: &mut String,
    prefix: &str,
    value: u32,
    width: u32,
    digits: &[u8; 16],
) {
    out.push_str(prefix);
    for index in (0..width).rev() {
        out.push(digits[(value >> (4 * index)) as usize & 0xf] as char);
    }
}

fn select_quote(has_single: bool, has_double: bool) -> char {
    if has_single && !has_double { '"' } else { '\'' }
}

fn write_repr(out: &mut String, text: impl Iterator<Item = u32> + Clone) {
    let quote = select_quote(
        text.clone().any(|ch| ch == '\'' as u32),
        text.clone().any(|ch| ch == '"' as u32),
    );
    out.push(quote);
    for ch in text {
        match char::from_u32(ch) {
            Some('\t') => out.push_str("\\t"),
            Some('\n') => out.push_str("\\n"),
            Some('\r') => out.push_str("\\r"),
            Some(printed) if unicode::is_printable(ch) => {
                if printed == '\\' || printed == quote {
                    out.push('\\');
                }
                out.push(printed);
            }
            _ if ch < 0x100 => push_hex(out, "\\x", ch, 2, HEX_LOWER),
            _ if ch < 0x10000 => push_hex(out, "\\u", ch, 4, HEX_LOWER),
            _ => push_hex(out, "\\U", ch, 8, HEX_LOWER),
        }
    }
    out.push(quote);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quotes() {
        assert_eq!(repr_str(""), "''");
        assert_eq!(repr_str("a'b"), "\"a'b\"");
        assert_eq!(repr_str("a\"b"), "'a\"b'");
        assert_eq!(repr_str("a'\"b"), "'a\\'\"b'");
        assert_eq!(repr_bytes(b""), "b''");
        assert_eq!(repr_bytes(b"a'b"), "b\"a'b\"");
        assert_eq!(repr_bytes(b"a'\"b"), "b'a\\'\"b'");
    }

    #[test]
    fn escapes() {
        assert_eq!(repr_str("\\\t\r\n\0\x7f"), r"'\\\t\r\n\x00\x7f'");
        assert_eq!(
            repr_str("\u{a0}\u{ad}\u{378}\u{2028}\u{e000}"),
            r"'\xa0\xad\u0378\u2028\ue000'"
        );
        assert_eq!(repr_str("\u{1f600}\u{10ffff}"), "'\u{1f600}\\U0010ffff'");
        assert_eq!(
            repr_bytes(b"\\\t\r\n\0\x7f\x80~"),
            r"b'\\\t\r\n\x00\x7f\x80~'"
        );
    }

    #[test]
    fn invalid_code_points() {
        assert_eq!(repr_ucs4(&[0xd800, 0x61, 0xdfff]), r"'\ud800a\udfff'");
        assert_eq!(repr_ucs4(&[0x110000]), r"'\U00110000'");
        assert_eq!(repr_ucs4(&[0x61, 0]), r"'a\x00'");
    }
}

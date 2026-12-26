//! The characters that control parsing, ported from
//! `textreading/parser_config.h` and the argument checks in
//! `textreading/readtext.c`.

use crate::error::{Error, Result};
use crate::unicode;

/// Characters with a special meaning.  `None` disables a feature, except for
/// the delimiter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParserConfig {
    /// Separates fields.  `None` splits at any whitespace and ignores it at the
    /// start and the end of lines, like `str.split()`.
    pub delimiter: Option<u32>,
    /// Encloses fields with special characters.
    pub quote: Option<u32>,
    /// Starts a comment that lasts until the end of the line.
    pub comment: Option<u32>,
    /// Imaginary unit of complex numbers.
    pub imaginary_unit: Option<u32>,
}

impl Default for ParserConfig {
    fn default() -> Self {
        ParserConfig {
            delimiter: Some(u32::from(b',')),
            quote: Some(u32::from(b'"')),
            comment: Some(u32::from(b'#')),
            imaginary_unit: Some(u32::from(b'j')),
        }
    }
}

impl ParserConfig {
    /// `error_if_matching_control_characters`: `TypeError` if delimiter, quote
    /// and comment character are not distinct or if one is a newline.
    ///
    /// Most of these combinations have a meaning, because there is an order of
    /// precedence, but it is likely a mistake.  The reader does not call this.
    pub fn check(&self) -> Result<()> {
        let ParserConfig {
            delimiter,
            quote,
            comment,
            ..
        } = *self;
        let newline = |c| c == u32::from(b'\r') || c == u32::from(b'\n');

        if comment.is_some() {
            if comment.is_some_and(newline) {
                return Err(newline_error("comment"));
            } else if comment == quote {
                return Err(incompatible("comment", "quotechar"));
            } else if comment == delimiter {
                return Err(incompatible("comment", "delimiter"));
            }
        }
        if quote.is_some() {
            if quote.is_some_and(newline) {
                return Err(newline_error("quotechar"));
            } else if quote == delimiter {
                return Err(incompatible("quotechar", "delimiter"));
            }
        }
        if delimiter.is_some_and(newline) {
            return Err(newline_error("delimiter"));
        }
        if delimiter.is_none() {
            if comment.is_some_and(unicode::is_space) {
                return Err(incompatible("delimiter", "comment"));
            } else if quote.is_some_and(unicode::is_space) {
                return Err(incompatible("delimiter", "quotechar"));
            }
        }
        Ok(())
    }
}

fn incompatible(first: &str, second: &str) -> Error {
    Error::type_error(format!(
        "The values for control characters '{first}' and '{second}' are incompatible"
    ))
}

fn newline_error(name: &str) -> Error {
    Error::type_error(format!(
        "control character '{name}' cannot be a newline (`\\r` or `\\n`)."
    ))
}

/// `parse_control_character` for a `str`: `TypeError` unless it has one
/// character.
pub fn control_character(text: &[u32]) -> Result<u32> {
    match text {
        [c] => Ok(*c),
        _ => Err(control_character_error(&unicode::repr(text))),
    }
}

/// `TypeError` for control characters that are neither `None` nor a `str` with
/// one character, given the `repr` of the object.
pub fn control_character_error(repr: &str) -> Error {
    Error::type_error(format!(
        "Text reading control character must be a single unicode character or None; but got: {}",
        truncated(repr)
    ))
}

/// The start of `repr` that `%.100R` prints.
pub(super) fn truncated(repr: &str) -> &str {
    match repr.char_indices().nth(100) {
        Some((end, _)) => &repr[..end],
        None => repr,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(delimiter: Option<char>, quote: Option<char>, comment: Option<char>) -> String {
        let config = ParserConfig {
            delimiter: delimiter.map(u32::from),
            quote: quote.map(u32::from),
            comment: comment.map(u32::from),
            ..ParserConfig::default()
        };
        config
            .check()
            .map_or_else(|e| e.to_string(), |()| "".into())
    }

    #[test]
    fn matching_control_characters() {
        assert_eq!(message(Some(','), Some('"'), Some('#')), "");
        assert_eq!(message(None, None, None), "");
        assert_eq!(message(Some(','), None, None), "");
        let incompatible = |first, second| {
            format!(
                "TypeError: The values for control characters '{first}' and '{second}' are \
                 incompatible"
            )
        };
        assert_eq!(
            message(Some(','), Some('#'), Some('#')),
            incompatible("comment", "quotechar")
        );
        assert_eq!(
            message(Some('#'), Some('"'), Some('#')),
            incompatible("comment", "delimiter")
        );
        assert_eq!(
            message(Some('"'), Some('"'), Some('#')),
            incompatible("quotechar", "delimiter")
        );
        assert_eq!(
            message(None, Some('"'), Some('\u{2003}')),
            incompatible("delimiter", "comment")
        );
        assert_eq!(
            message(None, Some(' '), Some('#')),
            incompatible("delimiter", "quotechar")
        );
        let newline = |name| {
            format!("TypeError: control character '{name}' cannot be a newline (`\\r` or `\\n`).")
        };
        assert_eq!(message(None, None, Some('\n')), newline("comment"));
        assert_eq!(message(None, Some('\r'), None), newline("quotechar"));
        assert_eq!(message(Some('\n'), None, None), newline("delimiter"));
    }

    #[test]
    fn control_characters() {
        assert_eq!(control_character(&[0x1F600]).unwrap(), 0x1F600);
        assert_eq!(
            control_character(&[b'a'.into(), b'\n'.into()])
                .unwrap_err()
                .to_string(),
            "TypeError: Text reading control character must be a single unicode character or \
             None; but got: 'a\\n'"
        );
        assert_eq!(truncated(&"é".repeat(150)), "é".repeat(100));
    }
}

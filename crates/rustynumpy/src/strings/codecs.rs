//! Between strings and bytes.

use crate::args::options::options;
use crate::error::Result;
use crate::text::{characters, escaped, from_characters, invalid_utf8, undecodable, unencodable};
use crate::{Array, ArrayLike, ArrayView, Kind};
use rustynumpy_core as engine;
use rustynumpy_core::{Error, ErrorKind};
use std::ops::Range;

/// How bytes stand for characters, for [`encode`] and [`decode`].
///
/// Python has about a hundred of these; others are what crates like `encoding_rs` are for.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum Encoding {
    /// `"utf-8"`
    #[default]
    Utf8,
    /// `"ascii"`: only the characters up to 127.
    Ascii,
    /// `"latin-1"`: one byte for each of the characters up to 255.
    Latin1,
}

impl Encoding {
    fn name(self) -> &'static str {
        match self {
            Encoding::Utf8 => "utf-8",
            Encoding::Ascii => "ascii",
            Encoding::Latin1 => "latin-1",
        }
    }

    /// Why a character cannot be encoded, if that is so.
    fn problem(self, code: u32) -> Option<&'static str> {
        match self {
            Encoding::Utf8 => char::from_u32(code)
                .is_none()
                .then_some("surrogates not allowed"),
            Encoding::Ascii => (code >= 128).then_some("ordinal not in range(128)"),
            Encoding::Latin1 => (code >= 256).then_some("ordinal not in range(256)"),
        }
    }
}

/// What to do with characters that an encoding does not have, and with bytes that are no
/// characters, for [`encode`] and [`decode`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum OnError {
    /// `"strict"`: the function fails.
    #[default]
    Strict,
    /// `"ignore"`: they are left out.
    Ignore,
    /// `"replace"`: a question mark takes their place, or the character U+FFFD.
    Replace,
    /// `"backslashreplace"`: like `\xe9`.
    BackslashReplace,
    /// `"xmlcharrefreplace"`: like `&#233;`. Only for [`encode`].
    XmlCharRefReplace,
}

options! {
    /// Options of [`encode`] and [`decode`]. The encoding can also be given directly.
    Codec from value(encoding: Encoding) {
        /// `encoding=`: how bytes stand for characters, which is UTF-8 by default.
        encoding: value(Encoding) = Encoding::Utf8;
        /// `errors=`: what to do with what cannot be converted.
        errors: value(OnError) = OnError::Strict;
    }
}

/// `np.strings.encode(a, encoding, errors)`: byte strings from strings.
///
/// ```
/// # use rustynumpy as np;
/// use np::strings::{Codec, Encoding, OnError};
/// let a = np::array(["Zoë", "Jim"]);
/// assert_eq!(np::strings::encode(&a, ())?.dtype(), np::dtype("S4")?);
/// assert_eq!(np::strings::encode(&a, Encoding::Latin1)?.dtype(), np::dtype("S3")?);
///
/// let ascii = Codec::new().encoding(Encoding::Ascii).errors(OnError::Replace);
/// assert_eq!(np::strings::encode(&a, ascii)?.to_string(), "[b'Zo?' b'Jim']");
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no strings, or the encoding does not have one of the characters.
#[track_caller]
pub fn encode(a: impl ArrayLike, options: impl Into<Codec>) -> Result<Array> {
    Ok(encoded(&a.asarray(), &options.into())?)
}

/// `np.strings.decode(a, encoding, errors)`: strings from byte strings.
///
/// ```
/// # use rustynumpy as np;
/// let bytes = np::array(["Jim", "Ann"]).astype(np::bytes_)?;
/// assert_eq!(np::strings::decode(&bytes, ())?, ["Jim", "Ann"]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no byte strings, or not in this encoding.
#[track_caller]
pub fn decode(a: impl ArrayLike, options: impl Into<Codec>) -> Result<Array> {
    Ok(decoded(&a.asarray(), &options.into())?)
}

fn encoded(a: &ArrayView<'_>, options: &Codec) -> engine::Result<Array> {
    if a.dtype().kind() == Kind::Bytes {
        return Err(without_method("bytes", "encode"));
    }
    let mut texts = characters(a)?;
    for text in &mut texts {
        *text = encode_one(text, options)?;
    }
    from_characters(&texts, Kind::Bytes, None, &a.raw().shape)
}

fn without_method(class: &str, method: &str) -> Error {
    let message = format!("type object '{class}' has no attribute '{method}'");
    Error::new(ErrorKind::Attribute, message)
}

/// The bytes of a string.
fn encode_one(text: &[u32], options: &Codec) -> engine::Result<Vec<u32>> {
    let encoding = options.encoding;
    let mut bytes = Vec::with_capacity(text.len());
    for (i, &code) in text.iter().enumerate() {
        let Some(problem) = encoding.problem(code) else {
            match char::from_u32(code) {
                Some(char) if encoding == Encoding::Utf8 => {
                    let char = char.to_string();
                    bytes.extend(char.bytes().map(u32::from));
                }
                _ => bytes.push(code),
            }
            continue;
        };
        let replacement = match options.errors {
            OnError::Strict => {
                // All characters up to the next one that the encoding has.
                let rest = &text[i..];
                let len = rest
                    .iter()
                    .position(|&code| encoding.problem(code).is_none());
                let range = i..i + len.unwrap_or(rest.len());
                return Err(unencodable(encoding.name(), text, range, problem));
            }
            OnError::Ignore => String::new(),
            OnError::Replace => "?".to_owned(),
            OnError::BackslashReplace => escaped(code),
            OnError::XmlCharRefReplace => format!("&#{code};"),
        };
        bytes.extend(replacement.bytes().map(u32::from));
    }
    Ok(bytes)
}

fn decoded(a: &ArrayView<'_>, options: &Codec) -> engine::Result<Array> {
    if matches!(a.dtype().kind(), Kind::Str | Kind::String) {
        return Err(without_method("str", "decode"));
    }
    let mut texts = characters(a)?;
    for text in &mut texts {
        let bytes: Vec<u8> = text.iter().map(|&byte| byte as u8).collect();
        *text = decode_one(&bytes, options)?;
    }
    from_characters(&texts, Kind::Str, None, &a.raw().shape)
}

/// The characters that bytes stand for.
fn decode_one(bytes: &[u8], options: &Codec) -> engine::Result<Vec<u32>> {
    let mut text = Vec::with_capacity(bytes.len());
    let mut position = 0;
    while position < bytes.len() {
        let (valid, invalid) = split_valid(bytes, position, options.encoding);
        text.extend(valid.chars().map(u32::from));
        let Some((range, reason)) = invalid else {
            break;
        };
        position = range.end;
        match options.errors {
            OnError::Strict => {
                let byte = bytes[range.start];
                return Err(undecodable(options.encoding.name(), byte, range, reason));
            }
            OnError::Ignore => {}
            OnError::Replace => text.push(char::REPLACEMENT_CHARACTER.into()),
            OnError::BackslashReplace => {
                let bytes = bytes[range].iter().map(|&byte| escaped(byte.into()));
                text.extend(bytes.collect::<String>().chars().map(u32::from));
            }
            OnError::XmlCharRefReplace => {
                return Err(Error::type_(
                    "don't know how to handle UnicodeDecodeError in error callback",
                ));
            }
        }
    }
    Ok(text)
}

/// The text from `start` up to the first bytes that are not in the encoding, and why they are not.
fn split_valid(
    bytes: &[u8],
    start: usize,
    encoding: Encoding,
) -> (String, Option<(Range<usize>, &'static str)>) {
    let rest = &bytes[start..];
    match encoding {
        Encoding::Latin1 => (rest.iter().copied().map(char::from).collect(), None),
        Encoding::Ascii => {
            let len = rest.iter().position(|byte| !byte.is_ascii());
            let valid = &rest[..len.unwrap_or(rest.len())];
            let invalid = len.map(|len| {
                let begin = start + len;
                (begin..begin + 1, "ordinal not in range(128)")
            });
            (valid.iter().copied().map(char::from).collect(), invalid)
        }
        Encoding::Utf8 => match std::str::from_utf8(rest) {
            Ok(text) => (text.to_owned(), None),
            Err(error) => {
                let valid = String::from_utf8_lossy(&rest[..error.valid_up_to()]).into_owned();
                (valid, Some(invalid_utf8(bytes, start, error)))
            }
        },
    }
}

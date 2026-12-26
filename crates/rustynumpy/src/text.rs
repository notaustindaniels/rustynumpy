//! Elements as text.

use crate::element::room_for;
use crate::{Array, ArrayView, DType, Kind, calls};
use rustynumpy_core as engine;
use rustynumpy_core::{Error, TypeNum};
use std::ops::Range;

/// The text of each element in C order, as NumPy writes it when it converts the array to
/// strings.
pub(crate) fn read_all(array: &ArrayView<'_>) -> engine::Result<Vec<String>> {
    let dtype = &array.raw().dtype;
    let mut texts = room_for(array.raw())?;
    match dtype.num() {
        TypeNum::Unicode => {
            let is_swapped = dtype.is_swapped();
            array.for_each_bytes(|item| texts.push(from_chars(item, is_swapped)));
            texts.into_iter().collect()
        }
        TypeNum::String => {
            array.for_each_bytes(|item| texts.push(from_bytes(item)));
            texts.into_iter().collect()
        }
        TypeNum::VString => calls::strings(array),
        _ => read_all(&array.cast_to(&engine::DType::unicode(0))?.0),
    }
}

/// An element of the dtype `S`, without the zeros that fill it up.
fn from_bytes(item: &[u8]) -> engine::Result<String> {
    let text = without_zeros(item);
    match std::str::from_utf8(text) {
        Ok(text) => Ok(text.to_owned()),
        Err(error) => {
            let (range, reason) = invalid_utf8(text, 0, error);
            Err(undecodable("utf-8", text[range.start], range, reason))
        }
    }
}

/// Which bytes are not UTF-8, and why. `error` is about the text from `start` on.
pub(crate) fn invalid_utf8(
    text: &[u8],
    start: usize,
    error: std::str::Utf8Error,
) -> (Range<usize>, &'static str) {
    let begin = start + error.valid_up_to();
    let is_start = matches!(text[begin], 0xC2..=0xF4);
    match error.error_len() {
        None => (begin..text.len(), "unexpected end of data"),
        Some(len) if is_start => (begin..begin + len, "invalid continuation byte"),
        Some(len) => (begin..begin + len, "invalid start byte"),
    }
}

/// Python's error for bytes that are no text in an encoding. `byte` is the first one of them.
pub(crate) fn undecodable(codec: &str, byte: u8, range: Range<usize>, reason: &str) -> Error {
    let (begin, last) = (range.start, range.end - 1);
    let what = match begin == last {
        true => format!("byte 0x{byte:02x} in position {begin}"),
        false => format!("bytes in position {begin}-{last}"),
    };
    Error::new(
        engine::ErrorKind::UnicodeDecode,
        format!("'{codec}' codec can't decode {what}: {reason}"),
    )
}

/// Python's error for characters that an encoding does not have.
pub(crate) fn unencodable(codec: &str, text: &[u32], range: Range<usize>, reason: &str) -> Error {
    let (begin, last) = (range.start, range.end - 1);
    let what = match begin == last {
        true => format!("character '{}' in position {begin}", escaped(text[begin])),
        false => format!("characters in position {begin}-{last}"),
    };
    Error::new(
        engine::ErrorKind::UnicodeEncode,
        format!("'{codec}' codec can't encode {what}: {reason}"),
    )
}

/// How Python writes a character that is not ASCII with a backslash.
pub(crate) fn escaped(code: u32) -> String {
    match code {
        0..=0xFF => format!("\\x{code:02x}"),
        0x100..=0xFFFF => format!("\\u{code:04x}"),
        _ => format!("\\U{code:08x}"),
    }
}

/// An element of the dtype `U`, without the zeros that fill it up.
fn from_chars(item: &[u8], is_swapped: bool) -> engine::Result<String> {
    let codes: Vec<u32> = code_points(item, is_swapped).collect();
    to_string(without_zeros(&codes))
}

/// A string with these characters. Those of Python can hold half of a surrogate pair, those of
/// Rust cannot.
pub(crate) fn to_string(codes: &[u32]) -> engine::Result<String> {
    let chars = codes.iter().enumerate().map(|(i, &code)| {
        let error = || unencodable("utf-8", codes, i..i + 1, "surrogates not allowed");
        char::from_u32(code).ok_or_else(error)
    });
    chars.collect()
}

fn without_zeros<T: Copy + Default + PartialEq>(item: &[T]) -> &[T] {
    let last = item.iter().rposition(|&unit| unit != T::default());
    &item[..last.map_or(0, |last| last + 1)]
}

/// The characters of each string in C order, or its bytes, without the zeros that fill it up.
pub(crate) fn characters(array: &ArrayView<'_>) -> engine::Result<Vec<Vec<u32>>> {
    let dtype = &array.raw().dtype;
    let mut texts = room_for(array.raw())?;
    match dtype.num() {
        TypeNum::Unicode => array.for_each_bytes(|item| {
            let codes: Vec<u32> = code_points(item, dtype.is_swapped()).collect();
            texts.push(without_zeros(&codes).to_vec());
        }),
        TypeNum::String => array.for_each_bytes(|item| {
            texts.push(without_zeros(item).iter().copied().map(u32::from).collect());
        }),
        TypeNum::VString => {
            let strings = calls::strings(array)?;
            texts.extend(
                strings
                    .iter()
                    .map(|text| text.chars().map(u32::from).collect()),
            );
        }
        _ => return Err(Error::type_("string operation on non-string array")),
    }
    Ok(texts)
}

/// The opposite of [`characters`]: an array of strings of this kind and length. Longer ones are
/// cut off. Without a length, it is that of the longest one.
pub(crate) fn from_characters(
    texts: &[Vec<u32>],
    kind: Kind,
    length: Option<usize>,
    shape: &[isize],
) -> engine::Result<Array> {
    let array = match kind {
        Kind::String => {
            let texts: Vec<String> = texts
                .iter()
                .map(|codes| to_string(codes))
                .collect::<Result<_, _>>()?;
            calls::of_strings(texts.iter().map(|text| Some(text.as_str())))?
        }
        _ => {
            let longest = || texts.iter().map(Vec::len).max().unwrap_or(0);
            let length = length.unwrap_or_else(longest).max(1);
            let codes = texts.iter().flat_map(|text| {
                let codes = text.iter().copied().chain(std::iter::repeat(0));
                codes.take(length)
            });
            let (units, dtype) = match kind {
                Kind::Bytes => {
                    let bytes = codes.map(|code| u8::try_from(code).map_err(|_| not_a_byte()));
                    let bytes = bytes.collect::<engine::Result<Vec<u8>>>()?;
                    (Array::of_vec(bytes), engine::DType::bytes(length))
                }
                _ => (
                    Array::of_vec(codes.collect::<Vec<u32>>()),
                    engine::DType::unicode(length),
                ),
            };
            calls::view_as(&units, &DType::new(dtype)?)?.into_owned()
        }
    };
    Ok(array.reshaped(shape)?.into_owned())
}

fn not_a_byte() -> Error {
    Error::value("bytes must be in range(0, 256)")
}

/// The characters of an element of the dtype `U`, including the zeros that fill it up.
pub(crate) fn code_points(item: &[u8], is_swapped: bool) -> impl Iterator<Item = u32> + '_ {
    item.chunks_exact(4).map(move |bytes| {
        let code = u32::from_ne_bytes(bytes.try_into().expect("four bytes"));
        if is_swapped { code.swap_bytes() } else { code }
    })
}

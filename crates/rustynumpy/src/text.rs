//! Elements as text.

use crate::{ArrayView, calls};
use rustynumpy_core as engine;
use rustynumpy_core::{Error, TypeNum};

/// The text of each element in C order, as NumPy writes it when it converts the array to
/// strings.
pub(crate) fn read_all(array: &ArrayView<'_>) -> engine::Result<Vec<String>> {
    let dtype = &array.raw().dtype;
    let mut texts = Vec::with_capacity(array.size());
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
        TypeNum::VString => Ok(calls::strings(array)),
        _ => read_all(&array.cast_to(&engine::DType::unicode(0))?.0),
    }
}

/// An element of the dtype `S`, without the zeros that fill it up.
fn from_bytes(item: &[u8]) -> engine::Result<String> {
    let len = item
        .iter()
        .rposition(|&byte| byte != 0)
        .map_or(0, |last| last + 1);
    String::from_utf8(item[..len].to_vec()).map_err(|error| {
        let start = error.utf8_error().valid_up_to();
        Error::new(
            engine::ErrorKind::UnicodeDecode,
            format!(
                "'utf-8' codec can't decode byte 0x{:02x} in position {start}: invalid start byte",
                item[start]
            ),
        )
    })
}

/// An element of the dtype `U`, without the zeros that fill it up.
fn from_chars(item: &[u8], is_swapped: bool) -> engine::Result<String> {
    let mut chars = Vec::with_capacity(item.len() / 4);
    for code in code_points(item, is_swapped) {
        chars.push(code);
    }
    let len = chars
        .iter()
        .rposition(|&code| code != 0)
        .map_or(0, |last| last + 1);
    let text = chars[..len].iter().enumerate().map(|(i, &code)| {
        // Python's strings can hold half of a surrogate pair, those of Rust cannot.
        char::from_u32(code).ok_or_else(|| {
            Error::new(
                engine::ErrorKind::UnicodeEncode,
                format!(
                    "'utf-8' codec can't encode character '\\u{code:x}' in position {i}: \
                     surrogates not allowed"
                ),
            )
        })
    });
    text.collect()
}

/// The characters of an element of the dtype `U`, including the zeros that fill it up.
pub(crate) fn code_points(item: &[u8], is_swapped: bool) -> impl Iterator<Item = u32> + '_ {
    item.chunks_exact(4).map(move |bytes| {
        let code = u32::from_ne_bytes(bytes.try_into().expect("four bytes"));
        if is_swapped { code.swap_bytes() } else { code }
    })
}

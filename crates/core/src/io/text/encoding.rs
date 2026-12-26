//! Encodings of text files: what Python's `codecs` do for UTF-8, UTF-16, UTF-32, ASCII and
//! Latin-1, in one go and piece by piece.

use crate::bail;
use crate::cast::strings::decode_utf8;
use crate::err;
use crate::error::{Error, Result};

/// A text encoding, found by any of the names Python has for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    Utf8,
    /// UTF-8 with a mark at the start, which is not part of the text.
    Utf8Sig,
    Ascii,
    Latin1,
    /// Little or big endian; `None` if a mark at the start tells.
    Utf16(Option<Endian>),
    Utf32(Option<Endian>),
}

/// The order of the bytes of a number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endian {
    Little,
    Big,
}

use Endian::{Big, Little};

const NATIVE: Endian = if cfg!(target_endian = "little") { Little } else { Big };
const UTF8_MARK: &[u8] = b"\xef\xbb\xbf";

impl std::str::FromStr for Encoding {
    type Err = Error;

    fn from_str(name: &str) -> Result<Encoding> {
        // `encodings.normalize_encoding`
        let mut key = String::new();
        let mut gap = false;
        for c in name.chars() {
            if c.is_alphanumeric() || c == '.' {
                if gap && !key.is_empty() {
                    key.push('_');
                }
                if c.is_ascii() {
                    key.push(c.to_ascii_lowercase());
                }
                gap = false;
            } else {
                gap = true;
            }
        }
        Ok(match key.as_str() {
            "utf_8" | "utf8" | "u8" | "utf" | "utf8_ucs2" | "utf8_ucs4" | "cp65001" => {
                Encoding::Utf8
            }
            "utf_8_sig" => Encoding::Utf8Sig,
            "ascii" | "646" | "ansi_x3.4_1968" | "ansi_x3_4_1968" | "ansi_x3.4_1986" | "cp367"
            | "csascii" | "ibm367" | "iso646_us" | "iso_646.irv_1991" | "iso_ir_6" | "us"
            | "us_ascii" => Encoding::Ascii,
            "latin_1" | "8859" | "cp819" | "csisolatin1" | "ibm819" | "iso8859" | "iso8859_1"
            | "iso_8859_1" | "iso_8859_1_1987" | "iso_ir_100" | "l1" | "latin" | "latin1" => {
                Encoding::Latin1
            }
            "utf_16" | "u16" | "utf16" => Encoding::Utf16(None),
            "utf_16_le" | "utf_16le" | "unicodelittleunmarked" => Encoding::Utf16(Some(Little)),
            "utf_16_be" | "utf_16be" | "unicodebigunmarked" => Encoding::Utf16(Some(Big)),
            "utf_32" | "u32" | "utf32" => Encoding::Utf32(None),
            "utf_32_le" | "utf_32le" => Encoding::Utf32(Some(Little)),
            "utf_32_be" | "utf_32be" => Encoding::Utf32(Some(Big)),
            // The message of C ends at a null character.
            _ => bail!(Lookup, "unknown encoding: {}", name.split('\0').next().unwrap_or("")),
        })
    }
}

/// Decoded text in the smaller of two forms.
#[derive(Clone, Debug)]
pub(super) enum Decoded {
    /// Characters below U+0100, one byte each.
    Narrow(Vec<u8>),
    /// Code points.
    Wide(Vec<u32>),
}

impl Decoded {
    fn from_str(s: &str) -> Decoded {
        if s.is_ascii() {
            Decoded::Narrow(s.as_bytes().to_vec())
        } else {
            Decoded::Wide(s.chars().map(u32::from).collect())
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Decoded::Narrow(v) => v.len(),
            Decoded::Wide(v) => v.len(),
        }
    }

    pub fn into_code_points(self) -> Vec<u32> {
        match self {
            Decoded::Narrow(v) => v.into_iter().map(u32::from).collect(),
            Decoded::Wide(v) => v,
        }
    }
}

impl Encoding {
    /// `bytes.decode(encoding)`
    pub(super) fn decode(self, bytes: &[u8]) -> Result<Decoded> {
        match self {
            Encoding::Utf8Sig => Encoding::Utf8.decode(strip_mark(bytes)),
            Encoding::Utf16(None) => {
                let (endian, mark) = find_mark(bytes, 2).unwrap_or((NATIVE, 0));
                decode_utf16(bytes, mark, endian, true).map(|(text, _)| text)
            }
            Encoding::Utf32(None) => {
                let (endian, mark) = find_mark(bytes, 4).unwrap_or((NATIVE, 0));
                decode_utf32(bytes, mark, endian, true).map(|(text, _)| text)
            }
            _ => self.decode_part(bytes, true).map(|(text, _)| text),
        }
    }

    /// Decode the beginning of `bytes`, everything if they are the last ones. Also returns how
    /// many were used; the others are an incomplete character.
    fn decode_part(self, bytes: &[u8], last: bool) -> Result<(Decoded, usize)> {
        match self {
            Encoding::Utf8 | Encoding::Utf8Sig => {
                let complete = match std::str::from_utf8(bytes) {
                    Ok(s) => return Ok((Decoded::from_str(s), bytes.len())),
                    Err(e) if e.error_len().is_none() && !last => &bytes[..e.valid_up_to()],
                    Err(_) => bytes,
                };
                Ok((Decoded::from_str(decode_utf8(complete)?), complete.len()))
            }
            Encoding::Ascii => match bytes.iter().position(|b| !b.is_ascii()) {
                None => Ok((Decoded::Narrow(bytes.to_vec()), bytes.len())),
                Some(i) => {
                    let reason = "ordinal not in range(128)";
                    Err(Error::unicode_decode("ascii", bytes, i, i + 1, reason))
                }
            },
            Encoding::Latin1 => Ok((Decoded::Narrow(bytes.to_vec()), bytes.len())),
            Encoding::Utf16(endian) => decode_utf16(bytes, 0, endian.unwrap_or(NATIVE), last),
            Encoding::Utf32(endian) => decode_utf32(bytes, 0, endian.unwrap_or(NATIVE), last),
        }
    }
}

fn strip_mark(bytes: &[u8]) -> &[u8] {
    bytes.strip_prefix(UTF8_MARK).unwrap_or(bytes)
}

/// Byte order and length of the mark at the start of UTF-16 or UTF-32 text.
fn find_mark(bytes: &[u8], width: usize) -> Option<(Endian, usize)> {
    match (width, bytes.get(..width)?) {
        (2, [0xff, 0xfe]) | (4, [0xff, 0xfe, 0, 0]) => Some((Little, width)),
        (2, [0xfe, 0xff]) | (4, [0, 0, 0xfe, 0xff]) => Some((Big, width)),
        _ => None,
    }
}

/// `_PyUnicode_DecodeUTF16Stateful` from position `at` on. Positions in errors count from the
/// start of `bytes`.
fn decode_utf16(
    bytes: &[u8],
    mut at: usize,
    endian: Endian,
    last: bool,
) -> Result<(Decoded, usize)> {
    let name = if endian == Little { "utf-16-le" } else { "utf-16-be" };
    let fail = |start, end, reason| Err(Error::unicode_decode(name, bytes, start, end, reason));
    let unit = |at: usize| {
        let pair: [u8; 2] = bytes.get(at..at + 2)?.try_into().ok()?;
        Some(u32::from(if endian == Little {
            u16::from_le_bytes(pair)
        } else {
            u16::from_be_bytes(pair)
        }))
    };
    let mut out = Vec::with_capacity(bytes.len() / 2);
    while at < bytes.len() {
        let Some(c) = unit(at) else {
            if last {
                return fail(at, bytes.len(), "truncated data");
            }
            break;
        };
        match c {
            0xd800..0xdc00 => match unit(at + 2) {
                Some(low @ 0xdc00..0xe000) => {
                    out.push(0x10000 + ((c - 0xd800) << 10) + (low - 0xdc00));
                    at += 4;
                    continue;
                }
                Some(_) => return fail(at, at + 2, "illegal UTF-16 surrogate"),
                None if last => return fail(at, bytes.len(), "unexpected end of data"),
                None => break,
            },
            0xdc00..0xe000 => return fail(at, at + 2, "illegal encoding"),
            c => out.push(c),
        }
        at += 2;
    }
    Ok((Decoded::Wide(out), at))
}

/// `PyUnicode_DecodeUTF32Stateful`
fn decode_utf32(
    bytes: &[u8],
    mut at: usize,
    endian: Endian,
    last: bool,
) -> Result<(Decoded, usize)> {
    let name = if endian == Little { "utf-32-le" } else { "utf-32-be" };
    let fail = |start, end, reason| Err(Error::unicode_decode(name, bytes, start, end, reason));
    let mut out = Vec::with_capacity(bytes.len() / 4);
    while at < bytes.len() {
        let Some(unit) = bytes[at..].first_chunk::<4>() else {
            if last {
                return fail(at, bytes.len(), "truncated data");
            }
            break;
        };
        let c =
            if endian == Little { u32::from_le_bytes(*unit) } else { u32::from_be_bytes(*unit) };
        match c {
            0xd800..0xe000 => {
                return fail(at, at + 4, "code point in surrogate code point range");
            }
            0x110000.. => return fail(at, at + 4, "code point not in range(0x110000)"),
            c => out.push(c),
        }
        at += 4;
    }
    Ok((Decoded::Wide(out), at))
}

/// Decodes a file that arrives in pieces (`codecs.IncrementalDecoder`).
#[derive(Debug)]
pub(super) struct Decoder {
    encoding: Encoding,
    /// The marks at the start are yet to come.
    start: bool,
    /// Bytes of an incomplete character.
    rest: Vec<u8>,
}

impl Decoder {
    pub fn new(encoding: Encoding) -> Decoder {
        Decoder { encoding, start: true, rest: Vec::new() }
    }

    /// The text of the next bytes. Positions in errors count from the first byte that was not
    /// decoded before, as they do in Python.
    pub fn decode(&mut self, bytes: &[u8], last: bool) -> Result<Decoded> {
        let joined;
        let input = if self.rest.is_empty() {
            bytes
        } else {
            self.rest.extend_from_slice(bytes);
            joined = std::mem::take(&mut self.rest);
            &joined
        };
        let (text, used) =
            if self.start { self.first(input, last)? } else { self.next(input, last)? };
        self.rest = input[used..].to_vec();
        Ok(text)
    }

    fn next(&self, input: &[u8], last: bool) -> Result<(Decoded, usize)> {
        self.encoding.decode_part(input, last)
    }

    fn first(&mut self, input: &[u8], last: bool) -> Result<(Decoded, usize)> {
        let nothing = Ok((Decoded::Narrow(Vec::new()), 0));
        let width = match self.encoding {
            Encoding::Utf8Sig => {
                if input.len() < 3 && UTF8_MARK.starts_with(input) {
                    // Python ignores the start of a mark at the end of the file.
                    return nothing;
                }
                self.start = false;
                let text = strip_mark(input);
                let (out, used) = self.next(text, last)?;
                return Ok((out, used + input.len() - text.len()));
            }
            Encoding::Utf16(None) => 2,
            Encoding::Utf32(None) => 4,
            _ => {
                self.start = false;
                return self.next(input, last);
            }
        };
        let decode = if width == 2 { decode_utf16 } else { decode_utf32 };
        match find_mark(input, width) {
            Some((endian, mark)) => {
                self.start = false;
                self.encoding = if width == 2 {
                    Encoding::Utf16(Some(endian))
                } else {
                    Encoding::Utf32(Some(endian))
                };
                decode(input, mark, endian, last)
            }
            None => {
                // Errors in the text come before that of the missing mark.
                let (_, used) = decode(input, 0, NATIVE, last)?;
                if used >= width {
                    let name = if width == 2 { "utf-16" } else { "utf-32" };
                    let reason = "Stream does not start with BOM";
                    return Err(Error::unicode_decode(name, input, 0, width, reason));
                }
                nothing
            }
        }
    }
}

/// Encodes a file that is written in pieces, like Python's text files.
#[derive(Debug)]
pub(super) struct Encoder {
    encoding: Encoding,
    start: bool,
}

impl Encoder {
    pub fn new(encoding: Encoding) -> Encoder {
        Encoder { encoding, start: true }
    }

    /// Append the bytes of `text` to `out`.
    pub fn encode(&mut self, text: &[u32], out: &mut Vec<u8>) -> Result<()> {
        let start = std::mem::replace(&mut self.start, false);
        let extends_ascii = match self.encoding {
            Encoding::Ascii | Encoding::Latin1 | Encoding::Utf8 => true,
            Encoding::Utf8Sig => !start,
            Encoding::Utf16(_) | Encoding::Utf32(_) => false,
        };
        // Faster, and nearly every text.
        if extends_ascii && text.iter().fold(0, |all, c| all | c) < 0x80 {
            out.extend(text.iter().map(|&c| c as u8));
            return Ok(());
        }
        let bad_run = |encoding, bad: &dyn Fn(u32) -> bool, reason| {
            let first = text.iter().position(|&c| bad(c))?;
            let len = text[first..].iter().take_while(|&&c| bad(c)).count();
            Some(Error::unicode_encode(encoding, text, first, first + len, reason))
        };
        let is_surrogate = |c: u32| (0xd800..0xe000).contains(&c);
        let limited = |name, limit: u32, reason| bad_run(name, &|c| c >= limit, reason);
        let error = match self.encoding {
            Encoding::Ascii => limited("ascii", 0x80, "ordinal not in range(128)"),
            Encoding::Latin1 => limited("latin-1", 0x100, "ordinal not in range(256)"),
            Encoding::Utf8 | Encoding::Utf8Sig => {
                bad_run("utf-8", &is_surrogate, "surrogates not allowed")
            }
            Encoding::Utf16(endian) | Encoding::Utf32(endian) => {
                let wide = matches!(self.encoding, Encoding::Utf32(_));
                let name = match (wide, endian.or((!start).then_some(NATIVE))) {
                    (false, None) => "utf-16",
                    (false, Some(Little)) => "utf-16-le",
                    (false, Some(Big)) => "utf-16-be",
                    (true, None) => "utf-32",
                    (true, Some(Little)) => "utf-32-le",
                    (true, Some(Big)) => "utf-32-be",
                };
                text.iter()
                    .position(|&c| is_surrogate(c))
                    .map(|i| Error::unicode_encode(name, text, i, i + 1, "surrogates not allowed"))
            }
        };
        if let Some(error) = error {
            return Err(error);
        }

        if start && matches!(self.encoding, Encoding::Utf8Sig) {
            out.extend_from_slice(UTF8_MARK);
        }
        let mark = (start
            && matches!(self.encoding, Encoding::Utf16(None) | Encoding::Utf32(None)))
        .then_some(0xfeff);
        out.reserve(text.len());
        for c in mark.into_iter().chain(text.iter().copied()) {
            match self.encoding {
                Encoding::Ascii | Encoding::Latin1 => out.push(c as u8),
                Encoding::Utf8 | Encoding::Utf8Sig => {
                    let c = char::from_u32(c).ok_or_else(|| out_of_range(c))?;
                    out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
                }
                Encoding::Utf16(endian) => {
                    let c = char::from_u32(c).ok_or_else(|| out_of_range(c))?;
                    for unit in c.encode_utf16(&mut [0; 2]) {
                        out.extend(match endian.unwrap_or(NATIVE) {
                            Little => unit.to_le_bytes(),
                            Big => unit.to_be_bytes(),
                        });
                    }
                }
                Encoding::Utf32(endian) => out.extend(match endian.unwrap_or(NATIVE) {
                    Little => c.to_le_bytes(),
                    Big => c.to_be_bytes(),
                }),
            }
        }
        Ok(())
    }
}

/// Memory of a `str` array may contain numbers that are no characters, which cannot become a
/// `str` in Python either.
fn out_of_range(c: u32) -> Error {
    err!(Value, "character U+{c:x} is not in range [U+0000; U+10ffff]")
}

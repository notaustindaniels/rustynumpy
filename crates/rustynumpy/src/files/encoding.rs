//! Text as bytes.

use crate::args::{Input, io_error};
use crate::lib::format::encode_latin1;
use crate::text::{invalid_utf8, undecodable};
use rustynumpy_core::{Error, Result};
use std::borrow::Cow;
use std::io::Read;

/// The encodings of Python that matter for tables of numbers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Encoding {
    Utf8,
    Latin1,
}

impl Encoding {
    /// Finds an encoding by its name in Python. Without a name it is UTF-8.
    pub fn new(name: Option<&str>) -> Result<Encoding> {
        let Some(name) = name else {
            return Ok(Encoding::Utf8);
        };
        let normalized: String = name
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .map(|char| char.to_ascii_lowercase())
            .collect();
        match &normalized[..] {
            // Each ASCII text is UTF-8.
            "utf8" | "ascii" => Ok(Encoding::Utf8),
            "latin1" | "iso88591" => Ok(Encoding::Latin1),
            _ => Err(Error::value(format!("unknown encoding: {name}"))),
        }
    }

    pub fn encode(self, text: &str) -> Result<Cow<'_, [u8]>> {
        match self {
            Encoding::Utf8 => Ok(Cow::Borrowed(text.as_bytes())),
            Encoding::Latin1 => encode_latin1(text).map(Cow::Owned),
        }
    }

    /// Everything that a source contains.
    pub fn read_all(self, input: &mut Input<'_>) -> Result<String> {
        let bytes = input.read_all()?;
        match self {
            Encoding::Latin1 => Ok(bytes.into_iter().map(char::from).collect()),
            Encoding::Utf8 => String::from_utf8(bytes)
                .map_err(|error| not_utf8(error.as_bytes(), error.utf8_error(), 0)),
        }
    }
}

/// The error for a piece of a file that begins at this position.
fn not_utf8(bytes: &[u8], error: std::str::Utf8Error, position: usize) -> Error {
    let (range, reason) = invalid_utf8(bytes, 0, error);
    let byte = bytes[range.start];
    undecodable(
        "utf-8",
        byte,
        position + range.start..position + range.end,
        reason,
    )
}

/// Reads text piece by piece.
pub struct Chunks<'a> {
    pub input: Input<'a>,
    pub encoding: Encoding,
    /// Bytes that are the start of a character.
    rest: Vec<u8>,
    /// Where the next piece begins.
    position: usize,
}

impl<'a> Chunks<'a> {
    pub fn new(input: Input<'a>, encoding: Encoding) -> Chunks<'a> {
        Chunks {
            input,
            encoding,
            rest: Vec::new(),
            position: 0,
        }
    }

    /// The next piece, which is empty at the end.
    fn read(&mut self) -> Result<String> {
        const SIZE: u64 = 1 << 16;
        let mut bytes = std::mem::take(&mut self.rest);
        let before = bytes.len();
        (&mut self.input)
            .take(SIZE)
            .read_to_end(&mut bytes)
            .map_err(io_error)?;
        if self.encoding == Encoding::Latin1 {
            return Ok(bytes.into_iter().map(char::from).collect());
        }
        match String::from_utf8(bytes) {
            Ok(text) => {
                self.position += text.len();
                Ok(text)
            }
            Err(error) => {
                let (valid, is_cut) = {
                    let error = error.utf8_error();
                    (error.valid_up_to(), error.error_len().is_none())
                };
                if !is_cut || error.as_bytes().len() == before {
                    return Err(not_utf8(
                        error.as_bytes(),
                        error.utf8_error(),
                        self.position,
                    ));
                }
                let mut bytes = error.into_bytes();
                self.rest = bytes.split_off(valid);
                self.position += valid;
                Ok(String::from_utf8(bytes).expect("valid up to here"))
            }
        }
    }
}

impl Iterator for Chunks<'_> {
    type Item = Result<String>;

    fn next(&mut self) -> Option<Result<String>> {
        match self.read() {
            // A piece may consist of the start of a character only.
            Ok(text) if text.is_empty() && self.rest.is_empty() => None,
            text => Some(text),
        }
    }
}

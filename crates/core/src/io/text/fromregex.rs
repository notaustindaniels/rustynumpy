//! `np.fromregex` (`lib/_npyio_impl.py`).

use std::io::Read;
use std::path::Path;

use super::converter::FieldText;
use super::encoding::Encoding;
use super::iotools::code_points;
use super::source::{ByteLines, TextChunk, TextFile, TextSource};
use super::value::{Value, array_of_rows};
use crate::array::NdArray;
use crate::bail;
use crate::create::{ArrayOpts, Nested, array_with};
use crate::dtype::DType;
use crate::error::Result;

/// A part of a text that a [`Regex`] found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Found {
    /// Code points of a `str`.
    Str(Vec<u32>),
    Bytes(Vec<u8>),
}

impl From<&str> for Found {
    fn from(text: &str) -> Found {
        Found::Str(code_points(text))
    }
}
impl From<String> for Found {
    fn from(text: String) -> Found {
        Found::from(text.as_str())
    }
}
impl From<&[u32]> for Found {
    fn from(text: &[u32]) -> Found {
        Found::Str(text.to_vec())
    }
}
impl From<&[u8]> for Found {
    fn from(text: &[u8]) -> Found {
        Found::Bytes(text.to_vec())
    }
}
impl From<Found> for Value {
    fn from(found: Found) -> Value {
        match found {
            Found::Str(s) => Value::Str(s),
            Found::Bytes(s) => Value::Bytes(s),
        }
    }
}

/// Everything that a regular expression matches in a text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Matches {
    /// The expression has one group, or none: the text of the group or of the whole match.
    Single(Vec<Found>),
    /// The expression has several groups: the texts of all groups for each match.
    Groups(Vec<Vec<Found>>),
}

/// A compiled regular expression of any kind. Functions with the signature of
/// [`findall`](Regex::findall) implement it.
pub trait Regex {
    /// All matches in a text that do not overlap, from left to right. Like Python's
    /// `pattern.findall`, a group without a match gives an empty text.
    fn findall(&self, text: FieldText) -> Result<Matches>;
}

impl<F: Fn(FieldText) -> Result<Matches>> Regex for F {
    fn findall(&self, text: FieldText) -> Result<Matches> {
        self(text)
    }
}

/// `np.fromregex(path, regexp, dtype, encoding)`: an array of the matches of a regular expression
/// in a text file. The groups are the fields of the dtype. The default encoding is UTF-8.
pub fn fromregex(
    path: impl AsRef<Path>,
    regex: &dyn Regex,
    dtype: &DType,
    encoding: Option<&str>,
) -> Result<NdArray> {
    fromregex_source(&mut TextFile::open(path, encoding)?, regex, dtype)
}

/// [`fromregex`] for a stream of bytes: a file that is open, or anything in memory. The expression
/// gets `bytes`.
pub fn fromregex_from(stream: impl Read, regex: &dyn Regex, dtype: &DType) -> Result<NdArray> {
    fromregex_source(&mut ByteLines::new(stream), regex, dtype)
}

/// [`fromregex`] for strings and other sources.
///
/// ```
/// use rustynumpy_core::DType;
/// use rustynumpy_core::io::text::{FieldText, Found, Matches, Text, fromregex_source};
///
/// // `(\d+) (\w+)`
/// let regex = |text: FieldText| {
///     let text = text.to_text();
///     let line = |line: &str| line.split(' ').map(Found::from).collect();
///     Ok(Matches::Groups(text.lines().map(line).collect()))
/// };
/// let dtype: DType = "i8, S3".parse()?;
/// let a = fromregex_source(&mut Text::new("1312 foo\n1534 bar"), &regex, &dtype)?;
/// assert_eq!(a.shape(), [2]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn fromregex_source(
    source: &mut dyn TextSource,
    regex: &dyn Regex,
    dtype: &DType,
) -> Result<NdArray> {
    let Some(fields) = dtype.fields() else {
        bail!(Type, "dtype must be a structured datatype.");
    };
    let matches = match read_all(source)? {
        Found::Str(text) => regex.findall(FieldText::Str(&text))?,
        Found::Bytes(text) => regex.findall(FieldText::Bytes(&text))?,
    };
    match matches {
        Matches::Single(found) if !found.is_empty() => {
            let Some(field) = fields.first() else { bail!(Index, "tuple index out of range") };
            let opts = ArrayOpts { dtype: Some(field.dtype.clone()), ..Default::default() };
            let values = found.into_iter().map(|found| Value::from(found).into()).collect();
            array_with(Nested::List(values), &opts)?.view_dtype(dtype)
        }
        Matches::Single(_) => array_of_rows(&[], 0, dtype),
        Matches::Groups(rows) => {
            let (num_rows, num_columns) = (rows.len(), rows.first().map_or(0, Vec::len));
            let mut columns: Vec<Vec<Value>> = vec![Vec::with_capacity(num_rows); num_columns];
            for row in rows {
                if row.len() != num_columns {
                    bail!(Value, "all matches must have the same number of groups");
                }
                for (column, found) in columns.iter_mut().zip(row) {
                    column.push(found.into());
                }
            }
            array_of_rows(&columns, num_rows, dtype)
        }
    }
}

/// `file.read()`
fn read_all(source: &mut dyn TextSource) -> Result<Found> {
    let mut bytes = Vec::new();
    let mut text = Vec::new();
    let mut is_bytes = false;
    while let Some(chunk) = source.next_chunk()? {
        match chunk {
            TextChunk::Bytes(part) => {
                is_bytes = true;
                bytes.extend_from_slice(part);
            }
            part => part.append_to(&mut text, Encoding::Utf8)?,
        }
    }
    match (is_bytes, text.is_empty()) {
        (true, true) => Ok(Found::Bytes(bytes)),
        (false, _) => Ok(Found::Str(text)),
        _ => bail!(Type, "a source must not mix str and bytes"),
    }
}

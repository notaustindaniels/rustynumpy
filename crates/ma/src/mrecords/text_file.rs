//! `fromtextfile`: records of a text file with one record on each line.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use rustynumpy_core::create::{IntoArray, Nested};
use rustynumpy_core::dtype::StructBuilder;
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::strings::unicode::is_space;
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{DType, Error, ErrorKind, Index, NdArray, Result, Scalar, bail, err};
use rustynumpy_core::{pytext, raw};

use super::MaskedRecords;
use super::create::{FromarraysOpts, fromarrays_with};
use crate::array::{MaskedArray, MaskedArrayOpts, default_fill_value};

/// Options of [`fromtextfile_with`] and [`fromtextfile_from`].
#[derive(Clone, Debug)]
pub struct FromtextfileOpts {
    /// What separates the values; by default any white space.
    pub delimiter: Option<String>,
    /// Lines that start with this character are ignored, and so is the end of the line with the
    /// names from this character on.
    pub commentchar: String,
    /// The text of a missing value, which becomes masked. It has to be a valid value nevertheless.
    pub missingchar: String,
    /// Names of the fields. The first line with several names is skipped also if they are given.
    pub varnames: Option<Vec<String>>,
    /// Dtypes of the fields. By default they are guessed from the first record.
    pub vartypes: Option<Vec<DType>>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for FromtextfileOpts {
    fn default() -> Self {
        FromtextfileOpts {
            delimiter: None,
            commentchar: "#".to_owned(),
            missingchar: String::new(),
            varnames: None,
            vartypes: None,
            __more: (),
        }
    }
}

/// Open a text file (`np.ma.mrecords.openfile`). A file that starts with a backslash and an `x`
/// is an error, as NumPy takes that for binary data.
pub fn openfile(fname: impl AsRef<Path>) -> Result<File> {
    let path = fname.as_ref();
    // Reading nothing fails like Python does if the file cannot be opened.
    let nothing = raw::FromfileOpts { count: 0, ..Default::default() };
    raw::fromfile_with(path, &nothing).map_err(|e| match e.kind() {
        ErrorKind::FileNotFound => err!(FileNotFound, "No such file: '{}'", path.display()),
        _ => e,
    })?;
    let mut file = File::open(path).map_err(os_error)?;
    let mut start = Vec::new();
    (&mut file).take(2).read_to_end(&mut start).map_err(os_error)?;
    if start == b"\\x" {
        bail!(NotImplemented, "Wow, binary file");
    }
    file.seek(SeekFrom::Start(0)).map_err(os_error)?;
    Ok(file)
}

fn os_error(e: io::Error) -> Error {
    err!(Os, "{e}")
}

/// Records of a text file: `np.ma.mrecords.fromtextfile(fname)`. The first line with several words
/// has the names of the fields.
pub fn fromtextfile(fname: impl AsRef<Path>) -> Result<MaskedRecords> {
    fromtextfile_with(fname, &FromtextfileOpts::default())
}

/// `np.ma.mrecords.fromtextfile(fname, delimiter, commentchar, missingchar, varnames, vartypes)`
pub fn fromtextfile_with(
    fname: impl AsRef<Path>,
    opts: &FromtextfileOpts,
) -> Result<MaskedRecords> {
    fromtextfile_from(&mut openfile(fname)?, opts)
}

/// [`fromtextfile_with`] for an open file, which has UTF-8 text.
///
/// ```
/// use rustynumpy_ma::mrecords::{FromtextfileOpts, fromtextfile_from};
/// let text = "# prices\nitem,price\nbread,2.5\nmilk,-1\n";
/// let opts = FromtextfileOpts {
///     delimiter: Some(",".into()),
///     missingchar: "-1".into(),
///     ..Default::default()
/// };
/// let r = fromtextfile_from(&mut text.as_bytes(), &opts)?;
/// assert_eq!(r.records().to_string(), "[('bread',  2.5) ('milk', -1. )]");
/// assert_eq!(r.attr("price")?.into_array()?.count(None)?.item::<i64>()?, 1);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn fromtextfile_from(file: &mut impl Read, opts: &FromtextfileOpts) -> Result<MaskedRecords> {
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).map_err(os_error)?;
    let text = decode(&bytes)?;
    let mut lines = Lines { text: &text };
    let units = |text: &str| text.chars().map(u32::from).collect::<Vec<u32>>();
    let comment = units(&opts.commentchar);
    let delimiter = opts.delimiter.as_deref().map(units);

    let names = loop {
        let Some(line) = lines.next() else {
            // NumPy never comes back from here.
            bail!(Value, "no line with the names of several fields");
        };
        // Without a comment, the last character goes: the end of the line, or what is there in its
        // place at the end of the file.
        let end = find(line, &comment).unwrap_or(line.len() - 1);
        let names = split(strip(&line[..end]), delimiter.as_deref())?;
        if names.len() > 1 {
            break names;
        }
    };
    let names: Vec<String> = match &opts.varnames {
        Some(names) => names.clone(),
        None => names.iter().map(|name| to_string(name)).collect(),
    };

    let mut rows = Vec::new();
    for line in lines.filter(|line| line[..1] != comment[..] && line.len() > 1) {
        let words = split(strip(line), delimiter.as_deref())?;
        rows.push(Nested::List(words.iter().map(|w| word(w)).collect()));
    }
    let variables = rustynumpy_core::create::array(Nested::List(rows))?;
    let &[_, nfields] = variables.shape() else {
        bail!(Value, "not enough values to unpack (expected 2, got 1)");
    };
    let first = variables.i(0)?;
    let types = match &opts.vartypes {
        Some(types) if types.len() == nfields => types.clone(),
        Some(types) => {
            warnings::warn(
                Category::User,
                &format!(
                    "Attempting to {} dtypes for {nfields} fields! Reverting to default.",
                    types.len()
                ),
            )?;
            guess_types(&first)?
        }
        None => guess_types(&first)?,
    };

    let mut dtype = StructBuilder::new(false);
    for (name, t) in names.iter().zip(&types) {
        dtype.push(name, None, t.clone())?;
    }
    let dtype = dtype.finish()?;
    let missing = Scalar::Str(units(&opts.missingchar));
    let mut columns = Vec::with_capacity(nfields);
    for (i, t) in types.iter().enumerate() {
        let texts = variables.index(&[Index::from(..), Index::Int(i as isize)])?;
        let missing = NdArray::from_scalar(&missing);
        let opts = MaskedArrayOpts {
            mask: texts.rich_compare(&(&missing).into(), CmpOp::Eq)?.into(),
            dtype: Some(t.clone()),
            fill_value: Some(default_fill_value(t)?.into()),
            ..Default::default()
        };
        columns.push(MaskedArray::new_with(texts, &opts)?);
    }
    fromarrays_with(columns, &FromarraysOpts { dtype: Some(dtype), ..Default::default() })
}

/// How many bytes Python decodes at once, which positions in error texts depend on.
const CHUNK: usize = 8192;

/// The characters of the text, with `\n` at the end of each line.
fn decode(bytes: &[u8]) -> Result<Vec<u32>> {
    let text = std::str::from_utf8(bytes).map_err(|e| {
        let start = e.valid_up_to();
        let (len, reason) = match e.error_len() {
            None => (bytes.len() - start, "unexpected end of data"),
            Some(len) if matches!(bytes[start], 0xc2..0xf5) => (len, "invalid continuation byte"),
            Some(len) => (len, "invalid start byte"),
        };
        // Bytes of a character that is not complete yet go to the front of the next chunk. The
        // error is found in the one that has its last byte.
        let is_end = e.error_len().is_none();
        let mut first = if is_end { start } else { (start + len - 1) / CHUNK * CHUNK };
        first = first.min(start);
        while !is_end && first > 0 && first < start && !text_boundary(bytes, first) {
            first -= 1;
        }
        let end = if is_end {
            bytes.len()
        } else {
            bytes.len().min((start + len - 1) / CHUNK * CHUNK + CHUNK)
        };
        Error::unicode_decode(
            "utf-8",
            &bytes[first..end],
            start - first,
            start - first + len,
            reason,
        )
    })?;
    let mut out = Vec::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\r' {
            chars.next_if_eq(&'\n');
            out.push('\n' as u32);
        } else {
            out.push(c as u32);
        }
    }
    Ok(out)
}

/// Does a character start here? The bytes before are valid.
fn text_boundary(bytes: &[u8], i: usize) -> bool {
    bytes[i] & 0xc0 != 0x80
}

/// Lines of a text with their ends (`file.readline()`).
struct Lines<'a> {
    text: &'a [u32],
}

impl<'a> Iterator for Lines<'a> {
    type Item = &'a [u32];
    fn next(&mut self) -> Option<&'a [u32]> {
        if self.text.is_empty() {
            return None;
        }
        let end = self.text.iter().position(|&c| c == '\n' as u32);
        let (line, rest) = self.text.split_at(end.map_or(self.text.len(), |i| i + 1));
        self.text = rest;
        Some(line)
    }
}

/// `text.find(pattern)`
fn find(text: &[u32], pattern: &[u32]) -> Option<usize> {
    if pattern.is_empty() {
        return Some(0);
    }
    text.windows(pattern.len()).position(|part| part == pattern)
}

/// `text.strip()`
fn strip(mut text: &[u32]) -> &[u32] {
    while let [first, rest @ ..] = text
        && is_space(*first)
    {
        text = rest;
    }
    while let [rest @ .., last] = text
        && is_space(*last)
    {
        text = rest;
    }
    text
}

/// `text.split(delimiter)`
fn split<'a>(mut text: &'a [u32], delimiter: Option<&[u32]>) -> Result<Vec<&'a [u32]>> {
    let Some(delimiter) = delimiter else {
        let words = text.split(|&c| is_space(c)).filter(|word| !word.is_empty());
        return Ok(words.collect());
    };
    if delimiter.is_empty() {
        bail!(Value, "empty separator");
    }
    let mut words = Vec::new();
    while let Some(end) = find(text, delimiter) {
        words.push(&text[..end]);
        text = &text[end + delimiter.len()..];
    }
    words.push(text);
    Ok(words)
}

fn word(text: &[u32]) -> Nested {
    Scalar::Str(text.to_vec()).into_nested()
}

fn to_string(text: &[u32]) -> String {
    text.iter().filter_map(|&c| char::from_u32(c)).collect()
}

/// The dtype for each text: the first of int, float and complex that can read it, or that of the
/// texts (`_guessvartypes`).
fn guess_types(texts: &NdArray) -> Result<Vec<DType>> {
    let guess = |i: usize| {
        let element = texts.i(i as isize)?;
        let Scalar::Str(text) = element.to_scalar()? else {
            return Ok(element.dtype().clone());
        };
        Ok(if pytext::parse_int(&text, 10).is_some() {
            DType::I64
        } else if pytext::parse_float(&text).is_some() {
            DType::F64
        } else if pytext::parse_complex(&text).is_some() {
            DType::C128
        } else {
            texts.dtype().clone()
        })
    };
    (0..texts.size()).map(guess).collect()
}

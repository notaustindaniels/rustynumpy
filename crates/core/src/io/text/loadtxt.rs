//! `np.loadtxt` (`lib/_npyio_impl.py`).

use std::io::Read;
use std::path::Path;

use super::convert::field_value;
use super::encoding::Encoding;
use super::rows::{
    Converters, ReadOpts, Texts, Values, control_character, load_from_filelike, load_texts,
};
use super::source::{ByteLines, TextChunk, TextFile, TextSource};
use super::value::from_none;
use crate::args::Axis;
use crate::array::{NdArray, atleast_1d, atleast_2d};
use crate::create::{ArrayOpts, Nested, array_with, assign_element, concatenate};
use crate::dtype::{DType, DateTimeUnit, TypeNum, promote_types};
use crate::error::Result;
use crate::printing::array_str;
use crate::warnings::{self, Category};
use crate::{bail, pytext};

/// Rows that are read at once if the values determine the dtype.
const CHUNK_SIZE: isize = 50000;

/// Options of [`loadtxt_with`]. The defaults are those of `np.loadtxt`.
#[derive(Clone, Debug)]
pub struct LoadtxtOpts {
    pub dtype: DType,
    /// Texts that start a comment. `None` or an empty list: there are no comments.
    pub comments: Option<Vec<String>>,
    /// A single character. `None` splits at white space.
    pub delimiter: Option<String>,
    pub converters: Converters,
    pub skiprows: isize,
    pub usecols: Option<Vec<isize>>,
    /// Return the columns, or a list of the fields: see [`TextData`].
    pub unpack: bool,
    /// 0, 1 or 2.
    pub ndmin: isize,
    /// The encoding of files and bytes. `"bytes"` is the default encoding, but converters get
    /// `bytes`.
    pub encoding: Option<String>,
    pub max_rows: Option<isize>,
    /// A single character.
    pub quotechar: Option<String>,
    /// `_loadtxt_chunksize`, which tests of NumPy change.
    #[doc(hidden)]
    pub chunk_size: isize,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for LoadtxtOpts {
    fn default() -> LoadtxtOpts {
        LoadtxtOpts {
            dtype: DType::F64,
            comments: Some(vec!["#".to_owned()]),
            delimiter: None,
            converters: Converters::None,
            skiprows: 0,
            usecols: None,
            unpack: false,
            ndmin: 0,
            encoding: None,
            max_rows: None,
            quotechar: None,
            chunk_size: CHUNK_SIZE,
            __more: (),
        }
    }
}

/// What [`loadtxt_with`] and [`genfromtxt_with`](super::genfromtxt_with) return: a single array,
/// or one for each field if the dtype has fields and `unpack` is set.
#[derive(Clone, Debug)]
pub enum TextData {
    Array(NdArray),
    Fields(Vec<NdArray>),
}

impl TextData {
    /// The array. Fields that were unpacked are not put together again: this is an error for them.
    pub fn into_array(self) -> Result<NdArray> {
        match self {
            TextData::Array(a) => Ok(a),
            TextData::Fields(_) => bail!(Value, "the result is a list of fields"),
        }
    }

    /// What `x, y = np.loadtxt(.., unpack=True)` gives: the fields, or the parts of the array
    /// along its first axis.
    pub fn into_columns(self) -> Result<Vec<NdArray>> {
        match self {
            TextData::Fields(fields) => Ok(fields),
            TextData::Array(a) if a.ndim() == 0 => bail!(Type, "iteration over a 0-d array"),
            TextData::Array(a) => {
                let (shape, strides) = (&a.shape()[1..], &a.strides()[1..]);
                (0..a.shape()[0])
                    .map(|i| {
                        a.view_layout(i as isize * a.strides()[0], shape.into(), strides.into())
                    })
                    .collect()
            }
        }
    }

    /// Apply `unpack`: fields become a list, other arrays are transposed.
    pub(super) fn new(array: NdArray, unpack: bool) -> Result<TextData> {
        let names: Option<Vec<String>> =
            array.dtype().names().map(|names| names.map(str::to_owned).collect());
        Ok(match names {
            _ if !unpack => TextData::Array(array),
            None => TextData::Array(array.t()),
            Some(names) => TextData::Fields(
                names.iter().map(|name| array.field_view(name)).collect::<Result<_>>()?,
            ),
        })
    }
}

/// `np.loadtxt(path)`: read an array of numbers from a text file. Every row of the file is a row
/// of the array. Files with the extension `.gz` are unpacked.
///
/// ```no_run
/// let table = rustynumpy_core::io::text::loadtxt("table.txt")?;
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn loadtxt(path: impl AsRef<Path>) -> Result<NdArray> {
    loadtxt_with(path, &LoadtxtOpts::default())?.into_array()
}

/// [`loadtxt`] with options.
pub fn loadtxt_with(path: impl AsRef<Path>, opts: &LoadtxtOpts) -> Result<TextData> {
    let request = Request::new(opts)?;
    let mut file = TextFile::open(path, request.encoding)?;
    request.read(&mut file, true)
}

/// [`loadtxt_with`] for a stream of bytes: a file that is open, or anything in memory.
///
/// ```
/// use rustynumpy_core::io::text::{LoadtxtOpts, loadtxt_from};
///
/// let opts = LoadtxtOpts { delimiter: Some(",".into()), ..Default::default() };
/// let a = loadtxt_from(&b"1,2\n3,4\n"[..], &opts)?.into_array()?;
/// assert_eq!(a.shape(), [2, 2]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn loadtxt_from(stream: impl Read, opts: &LoadtxtOpts) -> Result<TextData> {
    loadtxt_source(&mut ByteLines::new(stream), opts)
}

/// [`loadtxt_with`] for strings, lists of lines and other sources.
///
/// ```
/// use rustynumpy_core::io::text::{Lines, LoadtxtOpts, loadtxt_source};
///
/// let lines = ["1 2", "3 4 # comment"];
/// let a = loadtxt_source(&mut Lines::list(&lines), &LoadtxtOpts::default())?.into_array()?;
/// assert_eq!(a.shape(), [2, 2]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn loadtxt_source(source: &mut dyn TextSource, opts: &LoadtxtOpts) -> Result<TextData> {
    Request::new(opts)?.read(source, false)
}

/// Is `ndmin` one of the values that NumPy allows?
pub(super) fn check_ndmin(ndmin: isize) -> Result<()> {
    if !(0..=2).contains(&ndmin) {
        bail!(Value, "Illegal value of ndmin keyword: {ndmin}");
    }
    Ok(())
}

/// `_ensure_ndmin_ndarray`
pub(super) fn ensure_ndmin(mut a: NdArray, ndmin: isize) -> Result<NdArray> {
    if a.ndim() as isize > ndmin {
        a = a.squeeze(Axis::None)?;
    }
    Ok(match ndmin {
        1 if a.ndim() < 1 => atleast_1d(&a),
        2 if a.ndim() < 2 => atleast_2d(&a).t(),
        _ => a,
    })
}

/// Options that were checked.
struct Request<'a> {
    opts: &'a LoadtxtOpts,
    encoding: Option<&'a str>,
    byte_converters: bool,
    /// A single character for the parser.
    comment: Option<&'a str>,
    /// Longer comments, or several. They have to be removed before.
    comments: Vec<Vec<u32>>,
}

impl<'a> Request<'a> {
    /// The first part of `_read`: checks that come before anything is opened.
    fn new(opts: &'a LoadtxtOpts) -> Result<Request<'a>> {
        let byte_converters = opts.encoding.as_deref() == Some("bytes");
        check_ndmin(opts.ndmin)?;
        let comments = opts.comments.as_deref().unwrap_or(&[]);
        if comments.iter().any(String::is_empty) {
            bail!(
                Value,
                "comments cannot be an empty string. Use comments=None to disable comments."
            );
        }
        let is_single = |c: &str| c.chars().nth(1).is_none();
        let (comment, comments) = match comments {
            [comment] if is_single(comment) => (Some(comment.as_str()), &[][..]),
            comments => (None, comments),
        };
        let codes = |s: &String| s.chars().map(u32::from).collect::<Vec<u32>>();
        if let Some(delimiter) = &opts.delimiter
            && comments.len() > 1
            && comments.contains(delimiter)
        {
            let list: Vec<String> = comments.iter().map(|c| pytext::repr_str(&codes(c))).collect();
            bail!(
                Type,
                "Comment characters '({})' cannot include the delimiter '{delimiter}'",
                list.join(", ")
            );
        }
        if !comments.is_empty() && opts.quotechar.is_some() {
            bail!(
                Value,
                "when multiple comments or a multi-character comment is given, quotes are not \
                 supported.  In this case quotechar must be set to None."
            );
        }
        if opts.skiprows < 0 || opts.max_rows.is_some_and(|n| n < 0) {
            bail!(Value, "argument must be nonnegative");
        }
        Ok(Request {
            opts,
            encoding: opts.encoding.as_deref().filter(|_| !byte_converters),
            byte_converters,
            comment,
            comments: comments.iter().map(codes).collect(),
        })
    }

    fn read(&self, source: &mut dyn TextSource, is_file: bool) -> Result<TextData> {
        let opts = self.opts;
        let encoding = self.encoding.or(source.encoding()).unwrap_or("latin1").to_owned();
        let name = source.name();
        let mut stripped;
        let (source, is_file): (&mut dyn TextSource, bool) = if self.comments.is_empty() {
            (source, is_file)
        } else {
            stripped = WithoutComments {
                source,
                comments: &self.comments,
                encoding: &encoding,
                line: Vec::new(),
            };
            (&mut stripped, false)
        };
        let character = |c: &Option<String>| c.as_deref().map(control_character).transpose();
        let mut read_opts = ReadOpts {
            delimiter: character(&opts.delimiter)?,
            comment: self.comment.map(control_character).transpose()?,
            quote: character(&opts.quotechar)?,
            usecols: opts.usecols.clone(),
            skiplines: opts.skiprows,
            max_rows: opts.max_rows.unwrap_or(-1),
            converters: opts.converters.clone(),
            dtype: opts.dtype.clone(),
            encoding: Some(encoding.clone()),
            filelike: is_file,
            byte_converters: self.byte_converters,
            ..ReadOpts::default()
        };
        let array = if is_open(&opts.dtype) {
            read_opts.filelike = false;
            read_opts.c_byte_converters = opts.dtype.num() == TypeNum::String;
            self.read_chunks(source, read_opts)?
        } else {
            load_from_filelike(source, &read_opts)?
        };
        let array = ensure_ndmin(array, opts.ndmin)?;
        if array.shape().first() == Some(&0) {
            let message = format!("loadtxt: input contained no data: \"{name}\"");
            warnings::warn(Category::User, &message)?;
        }
        TextData::new(array, opts.unpack)
    }

    /// Read values that determine the length of strings or the unit of times.
    fn read_chunks(&self, source: &mut dyn TextSource, mut opts: ReadOpts) -> Result<NdArray> {
        let mut left = opts.max_rows;
        let mut chunks: Vec<NdArray> = Vec::new();
        while left != 0 {
            let all = self.opts.chunk_size.max(1);
            let size = if left < 0 { all } else { all.min(left) };
            opts.max_rows = size;
            let texts = load_texts(source, &opts)?;
            let is_last = texts.num_rows < size as usize;
            chunks.push(texts.into_array(&self.opts.dtype)?);
            opts.skiplines = 0;
            if left > 0 {
                left -= size;
            }
            if is_last {
                break;
            }
        }
        if chunks.len() > 1 && chunks.last().is_some_and(|a| a.shape()[0] == 0) {
            chunks.pop();
        }
        match chunks.len() {
            1 => Ok(chunks.remove(0)),
            // Without chunks this is an error, as in NumPy.
            _ => concatenate(&chunks, 0),
        }
    }
}

/// Does the dtype leave the length or the unit to the values?
fn is_open(dtype: &DType) -> bool {
    match dtype.num() {
        TypeNum::String | TypeNum::Unicode => dtype.itemsize() == 0 && dtype.is_native(),
        n if n.is_datetime() => {
            dtype.is_native() && dtype.datetime_meta().base == DateTimeUnit::Generic
        }
        _ => false,
    }
}

impl Texts {
    /// `objects.astype(dtype)`, where `dtype` is one of those of [`is_open`].
    fn into_array(self, dtype: &DType) -> Result<NdArray> {
        let shape = [self.num_rows, self.num_columns];
        let text_dtype = |n: usize| {
            if dtype.num() == TypeNum::String { DType::bytes(n) } else { DType::str_(n) }
        };
        let is_time = dtype.num().is_datetime();
        match self.values {
            _ if self.num_rows == 0 => {
                let dtype = if is_time { dtype.clone() } else { text_dtype(1) };
                NdArray::zeros(shape, &dtype)
            }
            Values::Text { chars, ends } => {
                let mut start = 0;
                let texts: Vec<&[u32]> = ends
                    .iter()
                    .map(|&end| &chars[std::mem::replace(&mut start, end)..end])
                    .collect();
                let width = texts.iter().map(|text| text.len()).max().unwrap_or(0).max(1);
                if is_time {
                    let texts = str_array(&texts, width)?.reshape(shape)?;
                    let opts = ArrayOpts { dtype: Some(dtype.clone()), ..Default::default() };
                    return array_with(Nested::Values(texts), &opts);
                }
                let array = match dtype.num() {
                    TypeNum::String => {
                        let mut bytes = vec![0u8; checked_len(texts.len(), width)?];
                        for (out, text) in bytes.chunks_exact_mut(width).zip(&texts) {
                            for (out, &c) in out.iter_mut().zip(*text) {
                                *out = c as u8;
                            }
                        }
                        let raw = NdArray::from_vec(bytes);
                        raw.view_dtype(DType::bytes(width))?
                    }
                    _ => str_array(&texts, width)?,
                };
                array.reshape(shape)
            }
            Values::Converted(mut values) => {
                for value in &mut values {
                    // Arrays are no scalars: `str(array)` determines their length.
                    if let Nested::Array(a) = value
                        && a.ndim() == 0
                        && !is_time
                    {
                        let text: Vec<u32> = array_str(a)?.chars().map(u32::from).collect();
                        *value = field_value(&text, false)?;
                    }
                }
                let dtype = common_dtype(&values, dtype)?;
                let array = NdArray::zeros([values.len()], &dtype)?;
                for (i, value) in values.iter().enumerate() {
                    let from_none = from_none(value, &dtype)?;
                    assign_element(&array.view_element(i), from_none.as_ref().unwrap_or(value))?;
                }
                array.reshape(shape)
            }
        }
    }
}

fn checked_len(count: usize, width: usize) -> Result<usize> {
    match count.checked_mul(width) {
        Some(n) if n <= isize::MAX as usize / 4 => Ok(n),
        _ => bail!(Memory, ""),
    }
}

/// An array of one dimension with elements of `width` characters.
pub(super) fn str_array(texts: &[&[u32]], width: usize) -> Result<NdArray> {
    let mut chars = vec![0u32; checked_len(texts.len(), width)?];
    for (out, text) in chars.chunks_exact_mut(width).zip(texts) {
        out[..text.len()].copy_from_slice(text);
    }
    NdArray::from_vec(chars).view_dtype(DType::str_(width))
}

/// The dtype that all values fit in. `dtype` leaves its length or unit open.
pub(super) fn common_dtype(values: &[Nested], dtype: &DType) -> Result<DType> {
    let opts = ArrayOpts { dtype: Some(dtype.clone()), ..Default::default() };
    let mut common: Option<DType> = None;
    for value in values {
        let is_list = match value {
            Nested::List(_) | Nested::Tuple(_) => true,
            Nested::Array(a) | Nested::Scalars(a) | Nested::Values(a) => a.ndim() > 0,
            Nested::Int(_) => false,
        };
        if is_list && !dtype.num().is_datetime() {
            bail!(Value, "setting an array element with a sequence");
        }
        // Integers have no unit. Converting them would warn a second time.
        let is_integer = match value {
            Nested::Int(_) => true,
            Nested::Scalars(a) | Nested::Values(a) => a.dtype().num().is_integer(),
            _ => false,
        };
        if is_integer && dtype.num() == TypeNum::TimeDelta {
            common = Some(match common {
                None => dtype.clone(),
                Some(old) => promote_types(&old, dtype)?,
            });
            continue;
        }
        let from_none = from_none(value, dtype)?;
        let one = array_with(from_none.unwrap_or_else(|| value.clone()), &opts)?;
        if one.ndim() > 0 {
            let name = if dtype.num() == TypeNum::DateTime { "datetime" } else { "timedelta" };
            bail!(Value, "Could not convert object to NumPy {name}");
        }
        common = Some(match common {
            None => one.dtype().clone(),
            Some(old) => promote_types(&old, one.dtype())?,
        });
    }
    Ok(common.unwrap_or_else(|| dtype.clone()))
}

/// Removes comments that the parser cannot handle (`_preprocess_comments`).
struct WithoutComments<'a> {
    source: &'a mut dyn TextSource,
    comments: &'a [Vec<u32>],
    encoding: &'a str,
    line: Vec<u32>,
}

impl TextSource for WithoutComments<'_> {
    fn next_line(&mut self) -> Result<Option<TextChunk<'_>>> {
        let Some(chunk) = self.source.next_line()? else { return Ok(None) };
        let encoding = match chunk {
            TextChunk::Bytes(_) => self.encoding.parse()?,
            _ => Encoding::Utf8,
        };
        self.line.clear();
        chunk.append_to(&mut self.line, encoding)?;
        for comment in self.comments {
            if let Some(at) = self.line.windows(comment.len()).position(|w| w == comment) {
                self.line.truncate(at);
            }
        }
        Ok(Some(TextChunk::Ucs4(&self.line)))
    }
}

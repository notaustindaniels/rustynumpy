//! `np.genfromtxt` (`lib/_npyio_impl.py`).

use std::collections::HashSet;
use std::io::Read;
use std::ops::Range;
use std::path::Path;

use smallvec::smallvec;

use super::converter::{Builtin, Converter, FieldText};
use super::encoding::Encoding;
use super::iotools::{
    CaseSensitive, Delimiter, Formats, LineSplitter, NameValidator, code_points, default_name,
    easy_dtype, find, flatten_dtype, has_nested_fields, split_names, strip,
};
use super::loadtxt::{TextData, check_ndmin, ensure_ndmin};
use super::source::{ByteLines, TextChunk, TextFile, TextSource};
use super::string_converter::{ConverterStart, StringConverter, class_dtype, is_value_error};
use super::value::{Value, array_of_rows};
use crate::array::NdArray;
use crate::bail;
use crate::create::{IntoArray, Nested};
use crate::dtype::info::{AbstractType, ScalarClass, issubdtype};
use crate::dtype::{DType, Descr, DescrField, FieldSpec, TypeNum};
use crate::error::{ErrorKind, Result};
use crate::object::CmpOp;
use crate::operand::{Operand, WeakScalar};
use crate::ufunc::UFuncOpts;
use crate::umath::ufuncs;
use crate::warnings::{self, Category};

/// A column of the file, by its position or by its name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Column {
    /// Negative numbers count from the last one.
    Index(isize),
    Name(String),
}

impl From<isize> for Column {
    fn from(index: isize) -> Column {
        Column::Index(index)
    }
}
impl From<&str> for Column {
    fn from(name: &str) -> Column {
        Column::Name(name.to_owned())
    }
}
impl From<String> for Column {
    fn from(name: String) -> Column {
        Column::Name(name)
    }
}

/// The argument `usecols` of [`genfromtxt_with`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum UseColumns {
    /// Names with commas between them.
    Text(String),
    List(Vec<Column>),
}

impl From<&str> for UseColumns {
    fn from(names: &str) -> UseColumns {
        UseColumns::Text(names.to_owned())
    }
}
impl From<isize> for UseColumns {
    fn from(column: isize) -> UseColumns {
        UseColumns::List(vec![Column::Index(column)])
    }
}
impl<C: Into<Column>> From<Vec<C>> for UseColumns {
    fn from(columns: Vec<C>) -> UseColumns {
        UseColumns::List(columns.into_iter().map(C::into).collect())
    }
}
impl<C: Into<Column>, const N: usize> From<[C; N]> for UseColumns {
    fn from(columns: [C; N]) -> UseColumns {
        UseColumns::List(columns.into_iter().map(C::into).collect())
    }
}

/// The argument `names` of [`genfromtxt_with`].
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub enum Names {
    /// Those of the dtype, if it has fields.
    #[default]
    None,
    /// `names=True`: the first line after the skipped ones has the names, even if it is a comment.
    FirstLine,
    /// Names with commas between them.
    Text(String),
    List(Vec<String>),
}

impl From<bool> for Names {
    /// NumPy accepts `False` too, but then fails in most cases, looking for the length of it.
    fn from(first_line: bool) -> Names {
        if first_line { Names::FirstLine } else { Names::None }
    }
}
impl From<&str> for Names {
    fn from(names: &str) -> Names {
        Names::Text(names.to_owned())
    }
}
impl From<Vec<String>> for Names {
    fn from(names: Vec<String>) -> Names {
        Names::List(names)
    }
}
impl<const N: usize> From<[&str; N]> for Names {
    fn from(names: [&str; N]) -> Names {
        Names::List(names.into_iter().map(str::to_owned).collect())
    }
}

/// Texts that stand for missing values, in addition to the empty one.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub enum MissingValues {
    #[default]
    None,
    /// Texts for all columns, with commas between them.
    Text(String),
    /// One text for each column.
    List(Vec<String>),
    /// Texts for some columns. Those for `None` belong to all.
    Map(Vec<(Option<Column>, Vec<String>)>),
    /// `str` of any other object: one text for all columns.
    Other(String),
}

impl From<&str> for MissingValues {
    fn from(texts: &str) -> MissingValues {
        MissingValues::Text(texts.to_owned())
    }
}
impl From<Vec<String>> for MissingValues {
    fn from(texts: Vec<String>) -> MissingValues {
        MissingValues::List(texts)
    }
}
impl<const N: usize> From<[&str; N]> for MissingValues {
    fn from(texts: [&str; N]) -> MissingValues {
        MissingValues::List(texts.into_iter().map(str::to_owned).collect())
    }
}

/// The values that missing ones are replaced by. Python's `None` stands for a default that depends
/// on the type.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub enum FillingValues {
    #[default]
    None,
    /// The same value for all columns.
    All(Nested),
    /// One value for each column, from the first one on.
    List(Vec<Nested>),
    /// Values for some columns.
    Map(Vec<(Column, Nested)>),
}

impl FillingValues {
    /// The same value for all columns.
    pub fn all(value: impl IntoArray) -> FillingValues {
        FillingValues::All(value.into_nested())
    }
}

/// Options of [`genfromtxt_with`]. The defaults are those of `np.genfromtxt`.
#[derive(Clone, Debug)]
pub struct GenfromtxtOpts {
    /// `None` finds a dtype for each column.
    pub dtype: Option<Formats>,
    /// The text that starts a comment.
    pub comments: Option<String>,
    pub delimiter: Delimiter,
    pub skip_header: isize,
    pub skip_footer: isize,
    /// Functions for some columns.
    pub converters: Vec<(Column, Converter)>,
    pub missing_values: MissingValues,
    pub filling_values: FillingValues,
    pub usecols: Option<UseColumns>,
    pub names: Names,
    /// Names that get a `_` appended, in addition to `return`, `file` and `print`.
    pub excludelist: Vec<String>,
    /// Characters to remove from names. `None` stands for all special ones.
    pub deletechars: Option<String>,
    pub replace_space: String,
    /// Remove white space around the fields.
    pub autostrip: bool,
    pub case_sensitive: CaseSensitive,
    /// Python format of the names of fields that have none.
    pub defaultfmt: String,
    /// Return the columns, or a list of the fields: see [`TextData`].
    pub unpack: bool,
    /// Also return the mask of missing values.
    pub usemask: bool,
    /// Text that is no value counts as missing. Otherwise it is an error.
    pub loose: bool,
    /// Lines with a wrong number of columns are an error. Otherwise there is a warning, and they
    /// are left out.
    pub invalid_raise: bool,
    pub max_rows: Option<isize>,
    /// The encoding of files and bytes: by default UTF-8 for files and Latin-1 for bytes.
    /// `"bytes"` is the default encoding, but converters get `bytes`, and strings become `bytes`.
    pub encoding: Option<String>,
    /// 0, 1 or 2.
    pub ndmin: isize,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for GenfromtxtOpts {
    fn default() -> GenfromtxtOpts {
        GenfromtxtOpts {
            dtype: Some(Formats::DType(DType::F64)),
            comments: Some("#".to_owned()),
            delimiter: Delimiter::Whitespace,
            skip_header: 0,
            skip_footer: 0,
            converters: Vec::new(),
            missing_values: MissingValues::None,
            filling_values: FillingValues::None,
            usecols: None,
            names: Names::None,
            excludelist: Vec::new(),
            deletechars: None,
            replace_space: "_".to_owned(),
            autostrip: false,
            case_sensitive: CaseSensitive::Yes,
            defaultfmt: "f%i".to_owned(),
            unpack: false,
            usemask: false,
            loose: true,
            invalid_raise: true,
            max_rows: None,
            encoding: None,
            ndmin: 0,
            __more: (),
        }
    }
}

/// Result of [`genfromtxt_with`].
#[derive(Clone, Debug)]
pub struct Genfromtxt {
    pub data: TextData,
    /// With [`usemask`](GenfromtxtOpts::usemask): `True` where a value was missing. This and `data`
    /// are the parts of the masked array that NumPy returns.
    pub mask: Option<TextData>,
}

impl Genfromtxt {
    /// The data. It is an error if there is a mask, or if the fields were unpacked.
    pub fn into_array(self) -> Result<NdArray> {
        if self.mask.is_some() {
            bail!(Value, "the result has a mask");
        }
        self.data.into_array()
    }
}

/// `np.genfromtxt(path)`: read an array of numbers from a text file in which some may be missing.
/// These become `nan`. Files with the extension `.gz` are unpacked.
///
/// ```no_run
/// let table = rustynumpy_core::io::text::genfromtxt("table.txt")?;
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn genfromtxt(path: impl AsRef<Path>) -> Result<NdArray> {
    genfromtxt_with(path, &GenfromtxtOpts::default())?.into_array()
}

/// [`genfromtxt`] with options.
pub fn genfromtxt_with(path: impl AsRef<Path>, opts: &GenfromtxtOpts) -> Result<Genfromtxt> {
    check(opts)?;
    read(&mut TextFile::open(path, encoding(opts))?, opts)
}

/// [`genfromtxt_with`] for a stream of bytes: a file that is open, or anything in memory.
///
/// ```
/// use rustynumpy_core::io::text::{GenfromtxtOpts, Names, genfromtxt_from};
///
/// let opts = GenfromtxtOpts {
///     delimiter: ",".into(),
///     names: Names::FirstLine,
///     dtype: None,
///     ..Default::default()
/// };
/// let a = genfromtxt_from(&b"id,weight\n1,2.5\n2,\n"[..], &opts)?.into_array()?;
/// assert_eq!(a.dtype().to_string(), "[('id', '<i8'), ('weight', '<f8')]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn genfromtxt_from(stream: impl Read, opts: &GenfromtxtOpts) -> Result<Genfromtxt> {
    genfromtxt_source(&mut ByteLines::new(stream), opts)
}

/// [`genfromtxt_with`] for strings, lists of lines and other sources.
pub fn genfromtxt_source(source: &mut dyn TextSource, opts: &GenfromtxtOpts) -> Result<Genfromtxt> {
    check(opts)?;
    read(source, opts)
}

/// Checks that come before anything is opened.
fn check(opts: &GenfromtxtOpts) -> Result<()> {
    check_ndmin(opts.ndmin)?;
    if let Some(max_rows) = opts.max_rows {
        if opts.skip_footer != 0 {
            bail!(
                Value,
                "The keywords 'skip_footer' and 'max_rows' can not be specified at the same time."
            );
        }
        if max_rows < 1 {
            bail!(Value, "'max_rows' must be at least 1.");
        }
    }
    Ok(())
}

fn has_byte_converters(opts: &GenfromtxtOpts) -> bool {
    opts.encoding.as_deref() == Some("bytes")
}

fn encoding(opts: &GenfromtxtOpts) -> Option<&str> {
    opts.encoding.as_deref().filter(|_| !has_byte_converters(opts))
}

/// The entry of a list of `len` items at an index as in Python.
fn index(len: usize, i: isize) -> Option<usize> {
    let i = if i < 0 { i.checked_add_unsigned(len)? } else { i };
    usize::try_from(i).ok().filter(|&i| i < len)
}

/// `list[i]`
fn get<T>(list: &[T], i: isize) -> Result<&T> {
    match index(list.len(), i) {
        Some(i) => Ok(&list[i]),
        None => bail!(Index, "list index out of range"),
    }
}

/// `names.index(name)`: `None` stands for a `ValueError`.
fn position(names: Option<&[String]>, name: &str) -> Result<Option<isize>> {
    match names {
        Some(names) => Ok(names.iter().position(|n| n == name).map(|i| i as isize)),
        None => bail!(Attribute, "'NoneType' object has no attribute 'index'"),
    }
}

/// Lines of text, decoded.
struct LineReader<'a> {
    source: &'a mut dyn TextSource,
    /// The encoding of lines that are bytes.
    encoding: &'a str,
}

impl LineReader<'_> {
    /// Replace `line` by the next one. `false` at the end.
    fn next(&mut self, line: &mut Vec<u32>) -> Result<bool> {
        line.clear();
        match self.source.next_line()? {
            Some(chunk) => {
                let encoding = match chunk {
                    TextChunk::Bytes(_) => self.encoding.parse()?,
                    _ => Encoding::Utf8,
                };
                chunk.append_to(line, encoding)?;
            }
            None => return Ok(false),
        }
        Ok(true)
    }

    /// Ignore the next line. `false` at the end.
    fn skip(&mut self) -> Result<bool> {
        Ok(self.source.next_line()?.is_some())
    }
}

/// The text without everything in front of the first comment and without the marks of comments.
fn without_comment_marks(line: &[u32], mark: &[u32]) -> Result<Option<Vec<u32>>> {
    if mark.is_empty() {
        bail!(Value, "empty separator");
    }
    let Some(first) = find(line, mark) else { return Ok(None) };
    let mut rest = &line[first + mark.len()..];
    let mut out = Vec::with_capacity(rest.len());
    while let Some(i) = find(rest, mark) {
        out.extend_from_slice(&rest[..i]);
        rest = &rest[i + mark.len()..];
    }
    out.extend_from_slice(rest);
    Ok(Some(out))
}

/// The fields of all rows.
#[derive(Default)]
struct Rows {
    text: Vec<u32>,
    /// The end of each field in `text`; it starts where the one before ends.
    ends: Vec<usize>,
    num_rows: usize,
}

impl Rows {
    fn field(&self, i: usize) -> &[u32] {
        &self.text[if i == 0 { 0 } else { self.ends[i - 1] }..self.ends[i]]
    }

    /// The fields of a column.
    fn column(&self, i: usize) -> impl Iterator<Item = &[u32]> + Clone {
        let step = self.ends.len().checked_div(self.num_rows).unwrap_or(1);
        (0..self.num_rows).map(move |row| self.field(row * step + i))
    }
}

/// What the first line and the options say about the columns.
struct Layout {
    first_line: Vec<u32>,
    first_values: Vec<Vec<u32>>,
    names: Option<Vec<String>>,
    /// Empty: all columns.
    usecols: Vec<isize>,
    dtype: Option<DType>,
    num_columns: usize,
}

fn read(source: &mut dyn TextSource, opts: &GenfromtxtOpts) -> Result<Genfromtxt> {
    let comments = opts.comments.as_deref();
    let splitter = LineSplitter::new(opts.delimiter.clone(), comments, opts.autostrip);
    let encoding = encoding(opts).unwrap_or("latin1");
    let mut lines = LineReader { source, encoding };

    let layout = read_layout(&mut lines, &splitter, opts)?;
    let missing = missing_values(&opts.missing_values, &layout)?;
    let filling = filling_values(&opts.filling_values, &layout)?;
    let dtype_flat = layout.dtype.as_ref().map_or(Vec::new(), |dtype| flatten_dtype(dtype, true));
    let mut converters = converters(&layout, &dtype_flat, &missing, &filling)?;
    let converted = update_converters(&mut converters, &layout, &missing, &filling, opts)?;

    let (rows, masks, invalid) = read_rows(&mut lines, &splitter, &layout, &missing, opts)?;
    if layout.dtype.is_none() {
        upgrade(&mut converters, &rows, opts.skip_header)?;
    }
    let skip_footer = report_invalid(invalid, rows.num_rows, layout.num_columns, opts)?;
    let num_rows = match usize::try_from(skip_footer) {
        Ok(skip) => rows.num_rows.saturating_sub(skip),
        Err(_) => rows.num_rows,
    };

    // The shortest of both lists counts.
    converters.truncate(if rows.ends.is_empty() { converters.len() } else { layout.num_columns });
    let mut data = Vec::with_capacity(converters.len());
    for (i, converter) in converters.iter_mut().enumerate() {
        let column = rows.column(i).take(num_rows);
        data.push(if opts.loose {
            column.map(|text| converter.loose(text)).collect::<Result<Vec<Value>>>()?
        } else {
            column.map(|text| converter.strict(text)).collect::<Result<Vec<Value>>>()?
        });
    }
    let masks: Vec<Vec<Value>> = masks
        .into_iter()
        .map(|column| column.into_iter().take(num_rows).map(Value::Bool).collect())
        .collect();

    let table = Table { converters: &converters, data, masks, num_rows, opts };
    let (data, mask) = match &layout.dtype {
        None => table.detected(layout.names.as_deref())?,
        Some(dtype) => table.with_dtype(dtype, &dtype_flat, layout.names.as_deref(), &converted)?,
    };
    if let Some(mask) = &mask {
        mask_missing(&data, mask, &mut converters)?;
    }
    let finish = |array: NdArray| {
        let array = ensure_ndmin(array, opts.ndmin)?;
        match array.dtype().names().map(|names| names.collect::<Vec<_>>()).as_deref() {
            Some([name]) if opts.unpack => Ok(TextData::Array(array.field_view(name)?)),
            _ => TextData::new(array, opts.unpack),
        }
    };
    Ok(Genfromtxt { data: finish(data)?, mask: mask.map(finish).transpose()? })
}

/// Skip the header, and find out the number of columns, their names and the dtype.
fn read_layout(
    lines: &mut LineReader,
    splitter: &LineSplitter,
    opts: &GenfromtxtOpts,
) -> Result<Layout> {
    let comments = opts.comments.as_deref().map(code_points);
    let names_in_file = matches!(opts.names, Names::FirstLine);
    let mut first_line = Vec::new();
    let mut fields: Vec<Range<usize>> = Vec::new();
    let mut is_empty = false;
    for _ in 0..opts.skip_header {
        if !lines.skip()? {
            is_empty = true;
            break;
        }
    }
    while !is_empty && fields.is_empty() {
        if !lines.next(&mut first_line)? {
            is_empty = true;
            break;
        }
        if names_in_file
            && let Some(mark) = &comments
            && let Some(line) = without_comment_marks(&first_line, mark)?
        {
            first_line = line;
        }
        splitter.split_ranges(&first_line, &mut fields)?;
    }
    let mut first_values: Vec<Vec<u32>> =
        fields.iter().map(|field| first_line[field.clone()].to_vec()).collect();
    if is_empty {
        first_line.clear();
        let message = format!("genfromtxt: Empty input file: \"{}\"", lines.source.name());
        warnings::warn(Category::User, &message)?;
    }

    if names_in_file {
        let first = strip(get(&first_values, 0)?);
        // Is it a part of the mark, such as the mark itself?
        if comments.is_some_and(|mark| first.is_empty() || find(&mark, first).is_some()) {
            first_values.remove(0);
        }
    }
    let columns = match &opts.usecols {
        None => Vec::new(),
        Some(UseColumns::Text(names)) => {
            split_names(names).iter().map(|name| Column::Name(strip_name(name))).collect()
        }
        Some(UseColumns::List(columns)) => columns.clone(),
    };
    let num_columns = if columns.is_empty() { first_values.len() } else { columns.len() };

    let validator = NameValidator {
        excludelist: opts.excludelist.clone(),
        deletechars: opts.deletechars.clone(),
        case_sensitive: opts.case_sensitive,
        replace_space: opts.replace_space.clone(),
    };
    let names = match &opts.names {
        Names::None => None,
        Names::FirstLine => {
            first_line.clear();
            Some(first_values.iter().map(|v| FieldText::Str(strip(v)).to_text()).collect())
        }
        Names::Text(names) => {
            Some(split_names(names).iter().map(|name| strip_name(name)).collect())
        }
        Names::List(names) => Some(names.clone()),
    };
    let mut names: Option<Vec<String>> =
        names.map(|names: Vec<String>| validator.validate(&names, "f%i", None)).transpose()?;
    let mut dtype = opts
        .dtype
        .as_ref()
        .map(|formats| easy_dtype(formats, names.as_deref(), &opts.defaultfmt, &validator))
        .transpose()?;

    let mut usecols = Vec::with_capacity(columns.len());
    for column in &columns {
        usecols.push(match column {
            Column::Index(i) if *i < 0 => i.saturating_add_unsigned(first_values.len()),
            Column::Index(i) => *i,
            Column::Name(name) => match position(names.as_deref(), name)? {
                Some(i) => i,
                None => {
                    bail!(Value, "{} is not in list", crate::pytext::repr_str(&code_points(name)))
                }
            },
        });
    }
    let dtype_names = |dtype: &DType| -> Option<Vec<String>> {
        dtype.names().map(|names| names.map(str::to_owned).collect())
    };
    if !usecols.is_empty() {
        if let Some(all) = &dtype
            && all.len() > num_columns
        {
            let descr = all.descr()?;
            let fields: Vec<DescrField> =
                usecols.iter().map(|&i| get(&descr, i).cloned()).collect::<Result<_>>()?;
            let part = Descr::Fields(fields).to_dtype()?;
            names = dtype_names(&part);
            dtype = Some(part);
        } else if let Some(all) = &names
            && all.len() > num_columns
        {
            names =
                Some(usecols.iter().map(|&i| get(all, i).cloned()).collect::<Result<Vec<_>>>()?);
        }
    } else if let (Some(dtype), Some(_)) = (&dtype, &names) {
        names = dtype_names(dtype);
    }
    Ok(Layout { first_line, first_values, names, usecols, dtype, num_columns })
}

fn strip_name(name: &str) -> String {
    FieldText::Str(strip(&code_points(name))).to_text()
}

impl Layout {
    /// The position among the used columns that a key of a dictionary stands for. `None`: there is
    /// no column of this name.
    fn key(&self, column: &Column) -> Result<Option<isize>> {
        let i = match column {
            Column::Index(i) => *i,
            Column::Name(name) => match position(self.names.as_deref(), name)? {
                Some(i) => i,
                None => return Ok(None),
            },
        };
        let used = self.usecols.iter().position(|&column| column == i);
        Ok(Some(used.map_or(i, |i| i as isize)))
    }
}

/// The texts that stand for missing values in each column.
fn missing_values(given: &MissingValues, layout: &Layout) -> Result<Vec<Vec<Vec<u32>>>> {
    let mut missing = vec![vec![Vec::new()]; layout.num_columns];
    let codes = |texts: &[String]| texts.iter().map(|s| code_points(s)).collect::<Vec<_>>();
    let mut extend_all = |texts: Vec<Vec<u32>>| {
        missing.iter_mut().for_each(|column| column.extend_from_slice(&texts));
    };
    match given {
        MissingValues::None => {}
        MissingValues::Text(text) if text.is_empty() => {}
        MissingValues::Text(texts) => extend_all(codes(&split_names(texts))),
        MissingValues::Other(text) => extend_all(vec![code_points(text)]),
        MissingValues::List(texts) => {
            for (text, column) in codes(texts).into_iter().zip(&mut missing) {
                if !column.contains(&text) {
                    column.push(text);
                }
            }
        }
        MissingValues::Map(map) => {
            for (column, texts) in map {
                let key = match column {
                    None => None,
                    Some(column) => match layout.key(column)? {
                        Some(key) => Some(key),
                        None => continue,
                    },
                };
                let texts = codes(texts);
                match key {
                    None => missing.iter_mut().for_each(|m| m.extend_from_slice(&texts)),
                    Some(key) => match index(missing.len(), key) {
                        Some(i) => missing[i].extend(texts),
                        None => bail!(Index, "list index out of range"),
                    },
                }
            }
        }
    }
    Ok(missing)
}

/// The value for missing entries of each column.
fn filling_values(given: &FillingValues, layout: &Layout) -> Result<Vec<Value>> {
    let mut filling = vec![Value::None; layout.num_columns];
    match given {
        FillingValues::None => {}
        FillingValues::All(value) => filling.fill(value.clone().into()),
        FillingValues::List(values) => {
            for (slot, value) in filling.iter_mut().zip(values) {
                *slot = value.clone().into();
            }
        }
        FillingValues::Map(map) => {
            for (column, value) in map {
                let Some(key) = layout.key(column)? else { continue };
                match index(filling.len(), key) {
                    Some(i) => filling[i] = value.clone().into(),
                    None => bail!(Index, "list assignment index out of range"),
                }
            }
        }
    }
    Ok(filling)
}

fn converters(
    layout: &Layout,
    dtype_flat: &[DType],
    missing: &[Vec<Vec<u32>>],
    filling: &[Value],
) -> Result<Vec<StringConverter>> {
    let start = |i: usize| match &layout.dtype {
        None => ConverterStart::Detect,
        Some(_) if dtype_flat.len() > 1 => ConverterStart::DType(dtype_flat[i].clone()),
        Some(dtype) => ConverterStart::DType(dtype.clone()),
    };
    let count = match dtype_flat.len() {
        0 | 1 => layout.num_columns,
        n => n.min(layout.num_columns),
    };
    (0..count)
        .map(|i| {
            let locked = layout.dtype.is_some();
            StringConverter::from_parts(&start(i), filling[i].clone(), &missing[i], locked)
        })
        .collect()
}

/// Which columns the user has converters for.
struct Converted {
    any: bool,
    columns: HashSet<isize>,
}

/// Use the converters of the user.
fn update_converters(
    converters: &mut [StringConverter],
    layout: &Layout,
    missing: &[Vec<Vec<u32>>],
    filling: &[Value],
    opts: &GenfromtxtOpts,
) -> Result<Converted> {
    let mut columns = HashSet::new();
    for (column, converter) in &opts.converters {
        // Position in the file and among the columns in use.
        let (j, i) = match column {
            Column::Name(name) => match position(layout.names.as_deref(), name)? {
                Some(j) => (j, j),
                None => continue,
            },
            Column::Index(j) => {
                columns.insert(*j);
                if layout.usecols.is_empty() {
                    (*j, *j)
                } else {
                    match layout.usecols.iter().position(|column| column == j) {
                        Some(i) => (*j, i as isize),
                        None => continue,
                    }
                }
            }
        };
        let testing_value = if layout.first_line.is_empty() {
            None
        } else {
            Some(get(&layout.first_values, j)?.as_slice())
        };
        let converter = if converter.is_builtin(Builtin::Bytes) || !has_byte_converters(opts) {
            converter.clone()
        } else {
            converter.clone().with_bytes()
        };
        let Some(k) = index(converters.len(), i) else {
            bail!(Index, "list index out of range");
        };
        let (default, missing) = (get(filling, i)?.clone(), get(missing, i)?);
        converters[k].update_parts(converter, default, testing_value, Some(missing), true)?;
        columns.insert(i);
    }
    Ok(Converted { any: !opts.converters.is_empty(), columns })
}

/// The number of a line and of the columns that it has.
type InvalidLine = (isize, usize);

/// Read the lines. The masks are given by columns.
fn read_rows(
    lines: &mut LineReader,
    splitter: &LineSplitter,
    layout: &Layout,
    missing: &[Vec<Vec<u32>>],
    opts: &GenfromtxtOpts,
) -> Result<(Rows, Vec<Vec<bool>>, Vec<InvalidLine>)> {
    let mut rows = Rows::default();
    let mut masks = vec![Vec::new(); if opts.usemask { layout.num_columns } else { 0 }];
    let mut invalid = Vec::new();
    let mut line = layout.first_line.clone();
    let mut fields: Vec<Range<usize>> = Vec::new();
    let mut used: Vec<Range<usize>> = Vec::new();
    let mut number = opts.skip_header;
    loop {
        number = number.saturating_add(1);
        splitter.split_ranges(&line, &mut fields)?;
        let is_valid = if layout.usecols.is_empty() {
            fields.len() == layout.num_columns
        } else {
            used.clear();
            used.extend(
                layout
                    .usecols
                    .iter()
                    .map_while(|&i| index(fields.len(), i).map(|i| fields[i].clone())),
            );
            used.len() == layout.num_columns
        };
        if fields.is_empty() {
            // Such a line does not count.
        } else if !is_valid {
            invalid.push((number, fields.len()));
        } else {
            let fields = if layout.usecols.is_empty() { &fields } else { &used };
            for field in fields {
                rows.text.extend_from_slice(&line[field.clone()]);
                rows.ends.push(rows.text.len());
            }
            for ((mask, field), missing) in masks.iter_mut().zip(fields).zip(missing) {
                let text = strip(&line[field.clone()]);
                mask.push(missing.iter().any(|m| m == text));
            }
            rows.num_rows += 1;
            if opts.max_rows == Some(rows.num_rows as isize) {
                break;
            }
        }
        if !lines.next(&mut line)? {
            break;
        }
    }
    Ok((rows, masks, invalid))
}

/// Find the types of the columns.
fn upgrade(converters: &mut [StringConverter], rows: &Rows, skip_header: isize) -> Result<()> {
    for (i, converter) in converters.iter_mut().enumerate() {
        match converter.upgrade_all(|| rows.column(i)) {
            Err(e) if e.kind() == ErrorKind::ConverterLock => {}
            result => {
                result?;
                continue;
            }
        }
        for (j, value) in rows.column(i).enumerate() {
            match converter.upgrade_text(value) {
                Err(e)
                    if is_value_error(&e)
                        || matches!(e.kind(), ErrorKind::Converter | ErrorKind::ConverterLock) =>
                {
                    let line = skip_header.saturating_add_unsigned(j + 1);
                    let value = FieldText::Str(value).to_text();
                    bail!(
                        Converter,
                        "Converter #{i} is locked and cannot be upgraded: (occurred line #{line} \
                         for value '{value}')"
                    );
                }
                result => drop(result?),
            }
        }
    }
    Ok(())
}

/// Raise or warn about lines with a wrong number of columns. Returns how many of the valid rows at
/// the end are to be skipped: lines that are not valid count for `skip_footer`, too.
fn report_invalid(
    mut invalid: Vec<InvalidLine>,
    num_rows: usize,
    num_columns: usize,
    opts: &GenfromtxtOpts,
) -> Result<isize> {
    let mut skip_footer = opts.skip_footer;
    if invalid.is_empty() {
        return Ok(skip_footer);
    }
    if skip_footer > 0 {
        let end = ((num_rows + invalid.len()) as isize)
            .saturating_sub(skip_footer)
            .saturating_add(opts.skip_header);
        let skipped = invalid.iter().filter(|(line, _)| *line > end).count();
        invalid.truncate(invalid.len() - skipped);
        skip_footer -= skipped as isize;
    }
    if invalid.is_empty() {
        return Ok(skip_footer);
    }
    let mut message = "Some errors were detected !".to_owned();
    for (line, columns) in invalid {
        message += &format!("\n    Line #{line} (got {columns} columns instead of {num_columns})");
    }
    if opts.invalid_raise {
        bail!(Value, "{message}");
    }
    warnings::warn(Category::Conversion, &message)?;
    Ok(skip_footer)
}

/// The dtype of the masks of an array of this dtype (`numpy.ma.make_mask_descr`).
fn mask_dtype(dtype: &DType) -> Result<DType> {
    if let Some(fields) = dtype.fields() {
        let fields: Vec<FieldSpec> = fields
            .iter()
            .map(|f| {
                let spec = FieldSpec::new(f.name.clone(), mask_dtype(&f.dtype)?);
                Ok(FieldSpec { title: f.title.clone(), ..spec })
            })
            .collect::<Result<_>>()?;
        return DType::from_list(&fields, false);
    }
    match dtype.subarray_parts() {
        Some((base, shape)) => {
            let spec = FieldSpec::new("", mask_dtype(base)?).shaped(shape);
            // A dtype with a shape is easiest to get from a field.
            let fields = DType::from_list(&[spec], false)?;
            Ok(fields.fields().map_or(DType::BOOL, |f| f[0].dtype.clone()))
        }
        None => Ok(DType::BOOL),
    }
}

/// Fields without names, all others being named by position.
fn unnamed_fields(dtypes: &[DType]) -> Result<DType> {
    let fields: Vec<_> = dtypes.iter().map(|d| FieldSpec::new("", d.clone())).collect();
    DType::from_list(&fields, false)
}

fn named_fields<'a>(fields: impl Iterator<Item = (&'a str, DType)>) -> Result<DType> {
    let fields: Vec<_> = fields.map(|(name, dtype)| FieldSpec::new(name, dtype)).collect();
    DType::from_list(&fields, false)
}

/// Converted values and masks, by columns, on their way into arrays.
struct Table<'a> {
    converters: &'a [StringConverter],
    data: Vec<Vec<Value>>,
    masks: Vec<Vec<Value>>,
    num_rows: usize,
    opts: &'a GenfromtxtOpts,
}

impl Table<'_> {
    fn array(&self, dtype: &DType) -> Result<NdArray> {
        array_of_rows(&self.data, self.num_rows, dtype)
    }

    /// The array of masks, if there is to be one.
    fn mask(&self, dtype: impl FnOnce() -> Result<DType>) -> Result<Option<NdArray>> {
        if !self.opts.usemask {
            return Ok(None);
        }
        array_of_rows(&self.masks, self.num_rows, &dtype()?).map(Some)
    }

    /// `(class, max(len(row[i]) for row in data))`
    fn sized(&self, class: &ScalarClass, i: usize) -> Result<DType> {
        let mut width = None;
        for value in &self.data[i] {
            width = width.max(Some(value.len()?));
        }
        let Some(width) = width else { bail!(Value, "max() iterable argument is empty") };
        match class {
            ScalarClass::Of(dtype) if dtype.num() == TypeNum::String => Ok(DType::bytes(width)),
            ScalarClass::Of(dtype) if dtype.num() == TypeNum::Unicode => Ok(DType::str_(width)),
            class => class_dtype(class),
        }
    }

    /// The array of a dtype that follows from the types of the columns.
    fn detected(mut self, names: Option<&[String]>) -> Result<(NdArray, Option<NdArray>)> {
        let mut classes: Vec<ScalarClass> =
            self.converters.iter().map(|c| c.class.clone()).collect();
        let is_text =
            |c: &ScalarClass| matches!(c, ScalarClass::Of(d) if d.num() == TypeNum::Unicode);
        let texts: Vec<usize> = (0..classes.len()).filter(|&i| is_text(&classes[i])).collect();
        if has_byte_converters(self.opts) && !texts.is_empty() {
            warnings::warn(
                Category::VisibleDeprecation,
                "Reading unicode strings without specifying the encoding argument is deprecated. \
                 Set the encoding, use None for the system default.",
            )?;
            if let Some(columns) = self.encoded(&texts)? {
                for (&i, column) in texts.iter().zip(columns) {
                    self.data[i] = column;
                    classes[i] = DType::bytes(0).into();
                }
            }
        }
        let mut sized = Vec::with_capacity(classes.len());
        for (i, class) in classes.iter().enumerate() {
            sized.push(match issubdtype(class.clone(), AbstractType::Character) {
                true => Ok(self.sized(class, i)?),
                // An error only if this dtype is used.
                false => class_dtype(class),
            });
        }
        let sized = |i: usize| sized[i].as_ref().map_err(|e| crate::err!(Type, "{}", e.message()));

        let given = match names {
            Some(names) => names.to_vec(),
            None => {
                let mut checked = self
                    .converters
                    .iter()
                    .zip(&classes)
                    .filter(|(converter, _)| converter.checked)
                    .map(|(_, class)| class);
                if let Some(first) = checked.next()
                    && checked.all(|class| is_same_class(class, first))
                {
                    let data = self.array(&class_dtype(first)?)?;
                    return Ok((data, self.mask(|| Ok(DType::BOOL))?));
                }
                let name = |i| default_name(&self.opts.defaultfmt, i);
                (0..classes.len()).map(name).collect::<Result<_>>()?
            }
        };
        let names = given.iter().map(String::as_str);
        let fields: Vec<_> = names
            .clone()
            .zip(0..classes.len())
            .map(|(name, i)| Ok((name, sized(i)?.clone())))
            .collect::<Result<_>>()?;
        let data = self.array(&named_fields(fields.into_iter())?)?;
        let count = classes.len();
        let mask = self.mask(|| named_fields(names.take(count).map(|name| (name, DType::BOOL))))?;
        Ok((data, mask))
    }

    /// Columns of `str` as Latin-1 encoded `bytes`. `None` if there are other characters.
    fn encoded(&self, columns: &[usize]) -> Result<Option<Vec<Vec<Value>>>> {
        let mut out = Vec::with_capacity(columns.len());
        for &i in columns {
            let mut column = Vec::with_capacity(self.num_rows);
            for value in &self.data[i] {
                let Value::Str(text) = value else {
                    let name = value.type_name();
                    bail!(Attribute, "'{name}' object has no attribute 'encode'");
                };
                match text.iter().map(|&c| u8::try_from(c)).collect() {
                    Ok(bytes) => column.push(Value::Bytes(bytes)),
                    Err(_) => return Ok(None),
                }
            }
            out.push(column);
        }
        Ok(Some(out))
    }

    /// The array of the dtype that was given.
    fn with_dtype(
        &self,
        dtype: &DType,
        dtype_flat: &[DType],
        names: Option<&[String]>,
        converted: &Converted,
    ) -> Result<(NdArray, Option<NdArray>)> {
        let renamed = match names {
            Some(names) if !names.is_empty() && dtype.fields().is_some() => {
                dtype.with_names(names)?
            }
            _ => dtype.clone(),
        };
        let mut dtype = renamed;
        if dtype_flat.len() > 1 {
            let data = if !dtype_flat.iter().any(|d| d.num() == TypeNum::Object) {
                self.array(&unnamed_fields(dtype_flat)?)?.view_dtype(&dtype)?
            } else if has_nested_fields(&dtype) {
                bail!(NotImplemented, "Nested fields involving objects are not supported...");
            } else {
                self.array(&dtype)?
            };
            let masks = self.mask(|| unnamed_fields(&vec![DType::BOOL; dtype_flat.len()]))?;
            let mask = masks.map(|mask| mask.view_dtype(mask_dtype(&dtype)?)).transpose()?;
            return Ok((data, mask));
        }
        if converted.any && !self.converters.is_empty() {
            let mut is_homogeneous = true;
            let mut fields = Vec::with_capacity(self.converters.len());
            let mut last = None;
            for (i, converter) in self.converters.iter().enumerate() {
                let class = &converter.class;
                if converted.columns.contains(&(i as isize)) {
                    is_homogeneous &= is_same_class(class, &type_class(&dtype));
                    let own = if issubdtype(class.clone(), AbstractType::Character) {
                        self.sized(class, i)?
                    } else {
                        class_dtype(class)?
                    };
                    fields.push(own.clone());
                    last = Some(own);
                } else {
                    fields.push(dtype.clone());
                    last = Some(class_dtype(class)?);
                }
            }
            if !is_homogeneous {
                dtype = match last {
                    Some(last) if fields.len() == 1 => last,
                    _ => unnamed_fields(&fields)?,
                };
            }
        }
        let data = self.array(&dtype)?;
        let mask = self.mask(|| match dtype.names() {
            Some(names) => named_fields(names.map(|name| (name, DType::BOOL))),
            None => Ok(DType::BOOL),
        })?;
        Ok((data, mask))
    }
}

/// `dtype.type`
fn type_class(dtype: &DType) -> ScalarClass {
    super::iotools::type_dtype(dtype).into()
}

fn is_same_class(a: &ScalarClass, b: &ScalarClass) -> bool {
    match (a, b) {
        (ScalarClass::Abstract(a), ScalarClass::Abstract(b)) => a == b,
        // Times have a unit.
        (ScalarClass::Of(a), ScalarClass::Of(b)) => a == b,
        _ => false,
    }
}

/// Mask all elements that equal the value of a text for missing ones.
fn mask_missing(data: &NdArray, mask: &NdArray, converters: &mut [StringConverter]) -> Result<()> {
    let names: Vec<String> =
        data.dtype().names().into_iter().flatten().map(str::to_owned).collect();
    for (name, converter) in names.iter().zip(converters) {
        let texts: Vec<Vec<u32>> =
            converter.missing_texts().iter().filter(|text| !text.is_empty()).cloned().collect();
        let values =
            texts.iter().map(|text| converter.strict(text)).collect::<Result<Vec<Value>>>()?;
        let dtype = data.field_view(name)?.dtype().clone();
        let has_no_none = dtype.num() != TypeNum::Object && dtype.num() != TypeNum::Void;
        for value in values {
            let operand = match value {
                Value::None if has_no_none => continue,
                Value::Int(v) => Operand::Weak(WeakScalar::Int(v)),
                Value::Float(v) => Operand::Weak(WeakScalar::Float(v)),
                Value::Complex(v) => Operand::Weak(WeakScalar::Complex(v)),
                other => Operand::Array(crate::create::array(Nested::from(other))?),
            };
            let field = mask.field_view(name)?;
            let equal = data.field_view(name)?.rich_compare(&operand, CmpOp::Eq)?;
            let opts = UFuncOpts { out: smallvec![Some(field.clone())], ..Default::default() };
            ufuncs::BITWISE_OR.call_with(&[field.into(), equal.into()], &opts)?;
        }
    }
    Ok(())
}

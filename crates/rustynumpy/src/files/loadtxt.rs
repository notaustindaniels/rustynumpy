//! `np.loadtxt`

use super::encoding::{Chunks, Encoding};
use crate::args::options::options;
use crate::args::{Input, Integer, Strings};
use crate::error::Result;
use crate::warnings::{WarningKind, warn};
use crate::{Array, ArrayView, DType, Kind, Source, Value, calls, float64};
use rustynumpy_core::format::pyrepr::repr_str;
use rustynumpy_core::text::textread::{
    self, ChunkStream, Converters, ElementKind, FieldType, Layout, LineStream, ParserConfig,
    ReadError, RowOptions, RowType, Stream, VecStorage, converter_column, field_types, read_rows,
};
use rustynumpy_core::{self as engine, DType as EngineDType, Error, TypeNum};
use std::fmt;
use std::sync::Arc;

options! {
    /// Options of [`np::loadtxt`](crate::loadtxt). The dtype can also be given directly.
    LoadTxt from dtype {
        /// `dtype=`: what the numbers are, by default `np::float64`. With a dtype that has
        /// fields, each row becomes one element.
        dtype: dtype;
        /// `comments=`: what starts a comment, which lasts until the end of the line. `()` if
        /// there are none.
        comments: into(Strings) = Strings::from("#");
        /// `delimiter=`: the character between the columns. By default any number of spaces and
        /// tabs.
        delimiter: some_into(String);
        /// `skiprows=`: how many lines to skip at the start, including comments.
        skiprows: integer = 0;
        /// `usecols=`: the columns to read, one or several. The first one is 0, and -1 is the
        /// last one.
        usecols: axes;
        /// `ndmin=`: the smallest number of dimensions of the result, from 0 to 2. Without it, a
        /// single row or column gives an array with one dimension.
        ndmin: integer = 0;
        /// `encoding=`: `"utf-8"`, which is the default, or `"latin1"`.
        encoding: some_into(String);
        /// `max_rows=`: how many rows to read at most, without lines that are empty.
        max_rows: some_integer;
        /// `quotechar=`: a character that encloses text in which delimiters and comments mean
        /// nothing. Twice this character stands for the character itself.
        quotechar: some(char);
        /// The functions that convert columns.
        column_converters: hidden(Vec<(isize, Converter)>);
        /// The function that converts all columns.
        converter_of_all: hidden(Option<Converter>);
    }
}

impl LoadTxt {
    /// `converters={column: f}`: converts the text of a column with a function, which returns a
    /// number, a string, or a `Result` with one of these. Can be used for several columns.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let percent = |text: &str| text.trim_end_matches('%').parse::<f64>().map(|x| x / 100.0);
    /// let options = np::LoadTxt::new().converter(1, percent);
    /// assert_eq!(np::loadtxt(b"1 50%\n2 25%", options)?, [[1.0, 0.5], [2.0, 0.25]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    pub fn converter<V: Converted>(
        mut self,
        column: impl Integer,
        f: impl Fn(&str) -> V + Send + Sync + 'static,
    ) -> LoadTxt {
        self.column_converters
            .push((column.to_isize(), Converter::new(f)));
        self
    }

    /// `converters=f`: converts the text of all columns with the same function, which is like
    /// that of [`converter`](Self::converter).
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let hex = |text: &str| i64::from_str_radix(text.trim_start_matches("0x"), 16);
    /// let options = np::LoadTxt::new().converters(hex).dtype("i8");
    /// assert_eq!(np::loadtxt(b"0xDE 0xAD\n0xC0 0xDE", options)?, [[222, 173], [192, 222]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    pub fn converters<V: Converted>(
        self,
        f: impl Fn(&str) -> V + Send + Sync + 'static,
    ) -> LoadTxt {
        LoadTxt {
            converter_of_all: Some(Converter::new(f)),
            ..self
        }
    }
}

/// What a converter returns, for [`np::loadtxt`](crate::loadtxt) and
/// [`np::genfromtxt`](crate::genfromtxt): a number or a string, or a `Result` with one of these.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "a converter cannot return `{Self}`",
    label = "expected a function that returns a number or a string, or a `Result` of these"
)]
pub trait Converted {
    #[doc(hidden)]
    fn into_array(self) -> engine::Result<Array>;

    #[doc(hidden)]
    fn store(self, place: &mut Array) -> engine::Result<()>;
}

impl<V: Value> Converted for V {
    fn into_array(self) -> engine::Result<Array> {
        Ok(self.value().into_view().into_owned())
    }

    fn store(self, place: &mut Array) -> engine::Result<()> {
        calls::assign(&mut *place.elements_mut()?, &self.value())
    }
}

impl<V: Value, E: fmt::Display> Converted for std::result::Result<V, E> {
    fn into_array(self) -> engine::Result<Array> {
        match self {
            Ok(value) => value.into_array(),
            Err(error) => Err(Error::value(error.to_string())),
        }
    }

    fn store(self, place: &mut Array) -> engine::Result<()> {
        match self {
            Ok(value) => value.store(place),
            Err(error) => Err(Error::value(error.to_string())),
        }
    }
}

/// A function that converts text.
#[derive(Clone)]
pub(crate) struct Converter {
    /// Stores the result in an array without dimensions.
    store: Arc<dyn Fn(&str, &mut Array) -> engine::Result<()> + Send + Sync>,
    /// Returns an array without dimensions.
    convert: Arc<dyn Fn(&str) -> engine::Result<Array> + Send + Sync>,
}

impl Converter {
    pub fn new<V: Converted>(f: impl Fn(&str) -> V + Send + Sync + 'static) -> Converter {
        let f = Arc::new(f);
        let f2 = f.clone();
        Converter {
            store: Arc::new(move |text, place| f(text).store(place)),
            convert: Arc::new(move |text| f2(text).into_array()),
        }
    }

    pub fn store(&self, text: &str, place: &mut Array) -> engine::Result<()> {
        (self.store)(text, place)
    }

    pub fn convert(&self, text: &str) -> engine::Result<Array> {
        (self.convert)(text)
    }
}

impl fmt::Debug for Converter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Converter(..)")
    }
}

/// `np.loadtxt(fname, dtype, comments, delimiter, ...)`: reads a table of numbers from text.
///
/// ```
/// # use rustynumpy as np;
/// use np::LoadTxt;
/// let text = "# x y\n1 2.5\n3 4\n";
/// assert_eq!(np::loadtxt(text.as_bytes(), ())?, [[1.0, 2.5], [3.0, 4.0]]);
///
/// let csv = "date,temperature,rain\n2024-01-01,3.5,0\n2024-01-02,-1,12.5\n";
/// let options = LoadTxt::new().delimiter(",").skiprows(1);
/// let weather = np::loadtxt(csv.as_bytes(), options.clone().usecols([1, 2]))?;
/// assert_eq!(weather, [[3.5, 0.0], [-1.0, 12.5]]);
///
/// // Columns of different kinds become the fields of a structured array.
/// let columns = [("date", "M8[D]"), ("temperature", "f4"), ("rain", "f4")];
/// let weather = np::loadtxt(csv.as_bytes(), options.dtype(columns))?;
/// assert_eq!(weather.field("rain")?, [0.0, 12.5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The first argument is the path of a file, or another [`Source`]. Text is UTF-8 if there is no
/// `encoding`. If a `max_rows` ends the reading, a reader may still have been read further.
///
/// Instead of `unpack=True`, take the columns out of the result:
///
/// ```
/// # use rustynumpy as np;
/// let [x, y] = np::loadtxt(b"1 2\n3 4\n5 6", ())?.t().unpack::<np::ArrayView, 2>()?;
/// assert_eq!(x, [1.0, 3.0, 5.0]);
/// # assert_eq!(y, [2.0, 4.0, 6.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// If there is no data, this is an empty array, and a warning.
///
/// # Errors
/// If the rows have different numbers of columns, or something cannot be converted. Use
/// [`np::genfromtxt`](crate::genfromtxt) if values are missing.
#[track_caller]
pub fn loadtxt(fname: impl Source, options: impl Into<LoadTxt>) -> Result<Array> {
    let options = options.into();
    Ok(fname.read_with(|input| read(input, &options))?)
}

/// `_read`
fn read(input: Input<'_>, options: &LoadTxt) -> engine::Result<Array> {
    let dtype = options.dtype.get()?.cloned().unwrap_or(float64);
    check_ndmin(options.ndmin)?;
    let delimiter = options.delimiter.as_deref();
    let quote = options.quotechar;
    let comments = options.comments.as_slice();
    if comments.iter().any(String::is_empty) {
        return Err(Error::value(
            "comments cannot be an empty string. Use comments=None to disable comments.",
        ));
    }
    if comments.len() > 1
        && delimiter.is_some_and(|delimiter| comments.iter().any(|c| c == delimiter))
    {
        let list: Vec<String> = comments.iter().map(|text| repr_str(text)).collect();
        return Err(Error::type_(format!(
            "Comment characters '({})' cannot include the delimiter '{}'",
            list.join(", "),
            delimiter.unwrap_or_default()
        )));
    }
    let single_comment = match comments {
        [comment] => only_char(comment),
        _ => None,
    };
    let is_complex_comment = single_comment.is_none() && !comments.is_empty();
    if is_complex_comment && quote.is_some() {
        return Err(Error::value(
            "when multiple comments or a multi-character comment is given, quotes are not \
             supported.  In this case quotechar must be set to None.",
        ));
    }
    if options.skiprows < 0 || options.max_rows.is_some_and(|rows| rows < 0) {
        return Err(Error::value("argument must be nonnegative"));
    }
    let encoding = Encoding::new(options.encoding.as_deref())?;
    let config = ParserConfig {
        delimiter: match delimiter {
            None => None,
            Some(text) => Some(only_char(text).ok_or_else(|| {
                engine::Error::from(textread::control_character_error(&repr_str(text)))
            })?),
        },
        comment: single_comment,
        quote: quote.map(u32::from),
        imaginary_unit: Some('j'.into()),
    };
    config.check()?;

    let name = input.name.clone();
    let mut chunks = Chunks::new(input, encoding);
    let array = if is_complex_comment {
        let text = chunks.collect::<engine::Result<String>>()?;
        let lines = text.lines().map(|line| {
            let mut line = line;
            for comment in comments {
                line = line.split(&comment[..]).next().unwrap_or_default();
            }
            Ok(line)
        });
        read_table(&mut LineStream::new(lines), &config, &dtype, options)?
    } else {
        read_table(&mut ChunkStream::new(&mut chunks), &config, &dtype, options)?
    };
    let array = with_ndmin(&array, options.ndmin)?.into_owned();
    if array.shape().first() == Some(&0) {
        warn(
            WarningKind::User,
            format!("loadtxt: input contained no data: \"{name}\""),
        );
    }
    Ok(array)
}

fn only_char(text: &str) -> Option<u32> {
    let mut chars = text.chars();
    match (chars.next(), chars.next()) {
        (Some(char), None) => Some(char.into()),
        _ => None,
    }
}

pub(super) fn check_ndmin(ndmin: isize) -> engine::Result<()> {
    match ndmin {
        0..=2 => Ok(()),
        _ => Err(Error::value(format!(
            "Illegal value of ndmin keyword: {ndmin}"
        ))),
    }
}

/// `_ensure_ndmin_ndarray`
pub(super) fn with_ndmin<'a>(array: &ArrayView<'a>, ndmin: isize) -> engine::Result<ArrayView<'a>> {
    let ndmin = ndmin as usize;
    let mut array = array.clone();
    if array.ndim() > ndmin {
        array = array.squeeze(())?;
    }
    if array.ndim() < ndmin {
        array = match ndmin {
            1 => crate::atleast_1d(&array),
            _ => crate::atleast_2d(&array).t(),
        };
    }
    Ok(array)
}

/// Reads the rows of a table, whose shape is not changed yet.
fn read_table(
    stream: &mut impl Stream<Error>,
    config: &ParserConfig,
    dtype: &DType,
    options: &LoadTxt,
) -> engine::Result<Array> {
    // The size or unit of these depends on the data.
    let is_open = match dtype.kind() {
        Kind::Str | Kind::Bytes => dtype.itemsize() == 0,
        Kind::Datetime | Kind::Timedelta => {
            matches!(dtype.datetime_data(), Some(("generic", _)))
        }
        Kind::String => true,
        _ => false,
    };
    let row_options = RowOptions {
        usecols: options.usecols.list(),
        skiplines: options.skiprows as usize,
        max_rows: options.max_rows.map(|rows| rows as usize),
    };
    let functions = Functions {
        columns: &options.column_converters,
        all: options.converter_of_all.as_ref(),
        used: Vec::new(),
    };
    let mut storage = VecStorage::default();
    if is_open {
        let mut converters = TextConverters {
            functions,
            place: Array::zeroed(&[], &DType::string())?,
            texts: Vec::new(),
        };
        let row_type = RowType::homogeneous(FieldType::new(ElementKind::Other(1)));
        let shape = read_rows(
            stream,
            config,
            &row_type,
            &row_options,
            &mut storage,
            &mut converters,
        )
        .map_err(read_error)?;
        let shape = [shape.rows as isize, shape.columns as isize];
        let texts = match dtype.kind() {
            Kind::Bytes => super::bytes_of(&converters.texts)?,
            _ => Array::of_strings(&converters.texts),
        };
        return texts.reshaped(&shape)?.cast_to(dtype.engine());
    }

    let (row_type, dtypes) = field_types(dtype.engine().clone(), dtype.itemsize(), layout_of)?;
    let places = dtypes
        .into_iter()
        .map(|dtype| Array::zeroed(&[], &DType::new(dtype)?))
        .collect::<engine::Result<_>>()?;
    let mut converters = ElementConverters { functions, places };
    let shape = read_rows(
        stream,
        config,
        &row_type,
        &row_options,
        &mut storage,
        &mut converters,
    )
    .map_err(read_error)?;
    let shape = [shape.rows as isize, shape.columns as isize];
    let shape = if row_type.homogeneous {
        &shape
    } else {
        &shape[..1]
    };
    let mut array = Array::zeroed(shape, dtype)?;
    let mut elements = array.elements_mut()?;
    calls::as_bytes_mut(&mut elements)
        .expect("a new array without strings")
        .copy_from_slice(&storage.into_bytes());
    drop(elements);
    Ok(array)
}

fn read_error(error: ReadError<Error>) -> Error {
    match error {
        ReadError::Error(error) => error.into(),
        ReadError::External(error) => error,
        ReadError::Converter { error, cause } => Error::from(error).caused_by(cause),
    }
}

/// What the parser needs to know about a dtype.
fn layout_of(dtype: &EngineDType) -> Layout<EngineDType> {
    if let Some((base, shape)) = dtype.subarray_info() {
        return Layout::Subarray {
            base: base.clone(),
            base_size: base.itemsize(),
            count: shape.iter().product::<isize>() as usize,
        };
    }
    if let Some(fields) = dtype.fields() {
        let fields = fields
            .iter()
            .map(|field| (field.dtype.clone(), field.offset));
        return Layout::Fields(fields.collect());
    }
    let size = dtype.itemsize();
    let num = dtype.num();
    let kind = match num {
        TypeNum::Bool => ElementKind::Bool,
        TypeNum::Float => ElementKind::Float32,
        TypeNum::Double | TypeNum::LongDouble => ElementKind::Float64,
        TypeNum::CFloat => ElementKind::Complex64,
        TypeNum::CDouble | TypeNum::CLongDouble => ElementKind::Complex128,
        TypeNum::String => ElementKind::Bytes(size),
        TypeNum::Unicode => ElementKind::Unicode(size / 4),
        _ => match (num.is_signed(), num.is_unsigned(), size) {
            (true, _, 1) => ElementKind::Int8,
            (true, _, 2) => ElementKind::Int16,
            (true, _, 4) => ElementKind::Int32,
            (true, _, 8) => ElementKind::Int64,
            (_, true, 1) => ElementKind::UInt8,
            (_, true, 2) => ElementKind::UInt16,
            (_, true, 4) => ElementKind::UInt32,
            (_, true, 8) => ElementKind::UInt64,
            _ => ElementKind::Other(size),
        },
    };
    Layout::Element {
        kind,
        swapped: dtype.is_swapped(),
    }
}

/// The converters that the caller has given.
struct Functions<'a> {
    columns: &'a [(isize, Converter)],
    all: Option<&'a Converter>,
    /// The function for each column of the result.
    used: Vec<Option<&'a Converter>>,
}

impl<'a> Functions<'a> {
    /// `create_conv_funcs`
    fn prepare(
        &mut self,
        columns: usize,
        usecols: Option<&[isize]>,
    ) -> textread::Result<(), Error> {
        self.used = vec![self.all; columns];
        for (key, function) in self.columns {
            if let Some(column) = converter_column(*key, columns, usecols)? {
                self.used[column] = Some(function);
            }
        }
        Ok(())
    }

    fn get(&self, column: usize) -> Option<&'a Converter> {
        self.used.get(column).copied().flatten()
    }
}

fn string_of(text: &[u32]) -> String {
    text.iter()
        .map(|&code| char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER))
        .collect()
}

/// Converts what the parser cannot, by the rules for assignments.
struct ElementConverters<'a> {
    functions: Functions<'a>,
    /// An array without dimensions for each field.
    places: Vec<Array>,
}

impl Converters<Error> for ElementConverters<'_> {
    fn prepare(
        &mut self,
        columns: usize,
        usecols: Option<&[isize]>,
    ) -> textread::Result<(), Error> {
        self.functions.prepare(columns, usecols)
    }

    fn has_converter(&self, column: usize) -> bool {
        self.functions.get(column).is_some()
    }

    fn convert(
        &mut self,
        field: usize,
        column: usize,
        text: &[u32],
        item: &mut [u8],
    ) -> engine::Result<()> {
        let place = &mut self.places[field];
        let text = string_of(text);
        match self.functions.get(column) {
            Some(function) => function.store(&text, place)?,
            None => text.store(place)?,
        }
        item.copy_from_slice(calls::as_bytes(place).expect("one element"));
        Ok(())
    }

    fn dtype_name(&mut self, field: usize, _: &FieldType) -> String {
        self.places[field].dtype().to_string()
    }
}

/// Collects the text of all elements.
struct TextConverters<'a> {
    functions: Functions<'a>,
    /// Has the result of a converter.
    place: Array,
    texts: Vec<String>,
}

impl Converters<Error> for TextConverters<'_> {
    fn prepare(
        &mut self,
        columns: usize,
        usecols: Option<&[isize]>,
    ) -> textread::Result<(), Error> {
        self.functions.prepare(columns, usecols)
    }

    fn convert(
        &mut self,
        _: usize,
        column: usize,
        text: &[u32],
        _: &mut [u8],
    ) -> engine::Result<()> {
        let mut text = string_of(text);
        if let Some(function) = self.functions.get(column) {
            function.store(&text, &mut self.place)?;
            text = self.place.only_item()?;
        }
        self.texts.push(text);
        Ok(())
    }

    fn dtype_name(&mut self, _: usize, _: &FieldType) -> String {
        "object".to_owned()
    }
}

//! Reads rows of text into arrays: `np._core._multiarray_umath._load_from_filelike` (`rows.c`,
//! `readtext.c`).

use std::sync::Arc;

use super::convert::{FieldType, convert, field_types, field_value};
use super::converter::Converter;
use super::growth::grow;
use super::source::TextSource;
use super::tokenize::{Input, ParserConfig, Tokenizer, is_space};
use crate::array::NdArray;
use crate::create::Nested;
use crate::dtype::{DType, TypeNum};
use crate::error::Result;
use crate::{bail, err, pytext};

/// The least amount of memory by which an array grows.
const MIN_BLOCK_SIZE: usize = 1 << 13;

/// The converters of the columns once their number is known.
type FindConverters =
    dyn Fn(usize, Option<&[isize]>) -> Result<Vec<Option<Converter>>> + Send + Sync;

/// The `converters` of [`loadtxt`](super::loadtxt).
#[derive(Clone, Default)]
#[non_exhaustive]
pub enum Converters {
    #[default]
    None,
    /// One for all columns.
    All(Converter),
    /// By column. With `usecols` the numbers must be the same as there, negative ones too, and
    /// others are ignored; without, negative ones count from the end.
    Columns(Vec<(isize, Converter)>),
    /// A function that is called for the first row that has data, with the number of columns of
    /// the result and `usecols`. It returns a converter or `None` for each of them.
    #[doc(hidden)]
    Deferred(Arc<FindConverters>),
}

impl std::fmt::Debug for Converters {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Converters::None => f.write_str("None"),
            Converters::All(c) => f.debug_tuple("All").field(c).finish(),
            Converters::Columns(c) => f.debug_tuple("Columns").field(c).finish(),
            Converters::Deferred(_) => f.write_str("Deferred(..)"),
        }
    }
}

impl From<Converter> for Converters {
    fn from(c: Converter) -> Converters {
        Converters::All(c)
    }
}
impl From<Vec<(isize, Converter)>> for Converters {
    fn from(c: Vec<(isize, Converter)>) -> Converters {
        Converters::Columns(c)
    }
}
impl<const N: usize> From<[(isize, Converter); N]> for Converters {
    fn from(c: [(isize, Converter); N]) -> Converters {
        Converters::Columns(c.into())
    }
}

impl Converters {
    /// `create_conv_funcs`; no converters at all are an empty list.
    fn resolve(
        &self,
        num_fields: usize,
        usecols: Option<&[isize]>,
    ) -> Result<Vec<Option<Converter>>> {
        let columns = match self {
            Converters::None => return Ok(Vec::new()),
            Converters::All(converter) => return Ok(vec![Some(converter.clone()); num_fields]),
            Converters::Deferred(find) => return find(num_fields, usecols),
            Converters::Columns(columns) => columns,
        };
        let mut out = vec![None; num_fields];
        for (column, converter) in columns {
            let index = match usecols {
                Some(usecols) => match usecols.iter().position(|c| c == column) {
                    Some(i) => i,
                    None => continue,
                },
                None => column_index(*column, num_fields).ok_or_else(|| {
                    err!(
                        Value,
                        "converter specified for column {column}, which is invalid for the \
                         number of fields {num_fields}."
                    )
                })?,
            };
            out[index] = Some(converter.clone());
        }
        Ok(out)
    }
}

fn column_index(column: isize, num_fields: usize) -> Option<usize> {
    let column = if column < 0 { column.checked_add_unsigned(num_fields)? } else { column };
    usize::try_from(column).ok().filter(|&c| c < num_fields)
}

/// The arguments of [`load_from_filelike`]. The defaults are those of NumPy.
#[derive(Clone, Debug)]
pub struct ReadOpts {
    /// `None` splits at white space.
    pub delimiter: Option<char>,
    pub comment: Option<char>,
    pub quote: Option<char>,
    pub imaginary_unit: Option<char>,
    pub usecols: Option<Vec<isize>>,
    pub skiplines: isize,
    /// Negative: all of them.
    pub max_rows: isize,
    pub converters: Converters,
    pub dtype: DType,
    /// The encoding of bytes. By default UTF-8, as in `PyUnicode_FromEncodedObject`.
    pub encoding: Option<String>,
    /// Read large pieces of a file instead of lines.
    pub filelike: bool,
    /// Give `bytes` to converters.
    pub byte_converters: bool,
    /// Store `bytes` rather than `str` in object arrays.
    pub c_byte_converters: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for ReadOpts {
    fn default() -> ReadOpts {
        ReadOpts {
            delimiter: Some(','),
            comment: Some('#'),
            quote: Some('"'),
            imaginary_unit: Some('j'),
            usecols: None,
            skiplines: 0,
            max_rows: -1,
            converters: Converters::None,
            dtype: DType::F64,
            encoding: None,
            filelike: true,
            byte_converters: false,
            c_byte_converters: false,
            __more: (),
        }
    }
}

/// `parse_control_character`: the only character of the text.
pub fn control_character(text: &str) -> Result<char> {
    let mut chars = text.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => Ok(c),
        _ => bail!(
            Type,
            "Text reading control character must be a single unicode character or None; but got: \
             {}",
            short_repr(&text.chars().map(u32::from).collect::<Vec<_>>())
        ),
    }
}

/// `%.100R`
fn short_repr(text: &[u32]) -> String {
    pytext::repr_str(text).chars().take(100).collect()
}

/// `error_if_matching_control_characters`
fn check_control_characters(opts: &ReadOpts) -> Result<()> {
    let ReadOpts { delimiter, comment, quote, .. } = *opts;
    let incompatible = |a: &str, b: &str| {
        err!(Type, "The values for control characters '{a}' and '{b}' are incompatible")
    };
    let no_newline = |name: &str, c: Option<char>| match c {
        Some('\r' | '\n') => {
            Err(err!(Type, "control character '{name}' cannot be a newline (`\\r` or `\\n`)."))
        }
        _ => Ok(()),
    };
    if comment.is_some() {
        no_newline("comment", comment)?;
        if comment == quote {
            return Err(incompatible("comment", "quotechar"));
        }
        if comment == delimiter {
            return Err(incompatible("comment", "delimiter"));
        }
    }
    if quote.is_some() {
        no_newline("quotechar", quote)?;
        if quote == delimiter {
            return Err(incompatible("quotechar", "delimiter"));
        }
    }
    no_newline("delimiter", delimiter)?;
    if delimiter.is_none() {
        let is_blank = |c: Option<char>| c.is_some_and(|c| is_space(c.into()));
        if is_blank(comment) {
            return Err(incompatible("delimiter", "comment"));
        }
        if is_blank(quote) {
            return Err(incompatible("delimiter", "quotechar"));
        }
    }
    Ok(())
}

/// The function of NumPy's C extension behind [`loadtxt`](super::loadtxt): read rows into an
/// array with one or two dimensions. Fails where it would have to find out the length of strings
/// or the unit of times, which `loadtxt` does.
pub fn load_from_filelike(source: &mut dyn TextSource, opts: &ReadOpts) -> Result<NdArray> {
    check_control_characters(opts)?;
    let fields = field_types(&opts.dtype)?;
    let is_homogeneous = opts.dtype.fields().is_none();
    if let Some(usecols) = &opts.usecols
        && !is_homogeneous
        && usecols.len() != fields.len()
    {
        bail!(
            Type,
            "If a structured dtype is used, the number of columns in `usecols` must match the \
             effective number of fields. But {} usecols were given and the number of fields is \
             {}.",
            usecols.len(),
            fields.len()
        );
    }
    // As in every new array, strings have at least one character. Nothing is stored in it.
    let dtype = match opts.dtype.num() {
        TypeNum::String if opts.dtype.itemsize() == 0 => DType::bytes(1),
        TypeNum::Unicode if opts.dtype.itemsize() == 0 => {
            DType::str_(1).with_byteorder(opts.dtype.byteorder())
        }
        _ => opts.dtype.clone(),
    };
    let mut sink = ArraySink {
        dtype: &dtype,
        is_homogeneous,
        max_rows: opts.max_rows,
        block: 1,
        num_columns: 0,
        row_size: 0,
        array: None,
        allocated: 0,
    };
    let num_rows = read_rows(source, opts, &fields, is_homogeneous, &mut sink)?;
    sink.finish(num_rows)
}

/// Values of an `S`, `U` or time dtype whose length or unit the values determine.
pub(super) struct Texts {
    pub num_columns: usize,
    pub num_rows: usize,
    pub values: Values,
}

pub(super) enum Values {
    /// The text of the fields, each with its end.
    Text { chars: Vec<u32>, ends: Vec<usize> },
    /// The values from converters.
    Converted(Vec<Nested>),
}

/// Read rows into a list of texts, where NumPy uses an object array.
pub(super) fn load_texts(source: &mut dyn TextSource, opts: &ReadOpts) -> Result<Texts> {
    check_control_characters(opts)?;
    let fields = field_types(&DType::OBJECT)?;
    let values = match opts.converters {
        Converters::None => Values::Text { chars: Vec::new(), ends: Vec::new() },
        _ => Values::Converted(Vec::new()),
    };
    let mut sink = Texts { num_columns: 1, num_rows: 0, values };
    let num_rows = read_rows(source, opts, &fields, true, &mut sink)?;
    sink.num_rows = num_rows;
    Ok(sink)
}

/// Where the fields go.
trait Sink {
    /// The number of columns is known: always, even if there are no rows.
    fn start(&mut self, num_columns: usize, has_rows: bool) -> Result<()>;
    /// Make room for row number `row`, which gets a value for every column.
    fn start_row(&mut self, row: usize) -> Result<()>;
    /// Store a field of the row. Failures without an error mean that the text is no value.
    fn set(
        &mut self,
        row: usize,
        column: usize,
        field: &FieldType,
        text: &[u32],
        config: &ParserConfig,
        converter: Option<&Converter>,
    ) -> Result<(), super::convert::Failure>;
}

/// `read_rows`. Returns the number of rows.
fn read_rows(
    source: &mut dyn TextSource,
    opts: &ReadOpts,
    fields: &[FieldType],
    is_homogeneous: bool,
    sink: &mut impl Sink,
) -> Result<usize> {
    let encoding = opts.encoding.as_deref().unwrap_or("utf-8");
    let config = ParserConfig {
        delimiter: opts.delimiter,
        quote: opts.quote,
        comment: opts.comment,
        imaginary_unit: opts.imaginary_unit,
        byte_converters: opts.byte_converters,
        c_byte_converters: opts.c_byte_converters,
    };
    let mut input = Input { source, encoding, filelike: opts.filelike };
    let usecols = opts.usecols.as_deref();
    let mut tokenizer = Tokenizer::new(&config);
    // How many columns the result has, if that does not depend on the text.
    let mut num_columns = match usecols {
        Some(usecols) => Some(usecols.len()),
        None => (!is_homogeneous).then_some(fields.len()),
    };

    let mut finished = false;
    for _ in 0..opts.skiplines {
        finished = tokenizer.skip_line(&mut input)?;
        if finished {
            break;
        }
    }

    let mut converters = Vec::new();
    let mut row = 0usize;
    while !finished && (opts.max_rows < 0 || row < opts.max_rows as usize) {
        finished = tokenizer.next_row(&mut input)?;
        let found = tokenizer.num_fields();
        if found == 0 {
            continue;
        }
        let expected = *num_columns.get_or_insert(found);
        if row == 0 {
            converters = opts.converters.resolve(expected, usecols)?;
            sink.start(expected, true)?;
        }
        if usecols.is_none() && expected != found {
            let number = row + 1;
            let hint = "use `usecols` to select a subset and avoid this error";
            if is_homogeneous {
                bail!(
                    Value,
                    "the number of columns changed from {expected} to {found} at row {number}; \
                     {hint}"
                );
            }
            bail!(
                Value,
                "the dtype passed requires {expected} columns but {found} were found at row \
                 {number}; {hint}"
            );
        }
        sink.start_row(row)?;
        for i in 0..expected {
            let field = if is_homogeneous { &fields[0] } else { &fields[i] };
            let column = match usecols {
                None => i,
                Some(usecols) => column_index(usecols[i], found).ok_or_else(|| {
                    err!(
                        Value,
                        "invalid column index {} at row {} with {found} columns",
                        usecols[i],
                        row + 1
                    )
                })?,
            };
            let text = tokenizer.field(column);
            let converter = converters.get(i).and_then(Option::as_ref);
            if let Err(cause) = sink.set(row, i, field, text, &config, converter) {
                let error = err!(
                    Value,
                    "could not convert string {} to {} at row {row}, column {}.",
                    short_repr(text),
                    field.dtype,
                    column + 1
                );
                return Err(match cause {
                    Some(cause) => error.with_cause(cause),
                    None => error,
                });
            }
        }
        row += 1;
    }
    if row == 0 {
        sink.start(num_columns.unwrap_or(1), false)?;
    }
    Ok(row)
}

/// An array that grows.
struct ArraySink<'a> {
    dtype: &'a DType,
    is_homogeneous: bool,
    max_rows: isize,
    /// How many rows to add at least, a power of two.
    block: usize,
    num_columns: usize,
    row_size: usize,
    array: Option<NdArray>,
    /// Rows for which there is memory.
    allocated: usize,
}

impl ArraySink<'_> {
    fn shape(&self, num_rows: usize) -> Vec<usize> {
        if self.is_homogeneous { vec![num_rows, self.num_columns] } else { vec![num_rows] }
    }

    fn resize(&mut self, num_rows: usize) -> Result<()> {
        let shape: Vec<isize> = self.shape(num_rows).iter().map(|&n| n as isize).collect();
        if let Some(array) = &mut self.array {
            array.resize_in_place(shape, false)?;
        }
        Ok(())
    }

    fn finish(mut self, num_rows: usize) -> Result<NdArray> {
        if self.allocated != num_rows {
            self.resize(num_rows)?;
        }
        self.array.ok_or_else(|| err!(System, "no array was allocated"))
    }
}

impl Sink for ArraySink<'_> {
    fn start(&mut self, num_columns: usize, has_rows: bool) -> Result<()> {
        self.num_columns = num_columns;
        let itemsize = self.dtype.itemsize();
        self.row_size = if self.is_homogeneous {
            itemsize.checked_mul(num_columns).ok_or_else(|| err!(Memory, ""))?
        } else {
            itemsize
        };
        self.allocated = match (has_rows, usize::try_from(self.max_rows)) {
            (false, _) => 0,
            (true, Ok(max_rows)) => max_rows,
            (true, Err(_)) => {
                self.block = match self.row_size {
                    0 => 512,
                    size => MIN_BLOCK_SIZE.div_ceil(size).next_power_of_two(),
                };
                self.block
            }
        };
        self.array = Some(NdArray::zeros(self.shape(self.allocated), self.dtype)?);
        Ok(())
    }

    fn start_row(&mut self, row: usize) -> Result<()> {
        if row < self.allocated {
            return Ok(());
        }
        let (rows, _) = grow(self.allocated, self.block, self.row_size).ok_or_else(|| {
            err!(
                Value,
                "array is too big. Cannot read file as a single array; providing a maximum \
                 number of rows to read may help."
            )
        })?;
        self.resize(rows)?;
        self.allocated = rows;
        Ok(())
    }

    #[inline]
    fn set(
        &mut self,
        row: usize,
        column: usize,
        field: &FieldType,
        text: &[u32],
        config: &ParserConfig,
        converter: Option<&Converter>,
    ) -> Result<(), super::convert::Failure> {
        let Some(array) = &self.array else { return Err(None) };
        assert!(row < self.allocated);
        let within = if self.is_homogeneous {
            assert!(column < self.num_columns);
            column * field.dtype.itemsize()
        } else {
            field.offset
        };
        let at = row * self.row_size + within;
        // SAFETY: the array is contiguous and has more than `row` rows, and an element of this
        // dtype is there: a column, or a field that `field_types` found in the dtype.
        unsafe {
            match converter {
                None => field.set(array, at, text, config),
                Some(converter) => field.set_converted(array, at, text, config, converter),
            }
        }
    }
}

impl Sink for Texts {
    fn start(&mut self, num_columns: usize, _has_rows: bool) -> Result<()> {
        self.num_columns = num_columns;
        Ok(())
    }

    fn start_row(&mut self, _row: usize) -> Result<()> {
        Ok(())
    }

    fn set(
        &mut self,
        _row: usize,
        _column: usize,
        _field: &FieldType,
        text: &[u32],
        config: &ParserConfig,
        converter: Option<&Converter>,
    ) -> Result<(), super::convert::Failure> {
        match &mut self.values {
            Values::Text { chars, ends } => {
                if config.c_byte_converters {
                    super::convert::latin1(text)?;
                }
                let no_memory = |_| err!(Memory, "");
                chars.try_reserve(text.len()).map_err(no_memory)?;
                chars.extend_from_slice(text);
                ends.try_reserve(1).map_err(no_memory)?;
                ends.push(chars.len());
            }
            Values::Converted(values) => values.push(match converter {
                Some(converter) => convert(text, config, converter)?,
                None => field_value(text, config.c_byte_converters)?,
            }),
        }
        Ok(())
    }
}

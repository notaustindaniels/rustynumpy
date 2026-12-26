//! Reads rows into memory, ported from `textreading/rows.c`.

use super::config::{ParserConfig, truncated};
use super::convert::{ElementKind, FieldType, RowType};
use super::growth::grow_size_and_multiply;
use super::stream::Stream;
use super::tokenizer::{RowStatus, Tokenizer};
use super::{ReadError, Result};
use crate::error::{self, Error};
use crate::unicode;

/// Minimum number of bytes to allocate.  The actual size is less than twice as
/// much.
const MIN_BLOCK_SIZE: usize = 1 << 13;

/// Memory for the elements that are read, e.g. an array.
///
/// `allocate` is called once, before the first row is stored or, if there are
/// no rows, at the end with `rows == 0`.  `resize` follows any number of times.
/// Both should fail like the creation of an array does.
pub trait RowStorage<E> {
    /// Allocates `rows` rows of `row_size` bytes.  They have `columns` elements
    /// each.
    fn allocate(&mut self, rows: usize, columns: usize, row_size: usize) -> Result<(), E>;

    /// Changes the number of rows and keeps the content.  New rows have to be
    /// zero if elements are references.
    fn resize(&mut self, rows: usize) -> Result<(), E>;

    /// The memory of all rows.
    fn data(&mut self) -> &mut [u8];
}

/// Rows in a `Vec`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VecStorage {
    data: Vec<u8>,
    row_size: usize,
}

impl VecStorage {
    /// The memory of the rows.
    pub fn into_bytes(self) -> Vec<u8> {
        self.data
    }
}

impl<E> RowStorage<E> for VecStorage {
    fn allocate(&mut self, rows: usize, _columns: usize, row_size: usize) -> Result<(), E> {
        self.row_size = row_size;
        self.resize(rows)
    }

    fn resize(&mut self, rows: usize) -> Result<(), E> {
        let size = rows
            .checked_mul(self.row_size)
            .ok_or_else(|| Error::memory(""))?;
        let additional = size.saturating_sub(self.data.len());
        if self.data.try_reserve_exact(additional).is_err() {
            return Err(Error::memory("").into());
        }
        self.data.resize(size, 0);
        Ok(())
    }

    fn data(&mut self) -> &mut [u8] {
        &mut self.data
    }
}

/// The conversions that are left to the caller: elements of
/// [`ElementKind::Other`], and user-defined converters of columns.
///
/// `column` is the column of the result, `field` the index in
/// [`RowType::fields`].
pub trait Converters<E> {
    /// Called when the first row that is not empty was split and thus the number
    /// of columns of the result is known.  See [`converter_column`].
    fn prepare(&mut self, _columns: usize, _usecols: Option<&[isize]>) -> Result<(), E> {
        Ok(())
    }

    /// Whether to use [`convert`](Self::convert) for a column although the
    /// element type is supported.
    fn has_converter(&self, _column: usize) -> bool {
        false
    }

    /// Converts `text` and stores the result in `item`.  The error becomes the
    /// cause of a `ValueError`.
    ///
    /// NumPy creates a `str`, or `bytes` with the encoding Latin-1 if the
    /// converter wants that, calls the converter if there is one and assigns the
    /// result like `array[...] = value`.
    fn convert(
        &mut self,
        field: usize,
        column: usize,
        text: &[u32],
        item: &mut [u8],
    ) -> std::result::Result<(), E>;

    /// `str(dtype)` of an element, for messages.
    fn dtype_name(&mut self, _field: usize, field_type: &FieldType) -> String {
        field_type.name()
    }
}

/// No converters.
///
/// # Panics
/// `convert`, which is called for elements of [`ElementKind::Other`], panics.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoConverters;

impl<E> Converters<E> for NoConverters {
    fn convert(
        &mut self,
        _: usize,
        _: usize,
        _: &[u32],
        _: &mut [u8],
    ) -> std::result::Result<(), E> {
        panic!("other dtypes need a converter")
    }
}

/// The column of the result that a key of the `converters` dictionary belongs
/// to, as in `create_conv_funcs`.
///
/// With `usecols` the key has to be the same as in `usecols`, otherwise it is
/// not used and the result is `None`.  Negative keys count from the end only
/// without `usecols`.
pub fn converter_column(
    key: isize,
    columns: usize,
    usecols: Option<&[isize]>,
) -> error::Result<Option<usize>> {
    if let Some(usecols) = usecols {
        return Ok(usecols.iter().position(|&column| column == key));
    }
    let column = if key < 0 {
        columns.checked_add_signed(key)
    } else {
        Some(key as usize)
    };
    match column {
        Some(column) if column < columns => Ok(Some(column)),
        _ => Err(Error::value(format!(
            "converter specified for column {key}, which is invalid for the number of fields \
             {columns}."
        ))),
    }
}

/// `TypeError` for `converters` that are neither callable nor a dictionary.
pub fn invalid_converters() -> Error {
    Error::type_error(
        "converters must be a dictionary mapping columns to converter functions or a single \
         callable.",
    )
}

/// `TypeError` for a key of `converters` that is not an integer, given its
/// `repr`.
pub fn invalid_converter_key(repr: &str) -> Error {
    Error::type_error(format!(
        "keys of the converters dictionary must be integers; got {}",
        truncated(repr)
    ))
}

/// `TypeError` for a converter that is not callable, given the `repr` of its
/// key.
pub fn invalid_converter(key_repr: &str) -> Error {
    Error::type_error(format!(
        "values of the converters dictionary must be callable, but the value associated with key \
         {key_repr} is not"
    ))
}

/// Which part of the text to read.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RowOptions<'a> {
    /// The column that is read for each element of a row.  Negative numbers
    /// count from the end.  By default all columns are read.
    pub usecols: Option<&'a [isize]>,
    /// Number of lines to ignore at the beginning.
    pub skiplines: usize,
    /// Maximum number of rows, not counting empty lines.
    pub max_rows: Option<usize>,
}

/// Shape of the result, which only has one dimension if the dtype is
/// structured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    /// Number of rows.
    pub rows: usize,
    /// Number of elements in each of them.  If there are no rows and the number
    /// is not known otherwise, this is one.
    pub columns: usize,
}

/// `_readtext_from_stream` and `read_rows`: reads rows of the given type and
/// stores them.
///
/// See the [module documentation](super) for an example.
pub fn read_rows<E>(
    stream: &mut (impl Stream<E> + ?Sized),
    config: &ParserConfig,
    row_type: &RowType,
    options: &RowOptions<'_>,
    storage: &mut (impl RowStorage<E> + ?Sized),
    converters: &mut (impl Converters<E> + ?Sized),
) -> Result<Shape, E> {
    let RowOptions {
        usecols,
        skiplines,
        max_rows,
    } = *options;
    let homogeneous = row_type.homogeneous;
    let num_fields = row_type.fields.len();
    if let Some(usecols) = usecols
        && !homogeneous
        && usecols.len() != num_fields
    {
        return Err(Error::type_error(format!(
            "If a structured dtype is used, the number of columns in `usecols` must match the \
             effective number of fields. But {} usecols were given and the number of fields is \
             {num_fields}.",
            usecols.len()
        ))
        .into());
    }

    let mut tokenizer = Tokenizer::new(config);
    let mut status = RowStatus::More;
    for _ in 0..skiplines {
        status = tokenizer.skip_line(stream)?;
        if status == RowStatus::Finished {
            // It is fine if there are fewer lines.
            break;
        }
    }

    // The number of columns of the result, if it is known.
    let mut columns = match usecols {
        Some(usecols) => Some(usecols.len()),
        None if homogeneous => None,
        None => Some(num_fields),
    };
    let mut row_size = row_type.item_size;
    let mut rows_per_block = 1;
    let mut allocated_rows = None;
    let mut row = 0;

    while status == RowStatus::More && max_rows.is_none_or(|max| row < max) {
        status = tokenizer.next_row(stream)?;
        let found = tokenizer.num_fields();
        if found == 0 {
            // An empty line.
            continue;
        }

        let columns = *columns.get_or_insert(found);
        let allocated = match allocated_rows {
            Some(rows) => rows,
            None => {
                // This is the first row, so the number of columns is known.
                converters.prepare(columns, usecols)?;
                if homogeneous {
                    row_size = row_size.checked_mul(columns).ok_or_else(too_big)?;
                }
                let rows = max_rows.unwrap_or_else(|| {
                    rows_per_block = if row_size == 0 {
                        512
                    } else {
                        MIN_BLOCK_SIZE.div_ceil(row_size).next_power_of_two()
                    };
                    rows_per_block
                });
                storage.allocate(rows, columns, row_size)?;
                *allocated_rows.insert(rows)
            }
        };

        if usecols.is_none() && columns != found {
            return Err(columns_changed(homogeneous, columns, found, row).into());
        }

        if allocated == row {
            let (rows, _) =
                grow_size_and_multiply(row, rows_per_block, row_size).ok_or_else(too_big)?;
            storage.resize(rows)?;
            allocated_rows = Some(rows);
        }

        let start = row * row_size;
        for i in 0..columns {
            let (field, offset) = if homogeneous {
                (0, i * row_type.item_size)
            } else {
                (i, row_type.fields[i].offset)
            };
            let column = match usecols {
                None => i,
                Some(usecols) => {
                    let column = if usecols[i] < 0 {
                        found.checked_add_signed(usecols[i])
                    } else {
                        Some(usecols[i] as usize)
                    };
                    match column {
                        Some(column) if column < found => column,
                        _ => {
                            return Err(Error::value(format!(
                                "invalid column index {} at row {} with {found} columns",
                                usecols[i],
                                row + 1
                            ))
                            .into());
                        }
                    }
                }
            };

            let field_type = &row_type.fields[field];
            let text = tokenizer.field(column);
            let item_start = start + offset;
            let item = &mut storage.data()[item_start..item_start + field_type.kind.size()];
            let builtin = !matches!(field_type.kind, ElementKind::Other(_));
            let cause = if builtin && !converters.has_converter(i) {
                match field_type.convert(text, item, config.imaginary_unit) {
                    Ok(()) => continue,
                    Err(cause) => Cause::Text(cause),
                }
            } else {
                match converters.convert(field, i, text, item) {
                    Ok(()) => continue,
                    Err(cause) => Cause::External(cause),
                }
            };
            // NumPy counts rows from zero here, but columns from one.
            let error = Error::value(format!(
                "could not convert string {} to {} at row {row}, column {}.",
                unicode::repr_limited(text, 100),
                converters.dtype_name(field, field_type),
                column + 1
            ));
            return Err(match cause {
                Cause::Text(cause) => error.with_cause(cause).into(),
                Cause::External(cause) => ReadError::Converter { error, cause },
            });
        }
        row += 1;
    }

    // There has to be a guess for the number of columns if nothing was read.
    let columns = columns.unwrap_or(1);
    match allocated_rows {
        None => {
            if homogeneous {
                row_size = row_size.checked_mul(columns).ok_or_else(too_big)?;
            }
            storage.allocate(0, columns, row_size)?;
        }
        Some(allocated) if allocated != row => storage.resize(row)?,
        Some(_) => {}
    }
    Ok(Shape { rows: row, columns })
}

enum Cause<E> {
    Text(Option<Error>),
    External(E),
}

#[cold]
fn too_big() -> Error {
    Error::value(
        "array is too big. Cannot read file as a single array; providing a maximum number of rows \
         to read may help.",
    )
}

#[cold]
fn columns_changed(homogeneous: bool, expected: usize, found: usize, row: usize) -> Error {
    let row = row + 1;
    let change = if homogeneous {
        format!("the number of columns changed from {expected} to {found} at row {row}")
    } else {
        format!("the dtype passed requires {expected} columns but {found} were found at row {row}")
    };
    Error::value(format!(
        "{change}; use `usecols` to select a subset and avoid this error"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::textread::{ChunkStream, LineStream, Text};

    /// Reads integers of the given kind.
    fn read(
        text: &str,
        kind: ElementKind,
        options: &RowOptions<'_>,
        converters: &mut impl Converters<Error>,
    ) -> error::Result<(Shape, Vec<u8>)> {
        let mut storage = VecStorage::default();
        let shape = read_rows(
            &mut ChunkStream::from_text(text),
            &ParserConfig::default(),
            &RowType::homogeneous(FieldType::new(kind)),
            options,
            &mut storage,
            converters,
        )?;
        Ok((shape, storage.into_bytes()))
    }

    fn read_bytes(text: &str, options: &RowOptions<'_>) -> error::Result<(Shape, Vec<u8>)> {
        read(text, ElementKind::UInt8, options, &mut NoConverters)
    }

    fn shape(rows: usize, columns: usize) -> Shape {
        Shape { rows, columns }
    }

    #[test]
    fn selection_of_rows_and_columns() {
        let text = "1,2,3\n\n4,5,6\n7,8,9\n";
        let all = RowOptions::default();
        let expected = (shape(3, 3), vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(read_bytes(text, &all), Ok(expected));

        let usecols = Some(&[-1isize, 0][..]);
        let expected = (shape(3, 2), vec![3, 1, 6, 4, 9, 7]);
        assert_eq!(
            read_bytes(text, &RowOptions { usecols, ..all }),
            Ok(expected)
        );

        // Empty lines are skipped, but do not count as rows.
        let options = RowOptions {
            skiplines: 1,
            max_rows: Some(1),
            ..all
        };
        assert_eq!(read_bytes(text, &options), Ok((shape(1, 3), vec![4, 5, 6])));

        let options = RowOptions {
            max_rows: Some(0),
            ..all
        };
        assert_eq!(read_bytes(text, &options), Ok((shape(0, 1), vec![])));
        let options = RowOptions {
            skiplines: 99,
            usecols,
            ..all
        };
        assert_eq!(read_bytes(text, &options), Ok((shape(0, 2), vec![])));
    }

    /// Rows are counted from one or from zero, depending on the message.
    #[test]
    fn errors_tell_the_position() {
        let message = |text, usecols| {
            let options = RowOptions {
                usecols,
                ..RowOptions::default()
            };
            read_bytes(text, &options).unwrap_err().to_string()
        };
        assert_eq!(
            message("1,2\n3,x\n", None),
            "ValueError: could not convert string 'x' to uint8 at row 1, column 2."
        );
        assert_eq!(
            message("1,2\n3\n", None),
            "ValueError: the number of columns changed from 2 to 1 at row 2; use `usecols` to \
             select a subset and avoid this error"
        );
        assert_eq!(
            message("1,2\n3\n", Some(&[1])),
            "ValueError: invalid column index 1 at row 2 with 1 columns"
        );
        assert_eq!(
            message("1,2\n", Some(&[-3])),
            "ValueError: invalid column index -3 at row 1 with 2 columns"
        );
        // The column of the file, not that of the result.
        assert_eq!(
            message("1,2,x\n", Some(&[2])),
            "ValueError: could not convert string 'x' to uint8 at row 0, column 3."
        );
        // The `repr` is cut off after 100 characters, even without the quote.
        assert_eq!(
            message(&format!("{}\n", "x".repeat(200)), None),
            format!(
                "ValueError: could not convert string '{} to uint8 at row 0, column 1.",
                "x".repeat(99)
            )
        );
    }

    #[test]
    fn structured_rows() {
        let row_type = RowType {
            fields: vec![
                FieldType::new(ElementKind::UInt8),
                FieldType {
                    offset: 4,
                    ..FieldType::new(ElementKind::Bytes(2))
                },
            ],
            item_size: 6,
            homogeneous: false,
        };
        let read = |text: &str, usecols| {
            let mut storage = VecStorage::default();
            let shape = read_rows::<Error>(
                &mut ChunkStream::from_text(text),
                &ParserConfig::default(),
                &row_type,
                &RowOptions {
                    usecols,
                    ..RowOptions::default()
                },
                &mut storage,
                &mut NoConverters,
            )?;
            Ok::<_, Error>((shape, storage.into_bytes()))
        };
        // Nothing is written between the fields.
        let expected = (shape(2, 2), b"\x01\0\0\0a\0\x02\0\0\0bc".to_vec());
        assert_eq!(read("1,a\n2,bcd\n", None), Ok(expected));
        let expected = (shape(1, 2), b"\x02\0\0\0a\0".to_vec());
        assert_eq!(read("a,1,2\n", Some(&[2, 0])), Ok(expected));
        assert_eq!(
            read("1\n", None).unwrap_err().to_string(),
            "ValueError: the dtype passed requires 2 columns but 1 were found at row 1; use \
             `usecols` to select a subset and avoid this error"
        );
        assert_eq!(
            read("1\n", Some(&[0])).unwrap_err().to_string(),
            "TypeError: If a structured dtype is used, the number of columns in `usecols` must \
             match the effective number of fields. But 1 usecols were given and the number of \
             fields is 2."
        );
    }

    /// Records how the storage is used.
    #[derive(Default)]
    struct Recorder {
        storage: VecStorage,
        rows: Vec<usize>,
        fail: bool,
    }

    impl RowStorage<&'static str> for Recorder {
        fn allocate(
            &mut self,
            rows: usize,
            columns: usize,
            row_size: usize,
        ) -> Result<(), &'static str> {
            assert!(self.rows.is_empty());
            assert_eq!(columns, 1);
            self.storage.row_size = row_size;
            self.resize(rows)
        }

        fn resize(&mut self, rows: usize) -> Result<(), &'static str> {
            if self.fail {
                return Err(ReadError::External("storage"));
            }
            self.rows.push(rows);
            self.storage.resize(rows)
        }

        fn data(&mut self) -> &mut [u8] {
            RowStorage::<Error>::data(&mut self.storage)
        }
    }

    #[test]
    fn storage_grows_as_in_numpy() {
        let lines: String = (0..100_000).map(|i| format!("{i}\n")).collect();
        let read = |max_rows| {
            let mut storage = Recorder::default();
            let shape = read_rows(
                &mut ChunkStream::from_text(lines.as_str()),
                &ParserConfig::default(),
                &RowType::homogeneous(FieldType::new(ElementKind::Int32)),
                &RowOptions {
                    max_rows,
                    ..RowOptions::default()
                },
                &mut storage,
                &mut NoConverters,
            )
            .unwrap();
            let data = storage.data();
            assert_eq!(data.len(), shape.rows * 4);
            for (i, item) in data.as_chunks().0.iter().enumerate() {
                assert_eq!(i32::from_ne_bytes(*item), i as i32);
            }
            storage.rows
        };
        let rows = read(None);
        // Two blocks of 2^13 bytes, then a quarter more, rounded to blocks.
        assert_eq!(rows[..4], [2048, 4096, 6144, 8192]);
        assert_eq!(rows.last(), Some(&100_000));
        assert!(rows.len() < 25, "{rows:?}");
        // The size is known in advance.
        assert_eq!(read(Some(1000)), [1000]);
        assert_eq!(read(Some(200_000)), [200_000, 100_000]);
    }

    #[test]
    fn errors_of_the_caller_are_passed_on() {
        let read = |lines: Vec<std::result::Result<Text, &'static str>>, fail| {
            let mut storage = Recorder {
                fail,
                ..Recorder::default()
            };
            read_rows(
                &mut LineStream::new(lines.into_iter()),
                &ParserConfig::default(),
                &RowType::homogeneous(FieldType::new(ElementKind::Int32)),
                &RowOptions::default(),
                &mut storage,
                &mut NoConverters,
            )
        };
        let line = || Ok(Text::from("1\n"));
        assert_eq!(read(vec![line(), line()], false), Ok(shape(2, 1)));
        let error = Err(ReadError::External("storage"));
        assert_eq!(read(vec![line()], true), error);
        assert_eq!(read(vec![], true), error);
        let error = Err(ReadError::External("stream"));
        assert_eq!(read(vec![line(), Err("stream")], false), error);
    }

    /// Doubles the numbers of one column.
    struct Doubler {
        column: usize,
        prepared: Vec<usize>,
    }

    impl Converters<Error> for Doubler {
        fn prepare(&mut self, columns: usize, _: Option<&[isize]>) -> Result<(), Error> {
            self.prepared.push(columns);
            Ok(())
        }

        fn has_converter(&self, column: usize) -> bool {
            column == self.column
        }

        fn convert(
            &mut self,
            field: usize,
            column: usize,
            text: &[u32],
            item: &mut [u8],
        ) -> error::Result<()> {
            assert_eq!((field, column), (0, self.column));
            let text: String = text.iter().map(|&c| char::from_u32(c).unwrap()).collect();
            let value: u8 = text
                .parse()
                .map_err(|_| Error::type_error(format!("not a number: {text}")))?;
            item.copy_from_slice(&[2 * value]);
            Ok(())
        }
    }

    #[test]
    fn converters_replace_the_builtin_conversion() {
        let mut converters = Doubler {
            column: 1,
            prepared: Vec::new(),
        };
        let options = RowOptions::default();
        let mut read = |text| read(text, ElementKind::UInt8, &options, &mut converters);
        assert_eq!(read("1,2\n3,4\n"), Ok((shape(2, 2), vec![1, 4, 3, 8])));

        let error = read("1,2\n3,x\n").unwrap_err();
        assert_eq!(
            error.to_string(),
            "ValueError: could not convert string 'x' to uint8 at row 1, column 2."
        );
        let cause = error.cause().unwrap().to_string();
        assert_eq!(cause, "TypeError: not a number: x");

        // There is no call without rows.
        assert_eq!(read("# comment\n\n"), Ok((shape(0, 1), vec![])));
        assert_eq!(converters.prepared, [2, 2]);
    }

    #[test]
    fn columns_of_converters() {
        assert_eq!(converter_column(1, 3, None), Ok(Some(1)));
        assert_eq!(converter_column(-1, 3, None), Ok(Some(2)));
        for key in [3, -4, isize::MIN] {
            let error = converter_column(key, 3, None).unwrap_err();
            assert_eq!(
                error.to_string(),
                format!(
                    "ValueError: converter specified for column {key}, which is invalid for the \
                     number of fields 3."
                )
            );
        }
        // With `usecols` the numbers refer to the file.
        let usecols = Some(&[4isize, -1][..]);
        assert_eq!(converter_column(4, 2, usecols), Ok(Some(0)));
        assert_eq!(converter_column(-1, 2, usecols), Ok(Some(1)));
        assert_eq!(converter_column(0, 2, usecols), Ok(None));
    }

    #[test]
    fn elements_without_bytes() {
        let read = |max_rows| {
            let options = RowOptions {
                max_rows,
                ..RowOptions::default()
            };
            let text = "a b\n".repeat(2000);
            read(&text, ElementKind::Bytes(0), &options, &mut NoConverters)
        };
        assert_eq!(read(None), Ok((shape(2000, 1), vec![])));
        assert_eq!(read(Some(1500)), Ok((shape(1500, 1), vec![])));
    }

    #[test]
    fn storage_that_is_too_large() {
        let mut storage = VecStorage::default();
        for (rows, row_size) in [(usize::MAX, 2), (isize::MAX as usize, 1)] {
            let result: Result<(), Error> = storage.allocate(rows, 1, row_size);
            let error = Error::from(result.unwrap_err());
            assert_eq!(error.kind(), crate::ErrorKind::Memory);
        }
    }
}

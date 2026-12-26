//! Reading of numbers and strings from text, ported from
//! `_core/src/multiarray/textreading` (`numpy.loadtxt`) and from the text mode
//! of `numpy.fromstring` and `numpy.fromfile` in
//! `_core/src/multiarray/ctors.c`.
//!
//! [`read_rows`] is the whole of `_load_from_filelike` behind the conversion of
//! the arguments.  What depends on Python is left to implementations of three
//! traits: [`Stream`] provides the text, [`RowStorage`] the memory of the
//! result, and [`Converters`] converts fields to elements that this module does
//! not know.  They share the type of their errors, which are passed on.
//!
//! ```
//! use rnp_text::Error;
//! use rnp_text::textread::*;
//!
//! let mut stream = ChunkStream::from_text("# x, y\n1, 2.5\n3, nan\n");
//! let mut storage = VecStorage::default();
//! let shape = read_rows::<Error>(
//!     &mut stream,
//!     &ParserConfig::default(),
//!     &RowType::homogeneous(FieldType::new(ElementKind::Float64)),
//!     &RowOptions::default(),
//!     &mut storage,
//!     &mut NoConverters,
//! )?;
//! assert_eq!(shape, Shape { rows: 2, columns: 2 });
//! let bytes = storage.into_bytes();
//! let numbers = bytes.chunks_exact(8).map(|b| f64::from_ne_bytes(b.try_into().unwrap()));
//! assert_eq!(numbers.take(3).collect::<Vec<_>>(), [1.0, 2.5, 3.0]);
//! # Ok::<(), Error>(())
//! ```
//!
//! [`from_string`] and [`from_file`] are `numpy.fromstring` and
//! `numpy.fromfile` with a separator.

use std::fmt;

use crate::error::Error;

mod config;
mod convert;
mod growth;
mod number;
mod rows;
mod scan;
mod stream;
mod tokenizer;

pub use config::{ParserConfig, control_character, control_character_error};
pub use convert::{
    ElementKind, FieldType, Layout, RowType, field_types, to_complex, to_double, to_int64,
    to_uint64,
};
pub use growth::grow_size_and_multiply;
pub use rows::{
    Converters, NoConverters, RowOptions, RowStorage, Shape, VecStorage, converter_column,
    invalid_converter, invalid_converter_key, invalid_converters, read_rows,
};
pub use scan::{CharReader, TextType, from_file, from_string};
pub use stream::{
    BufferState, Chunk, ChunkStream, LineStream, NON_STRING, NOT_ITERABLE, READ_CHUNK_SIZE, Stream,
    Text,
};
pub use tokenizer::{RowStatus, Tokenizer};

/// Why text could not be read.  `E` is the error type of the traits that the
/// caller implements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadError<E> {
    /// An error that NumPy raises.
    Error(Error),
    /// An error of the stream, the storage or the converters, which is to be
    /// raised as it is.
    External(E),
    /// A converter failed.  `error` is to be raised with the given `cause`.
    Converter {
        /// The error, which tells the row and the column.
        error: Error,
        /// The error of the converter.
        cause: E,
    },
}

/// Result with a [`ReadError`].
pub type Result<T, E> = std::result::Result<T, ReadError<E>>;

impl<E> From<Error> for ReadError<E> {
    fn from(error: Error) -> Self {
        ReadError::Error(error)
    }
}

impl From<ReadError<Error>> for Error {
    fn from(error: ReadError<Error>) -> Self {
        match error {
            ReadError::Error(error) | ReadError::External(error) => error,
            ReadError::Converter { error, cause } => error.with_cause(Some(cause)),
        }
    }
}

impl<E: fmt::Display> fmt::Display for ReadError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReadError::Error(error) | ReadError::Converter { error, .. } => error.fmt(f),
            ReadError::External(error) => error.fmt(f),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for ReadError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ReadError::Error(error) => std::error::Error::source(error),
            ReadError::External(error) => error.source(),
            ReadError::Converter { cause, .. } => Some(cause),
        }
    }
}

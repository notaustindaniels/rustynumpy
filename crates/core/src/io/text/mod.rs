//! `loadtxt`, `savetxt`, `genfromtxt`, `fromregex`.

mod convert;
mod converter;
mod encoding;
mod fromregex;
mod genfromtxt;
mod growth;
mod iotools;
mod loadtxt;
mod rows;
mod savetxt;
mod source;
mod string_converter;
mod tokenize;
mod value;

pub use converter::{Converter, FieldText};
pub use encoding::{Encoding, Endian};
pub use fromregex::{Found, Matches, Regex, fromregex, fromregex_from, fromregex_source};
pub use genfromtxt::{
    Column, FillingValues, Genfromtxt, GenfromtxtOpts, MissingValues, Names, UseColumns,
    genfromtxt, genfromtxt_from, genfromtxt_source, genfromtxt_with,
};
pub use iotools::{
    CaseSensitive, Delimiter, Formats, LineSplitter, NameValidator, easy_dtype, flatten_dtype,
    has_nested_fields,
};
pub use loadtxt::{LoadtxtOpts, TextData, loadtxt, loadtxt_from, loadtxt_source, loadtxt_with};
pub use rows::{Converters, ReadOpts, control_character, load_from_filelike};
pub use savetxt::{SaveFormat, SavetxtOpts, savetxt, savetxt_to, savetxt_to_string, savetxt_with};
pub use source::{ByteLines, Line, Lines, Text, TextChunk, TextFile, TextSource};
pub use string_converter::{
    ConverterStart, MapperEntry, StringConverter, StringConverterOpts, UpdateOpts,
};

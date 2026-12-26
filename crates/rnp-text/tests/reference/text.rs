//! Text files and `np.fromstring`.

use std::io::Cursor;

use rnp_text::textread::{
    CharReader, ChunkStream, ElementKind, FieldType, LineStream, NoConverters, ParserConfig,
    ReadError, RowOptions, RowType, Shape, Text, TextType, VecStorage, from_file, from_string,
    read_rows,
};
use rnp_text::{Error, Result};

use crate::fixtures::{assert_error, optional_char, string};

/// Parses a dtype like `>f8`.
fn field_type(name: &str, offset: usize) -> FieldType {
    let (swapped, name) = match name.strip_prefix('>') {
        Some(name) => (cfg!(target_endian = "little"), name),
        None => (false, name),
    };
    let (kind, size) = name.split_at(1);
    let kind = match (kind, size) {
        ("?", _) => ElementKind::Bool,
        ("i", "1") => ElementKind::Int8,
        ("i", "2") => ElementKind::Int16,
        ("i", "4") => ElementKind::Int32,
        ("i", "8") => ElementKind::Int64,
        ("u", "1") => ElementKind::UInt8,
        ("u", "2") => ElementKind::UInt16,
        ("u", "4") => ElementKind::UInt32,
        ("u", "8") => ElementKind::UInt64,
        ("f", "4") => ElementKind::Float32,
        ("f", "8") => ElementKind::Float64,
        ("c", "8") => ElementKind::Complex64,
        ("c", "16") => ElementKind::Complex128,
        ("S", size) => ElementKind::Bytes(size.parse().unwrap()),
        ("U", size) => ElementKind::Unicode(size.parse().unwrap()),
        _ => panic!("unknown dtype {name}"),
    };
    FieldType {
        swapped,
        offset,
        ..FieldType::new(kind)
    }
}

/// Parses a float; Rust rounds correctly, so this is what NumPy printed.
fn float(token: &str) -> f64 {
    token.parse().unwrap()
}

/// Checks the bytes of an element against a token.
#[track_caller]
fn assert_element(bytes: &[u8], field: &FieldType, token: &str) {
    let words = |size: usize| {
        bytes.chunks_exact(size).map(move |word| {
            let mut word = word.to_vec();
            if field.swapped {
                word.reverse();
            }
            word
        })
    };
    let assert_floats = |size: usize| {
        for (word, token) in words(size).zip(token.split(',')) {
            let expected = float(token);
            if expected.is_nan() {
                let is_nan = match size {
                    4 => f32::from_ne_bytes(word.try_into().unwrap()).is_nan(),
                    _ => f64::from_ne_bytes(word.try_into().unwrap()).is_nan(),
                };
                assert!(is_nan);
            } else if size == 4 {
                assert_eq!(word, (expected as f32).to_ne_bytes());
            } else {
                assert_eq!(word, expected.to_ne_bytes());
            }
        }
    };
    let assert_string = |chars: Vec<u32>| {
        let mut expected = string(token);
        expected.resize(chars.len(), 0);
        assert_eq!(chars, expected);
    };
    match field.kind {
        ElementKind::Bool => assert_eq!(bytes, [u8::from(token == "T")]),
        ElementKind::Float32 | ElementKind::Complex64 => assert_floats(4),
        ElementKind::Float64 | ElementKind::Complex128 => assert_floats(8),
        ElementKind::Bytes(_) => assert_string(bytes.iter().map(|&c| u32::from(c)).collect()),
        ElementKind::Unicode(_) => {
            assert_string(
                words(4)
                    .map(|c| u32::from_ne_bytes(c.try_into().unwrap()))
                    .collect(),
            );
        }
        _ => {
            // The low bytes of the number are the element.
            let value: i128 = token.parse().unwrap();
            let expected = &value.to_le_bytes()[..bytes.len()];
            let mut word = words(bytes.len()).next().unwrap();
            if cfg!(target_endian = "big") {
                word.reverse();
            }
            assert_eq!(word, expected);
        }
    }
}

#[test]
fn text_files() {
    let file = include_str!("../data/textread.txt");
    let mut cases = 0;
    for case in file.split("@ ").skip(1) {
        cases += 1;
        let mut lines = case.lines();
        let header: Vec<&str> = lines.next().unwrap().split(' ').collect();
        let &[
            dtype,
            delimiter,
            quote,
            comment,
            imaginary_unit,
            usecols,
            skiplines,
            max_rows,
            filelike,
        ] = &header[..]
        else {
            panic!("bad header {header:?}");
        };

        let config = ParserConfig {
            delimiter: optional_char(delimiter),
            quote: optional_char(quote),
            comment: optional_char(comment),
            imaginary_unit: optional_char(imaginary_unit),
        };
        let mut item_size = 0;
        let fields: Vec<FieldType> = dtype
            .split(',')
            .map(|name| {
                let field = field_type(name, item_size);
                item_size += field.kind.size();
                field
            })
            .collect();
        let row_type = RowType {
            homogeneous: fields.len() == 1,
            fields,
            item_size,
        };
        let usecols: Option<Vec<isize>> =
            (usecols != "-").then(|| usecols.split(',').map(|t| t.parse().unwrap()).collect());
        let options = RowOptions {
            usecols: usecols.as_deref(),
            skiplines: skiplines.parse().unwrap(),
            max_rows: max_rows.parse().ok(),
        };

        let mut chunks = Vec::new();
        let result = loop {
            let line = lines.next().unwrap();
            if !line.starts_with('\'') {
                break line;
            }
            chunks.push(Text::from_chars(string(line).into_iter()));
        };
        let chunks = chunks.into_iter().map(Ok::<Text, Error>);
        let mut storage = VecStorage::default();
        let shape = if let Err(error) = config.check() {
            Err(error.into())
        } else if filelike == "T" {
            read_rows(
                &mut ChunkStream::new(chunks),
                &config,
                &row_type,
                &options,
                &mut storage,
                &mut NoConverters,
            )
        } else {
            read_rows(
                &mut LineStream::new(chunks),
                &config,
                &row_type,
                &options,
                &mut storage,
                &mut NoConverters,
            )
        };

        if let Some(expected) = result.strip_prefix("! ") {
            assert_error(&Error::from(shape.expect_err(case)), expected);
            continue;
        }
        let Shape { rows, columns } = shape.expect(case);
        assert_eq!(format!("> {rows} {columns}"), result, "{case}");
        let bytes = storage.into_bytes();
        let row_size = if row_type.homogeneous {
            columns * item_size
        } else {
            item_size
        };
        assert_eq!(bytes.len(), rows * row_size, "{case}");
        for row in bytes.chunks_exact(row_size) {
            let tokens: Vec<&str> = lines.next().unwrap().split(' ').collect();
            assert_eq!(tokens.len(), columns);
            for (i, token) in tokens.iter().enumerate() {
                let (field, start) = if row_type.homogeneous {
                    (&row_type.fields[0], i * item_size)
                } else {
                    (&row_type.fields[i], row_type.fields[i].offset)
                };
                assert_element(&row[start..start + field.kind.size()], field, token);
            }
        }
        assert_eq!(lines.next(), None, "{case}");
    }
    assert!(cases > 200);
}

fn text_type(code: &str) -> TextType {
    match code {
        "?" => TextType::Bool,
        "b" => TextType::Byte,
        "B" => TextType::UByte,
        "h" => TextType::Short,
        "H" => TextType::UShort,
        "i" => TextType::Int,
        "I" => TextType::UInt,
        "l" => TextType::Long,
        "L" => TextType::ULong,
        "q" => TextType::LongLong,
        "Q" => TextType::ULongLong,
        "e" => TextType::Half,
        "f" => TextType::Float,
        "d" => TextType::Double,
        "g" => TextType::LongDouble,
        "F" => TextType::CFloat,
        "D" => TextType::CDouble,
        _ => panic!("unknown type {code}"),
    }
}

/// The value of a half precision float.
fn half(bits: u16) -> f64 {
    let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
    let fraction = f64::from(bits & 0x3FF) / 1024.0;
    sign * match bits >> 10 & 0x1F {
        0 => fraction * 2f64.powi(-14),
        31 if fraction == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        exponent => (1.0 + fraction) * 2f64.powi(i32::from(exponent) - 15),
    }
}

#[test]
fn text_arrays() {
    for line in include_str!("../data/scan.txt").lines() {
        let (args, expected) = line
            .split_once(" >")
            .map(|(args, values)| (args, Ok(values.trim_start())))
            .or_else(|| {
                let (args, error) = line.split_once(" ! ")?;
                Some((args, Err(error)))
            })
            .unwrap();
        let &[source, code, count, separator, text] = &args.split(' ').collect::<Vec<_>>()[..]
        else {
            panic!("bad line {line}");
        };
        let kind = text_type(code);
        let count = count.parse::<usize>().ok();
        let bytes = |token| -> Vec<u8> { string(token).iter().map(|&c| c as u8).collect() };
        let (separator, text) = (bytes(separator), bytes(text));

        let mut storage = VecStorage::default();
        let mut position = None;
        let read: Result<usize> = if source == "S" {
            from_string(&text, kind, count, &separator, &mut storage).map_err(Error::from)
        } else {
            let mut reader = CharReader::new(Cursor::new(&text));
            let read = from_file(&mut reader, kind, count, &separator, &mut storage);
            position = Some(format!("@{}", reader.position()));
            assert!(reader.take_error().is_none());
            read.map_err(ReadError::into)
        };

        let expected = match expected {
            Ok(values) => values,
            Err(expected) => {
                assert_error(&read.expect_err(line), expected);
                continue;
            }
        };
        let read = read.expect(line);
        let bytes = storage.into_bytes();
        let mut tokens: Vec<&str> = expected.split(' ').filter(|t| !t.is_empty()).collect();
        if position.is_some() {
            assert_eq!(tokens.pop(), position.as_deref(), "{line}");
        }
        assert_eq!(read, tokens.len(), "{line}");
        for (element, token) in bytes.chunks_exact(kind.size()).zip(tokens) {
            let field = match code {
                "e" => {
                    let value = half(u16::from_ne_bytes(element.try_into().unwrap()));
                    let expected = float(token);
                    assert!(
                        value.to_bits() == expected.to_bits()
                            || value.is_nan() && expected.is_nan(),
                        "{line}"
                    );
                    continue;
                }
                "?" => "?".to_string(),
                "f" | "d" | "g" => format!("f{}", element.len()),
                "F" | "D" => format!("c{}", element.len()),
                _ if token.starts_with('-') => format!("i{}", element.len()),
                _ => format!("u{}", element.len()),
            };
            assert_element(element, &field_type(&field, 0), token);
        }
    }
}

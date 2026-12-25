//! Compares the crate with the output of NumPy 2.5.3 under Python 3.13.
//!
//! Each line of the files in `data` holds the description of a call and, after the last
//! tab, what NumPy returned.  Errors are written as `!<exception>: <message>`.

mod numbers;
mod parsing;
mod raw_array;

use rnp_format::arrayprint::{DType, PrintOptions};
use rnp_format::error::Error;
use rnp_format::scalar::LegacyMode;

/// Decodes the escape sequences of a data file: `\\` and `\u{...}`.
fn unescape(text: &str) -> String {
    let mut out = String::new();
    let mut parts = text.split('\\');
    out.push_str(parts.next().unwrap());
    while let Some(part) = parts.next() {
        if part.is_empty() {
            // Two backslashes.
            out.push('\\');
            out.push_str(parts.next().unwrap());
            continue;
        }
        let (code, rest) = part.strip_prefix("u{").unwrap().split_once('}').unwrap();
        out.push(char::from_u32(u32::from_str_radix(code, 16).unwrap()).unwrap());
        out.push_str(rest);
    }
    out
}

fn hex(text: &str) -> Vec<u8> {
    assert!(text.len().is_multiple_of(2));
    let digits = text.as_bytes().chunks(2);
    digits
        .map(|digits| u8::from_str_radix(std::str::from_utf8(digits).unwrap(), 16).unwrap())
        .collect()
}

fn hex_str(text: &str) -> String {
    String::from_utf8(hex(text)).unwrap()
}

fn hex_ucs4(text: &str) -> Vec<u32> {
    let bytes = hex(text);
    bytes
        .chunks(4)
        .map(|ch| u32::from_le_bytes(ch.try_into().unwrap()))
        .collect()
}

/// Options in the form `name=value;name=value`.
fn options(text: &str) -> impl Iterator<Item = (&str, &str)> {
    text.split(';').filter_map(|option| option.split_once('='))
}

fn legacy_mode(text: &str) -> LegacyMode {
    match text {
        "off" => LegacyMode::Off,
        _ => LegacyMode::from_version(text).unwrap(),
    }
}

/// The text for a result in the data files.
fn show(result: Result<String, Error>) -> String {
    result.unwrap_or_else(|error| format!("!{:?}: {}", error.kind(), error.message()))
}

/// Runs all cases of a file and reports the ones with an unexpected result.
fn check(data: &str, run: impl Fn(&[&str]) -> String) {
    let mut count = 0;
    let mut failures = Vec::new();
    for line in data.lines().filter(|line| !line.starts_with('#')) {
        let (case, expected) = line.rsplit_once('\t').unwrap();
        let expected = unescape(expected);
        let actual = run(&case.split('\t').collect::<Vec<_>>());
        if actual != expected {
            failures.push(format!("{case}\n  NumPy: {expected}\n  got:   {actual}"));
        }
        count += 1;
    }
    assert!(count > 0);
    let shown = failures[..failures.len().min(10)].join("\n");
    assert!(
        failures.is_empty(),
        "{} of {count} cases failed:\n{shown}",
        failures.len()
    );
}

#[test]
fn floats() {
    check(include_str!("data/floats.txt"), numbers::run_float);
}

#[test]
fn scalars() {
    check(include_str!("data/scalars.txt"), numbers::run_scalar);
}

#[test]
fn parsing() {
    check(include_str!("data/parsing.txt"), parsing::run);
}

#[test]
fn arrays() {
    check(include_str!("data/arrays.txt"), |case| {
        show(raw_array::run(case))
    });
}

/// What a dtype shows in several places, separated by newlines.
fn describe(case: &[&str]) -> String {
    let [legacy, dtype] = case.try_into().unwrap();
    let options = PrintOptions {
        legacy: legacy_mode(legacy),
        ..Default::default()
    };
    let dtype: DType = raw_array::parse_dtype(dtype);
    [
        dtype.to_str(options.legacy),
        dtype.to_repr(options.legacy),
        dtype.to_short_repr(options.legacy),
        dtype.name(),
        dtype.type_str(),
        dtype.itemsize().to_string(),
        dtype.alignment().to_string(),
        dtype.is_implied(options.legacy).to_string(),
    ]
    .join("\n")
}

#[test]
fn dtypes() {
    check(include_str!("data/dtypes.txt"), describe);
}

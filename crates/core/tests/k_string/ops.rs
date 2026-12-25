//! Replays of `numpy.strings` calls, element by element.

use std::cmp::Ordering;

use rustynumpy_core::strings::buffer::*;
use rustynumpy_core::strings::search::Ucs4;
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{Checker, Value};

use crate::text::{Element, encode, units, write, write_all_sizes};

struct Case<'a> {
    op: &'a str,
    case: &'a Value,
}

impl Case<'_> {
    fn rows(&self) -> usize {
        self.column(&self.case["out"][0]).len()
    }
    fn column<'v>(&self, v: &'v Value) -> &'v Vec<Value> {
        v.as_array().unwrap()
    }
    /// Inputs of length 1 are broadcast.
    fn input(&self, k: usize, row: usize) -> &Value {
        let column = self.column(&self.case["in"][k]);
        &column[if column.len() == 1 { 0 } else { row }]
    }
    fn text<E: Encoding>(&self, k: usize, row: usize) -> Element {
        let width = self.case["width"][k].as_u64().unwrap() as usize;
        Element::new::<E>(self.input(k, row).as_str().unwrap(), width)
    }
    fn int(&self, k: usize, row: usize) -> i64 {
        self.input(k, row).as_i64().unwrap()
    }
    fn output(&self, k: usize, row: usize) -> &Value {
        &self.case["out"][k][row]
    }
    fn has_input(&self, k: usize) -> bool {
        !self.case["in"][k].is_null()
    }
}

fn replay<E: Encoding>(check: &mut Checker, case: &Case) {
    let unit = size_of::<E::Unit>();
    for row in 0..case.rows() {
        let inputs = || {
            let shown = (0..4).filter(|&k| case.has_input(k)).map(|k| case.input(k, row));
            format!("{} {} {:?}", case.case["enc"], case.op, shown.collect::<Vec<_>>())
        };
        // A fixed-width result may end with NULs, which reading an element drops.
        let shown = |got: Vec<u8>| match got.iter().rposition(|&b| b != 0) {
            Some(last) if E::FIXED => got[..(last / unit + 1) * unit].to_vec(),
            None if E::FIXED => vec![],
            _ => got,
        };
        let mut texts = |k: usize, got: Vec<u8>| {
            let got = shown(got);
            let expected = encode::<E>(case.output(k, row).as_str().unwrap());
            check.check(got == expected, || {
                format!("{}: {:?}, not {:?}", inputs(), got.escape_ascii().to_string(), expected)
            });
        };
        let a = case.text::<E>(0, row);
        let a = a.get::<E>();
        match case.op {
            "find" | "rfind" | "count" | "startswith" | "endswith" => {
                let b = case.text::<E>(1, row);
                let (b, start, end) = (b.get::<E>(), case.int(2, row), case.int(3, row));
                let got = match case.op {
                    "find" => find(a, b, start, end),
                    "rfind" => rfind(a, b, start, end),
                    "count" => count(a, b, start, end),
                    "startswith" => startswith(a, b, start, end) as i64,
                    _ => endswith(a, b, start, end) as i64,
                };
                let expected = case.output(0, row).as_i64().unwrap();
                check.check(got == expected, || format!("{}: {got}, not {expected}", inputs()));
                let found = match case.op {
                    "find" => index(a, b, start, end),
                    "rfind" => rindex(a, b, start, end),
                    _ => continue,
                };
                check.check(found.ok() == (expected >= 0).then_some(expected), inputs);
            }
            "classes" => {
                for (k, name) in case.column(&case.case["names"]).iter().enumerate() {
                    let got = match name.as_str().unwrap() {
                        "isalpha" => a.is_alpha() as i64,
                        "isdigit" => a.is_digit() as i64,
                        "isspace" => a.is_space() as i64,
                        "isalnum" => a.is_alnum() as i64,
                        "islower" => a.is_lower() as i64,
                        "isupper" => a.is_upper() as i64,
                        "istitle" => a.is_title() as i64,
                        "isdecimal" => a.is_decimal() as i64,
                        "isnumeric" => a.is_numeric() as i64,
                        "str_len" => a.num_codepoints() as i64,
                        _ => panic!("unknown class {name}"),
                    };
                    let expected = case.output(k, row).as_i64().unwrap();
                    check.check(got == expected, || format!("{name} {}: {got}", inputs()));
                }
            }
            "compare" => {
                let b = case.text::<E>(1, row);
                let (b, rstrip) = (b.get::<E>(), case.case["rstrip"].as_bool().unwrap());
                let expected = |k| case.output(k, row).as_i64().unwrap() != 0;
                let order = a.compare(&b, rstrip);
                check.check(a.equal(&b, rstrip) == expected(0), inputs);
                check.check((order == Ordering::Equal) == expected(0), inputs);
                check.check((order == Ordering::Less) == expected(1), inputs);
                check.check((order != Ordering::Less) == expected(2), inputs);
                check.check(b.compare(&a, rstrip) == order.reverse(), inputs);
            }
            "strip" | "lstrip" | "rstrip" => {
                let kind = match case.op {
                    "strip" => StripType::Both,
                    "lstrip" => StripType::Left,
                    _ => StripType::Right,
                };
                let size = a.width();
                if !case.has_input(1) {
                    texts(0, write(size, |out| lrstrip_whitespace(a, kind, out)).unwrap());
                } else {
                    let b = case.text::<E>(1, row);
                    let b = b.get::<E>();
                    texts(0, write(size, |out| lrstrip_chars(a, b, kind, out)).unwrap());
                }
            }
            "replace" => {
                let (old, new) = (case.text::<E>(1, row), case.text::<E>(2, row));
                let (old, new) = (old.get::<E>(), new.get::<E>());
                let count = replace_count(a, old, case.int(3, row));
                let size = replace_size(a, old, new, count).unwrap();
                texts(0, write_all_sizes::<E>(size, |out| replace(a, old, new, count, out)));
            }
            "expandtabs" => {
                let tabsize = case.int(1, row);
                let mut size = expandtabs_length(a, tabsize).unwrap() as usize;
                if E::FIXED {
                    let expected = case.output(1, row).as_u64().unwrap() as usize;
                    check.check(size == expected, || format!("{}: length {size}", inputs()));
                    let len = write(size, |out| expandtabs(a, tabsize, out)).unwrap().len();
                    size = len / unit;
                }
                let got = shown(write_all_sizes::<E>(size, |out| expandtabs(a, tabsize, out)));
                let expected = encode::<E>(case.output(0, row).as_str().unwrap());
                check.check(got == expected, || format!("{}: {got:?}", inputs()));
            }
            "center" | "ljust" | "rjust" => {
                let fill = case.text::<E>(2, row);
                let (width, fill) = (case.int(1, row), fill.get::<E>().first().unwrap());
                let justify = match case.op {
                    "center" => Justify::Center,
                    "ljust" => Justify::Left,
                    _ => Justify::Right,
                };
                let size = pad_size(a, width, fill).unwrap();
                texts(0, write_all_sizes::<E>(size, |out| pad(a, width, fill, justify, out)));
            }
            "zfill" => {
                let width = case.int(1, row);
                let size = pad_size(a, width, '0' as u32).unwrap();
                texts(0, write_all_sizes::<E>(size, |out| zfill(a, width, out)));
            }
            "partition" | "rpartition" => {
                let sep = case.text::<E>(1, row);
                let sep = sep.get::<E>();
                let (direction, at) = if case.op == "partition" {
                    (StartPosition::Front, find(a, sep, 0, i64::MAX))
                } else {
                    (StartPosition::Back, rfind(a, sep, 0, i64::MAX))
                };
                let sizes = partition_sizes(a, sep, at, direction).unwrap();
                for k in 0..3 {
                    let part = write_all_sizes::<E>(sizes[k], |out| {
                        let mut others = [[0u8; 400]; 2];
                        let [x, y] = &mut others;
                        let (x, y) = (BufferMut::new(x), BufferMut::new(y));
                        let out = match k {
                            0 => [out, x, y],
                            1 => [x, out, y],
                            _ => [x, y, out],
                        };
                        partition(a, sep, at, direction, out).map(|written| written[k])
                    });
                    texts(k, part);
                }
            }
            "slice" => {
                let (start, stop, step) = (case.int(1, row), case.int(2, row), case.int(3, row));
                let size = slice_size(a, start, stop, step).unwrap();
                texts(0, write_all_sizes::<E>(size, |out| slice(a, start, stop, step, out)));
            }
            "add" => {
                let b = case.text::<E>(1, row);
                let b = b.get::<E>();
                let size = concat_size(a, b).unwrap();
                texts(0, write_all_sizes::<E>(size, |out| concat(a, b, out)));
            }
            "multiply" => {
                let reps = case.int(1, row);
                if let Some(width) = case.case["cut"].as_u64() {
                    texts(0, write(width as usize, |out| multiply(a, reps, out)).unwrap());
                } else {
                    let size = multiply_size(a, reps).unwrap();
                    texts(0, write(size, |out| multiply(a, reps, out)).unwrap());
                    texts(0, write(size + 2, |out| multiply(a, reps, out)).unwrap());
                }
            }
            op => panic!("unknown operation {op}"),
        }
    }
}

#[test]
fn numpy_strings() {
    let mut check = Checker::new("numpy.strings");
    let mut seen = std::collections::BTreeSet::new();
    for case in golden_records!("string_ops") {
        let op = case["op"].as_str().unwrap();
        let replayed = Case { op, case: &case };
        match case["enc"].as_str() {
            Some("S") => replay::<Ascii>(&mut check, &replayed),
            Some("U") => replay::<Utf32>(&mut check, &replayed),
            Some("T") => replay::<Utf8>(&mut check, &replayed),
            _ => continue,
        }
        seen.insert(format!("{} {op}", case["enc"]));
    }
    assert_eq!(seen.len(), 3 * 21 - 1, "{seen:?}");
    check.finish();
}

/// Units that are no characters: surrogates and values beyond U+10FFFF.
#[test]
fn arbitrary_utf32_units() {
    let mut check = Checker::new("UTF-32 units");
    let records = golden_records!("string_ops");
    let case = records.iter().find(|case| case["op"] == "codes").unwrap();
    let bytes = |v: &Value| -> Vec<u8> {
        let codes = v.as_array().unwrap().iter();
        codes.flat_map(|c| (c.as_u64().unwrap() as u32).to_ne_bytes()).collect()
    };
    let rows = case["a"].as_array().unwrap().len();
    assert!(rows > 0);
    for row in 0..rows {
        let (a, b) = (bytes(&case["a"][row]), bytes(&case["b"][row]));
        let (a, b) = (Element::from_bytes(&a), Element::from_bytes(&b));
        let (a, b) = (a.get::<Utf32>(), b.get::<Utf32>());
        for (name, got) in [
            ("isalpha", a.is_alpha() as i64),
            ("isdigit", a.is_digit() as i64),
            ("isspace", a.is_space() as i64),
            ("isalnum", a.is_alnum() as i64),
            ("islower", a.is_lower() as i64),
            ("isupper", a.is_upper() as i64),
            ("istitle", a.is_title() as i64),
            ("isdecimal", a.is_decimal() as i64),
            ("isnumeric", a.is_numeric() as i64),
            ("str_len", a.num_codepoints() as i64),
            ("find", find(a, b, 0, i64::MAX)),
            ("rfind", rfind(a, b, 0, i64::MAX)),
            ("count", count(a, b, 0, i64::MAX)),
            ("equal", a.equal(&b, false) as i64),
            ("less", a.compare(&b, false).is_lt() as i64),
        ] {
            check.check(case[name][row] == got, || format!("{name} {a:?} {b:?}: {got}"));
        }
        let mut stripped = [0xa5; 24];
        lrstrip_chars(a, b, StripType::Both, BufferMut::new(&mut stripped)).unwrap();
        check.check(stripped[..] == bytes(&case["strip"][row]), || format!("strip {a:?} {b:?}"));
        let mut sum = [0xa5; 32];
        concat(a, b, BufferMut::new(&mut sum)).unwrap();
        check.check(sum[..] == bytes(&case["add"][row]), || format!("add {a:?} {b:?}"));
    }
    check.finish();
}

#[test]
fn slice_indices() {
    let mut check = Checker::new("slice indices");
    for case in golden_records!("string_ops").iter().filter(|case| case["op"] == "indices") {
        for row in case["rows"].as_array().unwrap() {
            let row: Vec<_> = row.as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
            let got = adjust_slice_indices(row[0] as usize, row[1], row[2], row[3]);
            check.check(got == (row[4], row[5], row[6] as usize), || format!("{row:?}: {got:?}"));
        }
    }
    check.finish();
}

#[test]
fn utf8_validation_and_size() {
    let mut check = Checker::new("UTF-8");
    let pair = |v: &Value| -> Option<(usize, usize)> {
        let v = v.as_array()?;
        Some((v[0].as_u64().unwrap() as usize, v[1].as_u64().unwrap() as usize))
    };
    for case in golden_records!("string_ops") {
        if case["op"] != "valid" && case["op"] != "encodable" {
            continue;
        }
        let (texts, sizes) = (case["in"].as_array().unwrap(), case["out"].as_array().unwrap());
        for (text, size) in texts.iter().zip(sizes) {
            let expected = pair(size);
            if case["op"] == "valid" {
                let mut bytes = encode::<Ascii>(text.as_str().unwrap());
                bytes.extend([0, 0]);
                let got = utf8::utf8_buffer_size(&bytes);
                check.check(got == expected.map(|e| e.0), || format!("{text}: {got:?}"));
                let trimmed = &bytes[..bytes.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1)];
                let got = utf8::num_codepoints_for_utf8_bytes(trimmed).ok();
                check.check(got == expected.map(|e| e.1), || format!("{text}: {got:?} characters"));
            } else {
                let codes = text.as_array().unwrap().iter().map(|c| c.as_u64().unwrap() as u32);
                let codes: Vec<_> = codes.chain([0]).collect();
                let got = utf8::utf8_size(&codes);
                check.check(got == expected, || format!("{text}: {got:?}"));
                check.check(utf8::utf8_size(&units::<Ucs4>(&codes)) == expected, || text.clone());
            }
        }
    }
    check.finish();
}

#[test]
fn errors() {
    let ab = Element::new::<Utf32>("ab", 3);
    let ab = ab.get::<Utf32>();
    let c = Element::new::<Utf32>("c", 1);
    let c = c.get::<Utf32>();
    let empty = Buffer::<Utf32>::new(&[]);
    let tabs = Buffer::<Ascii>::new(b"a\t\t");
    let mut checked = 0;
    for case in golden_records!("string_ops").iter().filter(|case| case["op"] == "error") {
        let mut memory = [0u8; 60];
        let out = BufferMut::new(&mut memory);
        let error = match case["name"].as_str().unwrap() {
            "index" => index(ab, c, 0, i64::MAX).unwrap_err(),
            "rindex" => rindex(ab, c, 0, i64::MAX).unwrap_err(),
            "partition" => partition_sizes(ab, empty, 0, StartPosition::Front).unwrap_err(),
            "slice" => slice(ab, 0, 1, 0, out).unwrap_err(),
            "expandtabs" => expandtabs_length(tabs, 1 << 31).unwrap_err(),
            "expandtabs wrap" => expandtabs_length(tabs, i64::MAX).unwrap_err(),
            "multiply fixed" => multiply(ab, 1 << 62, out).unwrap_err(),
            "multiply variable" => {
                multiply(Buffer::<Utf8>::new(b"ab"), 1 << 62, BufferMut::new(&mut [])).unwrap_err()
            }
            "fill" => ascii_fill_char(0xe9).unwrap_err(),
            name => panic!("unknown error {name}"),
        };
        let got = (error.kind().python_name(), error.message());
        assert_eq!(got, (case["type"].as_str().unwrap(), case["message"].as_str().unwrap().into()));
        checked += 1;
    }
    assert_eq!(checked, 9);
}

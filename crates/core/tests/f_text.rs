//! `core::pytext` against Python 3.13 (records from `tools/golden/gen_pytext.py`).

use num_bigint::BigInt;
use num_traits::Num;
use rustynumpy_core::error::{Error, Result};
use rustynumpy_core::pytext::*;
use rustynumpy_core::{ErrorKind, c128};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Value};

/// zlib's CRC-32.
fn crc32(bytes: &[u8]) -> u64 {
    let step = |crc: u32, &b: &u8| {
        (0..8).fold(crc ^ b as u32, |crc, _| crc >> 1 ^ (0xedb88320 & 0u32.wrapping_sub(crc & 1)))
    };
    !bytes.iter().fold(!0, step) as u64
}

/// Text in a record: a string, or a list of code points if there are surrogates.
fn code_points(v: &Value) -> Vec<u32> {
    match v {
        Value::String(s) => s.chars().map(u32::from).collect(),
        Value::Array(a) => a.iter().map(|c| c.as_u64().unwrap() as u32).collect(),
        _ => panic!("not text: {v}"),
    }
}

/// UTF-8 with surrogates, as Python's "surrogatepass" writes it.
fn encode(s: &[u32]) -> Vec<u8> {
    let mut out = Vec::new();
    for &c in s {
        match char::from_u32(c) {
            Some(c) => out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
            None => {
                out.extend([0xe0 | c >> 12, 0x80 | c >> 6 & 63, 0x80 | c & 63].map(|b| b as u8))
            }
        }
    }
    out
}

/// "TypeError: message", as the generator writes exceptions.
fn show_error(e: &Error) -> String {
    format!("{}: {}", e.kind().python_name(), e.message())
}

fn big(v: &Value) -> BigInt {
    let hex = v.as_str().unwrap().replace("0x", "");
    BigInt::from_str_radix(&hex, 16).unwrap()
}

/// Owned form of the values that are formatted.
enum Owned {
    Str(Vec<u32>),
    Bytes(Vec<u8>),
    Other(FormatArg<'static>),
}

impl Owned {
    fn new(v: &Value) -> Self {
        let (kind, v) = v.as_object().unwrap().iter().next().unwrap();
        Owned::Other(match kind.as_str() {
            "int" => FormatArg::Int(big(v)),
            "float" => FormatArg::Float(raw::one(v)),
            "complex" => FormatArg::Complex(raw::one(v)),
            "bool" => FormatArg::Bool(v.as_bool().unwrap()),
            "str" => return Owned::Str(code_points(v)),
            "bytes" => return Owned::Bytes(raw::bytes(v)),
            _ => panic!("unknown kind {kind}"),
        })
    }
    fn arg(&self) -> FormatArg<'_> {
        match self {
            Owned::Str(s) => FormatArg::Str(s),
            Owned::Bytes(b) => FormatArg::Bytes(b),
            Owned::Other(v) => v.clone(),
        }
    }
}

/// Compare one result in clear text.
fn check_clear(c: &mut Checker, got: &Result<Vec<u32>>, want: &Value, what: impl Fn() -> String) {
    let ok = match (got, want) {
        (Ok(g), Value::String(_) | Value::Array(_)) => *g == code_points(want),
        (Err(e), Value::Object(w)) => w["e"].as_str() == Some(&show_error(e)),
        _ => false,
    };
    let shown = match got {
        Ok(g) => format!("{:?}", String::from_utf8_lossy(&encode(g))),
        Err(e) => show_error(e),
    };
    c.check(ok, || format!("{}: got {shown}, want {want}", what()));
}

fn checksum(results: &[Result<Vec<u32>>]) -> u64 {
    let mut all = Vec::new();
    for (i, r) in results.iter().enumerate() {
        if i > 0 {
            all.push(b'\n');
        }
        match r {
            Ok(s) => all.extend(encode(s)),
            Err(e) => all.extend(show_error(e).bytes()),
        }
    }
    crc32(&all)
}

/// The function that returns a `String` agrees with the one that returns code points, except
/// that it fails if there are surrogates.
fn check_string(c: &mut Checker, got: &Result<Vec<u32>>, string: Result<String>, what: &str) {
    let ok = match (got, &string) {
        (Ok(g), Ok(s)) => g.iter().copied().eq(s.chars().map(u32::from)),
        (Ok(g), Err(e)) => {
            e.kind() == ErrorKind::UnicodeEncode && g.iter().any(|c| (0xd800..0xe000).contains(c))
        }
        (Err(a), Err(b)) => show_error(a) == show_error(b),
        _ => false,
    };
    c.check(ok, || format!("{what}: `String` variant gives {string:?}"));
}

#[test]
fn format_specs() {
    let mut c = Checker::new("pytext_format");
    let records = golden_records!("pytext_format");
    let values: Vec<Owned> =
        records[0]["values"].as_array().unwrap().iter().map(Owned::new).collect();
    for r in &records[1..] {
        let spec = r["s"].as_str().unwrap();
        let units = code_points(&r["s"]);
        let results: Vec<_> = values.iter().map(|v| format_spec_u32(&v.arg(), &units)).collect();
        for (v, result) in values.iter().zip(&results) {
            check_string(&mut c, result, format_spec(&v.arg(), spec), spec);
        }
        let i = r["i"].as_u64().unwrap() as usize;
        if !r["r"].is_null() {
            check_clear(&mut c, &results[i], &r["r"], || {
                format!("format({:?}, {spec:?})", values[i].arg())
            });
        }
        c.check(r["crc"].as_u64() == Some(checksum(&results)), || format!("checksum of {spec:?}"));
    }
    c.finish();
}

#[test]
fn percent_formats() {
    let mut c = Checker::new("pytext_percent");
    let records = golden_records!("pytext_percent");
    let values: Vec<Owned> =
        records[0]["values"].as_array().unwrap().iter().map(Owned::new).collect();
    for r in &records[1..] {
        let fmt = code_points(&r["f"]);
        let args: Vec<_> = r["a"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| values[i.as_u64().unwrap() as usize].arg())
            .collect();
        let got = percent_format_u32(&fmt, &args);
        if !r["r"].is_null() {
            check_clear(&mut c, &got, &r["r"], || format!("{} % {args:?}", r["f"]));
        }
        if let Some(f) = r["f"].as_str() {
            check_string(&mut c, &got, percent_format(f, &args), f);
        }
        if let Some(crc) = r.get("crc") {
            let results: Vec<_> =
                values.iter().map(|v| percent_format_u32(&fmt, &[v.arg()])).collect();
            c.check(crc.as_u64() == Some(checksum(&results)), || format!("checksum of {}", r["f"]));
        }
    }
    c.finish();
}

#[test]
fn reprs_and_classes() {
    let mut c = Checker::new("pytext_repr");
    let block_crc = |xs: &[f64]| {
        crc32(xs.iter().map(|&x| repr_f64(x)).collect::<Vec<_>>().join("\n").as_bytes())
    };
    for r in golden_records!("pytext_repr") {
        let want = r["r"].as_str();
        if let Some(block) = r.get("random") {
            let mut state = 20260u64;
            for (i, crc) in r["crc"].as_array().unwrap().iter().enumerate() {
                let xs: Vec<f64> = (0..block.as_u64().unwrap())
                    .map(|_| {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        f64::from_bits(state)
                    })
                    .collect();
                c.check(crc.as_u64() == Some(block_crc(&xs)), || format!("random block {i}"));
            }
        } else if let Some(block) = r.get("block") {
            let xs: Vec<f64> = raw::vec(&r["x"]);
            let crcs = r["crc"].as_array().unwrap();
            let blocks = xs.chunks(block.as_u64().unwrap() as usize);
            assert_eq!(blocks.len(), crcs.len());
            for (xs, crc) in blocks.zip(crcs) {
                c.check(crc.as_u64() == Some(block_crc(xs)), || {
                    format!("block starting at {:?}", xs[0])
                });
            }
        } else if let Some(x) = r.get("x") {
            for (x, want) in raw::vec::<f64>(x).into_iter().zip(r["r"].as_array().unwrap()) {
                c.check(want == &repr_f64(x), || format!("{} != {want}", repr_f64(x)));
            }
        } else if let Some(z) = r.get("z") {
            for (z, want) in raw::vec::<c128>(z).into_iter().zip(r["r"].as_array().unwrap()) {
                let got = repr_complex(z.re, z.im);
                c.check(want == &got, || format!("{got} != {want}"));
            }
        } else if let Some(s) = r.get("s") {
            let got = repr_str(&code_points(s));
            c.check(want == Some(&got), || format!("{got} != {want:?}"));
        } else if let Some(b) = r.get("b") {
            let got = repr_bytes(&raw::bytes(b));
            c.check(want == Some(&got), || format!("{got} != {want:?}"));
        } else {
            let blocks = r["classes"].as_array().unwrap();
            assert_eq!(blocks.len(), 0x440);
            for (i, crc) in blocks.iter().enumerate() {
                let start = i as u32 * 1024;
                let mut text = String::new();
                for ch in start..start + 1024 {
                    text.push(if is_printable(ch) { 'p' } else { 'n' });
                    match parse_int(&[ch], 10) {
                        Some(digit) => text += &digit.to_string(),
                        None if !matches!(ch, 0x2b | 0x2d | 0x2e)
                            && parse_float(&[ch, 0x31]).is_some() =>
                        {
                            text.push('s')
                        }
                        None => {}
                    }
                }
                c.check(crc.as_u64() == Some(crc32(text.as_bytes())), || {
                    format!("classes from {start:#x}")
                });
            }
        }
    }
    c.finish();
}

/// `PyOS_double_to_string` with every combination of flags.
#[test]
fn double_to_string() {
    let mut c = Checker::new("pytext_float");
    let records = golden_records!("pytext_float");
    let xs: Vec<f64> = raw::vec(&records[0]["x"]);
    for r in &records[1..] {
        let code = r["code"].as_str().unwrap();
        let style = match code {
            "e" | "E" => FloatStyle::Exponent,
            "f" | "F" => FloatStyle::Fixed,
            _ => FloatStyle::General,
        };
        let bits = r["flags"].as_u64().unwrap();
        let flags = FloatFlags {
            sign: bits & 1 != 0,
            add_dot_0: bits & 2 != 0,
            alternate: bits & 4 != 0,
            no_negative_zero: bits & 8 != 0,
            upper: code == "E" || code == "F" || code == "G",
        };
        let mut text = Vec::new();
        for (i, &x) in xs.iter().enumerate() {
            if i > 0 {
                text.push(b'\n');
            }
            write_float(&mut text, x, style, r["precision"].as_u64().unwrap() as u32, flags)
                .unwrap();
        }
        c.check(r["crc"].as_u64() == Some(crc32(&text)), || r.to_string());
    }
    c.finish();
}

/// Same bits, or both NaN (their sign bit matters for complex numbers, too, but is not
/// specified by Python).
fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()
}

fn check_errors<T: std::fmt::Debug>(c: &mut Checker, got: Result<T>, want: &Value, s: &Value) {
    let got = got.map_err(|e| show_error(&e)).err();
    c.check(got.as_deref() == want.as_str(), || format!("{s}: got {got:?}, want {want}"));
}

#[test]
fn parsing() {
    let mut c = Checker::new("pytext_parse");
    let short = |v: &Value| v.to_string().chars().take(100).collect::<String>();
    for r in golden_records!("pytext_parse") {
        let list = |key: &str| r[key].as_array().unwrap();
        if let Some(name) = r.get("errors") {
            for (s, want) in list("s").iter().zip(list("e")) {
                match name.as_str().unwrap() {
                    "float" => check_errors(&mut c, float_from_str(&code_points(s)), want, s),
                    "float_bytes" => {
                        check_errors(&mut c, float_from_bytes(&raw::bytes(s)), want, s)
                    }
                    "complex" => check_errors(&mut c, complex_from_str(&code_points(s)), want, s),
                    name => panic!("unknown function {name}"),
                }
            }
        } else if r.get("float").is_some() || r.get("float_bytes").is_some() {
            let key = if r.get("float").is_some() { "float" } else { "float_bytes" };
            let results: Vec<f64> = raw::vec(&r["r"]);
            assert_eq!(results.len(), list(key).len());
            for (i, (s, want)) in list(key).iter().zip(results).enumerate() {
                let want = (!list("bad").contains(&i.into())).then_some(want);
                let got = if key == "float" {
                    parse_float(&code_points(s))
                } else {
                    parse_float_bytes(&raw::bytes(s))
                };
                let ok = match (got, want) {
                    (Some(a), Some(b)) => same(a, b),
                    (a, b) => a.is_none() && b.is_none(),
                };
                c.check(ok, || format!("{key} {}: got {got:?}, want {want:?}", short(s)));
            }
        } else if r.get("complex").is_some() {
            let results: Vec<c128> = raw::vec(&r["r"]);
            assert_eq!(results.len(), list("complex").len());
            for (i, (s, want)) in list("complex").iter().zip(results).enumerate() {
                let want = (!list("bad").contains(&i.into())).then_some(want);
                let got = parse_complex(&code_points(s));
                let ok = match (got, want) {
                    (Some(a), Some(b)) => same(a.re, b.re) && same(a.im, b.im),
                    (a, b) => a.is_none() && b.is_none(),
                };
                c.check(ok, || format!("complex {s}: got {got:?}, want {want:?}"));
            }
        } else if r.get("strtod").is_some() {
            let results: Vec<f64> = raw::vec(&r["r"]);
            assert_eq!(results.len(), list("strtod").len());
            for ((s, want), n) in list("strtod").iter().zip(results).zip(list("n")) {
                let s = raw::bytes(s);
                let got = ascii_strtod(&s);
                let ok = same(got.0, want) && n.as_u64() == Some(got.1 as u64);
                c.check(ok, || {
                    format!("strtod {}: got {got:?}, want {want:?}, {n}", repr_bytes(&s))
                });
            }
        } else {
            let s = code_points(&r["int"]);
            let base = r["base"].as_u64().unwrap() as u32;
            let got = int_from_str(&s, base).map_err(|e| show_error(&e));
            let ok = match &got {
                Ok(v) => r.get("r").is_some_and(|w| big(w) == *v),
                Err(e) => r.get("e").and_then(Value::as_str) == Some(e),
            };
            c.check(ok, || {
                format!(
                    "int({}, {base}): got {got:?}, want {:?}{:?}",
                    short(&r["int"]),
                    r.get("r"),
                    r.get("e")
                )
            });
            c.check(parse_int(&s, base) == got.ok(), || "parse_int differs".to_owned());
        }
    }
    c.finish();
}

/// Cases the records cannot express. The expected values are Python's.
#[test]
fn corner_cases() {
    // The smallest `*` width is no width at all in C; the next one is too large.
    let padded = |width: i64| percent_format("%*d|", &[width.into(), 7i64.into()]);
    assert_eq!(padded(i64::MIN).unwrap(), "7|");
    assert_eq!(padded(i64::MIN + 1).unwrap_err().kind(), ErrorKind::Memory);
    assert_eq!(padded(i64::MAX).unwrap_err().kind(), ErrorKind::Memory);

    // A lone surrogate is one character of the message, although messages cannot hold it.
    let spec = ['1' as u32, 0xd800, '2' as u32];
    let error = format_spec_u32(&FormatArg::Float(1.0), &spec).unwrap_err();
    assert_eq!(
        show_error(&error),
        "ValueError: Invalid format specifier '1\u{fffd}2' for object of type 'float'"
    );
}

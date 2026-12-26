//! Format strings of the buffer protocol.

use rustynumpy_core::dtype::FieldSpec;
use rustynumpy_core::dtype::pep3118::{Placement, format_of, parse};
use rustynumpy_core::{DType, ErrorKind};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{Checker, Value as Json, json};

use crate::build::{build, compare, error_json, list, text};

#[test]
fn formats_are_read_like_numpy_does() {
    let mut c = Checker::new("dtype_format");
    for r in golden_records!("dtype_format") {
        let got = parse(Some(text(&r["format"])));
        if let Err(e) = &got {
            let cause = e.cause().map_or(Json::Null, error_json);
            c.check(Some(&cause) == r.get("cause"), || {
                format!("{}: caused by {cause}, not {:?}", r["format"], r.get("cause"))
            });
        }
        compare(&mut c, &r, &got, &["cause"]);
    }
    c.finish();
}

/// The dtype and the format of the array that a record describes, compared with what NumPy
/// `wrote`.
pub fn check_export(c: &mut Checker, r: &Json, wrote: &Json) -> DType {
    let ints = |v: &Json| list(v).iter().map(|n| n.as_i64().unwrap() as isize).collect::<Vec<_>>();
    let d = build(&r["spec"], r.get("align").is_some()).unwrap();
    let shape: Vec<usize> = ints(&r["shape"]).iter().map(|&n| n as usize).collect();
    let strides = ints(&r["strides"]);
    let placement = Placement::Array {
        address: 4096 + r["offset"].as_u64().unwrap() as usize,
        shape: &shape,
        strides: &strides,
        aligned: r["aligned"] == true,
    };
    let got = match format_of(&d, placement) {
        Ok(format) => json!(format),
        Err(e) => json!({ "error": error_json(&e) }),
    };
    c.check(got == *wrote, || format!("{d:?} {placement:?}: {got}, not {wrote}"));
    d
}

#[test]
fn formats_are_written_like_numpy_does() {
    let mut c = Checker::new("dtype_export");
    for r in golden_records!("dtype_export") {
        let d = check_export(&mut c, &r, &r["format"]);
        // What NumPy wrote can be read again, apart from padding at the end.
        if let Some(format) = r["format"].as_str()
            && d.has_fields()
        {
            let again = parse(Some(format));
            let same = again.as_ref().is_ok_and(|a| {
                let names = |d: &DType| d.names().map(|n| n.map(str::to_owned).collect::<Vec<_>>());
                names(a) == names(&d)
            });
            let empty_name = d.names().is_some_and(|mut n| n.any(str::is_empty));
            c.check(same || empty_name || again.is_err(), || {
                format!("{format} gives {again:?}, not {d:?}")
            });
        }
    }
    c.finish();
}

/// The numbers are what `memoryview` shows for `np.zeros(1, dt)`.
#[test]
fn byte_orders_given_by_their_characters_are_written() {
    let little = DType::F64.newbyteorder("<").unwrap();
    let whole = |d: &DType| {
        let place = Placement::Array { address: 64, shape: &[1], strides: &[8], aligned: true };
        format_of(d, place).unwrap()
    };
    assert_eq!((whole(&DType::F64), whole(&little)), ("d".to_owned(), "<d".to_owned()));
    let nul = "a\0b";
    let d = DType::from_list(&[FieldSpec::new(nul, DType::I32)], false).unwrap();
    assert_eq!(format_of(&d, Placement::Scalar).unwrap(), "T{i:a");
}

#[test]
fn numbers_in_other_scripts() {
    let d = parse(Some("\u{663}i")).unwrap();
    assert_eq!(format!("{d:?}"), "dtype(('<i4', (3,)))");
    let e = parse(Some("\u{b2}i")).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Value);
    let cause = e.cause().unwrap();
    assert_eq!(cause.kind(), ErrorKind::Value);
    assert_eq!(cause.message(), "invalid literal for int() with base 10: '\u{b2}'");
}

#[test]
fn nesting_has_a_limit() {
    let nested = |n: usize| parse(Some(&format!("{}i{}", "T{".repeat(n), "}".repeat(n))));
    let mut d = nested(200).unwrap();
    for _ in 0..200 {
        d = d.fields().unwrap()[0].dtype.clone();
    }
    assert_eq!(d, DType::I32);
    let e = nested(100_000).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Value);
    assert_eq!(e.cause().unwrap().kind(), ErrorKind::Recursion);
}

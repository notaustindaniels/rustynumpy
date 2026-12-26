//! Tests of the golden harness with arrays that hold references: objects of the default
//! runtime, and strings of variable width.

use rustynumpy_core::object::{ObjectRef, value::Value as Object};
use rustynumpy_core::strings::vstring;
use rustynumpy_core::{ArrayFlags, DType, NdArray, Result};
use rustynumpy_testkit::raw::records;
use rustynumpy_testkit::{Case, Outcome, Replay, Value, golden, unknown};

/// Replace the element at `offset` of an object array.
fn store(a: &NdArray, offset: isize, value: Object) {
    // SAFETY: the tests only pass offsets of elements.
    unsafe { ObjectRef::from(value).store(a.data_ptr().wrapping_offset(offset)) };
}

fn describe(a: &NdArray) -> Outcome {
    let flags = a.flags();
    let has = |f| Value::from(flags.contains(f));
    Value::from(vec![
        a.dtype().into(),
        a.shape().into(),
        a.strides().into(),
        has(ArrayFlags::C_CONTIGUOUS),
        has(ArrayFlags::F_CONTIGUOUS),
        has(ArrayFlags::ALIGNED),
        has(ArrayFlags::WRITEABLE),
        has(ArrayFlags::OWNDATA),
    ])
}

fn item(a: &NdArray, i: isize) -> NdArray {
    let p = a.data_ptr().wrapping_offset(i * a.strides()[0]);
    // SAFETY: the tests only ask for elements of `a`.
    unsafe { a.view_raw(p, a.dtype().clone(), Default::default(), Default::default()) }
}

/// `out[...] = a * 2` for the shapes in the golden file.
fn double(a: &NdArray, out: &NdArray) -> Result<Outcome> {
    for (i, x) in a.iter::<i64>()?.enumerate() {
        let last = *out.strides().last().unwrap();
        store(out, i as isize * last, Object::Int((x * 2).into()));
        if out.ndim() == 2 {
            store(out, out.strides()[0] + i as isize * last, Object::Int((x * 2).into()));
        }
    }
    Ok(Value::None)
}

fn answer(case: &Case) -> Result<Outcome> {
    Ok(match case.op() {
        "object" | "object_kinds" => case.arg(0).value(),
        "object_describe" => describe(&case.arg(0).array()),
        "object_item" => item(&case.arg(0).array(), case.arg(1).isize()).into(),
        "object_double" => double(&case.arg(0).array(), &case.kwarg("out").array())?,
        other => return unknown(other),
    })
}

#[test]
fn object_arrays() {
    let report = golden!("selftest_object").filter("object").layout().report(answer);
    assert!(report.is_ok(), "{report}");
    assert_eq!(report.count(), 20);

    // Wrong elements and wrong objects behind arguments are noticed.
    let run = |op: &str, f: &dyn Fn(&Case) -> Result<Outcome>| {
        let r = golden!("selftest_object").filter(op).report(f);
        assert!(!r.is_ok(), "the harness did not notice");
        r.to_string()
    };
    let r =
        run("object_item", &|case| Ok(item(&case.arg(0).array(), case.arg(1).isize() - 1).into()));
    assert!(r.contains("expected -2.5, got 1") && r.contains("got \"x'y\""), "{r}");
    let r = run("object_double", &|case| {
        let out = case.kwarg("out").array();
        double(&case.arg(0).array(), &out)?;
        store(&out, 0, Object::Float(1.0));
        Ok(Value::None)
    });
    assert!(r.contains("expected 0, got 1.0"), "{r}");
    let r = run("object_item", &|case| {
        let a = case.arg(0).array();
        let result = item(&a, case.arg(1).isize());
        store(&a, 0, Object::Float(1.0));
        Ok(result.into())
    });
    assert!(r.contains("modified argument 0 after the call: 1 of 6 elements"), "{r}");
}

#[test]
fn string_arrays() {
    let identity = |case: &Case| Ok(case.arg(0).value());
    let report = golden!("selftest_object").filter("string").layout().report(identity);
    assert!(report.is_ok(), "{report}");
    assert!(report.count() >= 4);

    // An element is a Python string, or the object for missing ones.
    let plain = |ok: &str, a: &NdArray| {
        let record = format!(r#"{{"op":"x","args":[],"ok":{ok}}}"#).parse().unwrap();
        Replay::from_records("x", vec![record]).report(|_| Ok(a.into())).is_ok()
    };
    let text = NdArray::zeros((), DType::VSTRING).unwrap();
    // SAFETY: the array has one element.
    unsafe { vstring::set(text.data_ptr(), Some("other")) };
    assert!(plain(r#""other""#, &text) && !plain(r#""another""#, &text));
    assert!(!plain("null", &text) && !plain("1", &text));

    let r = golden!("selftest_object").filter("string").report(|case| {
        let a = case.arg(0).array();
        // SAFETY: the array has at least one element.
        unsafe { vstring::set(a.data_ptr(), Some("other")) };
        Ok(a.into())
    });
    assert!(r.to_string().contains("got \"other\""), "{r}");
}

#[test]
fn unsupported_objects_are_reported() {
    let r = golden!("selftest_object").filter("later").report(|case| Ok(case.arg(0).value()));
    assert!(!r.is_ok() && r.to_string().contains("not supported yet"), "{r}");
    let zero = NdArray::zeros((), DType::OBJECT).unwrap();
    let record = r#"{"op":"none","args":[],"ok":null}"#.parse().unwrap();
    assert!(Replay::from_records("none", vec![record]).report(|_| Ok((&zero).into())).is_ok());
    let names: Vec<_> = records(env!("CARGO_MANIFEST_DIR"), "selftest_object")
        .iter()
        .map(|r| r["op"].as_str().unwrap().to_owned())
        .collect();
    assert!(names.iter().all(|n| ["object", "string", "later"].iter().any(|p| n.starts_with(p))));
}

//! Random chains of operations, unions, odd names and pairs of similar dtypes.

use std::hash::{BuildHasher, RandomState};

use rustynumpy_core::dtype::pep3118::dtype_from_spec;
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{Checker, Value as Json, json};

use crate::buffers::check_export;
use crate::build::{build, compare, property, text, with_warnings};

/// The records that have this key, except those of exported buffers when asked for specs.
fn records(key: &str) -> Vec<Json> {
    let all = golden_records!("dtype_fuzz");
    let is_export = |r: &Json| r.get("exported").is_some();
    let wanted = |r: &Json| r.get(key).is_some() && (key != "spec" || !is_export(r));
    let records: Vec<Json> = all.into_iter().filter(wanted).collect();
    assert!(!records.is_empty());
    records
}

#[test]
fn random_formats_match_numpy() {
    let mut c = Checker::new("dtype_fuzz formats");
    for r in records("format") {
        compare(&mut c, &r, &dtype_from_spec(text(&r["format"])), &[]);
    }
    for r in records("exported") {
        check_export(&mut c, &r, &r["exported"]);
    }
    c.finish();
}

#[test]
fn random_dtypes_match_numpy() {
    let mut c = Checker::new("dtype_fuzz");
    let state = RandomState::new();
    for r in records("spec") {
        let got = with_warnings(&mut c, &r, || build(&r["spec"], r.get("align").is_some()));
        compare(&mut c, &r, &got, &["than", "equal"]);
        if let (Ok(d), Some(than)) = (&got, r.get("than")) {
            let other = match build(&than[0], than[1] == true) {
                Ok(other) => other,
                Err(e) => {
                    c.check(false, || format!("{}: {e:?}", than[0]));
                    continue;
                }
            };
            c.check(r["equal"] == (*d == other) && r["equal"] == (other == *d), || {
                format!("{d:?} == {other:?} is not {}", r["equal"])
            });
            c.check(*d != other || state.hash_one(d) == state.hash_one(&other), || {
                format!("{d:?} and {other:?} are equal, but not their hashes")
            });
        }
        // Different types that look alike in a record still differ in native byte order.
        if let Ok(d) = &got {
            let native = d.to_native();
            c.check(native.is_native() && property(&native, "size") == json!(d.itemsize()), || {
                format!("{native:?} is not {d:?} in native byte order")
            });
        }
    }
    c.finish();
}

//! Structured dtypes made in all ways.

use std::collections::HashMap;
use std::hash::{BuildHasher, RandomState};

use rustynumpy_core::dtype::{DType, Descr};
use rustynumpy_testkit::adapt::same_dtype;
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::Checker;

use crate::build::{build, compare, with_warnings};

const SKIP: &[&str] = &["class", "same"];

#[test]
fn structured_dtypes_match_numpy() {
    let mut c = Checker::new("dtype_struct");
    for r in golden_records!("dtype_struct") {
        let got = with_warnings(&mut c, &r, || build(&r["spec"], r.get("align").is_some()));
        compare(&mut c, &r, &got, SKIP);
    }
    c.finish();
}

/// NumPy's `==` divides all dtypes of the file into classes.
#[test]
fn equality_and_hash_match_numpy() {
    let mut c = Checker::new("dtype_struct equality");
    let state = RandomState::new();
    let mut classes: HashMap<u64, Vec<DType>> = HashMap::new();
    for r in golden_records!("dtype_struct") {
        if let Some(class) = r.get("class")
            && let Ok(d) = build(&r["spec"], r.get("align").is_some())
        {
            classes.entry(class.as_u64().unwrap()).or_default().push(d);
        }
    }
    assert!(classes.len() > 1000);
    let mut hashes = HashMap::new();
    for (class, members) in &classes {
        let first = &members[0];
        for d in members {
            c.check(d == first && first == d, || format!("{d:?} != {first:?}"));
            c.check(state.hash_one(d) == state.hash_one(first), || {
                format!("hashes of {d:?} and {first:?} differ")
            });
        }
        for (other, rest) in &classes {
            c.check(class == other || *first != rest[0], || format!("{first:?} == {:?}", rest[0]));
        }
        // Distinct dtypes have distinct hashes, unless they differ in objects.
        let old = hashes.insert(state.hash_one(first), first);
        let titles = |d: &DType| format!("{d:?}").contains("((");
        c.check(old.is_none_or(titles) || titles(first), || {
            format!("{first:?} and {old:?} have the same hash")
        });
    }
    c.finish();
}

/// What a dtype says about itself is enough to build it again.
#[test]
fn round_trips() {
    let mut c = Checker::new("round trips");
    for r in golden_records!("dtype_struct") {
        let Ok(d) = build(&r["spec"], r.get("align").is_some()) else {
            continue;
        };
        // Nothing in a `descr` says that a dtype is a record or aligned, or that fields without
        // a name are not padding.
        let text = format!("{d:?}");
        let plain = d.kind() == 'V' && d.has_fields() && d.scalar_type().is_none();
        let nameless = text.contains("''") || text.contains("'T'");
        if plain
            && !nameless
            && let Ok(descr) = d.descr()
        {
            let gaps = r["descr"].as_str().unwrap().contains("('', '|V");
            match Descr::Fields(descr).to_dtype() {
                Ok(again) if !gaps => c.check(again == d, || format!("{again:?} != {d:?}")),
                Ok(again) => c.check(again.itemsize() == d.itemsize(), || {
                    format!("{again:?} and {d:?} differ in size")
                }),
                // The new names of gaps may be taken.
                Err(e) => c.check(gaps, || format!("{d:?}: {e:?}")),
            }
        }
        if let Some(fields) = d.fields()
            && d.kind() == 'V'
        {
            let align = d.is_aligned_struct();
            let mut again = DType::structured(fields.to_vec(), d.itemsize(), d.alignment(), align);
            if let Ok(a) = &mut again {
                *a = a.with_scalar_type(d.scalar_type().cloned());
            }
            c.check(again.as_ref().is_ok_and(|a| same_dtype(&d, a)), || {
                format!("{again:?} is not {d:?}")
            });
        }
    }
    c.finish();
}

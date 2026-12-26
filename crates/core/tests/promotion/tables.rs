//! All pairs of about 110 dtypes, promotion of classes and what happens to metadata.

use std::sync::Arc;

use rustynumpy_core::dtype::{
    ByteOrder, DType, DTypeClass, ExtKind, Field, Metadata, ScalarType, TypeNum, can_cast,
    promote_classes, promote_types, result_type,
};
use rustynumpy_core::error::Result;
use rustynumpy_core::{Casting, Error};
use rustynumpy_testkit::adapt::{decode_dtype, dtype_text, error_name, same_dtype};
use rustynumpy_testkit::raw::{Checker, Value, records};

pub fn table(name: &str) -> Vec<Value> {
    let mut all = records(env!("CARGO_MANIFEST_DIR"), "promotion_tables");
    all.retain(|r| r["table"] == name);
    assert!(!all.is_empty(), "no table {name}");
    all
}

fn dtype(json: &Value) -> DType {
    decode_dtype(json).unwrap()
}

/// `["TypeError", "message"]`
pub fn is_error(expected: &Value, error: &Error) -> bool {
    expected[0] == error_name(error) && expected[1] == *error.message() && error.cause().is_none()
}

/// Does the outcome match `{"dtype": ..}` or `{"error": [..]}`?
fn compare(expected: &Value, actual: &Result<DType>) -> std::result::Result<(), String> {
    let (ok, text) = match actual {
        Ok(d) => (expected.get("dtype").is_some_and(|e| same_dtype(&dtype(e), d)), dtype_text(d)),
        Err(e) => (is_error(&expected["error"], e), format!("{}: {}", error_name(e), e.message())),
    };
    if ok { Ok(()) } else { Err(format!("expected {expected}, got {text}")) }
}

/// The packages whose conversions a pair of dtypes needs. Everything else is complete.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Needs {
    Nothing,
    Strings,
    Times,
    VStrings,
    Objects,
    /// The text of `StringDType` in a message.
    Text,
}

/// What `promote_types` converts: only strings and times have to be made from other dtypes.
fn promotion_needs(a: &DType, b: &DType) -> Needs {
    use TypeNum::{Object, Unicode, VString};
    if let (Some(x), Some(y)) = (a.fields(), b.fields()) {
        let mut needs = x.iter().zip(y).map(|(x, y)| promotion_needs(&x.dtype, &y.dtype));
        return needs.find(|n| *n != Needs::Nothing).unwrap_or(Needs::Nothing);
    }
    let either = |f: &dyn Fn(TypeNum) -> bool| f(a.num()) || f(b.num());
    if either(&|n| n == Object) {
        Needs::Nothing
    } else if a.num() == VString && b.num() == VString {
        if a.vstring_params().na.is_some() && b.vstring_params().na.is_some() {
            Needs::Text
        } else {
            Needs::Nothing
        }
    } else if a.num() == b.num() {
        Needs::Nothing
    } else if either(&|n| n == VString) {
        Needs::VStrings
    } else if either(&TypeNum::is_datetime) {
        Needs::Times
    } else if either(&|n| matches!(n, TypeNum::String | Unicode)) {
        Needs::Strings
    } else {
        Needs::Nothing
    }
}

/// What the question for a cast needs.
fn cast_needs(a: &DType, b: &DType) -> Needs {
    let leaves = |d: &DType| {
        let mut all = vec![d.clone()];
        let mut nums = vec![];
        while let Some(d) = all.pop() {
            match d.ext_kind() {
                ExtKind::Struct { fields, .. } => {
                    all.extend(fields.iter().map(|f| f.dtype.clone()));
                    nums.push(TypeNum::Void);
                }
                ExtKind::SubArray { base, .. } => {
                    all.push(base.clone());
                    nums.push(TypeNum::Void);
                }
                _ => nums.push(d.num()),
            }
        }
        nums
    };
    let nums = [leaves(a), leaves(b)].concat();
    // Only a cast of the whole element to or from an object does without the other dtype.
    let is_object = |d: &DType| d.num() == TypeNum::Object;
    if nums.contains(&TypeNum::VString) && !(is_object(a) || is_object(b)) {
        Needs::VStrings
    } else if nums.contains(&TypeNum::Object) {
        Needs::Objects
    } else if nums.iter().any(|n| n.is_datetime()) {
        Needs::Times
    } else if nums.iter().any(|n| n.is_flexible()) {
        Needs::Strings
    } else {
        Needs::Nothing
    }
}

const RULES: [Casting; 5] =
    [Casting::No, Casting::Equiv, Casting::Safe, Casting::SameKind, Casting::Unsafe];

fn check_pairs(needs: Needs) {
    let list = table("dtypes").remove(0);
    let dtypes: Vec<DType> = list["dtypes"].as_array().unwrap().iter().map(dtype).collect();
    let mut c = Checker::new(format!("pairs of dtypes that need {needs:?}"));
    for row in table("pairs") {
        let a = &dtypes[row["from"].as_u64().unwrap() as usize];
        if needs == Needs::Nothing {
            let canonical = compare(&row["canonical"], &a.canonical());
            c.check(canonical.is_ok(), || {
                format!("canonical({}): {}", dtype_text(a), canonical.as_ref().unwrap_err())
            });
        }
        for (i, b) in dtypes.iter().enumerate() {
            let name = || format!("{}, {}", dtype_text(a), dtype_text(b));
            if promotion_needs(a, b) == needs {
                let result = compare(&row["promoted"][i], &promote_types(a, b));
                c.check(result.is_ok(), || {
                    format!("promote_types({}): {}", name(), result.as_ref().unwrap_err())
                });
            }
            if cast_needs(a, b) == needs {
                let rules = RULES.iter().map(|&r| can_cast(a, b, r).unwrap());
                let result: String = rules.map(|ok| if ok { '1' } else { '0' }).collect();
                let expected = row["casts"][i].as_str().unwrap();
                c.check(result == expected, || {
                    format!("can_cast({}): expected {expected}, got {result}", name())
                });
            }
        }
    }
    c.finish();
}

#[test]
fn pairs() {
    check_pairs(Needs::Nothing);
}

#[test]
fn pairs_with_strings_or_fields() {
    check_pairs(Needs::Strings);
}

#[test]
#[ignore = "late: needs W-datetime"]
fn pairs_with_times() {
    check_pairs(Needs::Times);
}

#[test]
#[ignore = "late: needs W-vstring"]
fn pairs_with_variable_strings() {
    check_pairs(Needs::VStrings);
}

#[test]
fn pairs_with_objects() {
    check_pairs(Needs::Objects);
}

#[test]
fn pairs_with_different_missing_values() {
    check_pairs(Needs::Text);
}

fn class(name: &str) -> DTypeClass {
    match name {
        "int" => DTypeClass::PyInt,
        "float" => DTypeClass::PyFloat,
        "complex" => DTypeClass::PyComplex,
        _ => TypeNum::from_char(name.chars().next().unwrap()).unwrap().into(),
    }
}

#[test]
fn classes() {
    let mut c = Checker::new("promotion of classes");
    for r in table("classes") {
        let names = r["names"].as_array().unwrap();
        let classes: Vec<_> = names.iter().map(|n| class(n.as_str().unwrap())).collect();
        let result = promote_classes(&classes);
        let ok = match &result {
            Ok(class) => r["class"] == class.to_string(),
            Err(e) => is_error(&r["error"], e),
        };
        c.check(ok, || format!("{r}, got {result:?}"));
    }
    c.finish();
}

#[test]
fn numbers_alone_stay_numbers() {
    use DTypeClass::*;
    assert_eq!(promote_classes(&[PyInt]).unwrap(), PyInt);
    assert_eq!(promote_classes(&[PyInt, PyFloat, PyInt]).unwrap(), PyFloat);
    assert_eq!(promote_classes(&[PyComplex, PyInt, PyFloat]).unwrap(), PyComplex);
    let e = promote_classes(&[]).unwrap_err();
    assert_eq!(e.message(), "at least one type needed to promote");
}

/// 1 or 2 for the metadata made by `tag`, 0 without.
fn tag_of(d: &DType) -> u64 {
    d.metadata().map_or(0, |m| *m.downcast_ref::<u64>().unwrap())
}
fn tag(d: &DType, n: u64) -> DType {
    let metadata: Metadata = Arc::new(n);
    d.with_metadata(Some(metadata))
}

#[test]
fn metadata() {
    let mut c = Checker::new("metadata of results");
    for r in table("metadata") {
        let plain = dtype(&r["dtype"]);
        let (a, b) = (tag(&plain, 1), tag(&plain, 2));
        let mut results = vec![
            ("same", promote_types(&a, &a)),
            ("different", promote_types(&a, &b)),
            ("first", promote_types(&a, &plain)),
            ("second", promote_types(&plain, &b)),
            ("single", result_type([&a])),
            ("both", result_type([&a, &b])),
        ];
        if !r["number"].is_null() {
            results
                .push(("number", result_type([(&a).into(), 1.into()] as [super::calls::Arg; 2])));
        }
        for (key, result) in results {
            let found = tag_of(&result.unwrap());
            c.check(r[key] == found, || format!("{key} of {}: {found}", r["dtype"]));
        }
    }
    for r in table("inner metadata") {
        let base = tag(&DType::I32, 1);
        let make = |offset, size, alignment, aligned| {
            let dtype = base.clone();
            let field = Field { name: "a".into(), title: None, dtype, offset };
            // SAFETY: the field ends before `size`.
            unsafe { DType::struct_unchecked(vec![field], size, alignment, aligned) }
        };
        let d = match r["name"].as_str().unwrap() {
            "field" => make(0, 4, 1, false),
            "aligned field" => make(0, 4, 4, true),
            "loose field" => make(4, 8, 1, false),
            "subarray" => DType::subarray(base.clone(), &[2]).unwrap(),
            other => panic!("unknown case {other}"),
        };
        let result = promote_types(&d, &d).unwrap();
        let inner = result.fields().map_or(result.base(), |f| &f[0].dtype);
        c.check(r["n"] == tag_of(inner), || r.to_string());
    }
    c.finish();
}

/// Only a record dtype that is promoted with itself, or alone, stays one.
#[test]
fn records_become_plain_structures() {
    let make = |first: &DType, scalar_type| {
        let field = |name: &str, dtype: &DType, offset| Field {
            name: name.into(),
            title: None,
            dtype: dtype.clone(),
            offset,
        };
        let fields = vec![field("f0", first, 0), field("f1", &DType::I32, 4)];
        // SAFETY: the two fields of four bytes follow each other.
        unsafe { DType::struct_unchecked(fields, 8, 1, false) }.with_scalar_type(scalar_type)
    };
    let swapped = DType::I32.with_byteorder(ByteOrder::Swapped);
    let plain = make(&DType::I32, None);
    let record = make(&DType::I32, Some(ScalarType::Record));
    let other = make(&swapped, Some(ScalarType::Record));
    let is_record = |d: Result<DType>| d.unwrap().is_record();
    assert!(is_record(promote_types(&record, &record)));
    assert!(!is_record(promote_types(&record, &plain)));
    assert!(!is_record(promote_types(&plain, &record)));
    assert!(!is_record(promote_types(&other, &other)));
    assert!(is_record(result_type([&record])));
    assert!(is_record(result_type([&other])));
}

/// NumPy keeps the size of the first dtype, which is too small for the elements of the result.
#[test]
fn size_of_subarrays() {
    let pair = |base: DType| DType::subarray(base, &[2]).unwrap();
    for (a, b) in [(DType::I32, DType::I64), (DType::I64, DType::I32)] {
        let promoted = promote_types(&pair(a), &pair(b)).unwrap();
        assert_eq!((promoted.itemsize(), &promoted), (16, &pair(DType::I64)));
    }
}

/// A subarray keeps the alignment of the first dtype if its elements get another type of the
/// same size. The tables cannot tell such dtypes from others.
#[test]
fn alignment_of_subarrays() {
    let make = |base: DType, align: usize| {
        let pair = DType::subarray(base, &[2]).unwrap();
        let field =
            |name: &str, dtype, offset| Field { name: name.into(), title: None, dtype, offset };
        let fields = vec![field("a", DType::I8, 0), field("b", pair, align)];
        // SAFETY: the second field begins after the first one and has 16 bytes.
        unsafe { DType::struct_unchecked(fields, align + 16, align, true) }
    };
    let (complex, object) = (make(DType::C64, 4), make(DType::OBJECT, 8));
    // From NumPy: np.promote_types(complex, object) and the other way round.
    for (a, b, size, align) in [(&complex, &object, 20, 4), (&object, &complex, 24, 8)] {
        let promoted = promote_types(a, b).unwrap();
        let field = &promoted.fields().unwrap()[1];
        assert_eq!((promoted.itemsize(), promoted.alignment()), (size, align));
        assert_eq!((field.offset, field.dtype.alignment()), (align, align));
        assert_eq!(field.dtype.subarray_parts().unwrap().0, &DType::OBJECT);
    }
}

//! `assert_raises`, `assert_raises_regex`, `assert_warns` and `assert_no_warnings`.

use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{Error, ErrorKind, Result, bail, umath};
use rustynumpy_lib::testing::*;
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::Value as Json;

const KINDS: &[ErrorKind] = {
    use ErrorKind::*;
    &[
        Value,
        Type,
        Index,
        Key,
        Attribute,
        Name,
        Axis,
        ZeroDivision,
        Overflow,
        FloatingPoint,
        Memory,
        NotImplemented,
        Runtime,
        Recursion,
        Buffer,
        Os,
        FileNotFound,
        Eof,
        Lookup,
        Syntax,
        System,
        StopIteration,
        Unicode,
        UnicodeEncode,
        UnicodeDecode,
        Assertion,
        BadZipFile,
        Zlib,
        Unpickling,
        Token,
        LinAlg,
        Mask,
        MaskedArray,
        TooHard,
        DTypePromotion,
        UFuncNoLoop,
        UFuncBinaryResolution,
        UFuncInputCasting,
        UFuncOutputCasting,
        Warning,
        Foreign,
    ]
};
const CATEGORIES: &[Category] = {
    use Category::*;
    &[
        Runtime,
        Deprecation,
        PendingDeprecation,
        Future,
        User,
        Syntax,
        Import,
        Complex,
        VisibleDeprecation,
        Rank,
        Conversion,
    ]
};

fn f() -> Result<()> {
    Ok(())
}
fn text(v: &Json) -> &str {
    v.as_str().unwrap()
}
fn is_listed(bases: &Json, name: &str) -> bool {
    bases.as_array().unwrap().iter().any(|v| v == name)
}

/// Subclasses of exceptions and warnings, the texts of failed checks, and regular expressions.
#[test]
fn golden() {
    let mut texts = Vec::new();
    let mut count = 0;
    let mut wrong = Vec::new();
    for record in golden_records!("testing_raises") {
        count += 1;
        let name = record["name"].as_str().unwrap_or_default();
        match text(&record["kind"]) {
            "error" => {
                let kind = *KINDS.iter().find(|kind| kind.python_name() == name).unwrap();
                for &base in KINDS {
                    let fails = || -> Result<()> { Err(Error::new(kind, "text")) };
                    let result = check_raises(base, fails);
                    let error = result.as_ref().unwrap_or_else(|e| e);
                    assert_eq!((error.kind(), error.to_string()), (kind, "text".to_owned()));
                    let expected = is_listed(&record["bases"], base.python_name());
                    assert_eq!(result.is_ok(), expected, "{kind:?} {base:?}");
                    assert_eq!(check_raises([ErrorKind::Buffer, base], fails).is_ok(), {
                        expected || kind == ErrorKind::Buffer
                    });
                }
                let message = |e: Error| {
                    assert_eq!(e.kind(), ErrorKind::Assertion);
                    e.to_string()
                };
                let one = check_raises(kind, f).unwrap_err();
                assert_eq!(message(one), text(&record["one"]));
                let tuple = check_raises([kind], f).unwrap_err();
                assert_eq!(message(tuple), text(&record["tuple"]));
                let two = check_raises(&[kind, ErrorKind::Value][..], f).unwrap_err();
                assert_eq!(message(two), text(&record["two"]));
                let regex = check_raises_regex(kind, "b.d", f).unwrap_err();
                assert_eq!(message(regex), text(&record["regex"]));
            }
            "warning" => {
                let is = |category: &&Category| category.python_name() == name;
                let category = *CATEGORIES.iter().find(is).unwrap();
                for &base in CATEGORIES {
                    let expected = is_listed(&record["bases"], base.python_name());
                    let result = check_warns(base, || warn(category, "text"));
                    assert_eq!(result.is_ok(), expected, "{category:?} {base:?}");
                }
            }
            "message" if record["op"] == "warns" => {
                let error = check_warns(Category::User, f).unwrap_err();
                assert_eq!(error.to_string(), text(&record["text"]));
            }
            "message" => {
                let (pattern, expected) = (text(&record["pattern"]), text(&record["text"]));
                let start = format!("\"{pattern}\" does not match \"");
                let message = &expected[start.len()..expected.len() - 1];
                let fails = || -> Result<()> { bail!(Value, "{message}") };
                let error = check_raises_regex(ErrorKind::Value, pattern, fails).unwrap_err();
                assert_eq!(
                    (error.kind(), error.to_string()),
                    (ErrorKind::Assertion, expected.into())
                );
            }
            "texts" => {
                texts = record["texts"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| text(v).to_owned())
                    .collect();
            }
            "search" => {
                let pattern = text(&record["pattern"]);
                let mut found = String::new();
                let mut error = None;
                let count = record["found"].as_str().map_or(1, str::len);
                for message in &texts[..count] {
                    let fails = || -> Result<()> { bail!(Runtime, "{message}") };
                    match check_raises_regex(ErrorKind::Runtime, pattern, fails) {
                        Ok(_) => found.push('1'),
                        Err(e) if e.kind() == ErrorKind::Assertion => found.push('0'),
                        Err(e) => {
                            error = Some(e.to_string());
                            break;
                        }
                    }
                }
                let is_right = match &error {
                    Some(error) => record["error"] == **error,
                    None => record["found"] == *found,
                };
                if !is_right {
                    wrong.push(format!("{pattern:?}: {found} {error:?}, not {record}"));
                }
            }
            kind => panic!("unknown kind {kind}"),
        }
    }
    assert!(wrong.is_empty(), "{} of {count}:\n{}", wrong.len(), wrong.join("\n"));
}

/// Syntax without an answer is refused, never misunderstood.
#[test]
fn unsupported_patterns() {
    for pattern in [
        r"(a)\1",
        "(?P<n>a)(?P=n)",
        "(?i)a",
        "(?x)a",
        "(?a)a",
        "(?i:a)",
        "a++",
        "a*+",
        "a{2}+",
        "(?>a)",
        "(a)?(?(1)b|c)",
        r"\N{DIGIT ONE}",
        r"\ud800",
        "((a{1000}){1000}){1000}",
    ] {
        let error = check_raises_regex(ErrorKind::Foreign, pattern, f).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::NotImplemented, "{pattern}: {error}");
    }
    let error = check_raises_regex(ErrorKind::Value, &"(".repeat(100_000), f).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Recursion);
    // The time is linear, also where Python needs forever.
    let fails = || -> Result<()> { bail!(Value, "{}", "a".repeat(3000)) };
    let error = check_raises_regex(ErrorKind::Value, "(a*)*(a|a)*b", fails).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Assertion);
}

#[test]
fn warnings_are_caught() {
    let both = || {
        warn(Category::Rank, "rank")?;
        warn(Category::User, "it's")?;
        Ok(5)
    };
    let result = check_no_warnings(|| {
        // The other one goes to the surrounding check.
        assert_eq!(check_warns(Category::Runtime, both)?, 5);
        Ok(())
    });
    assert_eq!(
        result.unwrap_err().to_string(),
        "Got warnings when calling <lambda>: [UserWarning(\"it's\")]"
    );
    assert_eq!(assert_no_warnings(|| Ok(3)), 3);
    assert_eq!(assert_warns(Category::User, both), 5);
    // Errors take precedence.
    let fails = || {
        umath::log(0.0)?;
        bail!(Value, "wrong")
    };
    assert_eq!(check_no_warnings::<(), _>(fails).unwrap_err().to_string(), "wrong");
    assert_eq!(check_warns::<(), _>(Category::User, fails).unwrap_err().to_string(), "wrong");
}

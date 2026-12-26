//! Type strings and comma strings.

use rustynumpy_core::dtype::DType;
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{Checker, json};

use crate::build::{build, compare, error_json, list, text, with_warnings};

#[test]
fn type_strings_match_numpy() {
    let mut c = Checker::new("dtype_text");
    for r in golden_records!("dtype_text") {
        let got = with_warnings(&mut c, &r, || build(&r["spec"], r.get("align").is_some()));
        compare(&mut c, &r, &got, &[]);
        // The type string of a dtype without fields names it, byte order included.
        // (NumPy lets negative multipliers through, but only as the result of a division.)
        if let Ok(d) = &got
            && !d.is_structured()
            && !d.typestr().contains('-')
        {
            let again: DType = match d.kind() {
                'T' => "T".parse().unwrap(),
                _ => d.typestr().parse().unwrap(),
            };
            c.check(again == *d, || format!("{:?} gives {again:?}", d.typestr()));
        }
    }
    c.finish();
}

/// All repeat counts of up to six characters, which NumPy leaves to Python's parser.
#[test]
fn repeat_counts_match_python() {
    let mut c = Checker::new("dtype_literal");
    for r in golden_records!("dtype_literal") {
        let count = r["warnings"].as_u64().unwrap() as usize;
        for t in list(&r["texts"]) {
            rustynumpy_testkit::adapt::install_warnings_handler();
            rustynumpy_testkit::adapt::begin_warnings();
            let got = match format!("{}V1", text(t)).parse::<DType>() {
                Ok(d) => json!(d.subarray_parts().map(|(_, shape)| shape)),
                Err(e) => error_json(&e),
            };
            let warnings = rustynumpy_testkit::adapt::end_warnings().len();
            c.check(got == r["result"] && warnings == count, || {
                format!("{t}: {got} and {warnings} warnings, not {}", r["result"])
            });
        }
    }
    c.finish();
}

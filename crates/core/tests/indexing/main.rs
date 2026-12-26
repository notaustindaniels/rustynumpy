//! Indexing with arrays and masks, functions that select elements, and `ufunc.at`,
//! against recorded NumPy results.

mod api;
mod at;
mod fuzz;
#[path = "../gaps/mod.rs"]
mod gaps;
#[path = "../creation/nested.rs"]
mod nested;
mod selection;

use gaps::{late_tests, now};
use nested::nested;
use rustynumpy_core::{Error, ErrorKind, Result};
use rustynumpy_testkit::{Case, Report, Value, golden, unknown};

fn index(case: &Case) -> Result<Value> {
    let a = case.arg(0).array();
    let index = case.arg(1).index();
    let result = match case.op() {
        "getitem" => a.index(&index).map(Value::from),
        "setitem" => a.set_index(&index, nested(case.arg(2).value())).map(Value::from),
        other => unknown(other),
    };
    // Python shows the argument of a `KeyError` as a literal.
    result.map_err(|e| match e.kind() {
        ErrorKind::Key => Error::new(ErrorKind::Key, format!("'{}'", e.message())),
        _ => e,
    })
}

fn combinations() -> Report {
    golden!("indexing_combinations").layout().report(index)
}
fn random() -> Report {
    golden!("indexing_random").layout().report(index)
}
fn special() -> Report {
    golden!("indexing").layout().report(index)
}

#[test]
fn index_combinations_golden() {
    now(combinations());
}

#[test]
fn index_random_golden() {
    now(random());
}

#[test]
fn index_golden() {
    now(special());
}

fn all(judge: &dyn Fn(Report)) {
    judge(combinations());
    judge(random());
    judge(special());
    selection::all(judge);
    judge(at::report());
    judge(fuzz::report());
}
late_tests!(all);

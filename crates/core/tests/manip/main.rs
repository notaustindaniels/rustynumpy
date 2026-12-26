//! Building and rearranging arrays, against recorded NumPy results.

mod api;
mod edit;
#[path = "../gaps/mod.rs"]
mod gaps;
mod grids;
mod join;
#[path = "../creation/nested.rs"]
mod nested;
mod random;
mod spaces;
mod twodim;

use std::process::Command;

use gaps::{late_tests, now};
use nested::{nested, operand};
use rustynumpy_core::NdArray;
use rustynumpy_core::create::{Nested, asarray};
use rustynumpy_core::index::Index;
use rustynumpy_testkit::{Arg, Case, Report, Value};

/// The argument after `np.asarray`.
fn array(arg: Arg) -> rustynumpy_core::Result<NdArray> {
    asarray(nested(arg.value()))
}

fn value(arg: Arg) -> Nested {
    nested(arg.value())
}

/// Python returns these as lists.
fn list(arrays: Vec<NdArray>) -> Value {
    Value::List(arrays.into_iter().map(Value::from).collect())
}

fn tuple(arrays: Vec<NdArray>) -> Value {
    Value::Tuple(arrays.into_iter().map(Value::from).collect())
}

/// NumPy returns arrays without axes as scalars.
fn scalar(a: NdArray) -> Value {
    if a.ndim() == 0 { Value::NpScalar(a) } else { a.into() }
}

/// The argument `i`, or the keyword of that name.
fn either<'a, T>(
    case: &'a Case,
    i: usize,
    name: &str,
    default: T,
    get: impl FnOnce(Arg<'a>) -> T,
) -> T {
    match case.opt_arg(i) {
        Some(arg) => get(arg),
        None => case.kwarg_or(name, default, get),
    }
}

/// One entry of an index, as `insert` and `delete` take it.
fn position(arg: Arg) -> rustynumpy_core::Result<Index> {
    Ok(match arg.value() {
        Value::None => Index::NewAxis,
        Value::Ellipsis => Index::Ellipsis,
        Value::Int(v) => match i64::try_from(v) {
            Ok(v) => Index::Int(v as isize),
            Err(_) => Index::Array(array(arg)?),
        },
        Value::Slice(_) => Index::Slice(arg.slice()),
        Value::List(items) if items.is_empty() => Index::from(Vec::<i64>::new()),
        _ => Index::Array(array(arg)?),
    })
}

/// Run a test in a process that uses no fused operations. NumPy multiplies complex numbers
/// with them if the CPU can, and so do the loops here, but the golden results are those of a
/// CPU without them.
fn without_fma(test: &str, run: impl FnOnce()) {
    const NAME: &str = "RUSTYNUMPY_CPU";
    if std::env::var_os(NAME).is_some_and(|v| v == "v2") {
        return run();
    }
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env(NAME, "v2")
        .output()
        .unwrap();
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    assert!(output.status.success(), "{}{}", text(&output.stdout), text(&output.stderr));
}

fn all(judge: &dyn Fn(Report)) {
    join::all(judge);
    edit::all(judge);
    spaces::all(judge);
    twodim::all(judge);
    grids::all(judge);
    random::all(judge);
}
late_tests!(all);

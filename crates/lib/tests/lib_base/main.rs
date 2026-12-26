//! Set operations, numeric functions, `apply_along_axis`, `vectorize`, `nan_to_num`, ...
//! against recorded NumPy results.

mod api;
mod apply;
mod functions;
mod late;
#[path = "../../../core/tests/creation/nested.rs"]
mod nested;
mod numpy_tests;
mod pieces;
mod setops;
mod type_check;

use late::now;
use nested::{nested, operand};
use rustynumpy_core::NdArray;
use rustynumpy_core::create::{Nested, asarray};
use rustynumpy_testkit::{Arg, Case, Report, Value};

/// The argument after `np.asarray`.
fn array(arg: Arg) -> rustynumpy_core::Result<NdArray> {
    asarray(value(arg))
}

fn value(arg: Arg) -> Nested {
    nested(arg.value())
}

/// NumPy returns arrays without axes as scalars.
fn scalar(a: NdArray) -> Value {
    if a.ndim() == 0 { Value::NpScalar(a) } else { a.into() }
}

fn tuple(arrays: Vec<NdArray>) -> Value {
    Value::Tuple(arrays.into_iter().map(Value::from).collect())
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

fn all(judge: &dyn Fn(Report)) {
    setops::all(judge);
    functions::all(judge);
    pieces::all(judge);
    apply::all(judge);
    type_check::all(judge);
    numpy_tests::all(judge);
}

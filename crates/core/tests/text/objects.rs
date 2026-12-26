//! Object and datetime dtypes.

use rustynumpy_core::Result;
use rustynumpy_testkit::{Case, Outcome, golden};

use super::{genfromtxt, loadtxt};

fn call(case: &Case) -> Result<Outcome> {
    if case.op().ends_with("genfromtxt") { genfromtxt::call(case) } else { loadtxt::call(case) }
}

/// A converter whose default is of another type gives object arrays without being asked.
#[test]
fn detected_object_dtypes() {
    golden!("text_genfromtxt_objects").run(genfromtxt::call);
}

#[test]
fn object_dtypes() {
    golden!("text_objects").filter("object_").run(call);
}

#[test]
#[ignore = "late: needs W-datetime"]
fn datetime_dtypes() {
    golden!("text_objects").filter("datetime_").run(call);
}

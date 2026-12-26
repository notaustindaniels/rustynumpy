//! `nditer`, `nested_iters`, `broadcast`, `flatiter` and `Arrayterator` against NumPy.

mod nditer {
    pub mod session;
}

use nditer::session::{nested, session};
use rustynumpy_testkit::golden;

/// Replays a file with sessions, or a longer one from the same generator given by its name.
fn replay(topic: &str) {
    let topic = std::env::var("NDITER_TOPIC").unwrap_or(topic.into());
    golden!(&topic).layout().run(|case| match case.op() {
        "session" => session(case),
        "nested" => nested(case),
        other => panic!("unknown operation {other}"),
    });
}

/// Every iterator that NumPy's own tests make.
#[test]
#[cfg_attr(miri, ignore)]
fn numpy_tests() {
    replay("nditer_numpy_tests");
}

#[test]
#[cfg_attr(miri, ignore)]
fn nested_numpy_tests() {
    replay("nditer_nested");
}

/// Random operands, options and steps.
#[test]
#[cfg_attr(miri, ignore)]
fn random() {
    replay("nditer_random");
}

/// All pairs of flags.
#[test]
#[cfg_attr(miri, ignore)]
fn flags() {
    replay("nditer_flags");
}

/// Conversions of objects.
#[test]
#[ignore = "late: needs F-object"]
fn numpy_tests_with_objects() {
    replay("nditer_numpy_tests_object");
}

/// Conversions of dates and times.
#[test]
#[ignore = "late: needs W-datetime"]
fn numpy_tests_with_times() {
    replay("nditer_numpy_tests_times");
}

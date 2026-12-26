//! `numpy.testing` against real NumPy: the texts of all failed checks, and what does not fail.

mod files;
mod raises;
mod replay;
mod rust;

use replay::replay;
use rustynumpy_testkit::golden;

/// The calls in NumPy's own tests, and cases for each rule.
#[test]
fn checks() {
    golden!("testing").run(replay);
}

#[test]
fn checks_random() {
    golden!("testing_random").run(replay);
}

#[test]
fn checks_objects() {
    golden!("testing_objects").run(replay);
}

#[test]
#[ignore = "late: needs W-datetime"]
fn checks_times() {
    golden!("testing_times").run(replay);
}

#[test]
#[ignore = "late: needs W-vstring"]
fn checks_strings() {
    golden!("testing_vstrings").run(replay);
}

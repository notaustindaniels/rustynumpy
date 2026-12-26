//! `numpy.strings` and `numpy.char`. Golden data: `tools/golden/gen_strings_*.py`.

use rustynumpy_testkit::golden;

#[path = "strings/api.rs"]
mod api;
#[path = "strings/calls.rs"]
mod calls;
#[path = "strings/chararray.rs"]
mod chararray;
#[path = "strings/corners.rs"]
mod corners;
#[path = "strings/edges.rs"]
mod edges;
#[path = "strings/methods.rs"]
mod methods;
#[path = "strings/random.rs"]
mod random;

/// The calls in NumPy's own tests.
#[test]
fn numpy_tests() {
    golden!("strings_numpy_tests").layout().run(calls::strings);
    golden!("strings_numpy_tests_char").layout().run(calls::chars);
}

#[test]
#[ignore = "late: needs W-vstring"]
fn numpy_tests_of_variable_width_strings() {
    golden!("strings_numpy_tests_vstring").layout().run(calls::strings);
}

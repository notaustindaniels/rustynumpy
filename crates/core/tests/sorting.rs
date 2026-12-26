//! `np.sort`, `argsort`, `partition`, `searchsorted` and `lexsort` against NumPy.

mod sorting {
    pub mod api;
    pub mod properties;
    pub mod replay;
    pub mod user;
}

use rustynumpy_testkit::golden;
use sorting::replay::answer;

/// Numbers of all types, with every algorithm, axis and memory layout.
#[test]
#[cfg_attr(miri, ignore)]
fn numbers() {
    golden!("sorting").layout().run(answer);
}

/// Arrays that reach every branch of the algorithms.
#[test]
#[cfg_attr(miri, ignore)]
fn large_arrays() {
    golden!("sorting_large").layout().run(answer);
}

/// Strings, dates, void and structured dtypes.
#[test]
#[cfg_attr(miri, ignore)]
fn other_items() {
    golden!("sorting_items").layout().run(answer);
}

/// Random dtypes, layouts and options, all combined.
#[test]
#[cfg_attr(miri, ignore)]
fn random_calls() {
    golden!("sorting_random").layout().run(answer);
}

#[test]
#[cfg_attr(miri, ignore)]
fn errors() {
    golden!("sorting_errors").layout().run(answer);
}

#[test]
#[cfg_attr(miri, ignore)]
fn variable_strings() {
    golden!("sorting_vstring").layout().run(answer);
}

/// See also `sorting_runtime.rs`.
#[test]
#[ignore = "late: needs F-object"]
fn objects() {
    golden!("sorting_object").layout().run(answer);
    golden!("sorting_casts").filter("objects").run(answer);
}

#[test]
#[ignore = "late: needs W-datetime"]
fn search_with_conversion_of_dates() {
    golden!("sorting_casts").filter("dates").run(answer);
}

#[test]
#[ignore = "late: needs W-vstring"]
fn conversions_of_variable_strings() {
    golden!("sorting_casts").filter("strings").run(answer);
}

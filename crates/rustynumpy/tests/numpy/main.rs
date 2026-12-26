//! Compares results with those of NumPy.
//!
//! Each test has the Python code next to the Rust code:
//!
//! ```text
//! #[test]
//! fn percentile() {
//!     let t = test!(percentile);
//!     let a = t.given("a = rng.normal(size=(4, 6))");
//!     t.check("np.percentile(a, 30, axis=0)", np::percentile(&a, 30, 0));
//!     t.fails("np.percentile(a, 101)", np::percentile(&a, 101, ()));
//! }
//! ```
//!
//! `tools/expected_values.py` runs the Python code with NumPy and stores the results in
//! `expected/<module>.json`. Run it after each change of a test:
//!
//! ```text
//! /path/to/python/with/numpy tools/expected_values.py [MODULE]
//! cargo test -p rustynumpy --test numpy [TEST]
//! ```

// `1..-1` is an index here, and `x * 0` a calculation with arrays.
#![allow(clippy::reversed_empty_ranges, clippy::erasing_op)]
// Some tests lend a reader, to go on behind what has been read.
#![allow(clippy::needless_borrows_for_generic_args)]

#[macro_use]
mod harness;

mod array_utils;
mod bit_generators;
mod creation;
mod datetimes;
mod einsum;
mod emath;
mod examples;
mod fft;
mod files;
mod format;
mod histograms;
mod index_tricks;
mod indexing;
mod limits;
mod linalg;
mod logic;
mod ma;
mod ma_functions;
mod ma_fuzz;
mod manipulation;
mod mathematics;
mod nanfunctions;
mod padding;
mod poly;
mod polynomial;
mod printing;
mod products;
mod random;
mod random_state;
mod rec;
mod recfunctions;
mod reductions;
mod sets;
mod sorting;
mod statistics;
mod strings;
mod testing;
mod twodim;
mod types;
mod windows;

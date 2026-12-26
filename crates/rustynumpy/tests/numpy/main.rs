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

#[macro_use]
mod harness;

mod creation;
mod indexing;
mod logic;
mod manipulation;
mod mathematics;
mod products;
mod reductions;
mod sorting;
mod twodim;
mod types;

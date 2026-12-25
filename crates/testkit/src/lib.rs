//! Golden-file differential tests: replay what real NumPy did and compare.
//!
//! * [`run_golden!`] and [`golden!`] replay calls of array functions recorded with
//!   `Golden.case` in `tools/golden/golden.py`. A test maps each recorded [`Case`] to a
//!   call of the port; the harness compares results, errors, warnings and modified
//!   arguments, and optionally memory layouts.
//! * [`raw`] reads plain records for kernels that know nothing about arrays.
//!
//! `docs/TESTING.md` has a complete example. Golden tests live in
//! `crates/<crate>/tests`, never in `#[cfg(test)]` modules: this crate links the normal
//! build of `rustynumpy-core`, whose types differ from those of a unit-test build of the
//! same crate.

pub mod adapt;
mod case;
mod compare;
mod decode;
pub mod elements;
pub mod raw;
mod replay;
mod value;

pub use case::{Arg, Case, IndexItem, Operand};
pub use compare::show;
pub use elements::Tol;
pub use replay::{Failure, Replay, Report, unknown};
pub use value::{Outcome, Value};

/// The golden file `tests/golden/<topic>.jsonl.gz` of the calling crate as a [`Replay`]
/// to configure and run:
/// `golden!("trig").ulp(1).run(|case| match case.op() { .. })`.
#[macro_export]
macro_rules! golden {
    ($topic:expr) => {
        $crate::Replay::new(env!("CARGO_MANIFEST_DIR"), $topic)
    };
}

/// Replay a golden file with exact comparison:
/// `run_golden!("topic", |case| match case.op() { "add" => .., other => unknown(other) })`.
#[macro_export]
macro_rules! run_golden {
    ($topic:expr, $f:expr $(,)?) => {
        $crate::golden!($topic).run($f)
    };
}

//! Sums, means, extrema, rounding and comparisons of whole arrays, against real NumPy.

mod large;
mod replay;
mod speed;

use replay::replay;
use rustynumpy_core::loops::kernel::{CpuLevel, cpu_level};
use rustynumpy_testkit::{Tol, golden};

/// Every function with every dtype, layout and axis, and its errors.
#[test]
fn systematic() {
    golden!("reductions").layout().run(replay);
}

/// Random arrays with random options.
#[test]
fn random() {
    golden!("reductions_random").layout().run(replay);
}

/// Random calls with extreme values, dtypes that do not fit together and all error states.
#[test]
fn mixed() {
    golden!("reductions_mixed").layout().run(replay);
}

/// NumPy multiplies complex numbers with fused operations if the CPU has them, for some
/// layouts. The files are those of a CPU without.
#[test]
fn complex_products() {
    let tol = match cpu_level() {
        CpuLevel::V3 | CpuLevel::V4 => Tol::Close { rtol: 1e-5, atol: 0.0 },
        _ => Tol::Exact,
    };
    golden!("reductions_products").tolerance(|_| tol).layout().run(replay);
    golden!("reductions_random_products").tolerance(|_| tol).layout().run(replay);
    golden!("reductions_mixed_products").tolerance(|_| tol).layout().run(replay);
}

#[test]
fn closeness() {
    golden!("reductions_closeness").layout().run(replay);
}

/// The cases of NumPy's own tests.
#[test]
fn numpy_tests() {
    golden!("reductions_numpy_tests").layout().run(replay);
}

#[test]
#[ignore = "late: needs F-object"]
fn objects() {
    golden!("reductions_objects").layout().run(replay);
    golden!("reductions_mixed_objects").layout().run(replay);
}

#[test]
#[ignore = "late: needs W-datetime"]
fn times() {
    golden!("reductions_times").layout().run(replay);
}

#[test]
fn strings() {
    golden!("reductions_strings").layout().run(replay);
}

/// The warning about infinite tolerances shows them, whatever they are.
#[test]
fn tolerances() {
    golden!("reductions_tolerances").layout().run(replay);
}

#[test]
fn vstrings() {
    let mut report = golden!("reductions_vstrings").layout().report(replay);
    report.failures.retain(|f| !f.problems.iter().any(|p| p.contains("objects to dtype")));
    assert!(report.is_ok(), "\n{report}\n");
}

/// `mean` and `ptp` of missing values, which are objects then.
#[test]
#[ignore = "late: needs F-object"]
fn vstrings_with_objects() {
    golden!("reductions_vstrings").layout().run(replay);
}

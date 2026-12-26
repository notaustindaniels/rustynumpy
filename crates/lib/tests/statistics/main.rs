//! Statistics, reductions that ignore NaN, histograms and `pad`, against real NumPy.

mod replay;

use replay::replay;
use rustynumpy_core::loops::kernel::{CpuLevel, cpu_level};
use rustynumpy_testkit::{Arg, Case, Tol, golden};

/// NumPy multiplies complex numbers with fused operations if the CPU has them. The files are
/// those of a CPU without, and squares or weighted sums differ in the last digits.
fn complex_products(case: &Case) -> Tol {
    let is_fused = matches!(cpu_level(), CpuLevel::V3 | CpuLevel::V4);
    let multiplies = match case.op() {
        "average" => case.has_kwarg("weights"),
        name => matches!(name, "nanvar" | "nanstd"),
    };
    let is_complex = case
        .args()
        .iter()
        .chain(case.opt_kwarg("weights").iter())
        .any(|arg| arg.is_array() && arg.clone().array().dtype().num().is_complex());
    if is_fused && multiplies && is_complex {
        Tol::Close { rtol: 1e-5, atol: 0.0 }
    } else {
        Tol::Exact
    }
}

/// The matrix product behind covariances adds in another order than OpenBLAS.
fn products(case: &Case) -> Tol {
    match case.op() {
        "cov" | "corrcoef" => {
            let dtype = case.opt_kwarg("dtype").and_then(Arg::opt_dtype);
            let is_single = dtype.is_some_and(|dtype| dtype.itemsize() == 4);
            Tol::Norm(if is_single { 1e-6 } else { 1e-14 })
        }
        _ => complex_products(case),
    }
}

/// `quantile`, `percentile` and their relatives with all methods.
#[test]
fn quantiles() {
    golden!("quantiles").layout().run(replay);
}

/// `median`, `average`, `cov` and `corrcoef`.
#[test]
fn statistics() {
    golden!("statistics").layout().tolerance(products).run(replay);
}

#[test]
fn statistics_random() {
    golden!("statistics_random").layout().tolerance(products).run(replay);
}

/// Results without dimensions.
#[test]
fn scalars() {
    golden!("statistics_scalars").layout().tolerance(complex_products).run(replay);
}

#[test]
fn nanfunctions() {
    golden!("nanfunctions").layout().tolerance(complex_products).run(replay);
}

#[test]
fn nanfunctions_random() {
    golden!("nanfunctions_random").layout().tolerance(complex_products).run(replay);
}

#[test]
fn histograms() {
    golden!("histograms").layout().run(replay);
}

#[test]
fn histogramdd() {
    golden!("histogramdd").layout().run(replay);
}

#[test]
fn histograms_random() {
    golden!("histograms_random").layout().run(replay);
}

#[test]
fn pad() {
    golden!("pad").layout().run(replay);
}

/// The calls in NumPy's own tests.
#[test]
fn numpy_tests() {
    golden!("statistics_numpy_tests").layout().tolerance(products).run(replay);
}

#[test]
#[ignore = "late: needs F-object"]
fn numpy_tests_objects() {
    golden!("statistics_numpy_tests_objects").layout().run(replay);
}

#[test]
#[ignore = "late: needs W-datetime"]
fn numpy_tests_times() {
    golden!("statistics_numpy_tests_times").layout().run(replay);
}

#[test]
fn numpy_tests_strings() {
    golden!("statistics_numpy_tests_strings").layout().run(replay);
}

#[test]
#[ignore = "late: needs F-object"]
fn objects() {
    golden!("statistics_late_objects").layout().tolerance(products).run(replay);
}

#[test]
#[ignore = "late: needs W-datetime"]
fn times() {
    golden!("statistics_late_times").layout().run(replay);
}

#[test]
fn strings() {
    golden!("statistics_late_strings").layout().run(replay);
}

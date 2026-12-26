//! Power series and what all bases have in common, against `tools/golden/gen_polynomial_*.py`.

mod chebyshev;
mod common;
mod properties;
mod text;
mod utils;

use std::process::Command;

use common::{number, rounding, series, series_fits, val_opts};
use rustynumpy_polynomial::chebyshev::ChebyshevBasis;
use rustynumpy_polynomial::polynomial::{PolynomialBasis, polyvalfromroots, polyvalfromroots_with};
use rustynumpy_testkit::{golden, run_golden, unknown};

common::replay_functions! {
    functions in rustynumpy_polynomial::polynomial;
    arithmetic: polyline, polyfromroots, polyadd, polysub, polymulx, polymul, polydiv, polypow,
        polypow_with, polytrim, polytrim_with;
    values: polyval, polyval_with, polyval2d, polyval3d, polyvalnd, polygrid2d, polygrid3d;
    calculus: polyder, polyder_with, polyint, polyint_with;
    fits: polyvander, polyvander2d, polyvander3d, polyfit, polyfit_with, polycompanion, polyroots;
}

/// Run a test in a process that uses no fused operations. NumPy multiplies complex numbers with
/// them if the CPU can, and so do the loops here, but the golden results are those of a CPU without
/// them.
fn without_fma(test: &str, run: impl FnOnce()) {
    const NAME: &str = "RUSTYNUMPY_CPU";
    if std::env::var_os(NAME).is_some_and(|v| v == "v2") {
        return run();
    }
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env(NAME, "v2")
        .output()
        .unwrap();
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    assert!(output.status.success(), "{}{}", text(&output.stdout), text(&output.stderr));
}

/// All types, options, special values, shapes and errors.
#[test]
fn power_series() {
    without_fma("power_series", || {
        golden!("polynomial_functions").tolerance(rounding::<PolynomialBasis>).run(functions);
    });
}

#[test]
fn random_power_series() {
    without_fma("random_power_series", || {
        golden!("polynomial_random").tolerance(rounding::<PolynomialBasis>).run(functions);
    });
}

/// Least squares and eigenvalues, within the bounds that `polynomial_cases.py` derives.
#[test]
fn fits_and_roots() {
    run_golden!("polynomial_fits", functions);
}

#[test]
fn values_from_roots() {
    without_fma("values_from_roots", || {
        run_golden!("polynomial_valfromroots", |case| Ok(match case.op() {
            "valfromroots" => {
                let (x, r) = (number(case.arg(0)), case.arg(1).array_like());
                match case.has_kwarg("tensor") {
                    false => polyvalfromroots(x, r)?.into(),
                    true => polyvalfromroots_with(x, r, &val_opts(case))?.into(),
                }
            }
            other => return unknown(other),
        }));
    });
}

/// The class: constructors, methods, operators, composition and conversion.
#[test]
fn series_class() {
    without_fma("series_class", || {
        golden!("polynomial_series")
            .tolerance(rounding::<PolynomialBasis>)
            .run(series::<PolynomialBasis, ChebyshevBasis>);
    });
}

#[test]
fn series_fits_and_roots() {
    run_golden!("polynomial_series_fits", series_fits::<PolynomialBasis>);
}

/// Coefficients and points that are Python objects.
#[test]
fn objects() {
    golden!("polynomial_objects").run(|case| match case.op() {
        op if op.starts_with("p.") || !op.starts_with(char::is_alphabetic) => {
            series::<PolynomialBasis, ChebyshevBasis>(case)
        }
        "divmod" | "convert" => series::<PolynomialBasis, ChebyshevBasis>(case),
        _ => functions(case),
    });
}

/// Dates and time spans as coefficients, points and intervals.
#[test]
#[ignore = "late: needs W-datetime"]
fn times() {
    golden!("polynomial_times").run(|case| match case.op() {
        "new" | "cls.identity" => series::<PolynomialBasis, ChebyshevBasis>(case),
        "val" | "der" | "int" | "vander" => functions(case),
        "valfromroots" => {
            Ok(polyvalfromroots(number(case.arg(0)), case.arg(1).array_like())?.into())
        }
        _ => utils::call(case),
    });
}

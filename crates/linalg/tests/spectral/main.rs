//! Spectra, least squares and norms, against `tools/golden/gen_linalg_spectral.py` and
//! `gen_linalg_spectral_random.py`.

mod calls;
mod check;
mod properties;
mod speed;

use rustynumpy_testkit::{Arg, Case, Tol, golden};

/// The bounds that the generator gives. The spectral functions have a comparison of their own, see
/// the module `check`.
fn tolerance(case: &Case) -> Tol {
    let bound = |name| case.opt_kwarg(name).filter(|tol| !tol.is_none()).map(Arg::f64);
    match (bound("rtol_"), bound("atol_")) {
        (None, None) => Tol::Exact,
        (rtol, atol) => Tol::Close { rtol: rtol.unwrap_or(0.0), atol: atol.unwrap_or(0.0) },
    }
}

/// Types, layouts, stacks, shapes, options, special values, errors, random matrices.
#[test]
fn spectra_and_least_squares() {
    golden!("linalg_spectral").layout().tolerance(tolerance).run(calls::call);
}

#[test]
fn norms() {
    golden!("linalg_norms").layout().tolerance(tolerance).run(calls::call);
}

/// Norms of arrays of objects.
#[test]
#[ignore = "late: needs F-object"]
fn objects() {
    golden!("linalg_norms_object").layout().tolerance(tolerance).run(calls::call);
}

/// Norms of dates and time spans.
#[test]
#[ignore = "late: needs W-datetime"]
fn dates() {
    golden!("linalg_norms_datetime").layout().tolerance(tolerance).run(calls::call);
}

#[test]
fn generalized_ufuncs() {
    golden!("linalg_spectral_gufuncs").layout().tolerance(tolerance).run(calls::gufunc);
}

/// Any mixture of types, shapes, layouts and options, fitting or not.
#[test]
fn random_calls() {
    golden!("linalg_spectral_random").layout().tolerance(tolerance).run(|case| match case.op() {
        "gufunc" => calls::gufunc(case),
        _ => calls::call(case),
    });
}

//! Equations, determinants and factorisations, against `tools/golden/gen_linalg_basic.py`.

mod calls;
mod properties;
mod speed;

use rustynumpy_testkit::{Arg, Case, Tol, golden};

/// What LAPACK computes depends on the CPU in the last digits. The generator gives such cases the
/// bound that error analysis gives, `C * n * eps * cond`, relative to the largest element of the
/// result; the others are exact.
fn tolerance(case: &Case) -> Tol {
    match case.opt_kwarg("tol").map(Arg::f64) {
        // The logarithm of a determinant near 1 has the absolute error that the determinant has
        // relatively.
        Some(tol) if case.op() == "slogdet" => Tol::Close { rtol: tol, atol: tol },
        Some(tol) => Tol::Norm(tol),
        None => Tol::Exact,
    }
}

/// Types, layouts, stacks, empty and singular matrices, special values, errors.
#[test]
fn equations_and_factorisations() {
    golden!("linalg_factor").layout().tolerance(tolerance).run(calls::call);
}

#[test]
fn random_matrices() {
    golden!("linalg_random").layout().tolerance(tolerance).run(calls::call);
}

#[test]
fn powers_products_and_tensors() {
    golden!("linalg_products").layout().tolerance(tolerance).run(calls::call);
}

/// Products of arrays of objects.
#[test]
#[ignore = "late: needs F-object"]
fn objects() {
    golden!("linalg_object").layout().tolerance(tolerance).run(calls::call);
}

/// `qr` converts dates and time spans to `float64`.
#[test]
#[ignore = "late: needs W-datetime"]
fn dates() {
    golden!("linalg_datetime").layout().run(calls::call);
}

#[test]
fn generalized_ufuncs() {
    golden!("linalg_gufuncs").layout().tolerance(tolerance).run(calls::gufunc);
}

/// Random combinations of shapes, types and memory layouts, and `out` in the memory of an operand.
#[test]
fn mixtures() {
    golden!("linalg_mixed").layout().tolerance(tolerance).run(|case| match case.op() {
        "gufunc" => calls::gufunc(case),
        _ => calls::call(case),
    });
}

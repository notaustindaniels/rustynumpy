//! `dot`, `matmul` and their relatives, against `tools/golden/gen_linear.py`.

mod calls;
mod large;
mod speed;

use rustynumpy_core::errstate::{self, ErrMode, ErrState};
use rustynumpy_testkit::{Case, Tol, golden};

/// Integers and floating point numbers that are integers.
#[test]
fn dot_and_relatives() {
    golden!("linear_dot").layout().run(calls::call);
}

#[test]
fn generalized_ufuncs() {
    golden!("linear_matmul").layout().run(calls::call);
}

/// Random floating point numbers.
///
/// Sums of BLAS depend on the instruction set (NumPy's own results differ between machines), so
/// cases whose name ends in `~` get the error bound of a sum of products: a multiple of the number
/// of terms (at most 90) times the precision, relative to the largest element.
#[test]
fn rounding() {
    let tolerance = |case: &Case| match case.op().ends_with('~') {
        true if case.arg(0).array().dtype().char() as u8 | 32 == b'f' => {
            Tol::Norm(90.0 * f64::from(f32::EPSILON))
        }
        true => Tol::Norm(90.0 * f64::EPSILON),
        false => Tol::Exact,
    };
    golden!("linear_random").layout().tolerance(tolerance).run(calls::call);
}

/// Random types, shapes and layouts, against `tools/golden/gen_linear_fuzz.py`.
///
/// If BLAS is involved the results may differ in their rounding, where large integers meet floating
/// point numbers, and in the signs of complex zeros: both depend on the CPU.
#[test]
fn random_calls() {
    let ignore = ErrState::default().with_mode(errstate::ALL, ErrMode::Ignore);
    let tolerance = |case: &Case| {
        let blas = |i| "fdFD".contains(case.arg(i).array().dtype().char());
        if blas(0) || blas(1) { Tol::Norm(4.0 * f64::EPSILON) } else { Tol::Exact }
    };
    golden!("linear_fuzz").layout().tolerance(tolerance).run(|case| {
        match case.op().ends_with('!') {
            true => errstate::with(ignore.clone(), || calls::call(case)),
            false => calls::call(case),
        }
    });
}

#[test]
#[ignore = "late: needs W-datetime"]
fn dates_and_time_spans() {
    golden!("linear_times").layout().run(calls::call);
}

#[test]
#[ignore = "late: needs F-object"]
fn objects() {
    golden!("linear_objects").run(calls::call);
}

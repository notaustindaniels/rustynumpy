//! `einsum` and `einsum_path`, against `tools/golden/gen_einsum.py`.

mod calls;
mod naive;
mod speed;

use rustynumpy_core::errstate::{self, ErrMode, ErrState};
use rustynumpy_testkit::{Case, Tol, golden};

/// Random subscripts and shapes, and vectors of many lengths.
#[test]
fn sums() {
    golden!("einsum_sums").layout().run(calls::call);
}

/// Random memory layouts, and options.
#[test]
fn layouts() {
    let ignore = ErrState::default().with_mode(errstate::ALL, ErrMode::Ignore);
    golden!("einsum_layouts")
        .layout()
        .run(|case| errstate::with(ignore.clone(), || calls::call(case)));
}

/// Floating point sums depend on where the runs of the inner loop end.
#[test]
fn long_sums() {
    golden!("einsum_long").layout().run(calls::call);
}

/// BLAS rounds differently from CPU to CPU, so cases whose name ends in `~` get an error bound.
fn blas(case: &Case) -> Tol {
    if !case.op().ends_with('~') {
        return Tol::Exact;
    }
    let single = case
        .args()
        .into_iter()
        .any(|arg| arg.is_array() && "fF".contains(arg.array().dtype().char()));
    Tol::Norm(200.0 * if single { f64::from(f32::EPSILON) } else { f64::EPSILON })
}

#[test]
fn steps() {
    golden!("einsum_steps").layout().tolerance(blas).run(calls::call);
}

#[test]
fn paths_and_reports() {
    golden!("einsum_paths").run(calls::call);
}

#[test]
fn mistakes() {
    golden!("einsum_errors").layout().run(calls::call);
}

/// The calls that NumPy's own tests make.
#[test]
fn numpy_tests() {
    golden!("einsum_numpy_tests").layout().tolerance(blas).run(calls::call);
}

#[test]
#[ignore = "late: needs W-datetime"]
fn dates_and_time_spans() {
    golden!("einsum_times").layout().run(calls::call);
}

#[test]
#[ignore = "late: needs F-object"]
fn objects() {
    golden!("einsum_objects").run(calls::call);
}
